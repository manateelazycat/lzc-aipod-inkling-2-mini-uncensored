package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"inkling2-mini-deployer/internal/config"
)

func TestDualSourceAllowlist(t *testing.T) {
	for _, bad := range []struct{ url, provider string }{
		{"https://registry-static.lazycat.cloud/docker/registry/v2/blobs/sha256/ab/abcd/data", "modelscope"},
		{"https://registry.lazycat.cloud/test.tar", "huggingface"},
		{"http://huggingface.co/a/b/resolve/commit/f", "huggingface"},
		{"https://huggingface.co/a/b/resolve/commit/f", "modelscope"},
		{"https://modelscope.cn/models/a/b/resolve/commit/f", "huggingface"},
	} {
		if err := ValidateAllowedSourceURL(bad.url, bad.provider); err == nil {
			t.Fatalf("expected error for %s (%s)", bad.url, bad.provider)
		}
	}

	for _, good := range []struct{ url, provider string }{
		{"https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored/resolve/" + strings.Repeat("a", 40) + "/model-00001-of-00001.safetensors", "huggingface"},
		{"https://modelscope.cn/models/manateelazycat/Inkling-2-Mini-Uncensored/resolve/" + strings.Repeat("b", 40) + "/model-00001-of-00001.safetensors", "modelscope"},
	} {
		if err := ValidateAllowedSourceURL(good.url, good.provider); err != nil {
			t.Fatalf("expected valid URL %s, got err: %v", good.url, err)
		}
	}
}

func TestDualImageIDPreflight(t *testing.T) {
	ociID := "sha256:" + strings.Repeat("1", 64)
	cfgID := "sha256:" + strings.Repeat("2", 64)

	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/model-host/v1/devices/sn-1/images/status" {
			var req ImageStatusRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.ImageID == cfgID {
				writeJSON(w, http.StatusOK, ImageStatusResponse{Image: req.Image, ImageID: cfgID, Ready: true})
				return
			}
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: req.Image, Ready: false})
			return
		}
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
	}))

	rt := RuntimeTargetManifest{
		Target:        config.TargetOrinJP7,
		Image:         "local/inkling-2-mini-uncensored-orin-jp7:0.1.0",
		ImageID:       ociID,
		ConfigImageID: cfgID,
	}
	ready, matched, err := srv.deviceRuntimeImageReady(t.Context(), "sn-1", "u1", rt)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !ready || matched != cfgID {
		t.Fatalf("expected match on configImageId %s, got ready=%v matched=%q", cfgID, ready, matched)
	}
}

func TestMultiEngineComposeGenerationAndSanitization(t *testing.T) {
	groups := []ModelGroupEntry{
		{Role: "model", MountTarget: "/model"},
		{Role: "draft", MountTarget: "/draft"},
	}
	settings := deploymentSettings{ContextLength: 1048576, Concurrency: 8, ModelProvider: "modelscope"}

	sgRT := RuntimeTargetManifest{
		Target:             config.TargetThor,
		Image:              "local/inkling-2-mini-uncensored-thor:0.2.0",
		RuntimeImageSHA256: strings.Repeat("a", 64),
		LaunchProfile: RuntimeLaunchProfile{
			Engine:               config.EngineSGLang,
			MaxNumSeqs:           48,
			MaxNumBatchedTokens:  8192,
			SpeculativeMethod:    "DFLASH",
			NumSpeculativeTokens: 8,
			ReasoningParser:      "inkling",
			ToolCallParser:       "inkling2",
			MountHostPtxas:       true,
			ExtraEnv:             map[string]string{"INKLING_KV12S": "1", "PYTHONPATH": "/opt/inkling-overlay"},
			ExtraArgs:            []string{"--cuda-graph-max-bs-decode=48", "--swa-full-tokens-ratio", "0.037", "--max-mamba-cache-size", "512"},
		},
	}
	budget := ComputeMemoryBudget(config.TargetThor, 122<<30, 1048576, nil)
	sgCompose, err := BuildInferenceCompose(config.TargetThor, sgRT, groups, "/ssd/models/inkling2", "cache-thor", settings, budget)
	if err != nil {
		t.Fatalf("sglang BuildInferenceCompose error: %v", err)
	}
	ss := string(sgCompose)
	for _, want := range []string{
		`pull_policy: never`,
		`shm_size: 16gb`,
		`AIPOD_METRICS_PORT: "18152"`,
		`INKLING_KV12S: "1"`,
		`PYTHONPATH: "/opt/inkling-overlay"`,
		`/ssd/models/inkling2/draft:/draft:ro`,
		`sglang.launch_server`,
		`--served-model-name","inkling-2-mini-uncensored"`,
		`--context-length","1048576"`,
		`--speculative-algorithm","DFLASH"`,
		`--speculative-draft-model-path","/draft"`,
		`--speculative-draft-attention-backend","fa4"`,
		`--speculative-use-block-verification"`,
		`--reasoning-parser","inkling"`,
		`--tool-call-parser","inkling2"`,
		`--weight-loader-disable-mmap"`,
		`--enable-metrics`,
		`/usr/local/cuda/bin/ptxas:/usr/local/cuda/bin/ptxas:ro`,
	} {
		if !strings.Contains(ss, want) {
			t.Fatalf("sglang compose missing %q:\n%s", want, ss)
		}
	}

	raw := "failed launching registry.lazycat.cloud/catdogai/inkling2:dev with --quantization modelopt at /ssd/lzc-ai-agent/models/inkling2 and https://user:pass@huggingface.co/a?token=secret"
	clean := SanitizePublicText(raw)
	for _, secret := range []string{"registry.lazycat.cloud", "--quantization", "/ssd/lzc-ai-agent", "token=secret", "user:pass"} {
		if strings.Contains(clean, secret) {
			t.Fatalf("SanitizePublicText leaked %q: %s", secret, clean)
		}
	}
}

func TestBuildPiAgentConfig(t *testing.T) {
	cfg := BuildPiAgentConfig(DeploymentRecord{
		ContextLength: 131072,
		APIURL:        "https://inkling2.example.heiyu.space/api",
	})
	providers := cfg["providers"].(map[string]any)
	prov := providers["inkling-2-mini-uncensored"].(map[string]any)
	if prov["baseUrl"] != "https://inkling2.example.heiyu.space/api/v1" {
		t.Fatalf("unexpected baseUrl: %v", prov["baseUrl"])
	}
	compat := prov["compat"].(map[string]any)
	if compat["thinkingFormat"] != "chat-template" {
		t.Fatalf("expected thinkingFormat=chat-template, got %v", compat["thinkingFormat"])
	}
	if compat["supportsReasoningEffort"] != true {
		t.Fatalf("expected supportsReasoningEffort=true, got %v", compat["supportsReasoningEffort"])
	}
	kwargs, ok := compat["chatTemplateKwargs"].(map[string]any)
	if !ok || kwargs["reasoning_effort"] == nil {
		t.Fatalf("expected chatTemplateKwargs.reasoning_effort, got %#v", compat["chatTemplateKwargs"])
	}
}

func newTestServer(t *testing.T, handler http.Handler) *Server {
	t.Helper()
	ts := httptest.NewServer(handler)
	t.Cleanup(ts.Close)
	srv, err := NewServer(ts.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer failed: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

func TestEmbeddedManifestsLoadAndMemoryBudgets(t *testing.T) {
	m, err := LoadManifests()
	if err != nil {
		t.Fatalf("LoadManifests failed: %v", err)
	}
	for _, target := range []string{config.TargetThor, config.TargetOrinJP7} {
		if _, exists := m.Runtimes.Targets[target]; !exists {
			t.Fatalf("missing runtime target %s", target)
		}
	}
	for _, tc := range []struct {
		name     string
		target   string
		memBytes int64
		ctxLen   int
		wantFit  bool
	}{
		{"thor-t5000-131k", config.TargetThor, 122 << 30, 131072, true},
		{"thor-t5000-262k", config.TargetThor, 122 << 30, 262144, true},
		{"thor-t5000-1m", config.TargetThor, 122 << 30, 1048576, true},
		{"thor-t4000-131k", config.TargetThor, 60 << 30, 131072, true},
		{"thor-t4000-1m-rejected", config.TargetThor, 60 << 30, 1048576, false},
		{"orin-jp7-131k", config.TargetOrinJP7, 61 << 30, 131072, true},
		{"orin-jp7-262k", config.TargetOrinJP7, 61 << 30, 262144, true},
		{"orin-jp7-1m-rejected", config.TargetOrinJP7, 61 << 30, 1048576, false},
		{"32gb-rejected", config.TargetOrinJP7, 31 << 30, 131072, false},
	} {
		b := ComputeMemoryBudget(tc.target, tc.memBytes, tc.ctxLen, m)
		if tc.wantFit && b.TotalCapacityTooSmall {
			t.Fatalf("%s expected to fit, got error: %s", tc.name, b.CapacityError)
		}
		if !tc.wantFit && !b.TotalCapacityTooSmall {
			t.Fatalf("%s expected rejection, got fit (required=%d)", tc.name, b.RequiredBytes)
		}
	}
}

func TestDescriptorDeviceProfilesAndAutoDefaultContext(t *testing.T) {
	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{
				{SerialNumber: "sn-thor", Name: "Thor", Model: "NVIDIA Jetson AGX Thor Developer Kit", L4TVersion: "39.2.0", IP: "192.168.1.113", Online: true},
				{SerialNumber: "sn-orin", Name: "Orin", Model: "NVIDIA Jetson AGX Orin Developer Kit", L4TVersion: "39.2.1", IP: "192.168.1.86", Online: true},
			})
		case "/model-host/v1/devices/sn-thor/resources":
			writeJSON(w, http.StatusOK, HostDeviceResources{MemoryTotalBytes: 122 << 30, MemoryAvailableBytes: 110 << 30, DiskAvailableBytes: 200 << 30, DiskAvailableKnown: true})
		case "/model-host/v1/devices/sn-orin/resources":
			writeJSON(w, http.StatusOK, HostDeviceResources{MemoryTotalBytes: 61 << 30, MemoryAvailableBytes: 56 << 30, DiskAvailableBytes: 200 << 30, DiskAvailableKnown: true})
		case "/model-host/v1/devices/sn-thor/process/status", "/model-host/v1/devices/sn-orin/process/status":
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: map[string]HostServiceStatus{}})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
		}
	}))

	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/descriptor", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("descriptor status=%d", rec.Code)
	}
	var desc Descriptor
	if err := json.Unmarshal(rec.Body.Bytes(), &desc); err != nil {
		t.Fatalf("unmarshal descriptor: %v", err)
	}
	if desc.Model.ContextLength != 1048576 {
		t.Fatalf("expected default descriptor context 1048576, got %d", desc.Model.ContextLength)
	}
	if desc.DeviceProfiles["thor"].DefaultContextLength != 1048576 {
		t.Fatalf("expected thor profile default 1048576, got %d", desc.DeviceProfiles["thor"].DefaultContextLength)
	}
	if desc.DeviceProfiles["orin"].DefaultContextLength != 262144 || desc.DeviceProfiles["orin"].MaxContextLength != 262144 {
		t.Fatalf("expected orin profile default/max 262144, got %+v", desc.DeviceProfiles["orin"])
	}

	for _, tc := range []struct {
		serial  string
		wantCtx int
	}{
		{"sn-thor", 1048576},
		{"sn-orin", 262144},
	} {
		req := httptest.NewRequest(http.MethodGet, "/api/v1/deployments/requirements?serialNumber="+tc.serial, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rr := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rr, req)
		if rr.Code != http.StatusOK {
			t.Fatalf("%s requirements status=%d body=%s", tc.serial, rr.Code, rr.Body.String())
		}
		var body map[string]any
		_ = json.Unmarshal(rr.Body.Bytes(), &body)
		if int(body["contextLength"].(float64)) != tc.wantCtx {
			t.Fatalf("%s expected auto contextLength=%d, got %v", tc.serial, tc.wantCtx, body["contextLength"])
		}
		if body["insufficientMemory"].(bool) {
			t.Fatalf("%s unexpectedly insufficientMemory: %v", tc.serial, body["resourceError"])
		}
	}
}
