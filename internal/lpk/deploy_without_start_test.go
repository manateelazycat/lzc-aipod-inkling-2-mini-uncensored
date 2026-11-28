package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDeployWithoutStartContractOrinAndThor(t *testing.T) {
	srv, err := NewServer("http://127.0.0.1:1", t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	// 1. Descriptor advertises deployWithoutStart=true
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/descriptor", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("descriptor status=%d", rec.Code)
	}
	var desc Descriptor
	if err := json.Unmarshal(rec.Body.Bytes(), &desc); err != nil {
		t.Fatalf("unmarshal descriptor: %v", err)
	}
	if !desc.Capabilities["deployWithoutStart"] {
		t.Fatalf("expected capabilities.deployWithoutStart=true, got %+v", desc.Capabilities)
	}

	// 2. Query parser defaults to true and parses false/true/invalid
	if v, err := parseAutoStartQueryParam(httptest.NewRequest(http.MethodGet, "/?serialNumber=s", nil)); err != nil || !v {
		t.Fatalf("expected omitted autoStart=true, got %v err=%v", v, err)
	}
	if v, err := parseAutoStartQueryParam(httptest.NewRequest(http.MethodGet, "/?serialNumber=s&autoStart=false", nil)); err != nil || v {
		t.Fatalf("expected autoStart=false, got %v err=%v", v, err)
	}
	if _, err := parseAutoStartQueryParam(httptest.NewRequest(http.MethodGet, "/?serialNumber=s&autoStart=bad", nil)); err == nil {
		t.Fatalf("expected invalid autoStart error")
	}

	// 3. Orin (64GB) & Thor (128GB) preflight with autoStart=false when RAM=0 (busy pod) is NOT blocked
	for _, tc := range []struct {
		name      string
		model     string
		platform  string
		totalMem  int64
	}{
		{"orin-64g", "NVIDIA Jetson AGX Orin", "agxorin-jp7", 64 << 30},
		{"thor-128g", "NVIDIA Jetson AGX Thor", "thor-jp7", 128 << 30},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fakeHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/model-host/v1/devices":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"devices": []map[string]any{{
							"serialNumber": "sn-1", "name": tc.name, "model": tc.model,
							"platform": tc.platform, "ip": "192.168.1.50", "online": true,
						}},
					})
				case "/model-host/v1/devices/sn-1/resources":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"memoryTotalBytes": tc.totalMem, "memoryAvailableBytes": 0,
						"diskAvailableBytes": int64(800) << 30, "diskAvailableKnown": true,
					})
				case "/model-host/v1/devices/sn-1/process/status":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"services": map[string]any{"other-llm": map[string]any{"state": "running"}},
					})
				case "/model-host/v1/devices/sn-1/images/status", "/model-host/v1/devices/sn-1/artifacts/status":
					_ = json.NewEncoder(w).Encode(map[string]any{"ready": true})
				default:
					_ = json.NewEncoder(w).Encode(map[string]any{})
				}
			}))
			defer fakeHost.Close()

			s2, err := NewServer(fakeHost.URL, t.TempDir())
			if err != nil {
				t.Fatalf("NewServer: %v", err)
			}
			defer s2.Close()

			req := httptest.NewRequest(http.MethodGet, "/api/v1/deployments/requirements?serialNumber=sn-1&autoStart=false", nil)
			req.Header.Set("X-HC-User-ID", "u1")
			rr := httptest.NewRecorder()
			s2.Handler().ServeHTTP(rr, req)
			if rr.Code != http.StatusOK {
				t.Fatalf("preflight status=%d body=%s", rr.Code, rr.Body.String())
			}
			var body map[string]any
			_ = json.Unmarshal(rr.Body.Bytes(), &body)
			if blocked, _ := body["blocked"].(bool); blocked {
				t.Fatalf("expected autoStart=false not blocked on busy %s: %+v", tc.name, body)
			}
			if rc, _ := body["requiresConfirmation"].(bool); rc {
				t.Fatalf("expected autoStart=false requiresConfirmation=false on busy %s: %+v", tc.name, body)
			}
		})
	}
}
