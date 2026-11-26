package lpk

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"inkling2-mini-deployer/internal/config"
)

func setupLifecycleTestFixtures(t *testing.T) (driveBase string, modelContent []byte, imgID string) {
	t.Helper()
	driveBase = t.TempDir()
	t.Setenv("INKLING2_NETWORK_DRIVE_BASE", driveBase)

	modelContent = []byte("fake-qwen36-nvfp4-weights")
	modelSum := sha256Hex(modelContent)
	rev := strings.Repeat("a", 40)
	rtRev := strings.Repeat("b", 40)
	rtSha := strings.Repeat("c", 64)
	imgID = "sha256:" + strings.Repeat("d", 64)

	modelsManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-model-manifest.v1",
  "status": "locked",
  "modelId": "inkling-2-mini-uncensored",
  "models": [
    {
      "id": "thor-nvfp4",
      "targets": ["thor"],
      "role": "model",
      "destination": "model",
      "mountTarget": "/model",
      "name": "Inkling 2 Mini Uncensored",
      "sources": {
        "huggingface": {"repository": "nvidia/Inkling-2-Mini-Uncensored", "revision": %q},
        "modelscope": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored", "revision": %q}
      },
      "files": [
        {"path": "model.safetensors", "size": %d, "sha256": %q}
      ]
    }
  ]
}`, rev, rev, len(modelContent), modelSum)

	runtimesManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-images.v1",
  "status": "locked",
  "targets": {
    "thor": {
      "target": "thor",
      "displayName": "AGX Thor",
      "image": "local/inkling-2-mini-uncensored-thor:0.1.0",
      "imageId": %q,
      "configImageId": %q,
      "runtimeImageSha256": %q,
      "name": "inkling-2-mini-uncensored-thor-0.1.0.tar.gz",
      "size": 1024,
      "unpackedSize": 4096,
      "sha256": %q,
      "launchProfile": {
        "engine": "vllm",
        "quantization": "modelopt",
        "kvCacheDtype": "auto",
        "maxNumSeqs": 8,
        "maxNumBatchedTokens": 8192,
        "enablePrefixCaching": true,
        "limitMmPerPrompt": "{\"image\": 4, \"video\": 0}"
      },
      "sources": {
        "huggingface": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored-Runtime", "revision": %q, "path": "thor/qwen36-thor.tar.gz"},
        "modelscope": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored-Runtime", "revision": %q, "path": "thor/qwen36-thor.tar.gz"}
      }
    }
  }
}`, imgID, imgID, rtSha, rtSha, rtRev, rtRev)

	tmpManifestDir := t.TempDir()
	modelsPath := filepath.Join(tmpManifestDir, "models.json")
	runtimesPath := filepath.Join(tmpManifestDir, "runtimes.json")
	_ = os.WriteFile(modelsPath, []byte(modelsManifest), 0o600)
	_ = os.WriteFile(runtimesPath, []byte(runtimesManifest), 0o600)
	t.Setenv("INKLING2_MODELS_MANIFEST", modelsPath)
	t.Setenv("INKLING2_RUNTIMES_MANIFEST", runtimesPath)
	return driveBase, modelContent, imgID
}

func TestDeferredStopAndPersistentDataLifecycle(t *testing.T) {
	driveBase, modelContent, imgID := setupLifecycleTestFixtures(t)

	var (
		mu              sync.Mutex
		events          []string
		ownedServices   = map[string]bool{}
		oldServiceAlive = true
		imageLoaded     = false
		modelUploaded   = false
		serviceDeployed = false
		serviceDeleted  = false
	)

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		uid := strings.TrimSpace(r.Header.Get("X-HC-User-ID"))
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion:    "1.0",
				ArtifactDownloader: "aria2",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
					"cacheRestore":         true,
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{{
				SerialNumber: "thor-1",
				Name:         "Thor Dev",
				Model:        "NVIDIA Jetson AGX Thor Developer Kit",
				L4TVersion:   "39.2.0",
				IP:           "192.168.1.141",
				Online:       true,
			}})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices/thor-1/resources":
			avail := int64(100 << 30)
			if oldServiceAlive {
				avail = int64(10 << 30)
			}
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes:     122 << 30,
				MemoryAvailableBytes: avail,
				VRAMTotalBytes:       122 << 30,
				VRAMAvailableBytes:   avail,
				DiskAvailableBytes:   400 << 30,
				DiskAvailableKnown:   true,
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices/thor-1/process/status":
			svcs := map[string]HostServiceStatus{"traefik": {MemoryUsage: 100 << 20}}
			if oldServiceAlive {
				svcs["vllm-old"] = HostServiceStatus{MemoryUsage: 50 << 30}
			}
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: svcs})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/artifacts/status":
			events = append(events, "artifacts/status")
			writeJSON(w, http.StatusOK, ArtifactStatus{
				Root:    "/ssd/lzc-ai-agent/models/qwen36",
				Ready:   modelUploaded,
				Missing: []string{"model/model.safetensors"},
			})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/images/status":
			events = append(events, "images/status")
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: "local/inkling-2-mini-uncensored-thor:0.1.0", ImageID: imgID, Ready: imageLoaded})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/artifacts/prepare":
			events = append(events, "artifacts/prepare")
			if !oldServiceAlive {
				t.Errorf("old service was stopped BEFORE artifacts/prepare completed!")
			}
			roleDir := filepath.Join(driveBase, strings.Trim(config.NetworkDriveDisplay, "/"), "model")
			_ = os.MkdirAll(roleDir, 0o755)
			_ = os.WriteFile(filepath.Join(roleDir, "model.safetensors"), modelContent, 0o600)
			writeJSON(w, http.StatusAccepted, ArtifactPrepareResponse{JobID: "prep-1", Status: "succeeded", Progress: 100})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/artifacts/upload":
			events = append(events, "artifacts/upload")
			if !oldServiceAlive {
				t.Errorf("old service was stopped BEFORE artifacts/upload completed!")
			}
			modelUploaded = true
			writeJSON(w, http.StatusOK, map[string]bool{"reused": false})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/images/load":
			events = append(events, "images/load")
			if !oldServiceAlive {
				t.Errorf("old service was stopped BEFORE images/load completed!")
			}
			imageLoaded = true
			writeJSON(w, http.StatusOK, ImageLoadResponse{Status: "succeeded", Loaded: true, Progress: 100})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/services/ownership":
			var req ServiceOwnershipRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if uid == "" {
				t.Errorf("services/ownership missing X-HC-User-ID")
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing user"})
				return
			}
			if req.PackageID != config.PackageID || req.ServiceID != config.DefaultServiceName {
				t.Errorf("unexpected ownership request: %+v", req)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid ownership identity"})
				return
			}
			events = append(events, "services/ownership")
			ownedServices[uid+"|"+req.PackageID+"|"+req.ServiceID] = true
			writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: true})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/process/stop":
			var req ProcessStopRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			events = append(events, "process/stop:"+strings.Join(req.PackageIDs, ","))
			if len(req.PackageIDs) == 0 {
				t.Errorf("process/stop called with empty packageIds")
			}
			for _, id := range req.PackageIDs {
				if id == "vllm-old" {
					oldServiceAlive = false
				}
			}
			writeJSON(w, http.StatusOK, map[string]any{"stopped": req.PackageIDs})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/services/deploy":
			var req DeployServiceRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.OwnerPackageID != "" && !ownedServices[uid+"|"+req.OwnerPackageID+"|"+req.ServiceID] {
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service ownership is not registered"})
				return
			}
			events = append(events, "services/deploy")
			serviceDeployed = true
			writeJSON(w, http.StatusAccepted, map[string]bool{"accepted": true})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices/thor-1/services/progress":
			writeJSON(w, http.StatusOK, HostServiceDeployStatus{ServiceID: config.DefaultServiceName, Stage: "health_check", Progress: 98})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/services/health":
			writeJSON(w, http.StatusOK, HealthResponse{
				Healthy:    true,
				StatusCode: 200,
				Body:       fmt.Sprintf(`{"data":[{"id":%q}]}`, config.PublicModelID),
			})
		case r.Method == http.MethodDelete && r.URL.Path == "/model-host/v1/devices/thor-1/services/"+config.DefaultServiceName:
			serviceDeleted = true
			writeJSON(w, http.StatusOK, map[string]bool{"deleted": true})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	dataDir := t.TempDir()
	srv, err := NewServer(mockHost.URL, dataDir)
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}

	rec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"}}`)
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "vllm-old") {
		t.Fatalf("expected 409 conflict with vllm-old, got %d (%s)", rec.Code, rec.Body.String())
	}

	rec = doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"},"stopProtected":true,"protectedProcessIds":["vllm-old"]}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202 accepted, got %d (%s)", rec.Code, rec.Body.String())
	}
	var dep DeploymentRecord
	_ = json.Unmarshal(rec.Body.Bytes(), &dep)

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		r2 := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &dep)
		if dep.Status == "succeeded" || dep.Status == "failed" {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if dep.Status != "succeeded" || !serviceDeployed {
		t.Fatalf("deployment failed: status=%s err=%s", dep.Status, dep.Error)
	}

	mu.Lock()
	evList := append([]string(nil), events...)
	mu.Unlock()
	idxPrepare := indexOfPrefix(evList, "artifacts/prepare")
	idxUpload := indexOfPrefix(evList, "artifacts/upload")
	idxLoad := indexOfPrefix(evList, "images/load")
	idxOwnership := indexOfPrefix(evList, "services/ownership")
	idxStop := indexOfPrefix(evList, "process/stop:vllm-old")
	idxDeploy := indexOfPrefix(evList, "services/deploy")
	if !(idxPrepare >= 0 && idxUpload > idxPrepare && idxLoad > idxUpload && idxOwnership > idxLoad && idxStop > idxOwnership && idxDeploy > idxStop) {
		t.Fatalf("deferred stop & ownership ordering violated! events=%v", evList)
	}

	if otherUser := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u2", ""); otherUser.Code != http.StatusNotFound {
		t.Fatalf("cross-user access should return 404, got %d", otherUser.Code)
	}

	for _, badDel := range []string{"?deleteData=", "?deleteData=TRUE", "?deleteData=1", "?deleteData=true&deleteData=false"} {
		if badRes := doAPI(t, srv, http.MethodDelete, "/api/v1/deployments/"+dep.ID+badDel, "u1", ""); badRes.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d", badDel, badRes.Code)
		}
	}

	delKeep := doAPI(t, srv, http.MethodDelete, "/api/v1/deployments/"+dep.ID+"?deleteData=false", "u1", "")
	if delKeep.Code != http.StatusOK || serviceDeleted {
		t.Fatalf("deleteData=false failed or deleted data: code=%d serviceDeleted=%v", delKeep.Code, serviceDeleted)
	}
	srv.Close()

	srv2, err := NewServer(mockHost.URL, dataDir)
	if err != nil {
		t.Fatalf("restart NewServer: %v", err)
	}
	defer srv2.Close()
	if listAfterRestart := doAPI(t, srv2, http.MethodGet, "/api/v1/deployments", "u1", ""); strings.Contains(listAfterRestart.Body.String(), dep.ID) {
		t.Fatalf("deleted record resurrected after restart: %s", listAfterRestart.Body.String())
	}

	rec2 := doAPI(t, srv2, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"},"stopExisting":true}`)
	if rec2.Code != http.StatusAccepted {
		t.Fatalf("redeploy failed: %d (%s)", rec2.Code, rec2.Body.String())
	}
	var dep2 DeploymentRecord
	_ = json.Unmarshal(rec2.Body.Bytes(), &dep2)
	deadline = time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		r2 := doAPI(t, srv2, http.MethodGet, "/api/v1/deployments/"+dep2.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &dep2)
		if dep2.Status == "succeeded" || dep2.Status == "failed" {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if dep2.Status != "succeeded" {
		t.Fatalf("redeploy did not succeed: %s (%s)", dep2.Status, dep2.Error)
	}
	delDestroy := doAPI(t, srv2, http.MethodDelete, "/api/v1/deployments/"+dep2.ID+"?deleteData=true", "u1", "")
	if delDestroy.Code != http.StatusOK || !serviceDeleted {
		t.Fatalf("deleteData=true failed: code=%d serviceDeleted=%v", delDestroy.Code, serviceDeleted)
	}
}

func TestServiceOwnershipRegistrationAndConflictProtection(t *testing.T) {
	_, _, imgID := setupLifecycleTestFixtures(t)

	var (
		mu              sync.Mutex
		ownershipMode   = "ok"
		stopCalls       int
		deployCalls     int
		ownedServices   = map[string]bool{}
		oldServiceAlive = true
	)

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		uid := strings.TrimSpace(r.Header.Get("X-HC-User-ID"))
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion:    "1.0",
				ArtifactDownloader: "aria2",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{{
				SerialNumber: "thor-1",
				Name:         "Thor Dev",
				Model:        "NVIDIA Jetson AGX Thor Developer Kit",
				L4TVersion:   "39.2.0",
				IP:           "192.168.1.141",
				Online:       true,
			}})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices/thor-1/resources":
			avail := int64(100 << 30)
			if oldServiceAlive {
				avail = int64(10 << 30)
			}
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes:     122 << 30,
				MemoryAvailableBytes: avail,
				VRAMTotalBytes:       122 << 30,
				VRAMAvailableBytes:   avail,
				DiskAvailableBytes:   400 << 30,
				DiskAvailableKnown:   true,
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices/thor-1/process/status":
			svcs := map[string]HostServiceStatus{}
			if oldServiceAlive {
				svcs["vllm-old"] = HostServiceStatus{MemoryUsage: 50 << 30}
			}
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: svcs})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/artifacts/status":
			writeJSON(w, http.StatusOK, ArtifactStatus{
				Root:  "/ssd/lzc-ai-agent/models/qwen36",
				Ready: true,
			})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/images/status":
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: "local/inkling-2-mini-uncensored-thor:0.1.0", ImageID: imgID, Ready: true})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/services/ownership":
			var req ServiceOwnershipRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			switch ownershipMode {
			case "ok":
				ownedServices[uid+"|"+req.PackageID+"|"+req.ServiceID] = true
				writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: true})
			case "legacy404":
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte("404 page not found"))
			case "unbound404":
				writeJSON(w, http.StatusNotFound, map[string]string{"error": "device is not bound"})
			case "unregistered":
				writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: false})
			case "conflict":
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service belongs to another application or user"})
			default:
				http.NotFound(w, r)
			}
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/process/stop":
			stopCalls++
			oldServiceAlive = false
			writeJSON(w, http.StatusOK, map[string]any{"stopped": []string{"vllm-old"}})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/services/deploy":
			deployCalls++
			var req DeployServiceRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.OwnerPackageID != "" && !ownedServices[uid+"|"+req.OwnerPackageID+"|"+req.ServiceID] {
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service ownership is not registered"})
				return
			}
			writeJSON(w, http.StatusAccepted, map[string]bool{"accepted": true})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices/thor-1/services/progress":
			writeJSON(w, http.StatusOK, HostServiceDeployStatus{ServiceID: config.DefaultServiceName, Stage: "health_check", Progress: 98})
		case r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/devices/thor-1/services/health":
			writeJSON(w, http.StatusOK, HealthResponse{
				Healthy:    true,
				StatusCode: 200,
				Body:       fmt.Sprintf(`{"data":[{"id":%q}]}`, config.PublicModelID),
			})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	srv, err := NewServer(mockHost.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	ctx := context.Background()
	for _, tc := range []struct {
		mode    string
		wantErr bool
	}{
		{mode: "ok", wantErr: false},
		{mode: "legacy404", wantErr: false},
		{mode: "unbound404", wantErr: true},
		{mode: "unregistered", wantErr: true},
		{mode: "conflict", wantErr: true},
	} {
		mu.Lock()
		ownershipMode = tc.mode
		mu.Unlock()
		err := srv.registerServiceOwnership(ctx, "thor-1", "u1")
		if tc.wantErr && err == nil {
			t.Fatalf("mode=%s expected error, got nil", tc.mode)
		}
		if !tc.wantErr && err != nil {
			t.Fatalf("mode=%s expected nil error, got %v", tc.mode, err)
		}
	}

	mu.Lock()
	ownershipMode = "conflict"
	ownedServices = map[string]bool{}
	stopCalls = 0
	deployCalls = 0
	oldServiceAlive = true
	mu.Unlock()

	rec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["thor-1"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"},"stopProtected":true,"protectedProcessIds":["vllm-old"]}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202 accepted, got %d (%s)", rec.Code, rec.Body.String())
	}
	var dep DeploymentRecord
	_ = json.Unmarshal(rec.Body.Bytes(), &dep)

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		r2 := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &dep)
		if dep.Status == "failed" || dep.Status == "succeeded" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if dep.Status != "failed" || !strings.Contains(dep.Error, "service belongs to another application or user") {
		t.Fatalf("expected ownership failure, got status=%s err=%s", dep.Status, dep.Error)
	}

	mu.Lock()
	gotStops, gotDeploys, alive := stopCalls, deployCalls, oldServiceAlive
	ownershipMode = "ok"
	mu.Unlock()
	if gotStops != 0 || gotDeploys != 0 || !alive {
		t.Fatalf("ownership conflict must not stop neighbor workload or call deploy: stopCalls=%d deployCalls=%d alive=%v", gotStops, gotDeploys, alive)
	}

	retryRec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments/"+dep.ID+"/retry", "u1", "")
	if retryRec.Code != http.StatusAccepted {
		t.Fatalf("expected retry 202, got %d (%s)", retryRec.Code, retryRec.Body.String())
	}
	deadline = time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		r2 := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+dep.ID, "u1", "")
		_ = json.Unmarshal(r2.Body.Bytes(), &dep)
		if dep.Status == "succeeded" || dep.Status == "failed" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if dep.Status != "succeeded" {
		t.Fatalf("expected retry to succeed after conflict cleared, got status=%s err=%s", dep.Status, dep.Error)
	}
	mu.Lock()
	finalStops, finalDeploys := stopCalls, deployCalls
	mu.Unlock()
	if finalStops != 1 || finalDeploys != 1 {
		t.Fatalf("expected 1 stop and 1 deploy after retry, got stopCalls=%d deployCalls=%d", finalStops, finalDeploys)
	}
}

func TestConcurrentThorAndOrinJP7SerializePrepareAndDeployInParallel(t *testing.T) {
	driveBase := t.TempDir()
	t.Setenv("INKLING2_NETWORK_DRIVE_BASE", driveBase)

	modelBytes := []byte("fake-inkling2-nvfp4-mxfp8-weights")
	mtpBytes := []byte("fake-inkling2-dspark-mtp")
	modelSum := sha256Hex(modelBytes)
	mtpSum := sha256Hex(mtpBytes)
	rev := strings.Repeat("a", 40)
	rtRev := strings.Repeat("b", 40)
	thorSha := strings.Repeat("c", 64)
	jp7Sha := strings.Repeat("d", 64)
	thorImgID := "sha256:" + strings.Repeat("e", 64)
	jp7ImgID := "sha256:" + strings.Repeat("f", 64)

	modelsManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-model-manifest.v1",
  "status": "locked",
  "modelId": "inkling-2-mini-uncensored",
  "models": [
    {
      "id": "inkling2-mini-nvfp4-mxfp8",
      "targets": ["thor", "orin-jp7"],
      "role": "model",
      "destination": "model",
      "mountTarget": "/model",
      "name": "Inkling 2 Mini Uncensored",
      "sources": {
        "huggingface": {"repository": "OpenUncensored/Inkling-2-Mini-Uncensored", "revision": %q},
        "modelscope": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored", "revision": %q}
      },
      "files": [
        {"path": "model-00001-of-00001.safetensors", "size": %d, "sha256": %q},
        {"path": "mtp.safetensors", "size": %d, "sha256": %q}
      ]
    }
  ]
}`, rev, rev, len(modelBytes), modelSum, len(mtpBytes), mtpSum)

	runtimesManifest := fmt.Sprintf(`{
  "schema": "model-host.runtime-images.v1",
  "status": "locked",
  "targets": {
    "thor": {
      "target": "thor",
      "displayName": "AGX Thor",
      "image": "local/inkling-2-mini-uncensored-thor:0.1.0",
      "imageId": %q,
      "configImageId": %q,
      "runtimeImageSha256": %q,
      "name": "inkling-2-mini-uncensored-thor-0.1.0.tar.gz",
      "size": 1024,
      "unpackedSize": 4096,
      "sha256": %q,
      "launchProfile": {"engine": "sglang", "maxNumSeqs": 8},
      "sources": {
        "huggingface": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored-Runtime", "revision": %q, "path": "thor/runtime.tar.gz"},
        "modelscope": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored-Runtime", "revision": %q, "path": "thor/runtime.tar.gz"}
      }
    },
    "orin-jp7": {
      "target": "orin-jp7",
      "displayName": "AGX Orin JP7",
      "image": "local/inkling-2-mini-uncensored-orin-jp7:0.1.0",
      "imageId": %q,
      "configImageId": %q,
      "runtimeImageSha256": %q,
      "name": "inkling-2-mini-uncensored-orin-jp7-0.1.0.tar.gz",
      "size": 1024,
      "unpackedSize": 4096,
      "sha256": %q,
      "launchProfile": {"engine": "sglang", "maxNumSeqs": 8},
      "sources": {
        "huggingface": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored-Runtime", "revision": %q, "path": "orin-jp7/runtime.tar.gz"},
        "modelscope": {"repository": "manateelazycat/Inkling-2-Mini-Uncensored-Runtime", "revision": %q, "path": "orin-jp7/runtime.tar.gz"}
      }
    }
  }
}`, thorImgID, thorImgID, thorSha, thorSha, rtRev, rtRev, jp7ImgID, jp7ImgID, jp7Sha, jp7Sha, rtRev, rtRev)

	tmpManifestDir := t.TempDir()
	modelsPath := filepath.Join(tmpManifestDir, "models.json")
	runtimesPath := filepath.Join(tmpManifestDir, "runtimes.json")
	_ = os.WriteFile(modelsPath, []byte(modelsManifest), 0o600)
	_ = os.WriteFile(runtimesPath, []byte(runtimesManifest), 0o600)
	t.Setenv("INKLING2_MODELS_MANIFEST", modelsPath)
	t.Setenv("INKLING2_RUNTIMES_MANIFEST", runtimesPath)

	var (
		mu                   sync.Mutex
		activePrepare        int
		maxConcurrentPrepare int
		prepareCalls         int
		uploaded             = map[string]bool{}
		imageLoaded          = map[string]bool{}
		owned                = map[string]bool{}
		deployed             = map[string]bool{}
	)

	mockHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/model-host/v1/artifacts/prepare" {
			mu.Lock()
			activePrepare++
			prepareCalls++
			if activePrepare > maxConcurrentPrepare {
				maxConcurrentPrepare = activePrepare
			}
			mu.Unlock()

			time.Sleep(100 * time.Millisecond)
			roleDir := filepath.Join(driveBase, strings.Trim(config.NetworkDriveDisplay, "/"), "model")
			_ = os.MkdirAll(roleDir, 0o755)
			_ = os.WriteFile(filepath.Join(roleDir, "model-00001-of-00001.safetensors"), modelBytes, 0o600)
			_ = os.WriteFile(filepath.Join(roleDir, "mtp.safetensors"), mtpBytes, 0o600)

			mu.Lock()
			activePrepare--
			mu.Unlock()
			writeJSON(w, http.StatusAccepted, ArtifactPrepareResponse{JobID: fmt.Sprintf("prep-%d", prepareCalls), Status: "succeeded", Progress: 100})
			return
		}

		mu.Lock()
		defer mu.Unlock()
		uid := strings.TrimSpace(r.Header.Get("X-HC-User-ID"))
		parts := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/capabilities":
			writeJSON(w, http.StatusOK, HostCapabilities{
				ProtocolVersion:    "1.0",
				ArtifactDownloader: "aria2",
				Capabilities: map[string]bool{
					"artifactDownload":     true,
					"selectiveProcessStop": true,
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/model-host/v1/devices":
			writeJSON(w, http.StatusOK, []HostDevice{
				{SerialNumber: "sn-thor", Name: "Thor T5000", Model: "NVIDIA Jetson AGX Thor", L4TVersion: "39.2.0", IP: "192.168.1.113", Online: true},
				{SerialNumber: "sn-jp7", Name: "Orin JP7", Model: "NVIDIA Jetson AGX Orin", L4TVersion: "39.2.1", IP: "192.168.1.86", Online: true},
			})
		case len(parts) == 5 && parts[2] == "devices" && parts[4] == "resources":
			writeJSON(w, http.StatusOK, HostDeviceResources{
				MemoryTotalBytes:     64 << 30,
				MemoryAvailableBytes: 56 << 30,
				VRAMTotalBytes:       64 << 30,
				VRAMAvailableBytes:   56 << 30,
				DiskAvailableBytes:   300 << 30,
				DiskAvailableKnown:   true,
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "process" && parts[5] == "status":
			writeJSON(w, http.StatusOK, HostProcessStatus{Services: map[string]HostServiceStatus{}})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "status":
			sn := parts[3]
			writeJSON(w, http.StatusOK, ArtifactStatus{
				Root:  "/ssd/lzc-ai-agent/models/inkling2",
				Ready: uploaded[sn],
			})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "artifacts" && parts[5] == "upload":
			sn := parts[3]
			uploaded[sn] = true
			writeJSON(w, http.StatusOK, map[string]bool{"reused": false})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "status":
			sn := parts[3]
			imgID := thorImgID
			imgName := "local/inkling-2-mini-uncensored-thor:0.1.0"
			if sn == "sn-jp7" {
				imgID = jp7ImgID
				imgName = "local/inkling-2-mini-uncensored-orin-jp7:0.1.0"
			}
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: imgName, ImageID: imgID, Ready: imageLoaded[sn]})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "images" && parts[5] == "load":
			sn := parts[3]
			imageLoaded[sn] = true
			writeJSON(w, http.StatusOK, ImageLoadResponse{Status: "succeeded", Loaded: true, Progress: 100})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "ownership":
			sn := parts[3]
			var req ServiceOwnershipRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			owned[sn+"|"+uid+"|"+req.PackageID+"|"+req.ServiceID] = true
			writeJSON(w, http.StatusOK, ServiceOwnershipResponse{Registered: true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "deploy":
			sn := parts[3]
			var req DeployServiceRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if !owned[sn+"|"+uid+"|"+req.OwnerPackageID+"|"+req.ServiceID] {
				writeJSON(w, http.StatusConflict, map[string]string{"error": "service ownership is not registered"})
				return
			}
			deployed[sn] = true
			writeJSON(w, http.StatusAccepted, map[string]bool{"accepted": true})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "progress":
			writeJSON(w, http.StatusOK, HostServiceDeployStatus{ServiceID: config.DefaultServiceName, Stage: "health_check", Progress: 98})
		case len(parts) == 6 && parts[2] == "devices" && parts[4] == "services" && parts[5] == "health":
			writeJSON(w, http.StatusOK, HealthResponse{
				Healthy:    true,
				StatusCode: 200,
				Body:       fmt.Sprintf(`{"data":[{"id":%q}]}`, config.PublicModelID),
			})
		default:
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unhandled " + r.URL.Path})
		}
	}))
	defer mockHost.Close()

	srv, err := NewServer(mockHost.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	rec := doAPI(t, srv, http.MethodPost, "/api/v1/deployments", "u1", `{"serialNumbers":["sn-thor","sn-jp7"],"parameters":{"contextLength":131072,"modelProvider":"modelscope"}}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202 accepted, got %d (%s)", rec.Code, rec.Body.String())
	}
	var batch struct {
		Records []DeploymentRecord `json:"records"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &batch); err != nil || len(batch.Records) != 2 {
		t.Fatalf("expected 2 deployment records, got %s (err=%v)", rec.Body.String(), err)
	}

	deadline := time.Now().Add(15 * time.Second)
	for _, r0 := range batch.Records {
		var dep DeploymentRecord
		for time.Now().Before(deadline) {
			resp := doAPI(t, srv, http.MethodGet, "/api/v1/deployments/"+r0.ID, "u1", "")
			_ = json.Unmarshal(resp.Body.Bytes(), &dep)
			if dep.Status == "succeeded" || dep.Status == "failed" {
				break
			}
			time.Sleep(25 * time.Millisecond)
		}
		if dep.Status != "succeeded" {
			t.Fatalf("device %s deployment failed: status=%s err=%s", r0.SerialNumber, dep.Status, dep.Error)
		}
	}

	mu.Lock()
	gotMaxPrepare := maxConcurrentPrepare
	gotDeployedThor := deployed["sn-thor"]
	gotDeployedJP7 := deployed["sn-jp7"]
	mu.Unlock()
	if gotMaxPrepare > 1 {
		t.Fatalf("concurrent /artifacts/prepare exceeded 1: maxConcurrentPrepare=%d", gotMaxPrepare)
	}
	if !gotDeployedThor || !gotDeployedJP7 {
		t.Fatalf("expected both devices deployed: thor=%v jp7=%v", gotDeployedThor, gotDeployedJP7)
	}
}

func doAPI(t *testing.T, srv *Server, method, path, userID, body string) *httptest.ResponseRecorder {
	t.Helper()
	var buf *bytes.Buffer
	if body != "" {
		buf = bytes.NewBufferString(body)
	} else {
		buf = &bytes.Buffer{}
	}
	req := httptest.NewRequest(method, path, buf)
	if userID != "" {
		req.Header.Set("X-HC-User-ID", userID)
	}
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	return rec
}

func indexOfPrefix(items []string, prefix string) int {
	for i, v := range items {
		if strings.HasPrefix(v, prefix) {
			return i
		}
	}
	return -1
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}
