package lpk

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"

	"inkling2-mini-deployer/internal/config"
)

func TestParameterContractEnforcement(t *testing.T) {
	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, []any{})
	}))

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=131072&modelProvider=modelscope",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=32768&modelProvider=huggingface",
		"/api/v1/deployments/requirements?serialNumber=sn-1&precision=nvfp4",
		"/api/v1/deployments/requirements?serialNumber=sn-1&precision=bf16",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	for _, query := range []string{
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=8192",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=131073",
		"/api/v1/deployments/requirements?serialNumber=sn-1&contextLength=262144&maxModelLen=131072",
		"/api/v1/deployments/requirements?serialNumber=sn-1&modelProvider=cdn",
		"/api/v1/deployments/requirements?serialNumber=sn-1&precision=fp8",
		"/api/v1/deployments/requirements?serialNumber=sn-1&concurrency=2",
		"/api/v1/deployments/requirements?serialNumber=sn-1&unknownParam=1",
	} {
		req := httptest.NewRequest(http.MethodGet, query, nil)
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d (%s)", query, rec.Code, rec.Body.String())
		}
	}

	badPayloads := []string{
		`{"serialNumber":"sn-1","contextLength":131072,"parameters":{"contextLength":65536}}`,
		`{"serialNumber":"sn-1","parameters":{"unknownKey":"abc"}}`,
		`{"serialNumber":"sn-1","concurrency":1}`,
		`{"serialNumber":"sn-1","parameters":{"contextLength":131072.5}}`,
		`{"serialNumber":"sn-1","parameters":{"contextLength":2097152}}`,
		`{"serialNumber":"sn-1","parameters":{"modelProvider":"registry"}}`,
		`{"serialNumber":"sn-1","parameters":{"precision":"int4"}}`,
		`{"serialNumber":"sn-1","precision":"nvfp4","parameters":{"precision":"bf16"}}`,
		`{"serialNumber":"sn-1","mode":"turbo"}`,
	}
	for _, body := range badPayloads {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/deployments", bytes.NewBufferString(body))
		req.Header.Set("X-HC-User-ID", "u1")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for payload %s, got %d (%s)", body, rec.Code, rec.Body.String())
		}
	}

	okCtx := config.MaxContextLength
	s, err := NormalizeDeployRequest(deployRequest{
		ContextLength: &okCtx,
		ModelProvider: "huggingface",
		Parameters: map[string]any{
			"contextLength": okCtx,
			"modelProvider": "huggingface",
		},
	})
	if err != nil || s.ContextLength != config.MaxContextLength || s.ModelProvider != "huggingface" || s.Concurrency != config.MaxConcurrency || s.Precision != config.DefaultThorPrecision {
		t.Fatalf("unexpected normalized settings: %+v, err=%v", s, err)
	}

	sBF16, err := NormalizeDeployRequest(deployRequest{
		Parameters: map[string]any{"precision": "bf16"},
	})
	if err != nil || sBF16.Precision != config.PrecisionBF16 || !sBF16.PrecisionExplicit {
		t.Fatalf("expected explicit bf16 precision, got %+v err=%v", sBF16, err)
	}
}
