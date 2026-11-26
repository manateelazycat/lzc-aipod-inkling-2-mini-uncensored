package lpk

import (
	"encoding/json"
	"testing"

	"inkling2-mini-deployer/internal/config"
)

func TestHostDeviceFlexiblePlatformUnmarshal(t *testing.T) {
	rawObj := `{"serialNumber":"1425124334189","name":"orin-jp7","model":"NVIDIA Jetson AGX Orin","l4tVersion":"39.2.1","platform":{"arch":"agxorin","jetpackVersion":"7.2.1","jetpackMajor":7,"jetpackMinor":2,"target":"agxorin-jp7"},"ip":"192.168.1.86","online":true}`
	var d1 HostDevice
	if err := json.Unmarshal([]byte(rawObj), &d1); err != nil {
		t.Fatalf("object platform unmarshal failed: %v", err)
	}
	if d1.Platform != "agxorin-jp7" {
		t.Fatalf("expected agxorin-jp7, got %q", d1.Platform)
	}
	if target, err := ClassifyDeviceTarget(d1); err != nil || target != config.TargetOrinJP7 {
		t.Fatalf("unexpected classify: target=%q err=%v", target, err)
	}

	rawStr := `{"serialNumber":"1422326009786","name":"thor-2","model":"NVIDIA Jetson AGX Thor","l4tVersion":"39.2.0","platform":"thor-jp7","ip":"192.168.1.113","online":true}`
	var d2 HostDevice
	if err := json.Unmarshal([]byte(rawStr), &d2); err != nil {
		t.Fatalf("string platform unmarshal failed: %v", err)
	}
	if d2.Platform != "thor-jp7" {
		t.Fatalf("expected thor-jp7, got %q", d2.Platform)
	}
}

func TestClassifyDeviceTarget(t *testing.T) {
	tests := []struct {
		name    string
		dev     HostDevice
		want    string
		wantErr bool
	}{
		{
			name: "thor jp7.2",
			dev:  HostDevice{SerialNumber: "s1", Model: "NVIDIA Jetson AGX Thor Developer Kit", L4TVersion: "39.2.0"},
			want: config.TargetThor,
		},
		{
			name: "thor jp7.1 t4000",
			dev:  HostDevice{SerialNumber: "s2", Model: "AGX Thor T4000", L4TVersion: "38.4.0"},
			want: config.TargetThor,
		},
		{
			name: "orin jp7",
			dev:  HostDevice{SerialNumber: "s3", Model: "NVIDIA Jetson AGX Orin", L4TVersion: "39.2.1"},
			want: config.TargetOrinJP7,
		},
		{
			name:    "orin jp6 rejected",
			dev:     HostDevice{SerialNumber: "s4", Model: "NVIDIA Jetson AGX Orin", L4TVersion: "36.4.3"},
			wantErr: true,
		},
		{
			name:    "orin missing l4t",
			dev:     HostDevice{SerialNumber: "s5", Model: "NVIDIA Jetson AGX Orin Developer Kit"},
			wantErr: true,
		},
		{
			name:    "orin nx rejected",
			dev:     HostDevice{SerialNumber: "s6", Model: "NVIDIA Jetson Orin NX", L4TVersion: "36.4.3"},
			wantErr: true,
		},
		{
			name:    "unknown x86 rejected",
			dev:     HostDevice{SerialNumber: "s7", Model: "Generic x86_64"},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ClassifyDeviceTarget(tc.dev)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got target %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestMemoryBudgetAndCapacity(t *testing.T) {
	orinBudget := ComputeMemoryBudget(config.TargetOrinJP7, 61<<30, 131072, nil)
	if orinBudget.TotalCapacityTooSmall {
		t.Fatalf("expected Orin 64GB 128K to fit, got error: %s", orinBudget.CapacityError)
	}
	if orinBudget.GPUMemoryUtilization > 0.85 {
		t.Fatalf("expected conservative gpu util on 64GB node, got %v", orinBudget.GPUMemoryUtilization)
	}

	smallBudget := ComputeMemoryBudget(config.TargetOrinJP7, 31<<30, 131072, nil)
	if !smallBudget.TotalCapacityTooSmall {
		t.Fatal("expected 31 GiB device to be rejected for total capacity")
	}

	thorBudget := ComputeMemoryBudget(config.TargetThor, 122<<30, 262144, nil)
	if thorBudget.TotalCapacityTooSmall {
		t.Fatalf("expected Thor 122GB 256K to fit, got: %s", thorBudget.CapacityError)
	}

	thorT4000Budget := ComputeMemoryBudget(config.TargetThor, 60<<30, 131072, nil)
	if thorT4000Budget.TotalCapacityTooSmall {
		t.Fatalf("expected Thor T4000 60GiB 128K to fit, got: %s", thorT4000Budget.CapacityError)
	}
}
