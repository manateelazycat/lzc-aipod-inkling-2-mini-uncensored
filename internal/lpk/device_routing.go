package lpk

import (
	"fmt"
	"strings"

	"inkling2-mini-deployer/internal/config"
)

const (
	// Minimum physical RAM threshold for 64GB unified-memory devices (~60 GiB usable on T4000 / Orin 64GB).
	MinSupportedTotalMemoryBytes = 56 << 30
)

func IsSupportedHardwareModel(model, platform string) bool {
	m := strings.ToLower(strings.TrimSpace(model + " " + platform))
	if strings.Contains(m, "thor") || strings.Contains(m, "t5000") || strings.Contains(m, "t4000") {
		return true
	}
	if strings.Contains(m, "orin") {
		if strings.Contains(m, "nano") || strings.Contains(m, "nx") || strings.Contains(m, "32gb") {
			return false
		}
		return true
	}
	return false
}

func ClassifyDeviceTarget(dev HostDevice) (string, error) {
	m := strings.ToLower(strings.TrimSpace(dev.Model + " " + dev.Platform))
	l4t := normalizeL4TVersion(dev.L4TVersion)

	if strings.Contains(m, "thor") || strings.Contains(m, "t5000") || strings.Contains(m, "t4000") {
		if l4t == "" || strings.HasPrefix(l4t, "38.4.") || strings.HasPrefix(l4t, "39.") {
			return config.TargetThor, nil
		}
		return "", fmt.Errorf("Thor 设备系统版本 %q 不受支持，仅支持 JetPack 7.1 (L4T 38.4.x) 与 JetPack 7.2+ (L4T 39.x)", dev.L4TVersion)
	}

	if strings.Contains(m, "orin") {
		if strings.Contains(m, "nano") || strings.Contains(m, "nx") || strings.Contains(m, "32gb") {
			return "", fmt.Errorf("设备型号 %q 不受支持，仅支持 AGX Orin 64GB", dev.Model)
		}
		if l4t == "" {
			return "", errorsMissingL4T(dev)
		}
		if strings.HasPrefix(l4t, "39.") {
			return config.TargetOrinJP7, nil
		}
		return "", fmt.Errorf("AGX Orin 系统版本 %q 不受支持，仅支持 JetPack 7 (L4T 39.x)", dev.L4TVersion)
	}

	return "", fmt.Errorf("算力舱型号 %q 不受支持，仅支持 AGX Orin 64GB (JP7) 与 AGX Thor", dev.Model)
}

func errorsMissingL4T(dev HostDevice) error {
	name := dev.Name
	if strings.TrimSpace(name) == "" {
		name = dev.SerialNumber
	}
	return fmt.Errorf("算力舱 %s 未上报 L4T 版本，无法区分 Orin JP6 / JP7，请升级算力舱 Agent 后重试", name)
}

func normalizeL4TVersion(raw string) string {
	v := strings.TrimSpace(strings.ToLower(raw))
	v = strings.TrimPrefix(v, "l4t")
	v = strings.TrimPrefix(v, "r")
	return strings.TrimSpace(v)
}
