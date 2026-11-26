package lpk

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"inkling2-mini-deployer/internal/config"
)

func effectiveThorPrecision(settings deploymentSettings) string {
	if strings.EqualFold(strings.TrimSpace(settings.Precision), config.PrecisionBF16) {
		return config.PrecisionBF16
	}
	return config.DefaultThorPrecision
}

func BuildCacheDirectoryName(target string, rt RuntimeTargetManifest, matchedCache *RuntimeCacheEntry, settings deploymentSettings) string {
	if matchedCache != nil && validSHA256Hex(matchedCache.Fingerprint) {
		return strings.ToLower(matchedCache.Fingerprint)
	}
	idPrefix := "unpinned"
	if len(rt.RuntimeImageSHA256) >= 12 {
		idPrefix = strings.ToLower(rt.RuntimeImageSHA256[:12])
	} else if len(rt.SHA256) >= 12 {
		idPrefix = strings.ToLower(rt.SHA256[:12])
	}
	if target == config.TargetThor {
		return fmt.Sprintf("cold-%s-%s-%s-%d-%d", target, effectiveThorPrecision(settings), idPrefix, settings.ContextLength, settings.Concurrency)
	}
	return fmt.Sprintf("cold-%s-%s-%d-%d", target, idPrefix, settings.ContextLength, settings.Concurrency)
}

func BuildInferenceCompose(target string, rt RuntimeTargetManifest, groups []ModelGroupEntry, modelRoot, cacheDir string, settings deploymentSettings, budget MemoryBudget) ([]byte, error) {
	modelRoot = strings.TrimSpace(modelRoot)
	if modelRoot == "" || modelRoot == "/" || !filepath.IsAbs(modelRoot) || strings.ContainsAny(modelRoot, "\r\n\x00:") {
		return nil, errors.New("算力舱模型存储根目录无效")
	}
	cacheDir = strings.TrimSpace(cacheDir)
	if cacheDir == "" || cacheDir == "." || cacheDir == ".." || filepath.Base(cacheDir) != cacheDir || strings.ContainsAny(cacheDir, "\\/\r\n\x00:") {
		return nil, errors.New("运行缓存目录名称无效")
	}
	if strings.TrimSpace(rt.Image) == "" {
		return nil, fmt.Errorf("目标 %s 缺少运行镜像名称", target)
	}
	if err := validateContextLengthValue(settings.ContextLength); err != nil {
		return nil, err
	}

	lp := rt.LaunchProfile
	engine := strings.ToLower(strings.TrimSpace(lp.Engine))
	if engine == "" {
		engine = config.EngineSGLang
	}

	maxBatched := lp.MaxNumBatchedTokens
	if maxBatched <= 0 {
		maxBatched = 8192
	}
	maxSeqs := lp.MaxNumSeqs
	if maxSeqs <= 0 {
		maxSeqs = config.MaxConcurrency
	}
	mmLimit := strings.TrimSpace(lp.LimitMMPerPrompt)
	if mmLimit == "" {
		mmLimit = `{"image": 4, "video": 0}`
	}
	gpuUtil := budget.GPUMemoryUtilization
	if gpuUtil <= 0.1 || gpuUtil > 0.95 {
		gpuUtil = 0.80
	}

	var args []string
	switch engine {
	case config.EngineSGLang:
		args = buildSGLangArgs(lp, groups, settings.ContextLength, maxSeqs, maxBatched, gpuUtil)
	case config.EngineVLLM:
		args = buildVLLMArgs(lp, groups, settings.ContextLength, maxSeqs, maxBatched, gpuUtil, mmLimit)
	default:
		return nil, fmt.Errorf("不支持的推理引擎 %q", lp.Engine)
	}

	var out strings.Builder
	out.WriteString("services:\n")
	fmt.Fprintf(&out, "  %s:\n", config.DefaultServiceName)
	fmt.Fprintf(&out, "    image: %s\n", rt.Image)
	out.WriteString("    pull_policy: never\n")
	out.WriteString("    restart: unless-stopped\n")
	out.WriteString("    network_mode: host\n")
	out.WriteString("    init: true\n")
	if target == config.TargetThor {
		out.WriteString("    gpus: all\n")
	} else {
		out.WriteString("    runtime: nvidia\n")
	}
	out.WriteString("    ipc: host\n")
	if target == config.TargetThor {
		out.WriteString("    shm_size: 16gb\n")
	} else {
		out.WriteString("    shm_size: 8gb\n")
	}
	out.WriteString("    ulimits:\n      memlock: -1\n      stack: 67108864\n")

	cmdJSON, _ := json.Marshal(args)
	fmt.Fprintf(&out, "    entrypoint: %s\n", cmdJSON)

	useThorNVFP4 := target == config.TargetThor && effectiveThorPrecision(settings) == config.PrecisionNVFP4

	out.WriteString("    volumes:\n")
	for _, g := range groups {
		targetPath := g.MountTarget
		if targetPath == "" {
			targetPath = "/" + g.Role
		}
		mountSpec, _ := json.Marshal(filepath.Join(modelRoot, g.Role) + ":" + targetPath + ":ro")
		fmt.Fprintf(&out, "      - %s\n", mountSpec)
	}
	if useThorNVFP4 {
		pluginMount, _ := json.Marshal(filepath.Join(modelRoot, "plugin") + ":/opt/inkling-plugin:ro")
		fmt.Fprintf(&out, "      - %s\n", pluginMount)
	}
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/cache:/root/.cache\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/triton:/root/.triton\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/nv:/root/.nv\n", cacheDir)
	if lp.MountHostPtxas {
		if target == config.TargetOrinJP7 {
			out.WriteString("      - /usr/local/cuda:/usr/local/cuda-host:ro\n")
			out.WriteString("      - /usr/local/cuda/lib64/libcudart.so.13:/usr/local/cuda/lib64/libcudart.so.13:ro\n")
		} else {
			out.WriteString("      - /usr/local/cuda/bin/ptxas:/usr/local/cuda/bin/ptxas:ro\n")
		}
	}

	extraEnv := make(map[string]string, len(lp.ExtraEnv)+8)
	for k, v := range lp.ExtraEnv {
		extraEnv[k] = v
	}
	if useThorNVFP4 {
		extraEnv["PYTHONPATH"] = "/opt/inkling-plugin:/opt/inkling-overlay"
		extraEnv["INKLING_THOR_PRECISION"] = config.PrecisionNVFP4
		extraEnv["INKLING_KERNELS"] = "moe_tiles"
		extraEnv["INKLING_PICO12"] = "0"
		extraEnv["INKLING_WIDE"] = "0"
		extraEnv["INKLING_CERT_HEAD"] = "0"
		extraEnv["INKLING_CERT_WIDE"] = "0"
		extraEnv["INKLING_PREFILL"] = "bias_layout,quant_once,partial_bf16"
		delete(extraEnv, "INKLING_PREFILL_QKVR_OUT")
		delete(extraEnv, "INKLING_WIDE_SCOPE")
		delete(extraEnv, "INKLING_CERT_WIDE_STATS")
	}

	out.WriteString("    environment:\n")
	fmt.Fprintf(&out, "      AIPOD_METRICS_PORT: %q\n", strconv.Itoa(config.DefaultAPIPort))
	fmt.Fprintf(&out, "      PORT: %q\n", strconv.Itoa(config.DefaultAPIPort))
	out.WriteString("      HF_HUB_OFFLINE: \"1\"\n")
	out.WriteString("      TRANSFORMERS_OFFLINE: \"1\"\n")
	out.WriteString("      TRITON_CACHE_DIR: /root/.triton\n")
	out.WriteString("      CUDA_CACHE_PATH: /root/.nv\n")
	out.WriteString("      HUMMING_CACHE_DIR: /root/.cache/humming\n")
	out.WriteString("      TORCHINDUCTOR_CACHE_DIR: /root/.cache/torch\n")
	out.WriteString("      VLLM_CACHE_ROOT: /root/.cache/vllm\n")
	out.WriteString("      VLLM_NO_USAGE_STATS: \"1\"\n")
	if _, ok := extraEnv["OMP_NUM_THREADS"]; !ok {
		out.WriteString("      OMP_NUM_THREADS: \"8\"\n")
	}
	if lp.MountHostPtxas {
		if target == config.TargetOrinJP7 {
			out.WriteString("      TRITON_PTXAS_PATH: /usr/local/cuda-host/bin/ptxas\n")
		} else {
			out.WriteString("      TRITON_PTXAS_PATH: /usr/local/cuda/bin/ptxas\n")
			out.WriteString("      TRITON_PTXAS_BLACKWELL_PATH: /usr/local/cuda/bin/ptxas\n")
		}
	}
	if len(extraEnv) > 0 {
		keys := make([]string, 0, len(extraEnv))
		for k := range extraEnv {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&out, "      %s: %q\n", k, extraEnv[k])
		}
	}

	hcScript := fmt.Sprintf(
		"import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:%d/v1/models',timeout=5)); assert any(m.get('id')=='%s' for m in d.get('data',[]))",
		config.DefaultAPIPort, config.PublicModelID,
	)
	hcArgs := []string{"CMD", "python3", "-c", hcScript}
	hcJSON, _ := json.Marshal(hcArgs)
	fmt.Fprintf(&out, "    healthcheck:\n      test: %s\n      interval: 10s\n      timeout: 10s\n      retries: 18\n      start_period: 20m\n", hcJSON)

	return []byte(out.String()), nil
}

func buildVLLMArgs(lp RuntimeLaunchProfile, groups []ModelGroupEntry, contextLength, maxSeqs, maxBatched int, gpuUtil float64, mmLimit string) []string {
	args := []string{
		"python3", "-m", "vllm.entrypoints.openai.api_server",
		"--model", "/model",
		"--served-model-name", config.PublicModelID,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(config.DefaultAPIPort),
		"--max-model-len", strconv.Itoa(contextLength),
		"--max-num-seqs", strconv.Itoa(maxSeqs),
		"--max-num-batched-tokens", strconv.Itoa(maxBatched),
		"--gpu-memory-utilization", fmt.Sprintf("%.2f", gpuUtil),
		"--limit-mm-per-prompt", mmLimit,
	}
	if lp.Quantization != "" {
		args = append(args, "--quantization", lp.Quantization)
	}
	if lp.KVCacheDtype != "" && lp.KVCacheDtype != "auto" {
		args = append(args, "--kv-cache-dtype", lp.KVCacheDtype)
	}
	if lp.MambaSSMCacheDtype != "" {
		args = append(args, "--mamba-ssm-cache-dtype", lp.MambaSSMCacheDtype)
	}
	if lp.EnablePrefixCaching {
		args = append(args, "--enable-prefix-caching")
	}
	if lp.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", lp.ReasoningParser)
	}
	if lp.ToolCallParser != "" {
		args = append(args, "--enable-auto-tool-choice", "--tool-call-parser", lp.ToolCallParser)
	}
	if lp.EnforceEager {
		args = append(args, "--enforce-eager")
	}
	if lp.CompilationConfig != "" {
		args = append(args, "--compilation-config", lp.CompilationConfig)
	}
	if lp.SpeculativeMethod != "" && lp.NumSpeculativeTokens > 0 {
		specCfg := map[string]any{
			"method":                 lp.SpeculativeMethod,
			"num_speculative_tokens": lp.NumSpeculativeTokens,
		}
		if lp.SpeculativeDraftSampleMethod != "" {
			specCfg["draft_sample_method"] = lp.SpeculativeDraftSampleMethod
		}
		// External draft models (e.g., eagle3/dflash) mount under /draft; native mtp/dspark uses /model weights directly.
		if !strings.EqualFold(lp.SpeculativeMethod, "mtp") && !strings.EqualFold(lp.SpeculativeMethod, "dspark") {
			for _, g := range groups {
				if g.Role == "draft" {
					mount := g.MountTarget
					if mount == "" {
						mount = "/draft"
					}
					specCfg["model"] = mount
				}
			}
		}
		rawSpec, _ := json.Marshal(specCfg)
		args = append(args, "--speculative-config", string(rawSpec))
	}
	args = append(args, lp.ExtraArgs...)
	return args
}

func buildSGLangArgs(lp RuntimeLaunchProfile, groups []ModelGroupEntry, contextLength, maxSeqs, maxBatched int, gpuUtil float64) []string {
	args := []string{
		"python3", "-m", "sglang.launch_server",
		"--model-path", "/model",
		"--served-model-name", config.PublicModelID,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(config.DefaultAPIPort),
		"--tp", "1",
		"--ep", "1",
		"--attention-backend", "fa4",
		"--dtype", "bfloat16",
		"--page-size", "128",
		"--context-length", strconv.Itoa(contextLength),
		"--max-running-requests", strconv.Itoa(maxSeqs),
		"--max-prefill-tokens", strconv.Itoa(maxBatched),
		"--mem-fraction-static", fmt.Sprintf("%.2f", gpuUtil),
		"--grammar-backend", "xgrammar",
		"--weight-loader-disable-mmap",
		"--enable-metrics",
	}
	if lp.Quantization != "" {
		args = append(args, "--quantization", lp.Quantization)
	}
	if lp.KVCacheDtype != "" && lp.KVCacheDtype != "auto" {
		args = append(args, "--kv-cache-dtype", lp.KVCacheDtype)
	}
	if lp.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", lp.ReasoningParser)
	}
	if lp.ToolCallParser != "" {
		args = append(args, "--tool-call-parser", lp.ToolCallParser)
	}
	if lp.SpeculativeMethod != "" && lp.NumSpeculativeTokens > 0 {
		algo := strings.ToUpper(lp.SpeculativeMethod)
		args = append(args,
			"--speculative-algorithm", algo,
			"--speculative-num-draft-tokens", strconv.Itoa(lp.NumSpeculativeTokens),
		)
		if algo == "DFLASH" {
			draftMount := "/draft"
			for _, g := range groups {
				if g.Role == "draft" && g.MountTarget != "" {
					draftMount = g.MountTarget
				}
			}
			args = append(args,
				"--speculative-draft-model-path", draftMount,
				"--speculative-draft-attention-backend", "fa4",
				"--speculative-use-block-verification",
			)
		}
	}
	args = append(args, lp.ExtraArgs...)
	return args
}
