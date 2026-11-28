package config

const (
	PackageID            = "cloud.lazycat.aipod.inkling-2-mini-uncensored"
	Version              = "0.3.1"
	PublicServiceName    = "Inkling 2 Mini Uncensored"
	PublicModelID        = "inkling-2-mini-uncensored"
	DefaultServiceName   = "inkling-2-mini-uncensored"
	DefaultAPIPort       = 18152
	DefaultAPIKey        = "local"
	DefaultPort          = 8080
	DefaultBackend       = "http://host.lzcapp:40794"
	DeviceModelNamespace = "inkling-2-mini-uncensored/models"
	ArtifactNamespace    = "cloud.lazycat.aipod.inkling-2-mini-uncensored/models"
	NetworkDriveDisplay  = "/AI 模型/Inkling 2 Mini Uncensored/"

	TargetThor    = "thor"
	TargetOrinJP7 = "orin-jp7"

	EngineSGLang = "sglang"
	EngineVLLM   = "vllm"

	PrecisionNVFP4       = "nvfp4"
	PrecisionBF16        = "bf16"
	DefaultThorPrecision = PrecisionNVFP4

	MinContextLength         = 16384
	MaxContextLength         = 1048576
	DefaultContextLength     = 1048576
	OrinMaxContextLength     = 262144
	OrinDefaultContextLength = 262144
	ContextLengthStep        = 1024
	MaxConcurrency           = 8
	DefaultModelProvider     = "modelscope"

	// Upstream source identity pinned to immutable commit.
	UpstreamRepository = "OpenUncensored/Inkling-2-Mini-Uncensored"
	UpstreamRevision   = "4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487"
	UpstreamLicense    = "Apache-2.0"
)

func DefaultContextLengthForTarget(target string) int {
	if target == TargetOrinJP7 {
		return OrinDefaultContextLength
	}
	return DefaultContextLength
}
