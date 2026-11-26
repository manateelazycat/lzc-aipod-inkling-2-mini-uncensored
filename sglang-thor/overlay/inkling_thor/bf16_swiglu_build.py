"""JIT builder & cache for inkling_thor BF16-input swiglu_quantize CUDA extension (sm_110a)."""
import hashlib
import os
import sys

_EXT = None


def _arch():
    env = os.environ.get("INKLING_CUDA_ARCH", "").strip()
    if env:
        return env
    try:
        import torch
        if torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability()
            return f"{maj}{mn}a" if maj >= 9 else f"{maj}{mn}"
    except Exception:
        pass
    return "110a"


def load():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load as cpp_load

    here = os.path.dirname(os.path.abspath(__file__))
    cu = os.path.join(here, "bf16_swiglu_quant.cu")
    arch = _arch()
    h = hashlib.sha256(open(cu, "rb").read() + arch.encode()).hexdigest()[:16]
    name = f"inkling_thor_bf16_swiglu_{h}"
    prebuilt = os.path.join(os.environ.get("INKLING_PREBUILT_DIR", "/opt/inkling-prebuilt"), "inkling-thor", f"bf16_swiglu_{h}", f"{name}.so")
    if os.path.isfile(prebuilt):
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, prebuilt)
        _EXT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_EXT)
        sys.stderr.write(f"[inkling_thor.bf16_swiglu pid={os.getpid()}] loaded prebuilt extension ({h}, arch={arch})\n")
        sys.stderr.flush()
        return _EXT
    cache_root = os.path.join(os.path.expanduser("~"), ".cache", "inkling-thor", f"bf16_swiglu_{h}")
    os.makedirs(cache_root, exist_ok=True)
    _EXT = cpp_load(
        name=name,
        sources=[cu],
        build_directory=cache_root,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        verbose=False,
    )
    sys.stderr.write(f"[inkling_thor.bf16_swiglu pid={os.getpid()}] loaded extension ({h}, arch={arch})\n")
    sys.stderr.flush()
    return _EXT
