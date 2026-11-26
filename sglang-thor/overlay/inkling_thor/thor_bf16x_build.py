"""Build and cache Thor sm_110a tcgen05 12-bit bf16x GEMM extension."""
import hashlib
import os
import sys

_MOD = None


def load():
    global _MOD
    if _MOD is not None:
        return _MOD
    import torch
    from torch.utils.cpp_extension import load as _load_ext

    src = os.path.join(os.path.dirname(__file__), "thor_bf16x_tcgen05.cu")
    digest = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}a" if cap[0] >= 9 else f"{cap[0]}{cap[1]}"
    name = f"inkling_thor_bf16x_{digest}"
    prebuilt = os.path.join(os.environ.get("INKLING_PREBUILT_DIR", "/opt/inkling-prebuilt"), "inkling-thor", f"thor_bf16x_{arch}_{digest}", f"{name}.so")
    if os.path.isfile(prebuilt):
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, prebuilt)
        _MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MOD)
        sys.stderr.write(f"[inkling_thor.bf16x pid={os.getpid()}] loaded prebuilt extension ({digest}, arch={arch})\n")
        sys.stderr.flush()
        return _MOD
    cache_dir = os.path.expanduser(
        os.environ.get("INKLING_THOR_CACHE", "~/.cache/inkling-thor")
    )
    build_dir = os.path.join(cache_dir, f"thor_bf16x_{arch}_{digest}")
    os.makedirs(build_dir, exist_ok=True)
    _MOD = _load_ext(
        name=name,
        sources=[src],
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        build_directory=build_dir,
        verbose=False,
    )
    sys.stderr.write(f"[inkling_thor.bf16x pid={os.getpid()}] loaded extension ({digest}, arch={arch})\n")
    sys.stderr.flush()
    return _MOD
