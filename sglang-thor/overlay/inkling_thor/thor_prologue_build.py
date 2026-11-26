"""JIT builder for Thor sm_110a CUDA attention prologue (heads=24, kv_heads=8)."""
import hashlib
import os
import sys

_EXT = None


def _log(msg: str):
    sys.stderr.write(f"[inkling_thor.prologue pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def load():
    global _EXT
    if _EXT is not None:
        return _EXT
    import torch
    from torch.utils.cpp_extension import load as cpp_load

    src = os.path.join(os.path.dirname(__file__), "thor_prologue.cu")
    digest = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}a" if cap[0] >= 9 else f"{cap[0]}{cap[1]}"
    cache_root = os.environ.get("INKLING_THOR_EXT_CACHE", "/root/.cache/inkling_thor_ext")
    build_dir = os.path.join(cache_root, f"thor_prologue_{arch}_{digest}")
    os.makedirs(build_dir, exist_ok=True)
    _EXT = cpp_load(
        name=f"inkling_thor_prologue_{digest}",
        sources=[src],
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "--use_fast_math",
        ],
        build_directory=build_dir,
        verbose=False,
    )
    _log(f"loaded extension ({digest}, arch={arch})")
    return _EXT
