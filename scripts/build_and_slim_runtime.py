#!/usr/bin/env python3
"""Build, slim (FROM scratch), audit, and package runtime & warm-cache archives
for Inkling-2-Mini-Uncensored on AGX Thor (sm_110a) and AGX Orin 64GB JP7 (sm_87).

Subcommands:
  runtime:
    1. Export flattened container rootfs from --base-image
    2. Inject patched vllm overlay (--vllm-overlay), prebuilt native CUDA .so extensions
       (--inkling2-ext-dir -> /opt/inkling2/ext/), and optional sitecustomize.py
    3. Strip unused bloat: static .a libraries (preserving CRT archives when --preserve-jit),
       pip/uv/apt caches, build tools (nvcc/ptxas/cmake/pip/apt/dpkg), unused packages,
       __pycache__, off-target cubins, and any model weight files
    4. Rebuild single-layer `FROM scratch` Docker image with `--platform linux/arm64`
    5. Export compressed `.tar.gz`, extract `imageId`, `configImageId`, `runtimeImageSha256`,
       `unpackedSize`, and run full negative layer audit (`--audit-out`)

  cache:
    Package verified warm `cache/`, `triton/`, `nv/` directories into a deterministic
    warm-cache archive bound to `runtimeImageSha256` and `fingerprint`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import uuid
from pathlib import Path
from typing import Any


UNNEEDED_DIST_PREFIXES = (
    "mooncake",
    "nixl",
    "runai_model_streamer",
    "bitsandbytes",
    "lmcache",
    "PyNvVideoCodec",
    "pynvvideocodec",
    "tilelang",
    "jaxlib",
    "jax",
    "dynamo",
    "aisim_core",
    "mscclpp",
    "cupy",
    "tensorstore",
    "pip",
    "pytest",
    "mypy",
    "black",
    "ruff",
)

FORBIDDEN_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".ckpt")
FORBIDDEN_STATIC_SUFFIXES = (".a", ".debug", ".whl")
ALWAYS_FORBIDDEN_BUILD_BINS = ("nvcc", "ptxas", "cmake", "pip", "pip3", "apt", "apt-get", "dpkg")
JIT_OPTIONAL_BUILD_BINS = ("ninja",)
PRESERVED_CRT_ARCHIVES = (
    "libgcc.a",
    "libgcc_eh.a",
    "libc_nonshared.a",
    "libssp_nonshared.a",
    "libatomic.a",
    "libgomp.a",
    "libstdc++fs.a",
    "libsupc++.a",
    "libpthread.a",
    "libdl.a",
    "librt.a",
    "libutil.a",
    "libanl.a",
)


def is_preserved_crt_archive(rel_posix: str, fname: str) -> bool:
    clean = rel_posix.lstrip("./")
    return fname in PRESERVED_CRT_ARCHIVES and (
        clean.startswith("usr/lib/gcc/") or clean.startswith("usr/lib/aarch64-linux-gnu/")
    )


def is_python_pth_hook(path_obj: Path, size: int) -> bool:
    return (
        path_obj.suffix.lower() == ".pth"
        and path_obj.parent.name in ("dist-packages", "site-packages")
        and 0 <= size <= 16384
    )


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def inspect_base_image(image: str) -> dict[str, Any]:
    raw = subprocess.check_output(["docker", "image", "inspect", image], text=True)
    info = json.loads(raw)[0]
    cfg = info.get("Config") or {}
    return {
        "env": cfg.get("Env") or [],
        "workdir": cfg.get("WorkingDir") or "/workspace",
        "cmd": cfg.get("Cmd") or [],
        "entrypoint": cfg.get("Entrypoint") or [],
        "platform": f"{info.get('Os', 'linux')}/{info.get('Architecture', 'arm64')}",
    }


def is_pruned_flashinfer_cubin(rel_posix: str, target: str) -> bool:
    if not ("flashinfer_cubin" in rel_posix or "flashinfer_jit_cache" in rel_posix):
        return False
    if not (rel_posix.endswith(".cubin") or rel_posix.endswith(".fatbin")):
        return False
    name = rel_posix.lower()
    if target == "thor":
        keep_tokens = ("sm110", "sm_110", "sm100", "sm_100", "110a", "100a", "100f", "generic", "common")
    else:
        keep_tokens = ("sm87", "sm_87", "87", "sm80", "sm_80", "generic", "common")
    other_arch = re.search(r"sm[_]?(?:70|75|80|86|87|89|90|100|103|107|110|120|121)", name)
    if not other_arch:
        return False
    return not any(tok in name for tok in keep_tokens)


def forbidden_bins_for_policy(preserve_jit: bool) -> tuple[str, ...]:
    if preserve_jit:
        return ALWAYS_FORBIDDEN_BUILD_BINS
    return ALWAYS_FORBIDDEN_BUILD_BINS + JIT_OPTIONAL_BUILD_BINS


def is_build_bin_path(rel_posix: str, name: str, forbidden_bins: tuple[str, ...]) -> bool:
    return name in forbidden_bins and (
        rel_posix.startswith("usr/")
        or rel_posix.startswith("bin/")
        or rel_posix.startswith("opt/")
    )


def inject_inkling2_payloads(
    rootfs: Path,
    target: str,
    vllm_overlay: str,
    ext_dir: str,
    sitecustomize_src: str,
    sglang_overlay: str = "",
    sglang_prebuilt_dir: str = "",
) -> dict[str, Any]:
    injected: dict[str, Any] = {
        "vllmOverlay": None,
        "sglangOverlay": None,
        "sglangPrebuilt": [],
        "extensions": [],
        "sitecustomize": None,
    }
    site_dirs = (
        list(rootfs.glob("opt/venv/lib/python*/site-packages"))
        + list(rootfs.glob("usr/local/lib/python*/dist-packages"))
        + list(rootfs.glob("usr/lib/python*/dist-packages"))
    )
    if not site_dirs:
        raise RuntimeError("Could not locate Python site-packages in exported rootfs")
    primary_site = site_dirs[0]

    if vllm_overlay:
        src = Path(vllm_overlay).resolve()
        if not src.is_dir():
            raise RuntimeError(f"Missing vLLM overlay dir: {src}")
        dst = primary_site / "vllm"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "tests"),
        )
        injected["vllmOverlay"] = dst.relative_to(rootfs).as_posix()

    if sitecustomize_src:
        sc = Path(sitecustomize_src).resolve()
        if sc.is_file():
            dst = primary_site / "sitecustomize.py"
            shutil.copy2(sc, dst)
            injected["sitecustomize"] = dst.relative_to(rootfs).as_posix()

    # Allow slimmed Orin cu126 image (zero nvcc inside image) to fall back to read-only host CUDA 13 toolkit
    # at /usr/local/cuda-host when compiling Humming kernels on a cold cache.
    humming_cuda_py = primary_site / "humming" / "utils" / "cuda.py"
    if target == "orin-jp7" and humming_cuda_py.is_file():
        txt = humming_cuda_py.read_text(encoding="utf-8")
        marker = "# AIPOD_ORIN_HOST_CUDA_FALLBACK"
        if marker not in txt:
            hook = (
                "\n\n" + marker + "\n"
                "_orig_filter_cuda_paths = filter_cuda_paths\n"
                "def filter_cuda_paths(target_version=None, required_headers=None, required_binaries=None, source=None):\n"
                "    try:\n"
                "        return _orig_filter_cuda_paths(target_version, required_headers, required_binaries, source)\n"
                "    except RuntimeError:\n"
                "        if os.path.isdir('/usr/local/cuda-host') and target_version is None:\n"
                "            os.environ['CUDA_HOME'] = '/usr/local/cuda-host'\n"
                "            return _orig_filter_cuda_paths(13, required_headers, required_binaries, source)\n"
                "        raise\n"
            )
            humming_cuda_py.write_text(txt + hook, encoding="utf-8")
            injected["hummingHostCudaFallback"] = humming_cuda_py.relative_to(rootfs).as_posix()

    if ext_dir:
        src_ext = Path(ext_dir).resolve()
        if not src_ext.is_dir():
            raise RuntimeError(f"Missing extensions dir: {src_ext}")
        arch = "110a" if target == "thor" else "87"
        opt_ext = rootfs / "opt" / "inkling2" / "ext"
        opt_ext.mkdir(parents=True, exist_ok=True)
        # 1. Optional Thor native conv_mix .so
        conv_so = src_ext / f"inkling2_conv_mix_sm{arch}.so"
        if conv_so.is_file():
            dst = opt_ext / conv_so.name
            shutil.copy2(conv_so, dst)
            injected["extensions"].append(dst.relative_to(rootfs).as_posix())
        # 2. Prebuilt pico12 .so (main + range)
        pico_src = src_ext / "pico12"
        if pico_src.is_dir():
            pico_dst = opt_ext / f"pico12_sm{arch}"
            pico_dst.mkdir(parents=True, exist_ok=True)
            for so in sorted(pico_src.rglob("*.so")):
                rel = so.relative_to(pico_src)
                dst = pico_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(so, dst)
                injected["extensions"].append(dst.relative_to(rootfs).as_posix())
        # 3. Prebuilt wide12 .so
        wide_src = src_ext / "wide"
        if wide_src.is_dir():
            wide_dst = opt_ext / f"wide_sm{arch}"
            wide_dst.mkdir(parents=True, exist_ok=True)
            for so in sorted(wide_src.rglob("*.so")):
                rel = so.relative_to(wide_src)
                dst = wide_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(so, dst)
                injected["extensions"].append(dst.relative_to(rootfs).as_posix())

    if sglang_overlay:
        src = Path(sglang_overlay).resolve()
        if not src.is_dir():
            raise RuntimeError(f"Missing SGLang overlay dir: {src}")
        dst = rootfs / "opt" / "inkling-overlay"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "tests"),
        )
        injected["sglangOverlay"] = dst.relative_to(rootfs).as_posix()

    if sglang_prebuilt_dir:
        src_pre = Path(sglang_prebuilt_dir).resolve()
        if not src_pre.is_dir():
            raise RuntimeError(f"Missing SGLang prebuilt dir: {src_pre}")
        dst_pre = rootfs / "opt" / "inkling-prebuilt"
        if dst_pre.exists():
            shutil.rmtree(dst_pre)
        dst_pre.mkdir(parents=True, exist_ok=True)
        for so in sorted(src_pre.rglob("*.so")):
            rel = so.relative_to(src_pre)
            dst = dst_pre / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(so, dst)
            injected["sglangPrebuilt"].append(dst.relative_to(rootfs).as_posix())

    return injected


def slim_rootfs_dir(rootfs: Path, target: str, prune_cubins: bool, preserve_jit: bool) -> dict[str, Any]:
    removed_bytes = 0
    removed_counts = {
        "staticArchives": 0,
        "unusedPackages": 0,
        "buildToolsAndCaches": 0,
        "pycacheAndTests": 0,
        "offTargetCubins": 0,
        "weightsRemoved": 0,
    }
    forbidden_bins = forbidden_bins_for_policy(preserve_jit)
    drop_prefixes = list(UNNEEDED_DIST_PREFIXES)
    if not preserve_jit:
        drop_prefixes.append("ninja")
    if target == "orin-jp7":
        # Orin vLLM+DSpark SM87 runtime does not use Cutlass DSL (Hopper/Blackwell FA4),
        # OpenCV/AV/ComfyUI/Diffusers/ONNX, or standalone flash_attn_2_cuda wheel.
        drop_prefixes.extend(
            [
                "cv2",
                "opencv",
                "comfy_kitchen",
                "comfy_angle",
                "diffusers",
                "nvidia_cutlass_dsl",
                "cutlass_library",
                "av",
                "cmake",
                "onnx",
                "flash_attn_2_cuda",
            ]
        )

    dist_dirs = (
        list(rootfs.glob("usr/local/lib/python*/dist-packages"))
        + list(rootfs.glob("usr/lib/python*/dist-packages"))
        + list(rootfs.glob("usr/local/lib/python*/site-packages"))
        + list(rootfs.glob("usr/lib/python*/site-packages"))
        + list(rootfs.glob("opt/venv/lib/python*/site-packages"))
        + list(rootfs.glob("opt/sglang/lib/python*/site-packages"))
    )
    for ddir in dist_dirs:
        if not ddir.is_dir():
            continue
        for entry in list(ddir.iterdir()):
            lname = entry.name.lower()
            if any(
                lname == p.lower()
                or lname.startswith(p.lower() + "_")
                or lname.startswith(p.lower() + "-")
                or lname.startswith(p.lower() + ".")
                for p in drop_prefixes
            ):
                size = (
                    sum(f.stat().st_size for f in entry.rglob("*") if f.is_file() and not f.is_symlink())
                    if entry.is_dir()
                    else (entry.stat().st_size if entry.is_file() else 0)
                )
                shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink(missing_ok=True)
                removed_bytes += size
                removed_counts["unusedPackages"] += 1

    extra_dirs: list[str] = [
        "layout",
        "root/.cache",
        "root/.triton",
        "root/.nv",
        "root/.cargo",
        "root/.rustup",
        "opt/uv/cache",
        "opt/nvidia/nsight-systems-cli",
        "opt/nvidia/nsight-compute",
        "tmp",
        "var/lib/apt/lists",
        "var/cache/apt",
        "usr/lib/apt",
        "usr/lib/dpkg",
        "usr/libexec/dpkg",
        "usr/share/dpkg",
        "usr/share/doc",
        "usr/share/man",
    ]
    if target == "orin-jp7":
        extra_dirs.extend(
            [
                "usr/local/share/qwen38",
                "opt/minimax-h3",
                "opt/h3-diffusers",
                "opt/ComfyUI",
                "opt/qwen38-orin-patch",
                "usr/lib/aarch64-linux-gnu/dri",
                "usr/lib/aarch64-linux-gnu/qt5",
                "usr/lib/aarch64-linux-gnu/qt6",
                "usr/lib/qt5",
                "usr/lib/qt6",
                "usr/lib/aarch64-linux-gnu/gstreamer-1.0",
            ]
        )

    for rel_dir in extra_dirs:
        p = rootfs / rel_dir
        if p.exists() and not p.is_symlink():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())
            shutil.rmtree(p, ignore_errors=True)
            removed_bytes += size
            removed_counts["buildToolsAndCaches"] += 1

    # Strip cuda-gdb* interactive debugger binaries (~90 MB) and CUDA nsight/sanitizer/extras/samples
    # strictly iterating real directories (never following absolute symlinks like usr/local/cuda -> /usr/local/cuda-12.6).
    for cuda_root in rootfs.glob("usr/local/cuda*"):
        if cuda_root.is_symlink() or not cuda_root.is_dir():
            continue
        for sub_name in ("nsight-compute", "nsight-systems", "compute-sanitizer", "extras", "samples"):
            sub_dir = cuda_root / sub_name
            if sub_dir.exists() and not sub_dir.is_symlink():
                size = sum(f.stat().st_size for f in sub_dir.rglob("*") if f.is_file() and not f.is_symlink())
                shutil.rmtree(sub_dir, ignore_errors=True)
                removed_bytes += size
                removed_counts["buildToolsAndCaches"] += 1
        bin_dir = cuda_root / "bin"
        if bin_dir.is_symlink() or not bin_dir.is_dir():
            continue
        for cuda_bin in bin_dir.glob("cuda-gdb*"):
            try:
                sz = 0 if cuda_bin.is_symlink() else cuda_bin.stat().st_size
            except OSError:
                sz = 0
            cuda_bin.unlink(missing_ok=True)
            removed_bytes += sz
            removed_counts["buildToolsAndCaches"] += 1

    if target == "orin-jp7":
        # Strip Hopper/Blackwell-only FA3 C++ extension (~895 MB; Orin SM87 uses _vllm_fa2_C),
        # unused OpenCV/Clang/LLDB/Qt/GTK/Vulkan-desktop libs.
        orin_file_globs = [
            "opt/venv/lib/python*/site-packages/vllm/vllm_flash_attn/_vllm_fa3_C*.so",
            "usr/lib/libopencv_*.so*",
            "usr/lib/aarch64-linux-gnu/libclang*.so*",
            "usr/lib/aarch64-linux-gnu/liblldb*.so*",
            "usr/lib/aarch64-linux-gnu/libQt5*.so*",
            "usr/lib/aarch64-linux-gnu/libQt6*.so*",
            "usr/lib/aarch64-linux-gnu/libgtk-3*.so*",
            "usr/lib/aarch64-linux-gnu/libvulkan_radeon*.so*",
            "usr/lib/aarch64-linux-gnu/libvulkan_lvp*.so*",
            "usr/lib/aarch64-linux-gnu/libvulkan_freedreno*.so*",
        ]
        for pat in orin_file_globs:
            for fp in rootfs.glob(pat):
                if fp.parent.is_symlink():
                    continue
                try:
                    sz = 0 if fp.is_symlink() else (fp.stat().st_size if fp.is_file() else 0)
                except OSError:
                    sz = 0
                if fp.is_dir() and not fp.is_symlink():
                    shutil.rmtree(fp, ignore_errors=True)
                else:
                    fp.unlink(missing_ok=True)
                removed_bytes += sz
                removed_counts["unusedPackages"] += 1

        # Inside real (non-symlink) usr/local/cuda*/targets/*/lib directories:
        # 1. Remove unused TensorRT (libnvinfer*) and NPP (libnpp*) libs
        # 2. Deduplicate unreferenced full-versioned CUDA .so.MAJOR.MINOR.* copies where the
        #    SONAME .so.MAJOR is already a standalone regular file and no symlink points to them.
        for cuda_root in rootfs.glob("usr/local/cuda*"):
            if cuda_root.is_symlink() or not cuda_root.is_dir():
                continue
            targets_dir = cuda_root / "targets"
            if targets_dir.is_symlink() or not targets_dir.is_dir():
                continue
            for arch_dir in targets_dir.iterdir():
                if arch_dir.is_symlink() or not arch_dir.is_dir():
                    continue
                lib_dir = arch_dir / "lib"
                if lib_dir.is_symlink() or not lib_dir.is_dir():
                    continue
                for pat in ("libnvinfer*.so*", "libnpp*.so*"):
                    for fp in lib_dir.glob(pat):
                        try:
                            sz = 0 if fp.is_symlink() else (fp.stat().st_size if fp.is_file() else 0)
                        except OSError:
                            sz = 0
                        fp.unlink(missing_ok=True)
                        removed_bytes += sz
                        removed_counts["unusedPackages"] += 1
                symlink_targets: set[str] = set()
                for entry in lib_dir.iterdir():
                    if entry.is_symlink():
                        try:
                            symlink_targets.add(os.path.basename(os.readlink(entry)))
                        except OSError:
                            pass
                for entry in list(lib_dir.iterdir()):
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    m = re.match(r"^(lib[A-Za-z0-9_]+\.so\.\d+)\.\d+.*$", entry.name)
                    if not m:
                        continue
                    soname_file = lib_dir / m.group(1)
                    if (
                        soname_file.is_file()
                        and not soname_file.is_symlink()
                        and entry.name not in symlink_targets
                    ):
                        sz = entry.stat().st_size
                        entry.unlink(missing_ok=True)
                        removed_bytes += sz
                        removed_counts["unusedPackages"] += 1

    for d, mode in (("tmp", 0o1777), ("root", 0o755), ("var/tmp", 0o1777), ("model", 0o755), ("draft", 0o755), ("run", 0o755)):
        dp = rootfs / d
        dp.mkdir(parents=True, exist_ok=True)
        os.chmod(dp, mode)

    for cur_root, dirs, files in os.walk(rootfs, topdown=True, followlinks=False):
        cur_path = Path(cur_root)
        rel_cur = cur_path.relative_to(rootfs).as_posix()

        for dname in list(dirs):
            is_cache_or_vcs = dname in ("__pycache__", ".git")
            is_safe_test_dir = dname in ("tests", "benchmarks") and not any(
                keep in rel_cur for keep in ("torch", "numpy", "cupy", "scipy", "triton", "flashinfer", "vllm", "sglang", "cutlass")
            )
            if is_cache_or_vcs or is_safe_test_dir:
                dp = cur_path / dname
                if not dp.is_symlink():
                    size = sum(f.stat().st_size for f in dp.rglob("*") if f.is_file() and not f.is_symlink())
                    shutil.rmtree(dp, ignore_errors=True)
                    dirs.remove(dname)
                    removed_bytes += size
                    removed_counts["pycacheAndTests"] += 1
                continue
            if prune_cubins and ("flashinfer_jit_cache/jit_cache" in rel_cur or "flashinfer_jit_cache/providers" in rel_cur):
                dl = dname.lower()
                if target == "thor":
                    off_target = any(tag in dl for tag in ("sm80", "sm86", "sm87", "sm89", "sm90", "sm103", "sm107", "sm120", "sm121", "_sm90", "_sm80", "_sm86", "_sm89", "_sm120", "fused_moe_90", "fused_moe_120", "fused_moe_103"))
                else:
                    off_target = any(tag in dl for tag in ("_sm90", "_sm100", "_sm103", "_sm110", "_sm120", "fused_moe_90", "fused_moe_100", "fused_moe_103", "fused_moe_120"))
                if off_target:
                    dp = cur_path / dname
                    if not dp.is_symlink():
                        size = sum(f.stat().st_size for f in dp.rglob("*") if f.is_file() and not f.is_symlink())
                        shutil.rmtree(dp, ignore_errors=True)
                        dirs.remove(dname)
                        removed_bytes += size
                        removed_counts["offTargetCubins"] += 1

        for fname in files:
            fp = cur_path / fname
            rel_posix = fp.relative_to(rootfs).as_posix()
            suffix = fp.suffix.lower()
            try:
                fsize = fp.lstat().st_size
            except OSError:
                continue

            if fp.is_symlink():
                if suffix in FORBIDDEN_WEIGHT_SUFFIXES and not is_python_pth_hook(fp, fsize):
                    fp.unlink(missing_ok=True)
                    removed_counts["weightsRemoved"] += 1
                elif (
                    suffix in FORBIDDEN_STATIC_SUFFIXES and not (preserve_jit and is_preserved_crt_archive(rel_posix, fp.name))
                ) or is_build_bin_path(rel_posix, fp.name, forbidden_bins):
                    fp.unlink(missing_ok=True)
                    removed_counts["staticArchives"] += 1
                continue

            if suffix in FORBIDDEN_WEIGHT_SUFFIXES and not is_python_pth_hook(fp, fsize):
                fp.unlink(missing_ok=True)
                removed_bytes += fsize
                removed_counts["weightsRemoved"] += 1
            elif suffix in FORBIDDEN_STATIC_SUFFIXES and not (preserve_jit and is_preserved_crt_archive(rel_posix, fp.name)):
                fp.unlink(missing_ok=True)
                removed_bytes += fsize
                removed_counts["staticArchives"] += 1
            elif is_build_bin_path(rel_posix, fp.name, forbidden_bins):
                fp.unlink(missing_ok=True)
                removed_bytes += fsize
                removed_counts["buildToolsAndCaches"] += 1
            elif prune_cubins and is_pruned_flashinfer_cubin(rel_posix, target):
                fp.unlink(missing_ok=True)
                removed_bytes += fsize
                removed_counts["offTargetCubins"] += 1

    preserved_notes = (
        [
            "usr/bin/gcc + usr/lib/gcc CRT archives + Python headers",
            "Reason: Triton/Humming cold-cache compilation of cuda_utils.so when /root/.triton starts empty; native Inkling2 CUDA extensions (conv_mix, pico12, wide12) are prebuilt .so in /opt/inkling2/ext/ requiring zero nvcc at runtime.",
        ]
        if preserve_jit
        else ["No JIT toolchain preserved"]
    )
    return {
        "removedBytes": removed_bytes,
        "removedCounts": removed_counts,
        "preservedTritonToolchain": preserved_notes,
    }


def audit_docker_save_archive(
    archive_path: Path,
    audit_out: Path,
    slim_report: dict[str, Any],
    injected: dict[str, Any],
    preserve_jit: bool,
) -> dict[str, Any]:
    violations: list[dict[str, str]] = []
    images: list[dict[str, Any]] = []
    layers: list[dict[str, Any]] = []
    forbidden_bins = forbidden_bins_for_policy(preserve_jit)

    with tarfile.open(archive_path, "r:gz") as saved:
        manifest_member = saved.getmember("manifest.json")
        manifest = json.load(saved.extractfile(manifest_member))
        seen_layers: set[str] = set()
        for item in manifest:
            cfg_bytes = saved.extractfile(item["Config"]).read()
            cfg = json.loads(cfg_bytes)
            config_id = "sha256:" + hashlib.sha256(cfg_bytes).hexdigest()
            images.append(
                {
                    "repoTags": item.get("RepoTags") or [],
                    "configId": config_id,
                    "architecture": cfg.get("architecture"),
                    "os": cfg.get("os"),
                    "diffIds": (cfg.get("rootfs") or {}).get("diff_ids") or [],
                }
            )
            if cfg.get("architecture") != "arm64" or cfg.get("os") != "linux":
                violations.append({"config": config_id, "reason": "Unexpected platform"})
            for lname in item.get("Layers") or []:
                if lname in seen_layers:
                    continue
                seen_layers.add(lname)
                file_count = 0
                file_bytes = 0
                largest: list[dict[str, Any]] = []
                with tarfile.open(fileobj=saved.extractfile(lname), mode="r|*") as layer_tar:
                    for m in layer_tar:
                        rel_name = m.name.lstrip("./")
                        p = Path(rel_name)
                        if p.is_absolute() or ".." in p.parts:
                            violations.append({"path": m.name, "reason": "Unsafe layer path"})
                        suffix = p.suffix.lower()
                        if suffix in FORBIDDEN_WEIGHT_SUFFIXES and not is_python_pth_hook(p, m.size):
                            violations.append({"path": m.name, "reason": "Model weight file in runtime"})
                        elif suffix in FORBIDDEN_STATIC_SUFFIXES and (m.isfile() or m.issym()) and not (preserve_jit and is_preserved_crt_archive(rel_name, p.name)):
                            violations.append({"path": m.name, "reason": "Static library/debug artifact"})
                        elif m.isfile() and is_build_bin_path(rel_name, p.name, forbidden_bins):
                            violations.append({"path": m.name, "reason": "Unstripped build tool"})
                        if m.isfile():
                            file_count += 1
                            file_bytes += m.size
                            largest.append({"path": m.name, "size": m.size})
                largest.sort(key=lambda x: x["size"], reverse=True)
                layers.append(
                    {
                        "name": lname,
                        "fileCount": file_count,
                        "fileBytes": file_bytes,
                        "largestFiles": largest[:15],
                    }
                )

    digest, archive_size = sha256_file(archive_path)
    report = {
        "schema": "model-host.runtime-audit.v1",
        "passed": len(violations) == 0,
        "archive": archive_path.name,
        "size": archive_size,
        "sha256": digest,
        "images": images,
        "layers": layers,
        "violations": violations,
        "injectedPayloads": injected,
        "slimSummary": slim_report,
        "jitPolicy": (
            "Offline weightless single-layer FROM scratch runtime with empty /root/.cache, /root/.triton, /root/.nv; "
            "prebuilt sm-native .so extensions in /opt/inkling2/ext/ require zero nvcc at runtime; "
            "minimal gcc + Python headers preserved solely for Triton cold-cache JIT."
            if preserve_jit
            else "Zero build toolchains included."
        ),
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if violations:
        raise RuntimeError(f"Runtime archive audit failed with {len(violations)} violations; see {audit_out}")
    return report


def build_runtime(args: argparse.Namespace) -> None:
    work = Path(args.work_dir).resolve()
    ctx = work / f"ctx-{args.target}"
    rootfs = ctx / "rootfs"
    shutil.rmtree(ctx, ignore_errors=True)
    rootfs.mkdir(parents=True, exist_ok=True)

    base_meta = inspect_base_image(args.base_image)
    cname = f"inkling2-export-{args.target}-{uuid.uuid4().hex[:8]}"
    print(f"[runtime] Exporting rootfs from {args.base_image} via temporary container {cname} ...", flush=True)
    if args.sglang_dflash2_patch:
        patch_src = Path(args.sglang_dflash2_patch).resolve()
        if not patch_src.is_file():
            raise RuntimeError(f"Missing SGLang DFlash2 patch script: {patch_src}")
        print(f"[runtime] Applying DFlash2 SGLang compatibility patch inside temp container {cname} ...", flush=True)
        subprocess.run(
            ["docker", "run", "--name", cname, "-v", f"{patch_src}:/tmp/sglang_inkling_dflash2.py:ro",
             "--entrypoint", "python3", args.base_image, "-I", "/tmp/sglang_inkling_dflash2.py"],
            check=True,
        )
    else:
        subprocess.run(["docker", "create", "--name", cname, args.base_image], check=True, stdout=subprocess.DEVNULL)
    try:
        export_proc = subprocess.Popen(["docker", "export", cname], stdout=subprocess.PIPE)
        untar_proc = subprocess.run(["tar", "--numeric-owner", "-xf", "-", "-C", str(rootfs)], stdin=export_proc.stdout)
        if export_proc.stdout:
            export_proc.stdout.close()
        if export_proc.wait() != 0 or untar_proc.returncode != 0:
            raise RuntimeError("docker export / tar extract failed")
    finally:
        subprocess.run(["docker", "rm", "-f", cname], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"[runtime] Injecting overlays & native extensions for {args.target} (engine={args.engine}) ...", flush=True)
    injected = inject_inkling2_payloads(
        rootfs,
        args.target,
        args.vllm_overlay,
        args.inkling2_ext_dir,
        args.sitecustomize,
        sglang_overlay=args.sglang_overlay,
        sglang_prebuilt_dir=args.sglang_prebuilt_dir,
    )
    if args.sglang_dflash2_patch:
        injected["sglangDflash2Patched"] = True

    preserve_jit = not args.no_jit
    print(f"[runtime] Slimming rootfs (prune_cubins={args.prune_cubins}, preserve_jit={preserve_jit}) ...", flush=True)
    slim_report = slim_rootfs_dir(rootfs, args.target, args.prune_cubins, preserve_jit)

    change_args: list[str] = []
    for env_item in base_meta.get("env", []):
        if "=" in env_item:
            k, v = env_item.split("=", 1)
            change_args += ["-c", f"ENV {k}={json.dumps(v)}"]
    if args.engine == "sglang":
        change_args += [
            "-c",
            'ENV HF_HUB_OFFLINE="1" TRANSFORMERS_OFFLINE="1" PYTHONPATH="/opt/inkling-overlay" INKLING_PREBUILT_DIR="/opt/inkling-prebuilt"',
            "-c",
            f"WORKDIR {json.dumps(base_meta.get('workdir') or '/workspace')}",
            "-c",
            'ENTRYPOINT ["python3", "-m", "sglang.launch_server"]',
        ]
    else:
        change_args += [
            "-c",
            'ENV HF_HUB_OFFLINE="1" TRANSFORMERS_OFFLINE="1" VLLM_NO_USAGE_STATS="1"',
            "-c",
            f"WORKDIR {json.dumps(base_meta.get('workdir') or '/workspace')}",
            "-c",
            'ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server"]',
        ]

    print(f"[runtime] Importing single-layer FROM scratch rootfs -> {args.image_tag} ...", flush=True)
    tar_proc = subprocess.Popen(
        ["tar", "--owner=0", "--group=0", "-cf", "-", "-C", str(rootfs), "."],
        stdout=subprocess.PIPE,
    )
    imp_proc = subprocess.run(
        ["docker", "import", "--platform", "linux/arm64", *change_args, "-", args.image_tag],
        stdin=tar_proc.stdout,
    )
    if tar_proc.stdout:
        tar_proc.stdout.close()
    if tar_proc.wait() != 0 or imp_proc.returncode != 0:
        raise RuntimeError("tar | docker import failed")

    inspect_raw = json.loads(subprocess.check_output(["docker", "image", "inspect", args.image_tag], text=True))[0]
    image_id = inspect_raw["Id"]
    unpacked_size = int(inspect_raw["Size"])

    archive_path = Path(args.archive_out).resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = archive_path.with_name(f".{archive_path.name}.part")
    compressor = "pigz" if shutil.which("pigz") else "gzip"
    print(f"[runtime] Saving image -> {archive_path} using {compressor} -6 ...", flush=True)
    with tmp_archive.open("wb") as out_f:
        save_proc = subprocess.Popen(["docker", "save", args.image_tag], stdout=subprocess.PIPE)
        comp_proc = subprocess.run([compressor, "-6"], stdin=save_proc.stdout, stdout=out_f)
        if save_proc.stdout:
            save_proc.stdout.close()
        if save_proc.wait() != 0 or comp_proc.returncode != 0:
            tmp_archive.unlink(missing_ok=True)
            raise RuntimeError("docker save | gzip failed")
    os.replace(tmp_archive, archive_path)

    audit_path = Path(args.audit_out).resolve()
    audit_report = audit_docker_save_archive(archive_path, audit_path, slim_report, injected, preserve_jit)
    config_id = audit_report["images"][0]["configId"]

    meta = {
        "target": args.target,
        "image": args.image_tag,
        "imageId": image_id,
        "configImageId": config_id,
        "runtimeImageSha256": audit_report["sha256"],
        "sha256": audit_report["sha256"],
        "size": audit_report["size"],
        "unpackedSize": unpacked_size,
        "archivePath": str(archive_path),
        "auditPath": str(audit_path),
        "auditPassed": audit_report["passed"],
    }
    archive_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(ctx, ignore_errors=True)
    print(json.dumps(meta, indent=2), flush=True)


def collect_regular_files(root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir() or root.is_symlink():
        return []
    out: list[tuple[str, Path]] = []
    for item in sorted(root.rglob("*"), key=lambda x: x.as_posix()):
        st = item.lstat()
        if stat.S_ISLNK(st.st_mode):
            continue
        if stat.S_ISDIR(st.st_mode):
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        out.append((item.relative_to(root).as_posix(), item))
    return out


def tar_entry_info(name: str, is_dir: bool = False) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.mtime = 0
    ti.mode = 0o755 if is_dir else 0o644
    if is_dir:
        ti.type = tarfile.DIRTYPE
        ti.size = 0
    return ti


def package_cache(args: argparse.Namespace) -> None:
    src = Path(args.cache_source).resolve()
    layout = {k: collect_regular_files(src / k) for k in ("cache", "triton", "nv")}
    profile = {
        "layoutVersion": 1,
        "target": args.target,
        "engine": args.engine,
        "runtimeImageSha256": args.runtime_sha256,
        "contextLength": args.context_length,
        "maxNumSeqs": args.max_num_seqs,
        "kvCacheDtype": args.kv_cache_dtype,
        "speculativeMethod": args.speculative_method,
    }
    fingerprint = hashlib.sha256(
        json.dumps(profile, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest_files = []
    for root_name in ("cache", "triton", "nv"):
        for rel, fp in layout[root_name]:
            d, sz = sha256_file(fp)
            manifest_files.append({"path": f"{root_name}/{rel}", "sha256": d, "size": sz})
    manifest = {
        "layoutVersion": 1,
        "fingerprint": fingerprint,
        "runtimeImageSha256": args.runtime_sha256,
        "profile": profile,
        "files": manifest_files,
    }

    out = Path(args.cache_archive_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.part")
    with tmp.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(mode="w", fileobj=gz, format=tarfile.GNU_FORMAT) as tf:
                mbytes = json.dumps(manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
                minfo = tar_entry_info("manifest.json")
                minfo.size = len(mbytes)
                tf.addfile(minfo, fileobj=io.BytesIO(mbytes))
                for root_name in ("cache", "triton", "nv"):
                    tf.addfile(tar_entry_info(root_name + "/", is_dir=True))
                    for rel, fp in layout[root_name]:
                        ti = tar_entry_info(f"{root_name}/{rel}")
                        ti.size = fp.stat().st_size
                        with fp.open("rb") as fsrc:
                            tf.addfile(ti, fileobj=fsrc)
    os.replace(tmp, out)
    digest, size = sha256_file(out)
    meta = {
        "target": args.target,
        "engine": args.engine,
        "name": out.name,
        "size": size,
        "sha256": digest,
        "fingerprint": fingerprint,
        "runtimeImageSha256": args.runtime_sha256,
        "layoutVersion": 1,
        "contextLength": args.context_length,
        "maxNumSeqs": args.max_num_seqs,
        "fileCount": len(manifest_files),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("runtime", help="Build, slim, export and audit FROM scratch runtime image")
    pr.add_argument("--base-image", required=True)
    pr.add_argument("--target", choices=("thor", "orin-jp7"), required=True)
    pr.add_argument("--image-tag", required=True)
    pr.add_argument("--work-dir", required=True)
    pr.add_argument("--archive-out", required=True)
    pr.add_argument("--audit-out", required=True)
    pr.add_argument("--vllm-overlay", default="")
    pr.add_argument("--inkling2-ext-dir", default="")
    pr.add_argument("--sitecustomize", default="")
    pr.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    pr.add_argument("--sglang-overlay", default="")
    pr.add_argument("--sglang-prebuilt-dir", default="")
    pr.add_argument("--sglang-dflash2-patch", default="")
    pr.add_argument("--prune-cubins", action="store_true")
    pr.add_argument("--no-jit", action="store_true")

    pc = sub.add_parser("cache", help="Package verified warm cache directories")
    pc.add_argument("--target", choices=("thor", "orin-jp7"), required=True)
    pc.add_argument("--engine", default="vllm")
    pc.add_argument("--cache-source", required=True, help="Directory containing cache/, triton/, nv/")
    pc.add_argument("--cache-archive-out", required=True)
    pc.add_argument("--runtime-sha256", required=True)
    pc.add_argument("--context-length", type=int, default=131072)
    pc.add_argument("--max-num-seqs", type=int, default=8)
    pc.add_argument("--kv-cache-dtype", default="auto")
    pc.add_argument("--speculative-method", default="dspark")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "runtime":
        build_runtime(args)
    else:
        package_cache(args)


if __name__ == "__main__":
    main()
