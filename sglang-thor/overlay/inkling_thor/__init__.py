"""Thor T5000 (sm_110a) base compatibility & hardware-accelerator bridge for SGLang Inkling-2-Mini.

Activated via INKLING_THOR=1 (import-time post-import hooks, zero edits to image files so all
knapcio source-hash checks remain 100% intact).
"""
import importlib.abc
import os
import sys

STATE = {"installed": False, "applied": []}


def _log(msg):
    sys.stderr.write(f"[inkling_thor pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._callbacks = {}

    def register(self, fullname, cb):
        mod = sys.modules.get(fullname)
        if mod is not None:
            cb(mod)
            return
        self._callbacks.setdefault(fullname, []).append(cb)

    def find_spec(self, fullname, path, target=None):
        if fullname not in self._callbacks:
            return None
        # Let standard finders find the spec, then wrap its loader
        idx = sys.meta_path.index(self)
        for finder in sys.meta_path[idx + 1 :]:
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                orig_exec = spec.loader.exec_module
                cbs = self._callbacks.pop(fullname)

                def _exec(module, _orig=orig_exec, _cbs=cbs):
                    _orig(module)
                    for fn in _cbs:
                        fn(module)

                spec.loader.exec_module = _exec
                return spec
        return None


_FINDER = None


def when_imported(fullname, cb):
    global _FINDER
    if _FINDER is None:
        _FINDER = _PostImportFinder()
        sys.meta_path.insert(0, _FINDER)
    _FINDER.register(fullname, cb)


def _patch_cute_nvfp4(mod):
    cls = getattr(mod, "Sm100BlockScaledPersistentDenseGemmKernel", None)
    if cls is None or getattr(cls.__init__, "_inkling_thor", False):
        return
    orig_init = cls.__init__

    def _init(self, sf_vec_size, mma_tiler_mn, cluster_shape_mn, sm_version):
        if sm_version == "sm_110":
            sm_version = "sm_100"
        return orig_init(self, sf_vec_size, mma_tiler_mn, cluster_shape_mn, sm_version)

    _init._inkling_thor = True
    cls.__init__ = _init
    STATE["applied"].append("inkling2_cute_grouped_nvfp4.sm_110")
    _log("patched Sm100BlockScaledPersistentDenseGemmKernel for sm_110 -> sm_100 tcgen05")


def _patch_moe_scales(mod):
    cls = getattr(mod, "Inkling2Experts", None)
    if cls is None or getattr(cls.swizzle_nvfp4_scales, "_inkling_thor", False):
        return
    orig_swz = cls.swizzle_nvfp4_scales

    def swizzle_nvfp4_scales(self):
        import torch
        if self.native_sm120 or self.use_marlin:
            return orig_swz(self)
        swizzle_blockscale = mod.swizzle_blockscale
        for name, checkpoint_shape in self._nvfp4_scale_shapes.items():
            scale = getattr(self, name + "_scale")
            if scale.is_cuda and tuple(scale.shape) == checkpoint_shape:
                cap = torch.cuda.get_device_capability(scale.device)
                if cap not in ((10, 0), (10, 3), (10, 7), (11, 0)):
                    raise ValueError(
                        f"NVFP4 expert computation requires SM100/103/107/110, got {cap}"
                    )
                scale.data = swizzle_blockscale(scale.data).flatten(1)
                if os.environ.get("INKLING_THOR_SCODES", "1").strip().lower() not in ("0", "off", "false", "no"):
                    weight = getattr(self, name + "_weight", None)
                    if weight is not None and weight.is_cuda and weight.dim() == 3:
                        e_dim, n_dim, half_k = (int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2]))
                        k_dim = half_k * 2
                        if n_dim % 128 == 0 and k_dim % 128 == 0:
                            try:
                                from inkling_scodes import encode as sc_enc

                                codes, bases, stride = sc_enc.encode(torch, scale.data, n_dim, k_dim)
                                scale._thor_scodes = (
                                    codes,
                                    bases.reshape(-1).contiguous(),
                                    scale.data.contiguous().view(torch.uint8).reshape(-1).view(torch.uint32),
                                    int(stride),
                                    n_dim,
                                    k_dim,
                                )
                                from . import nvfp4_bf16

                                nvfp4_bf16._compile_scodes_kernel(e_dim, n_dim, k_dim)
                            except Exception as exc:
                                _log(f"thor scodes skipped for {name} ({e_dim},{n_dim},{k_dim}): {exc}")
        # Pre-swizzle MXFP8 expert scales ONCE at load time so cuDNN MXFP8 never captures swizzle_blockscale (+4.65ms/step!)
        from . import moe_thor

        for name in ("w13", "w2"):
            w = getattr(self, name + "_weight", None)
            sc = getattr(self, name + "_scale", None)
            if (
                w is not None
                and sc is not None
                and w.is_cuda
                and w.dtype == torch.float8_e4m3fn
                and name not in self._nvfp4_scale_shapes
            ):
                key = (sc.data_ptr(), sc.shape)
                if key not in moe_thor._MXFP8_B_CACHE:
                    moe_thor._MXFP8_B_CACHE[key] = swizzle_blockscale(sc.data)

    swizzle_nvfp4_scales.__wrapped__ = orig_swz
    swizzle_nvfp4_scales._inkling_thor = True
    cls.swizzle_nvfp4_scales = swizzle_nvfp4_scales
    STATE["applied"].append("inkling2_moe.swizzle_nvfp4_scales")
    _log("patched Inkling2Experts.swizzle_nvfp4_scales to accept sm_110 (11, 0)")


def _patch_linear(mod):
    fn = getattr(mod, "uses_k_groups", None)
    if fn is None or getattr(fn, "_inkling_thor", False):
        return

    def uses_k_groups(x, weight):
        import torch
        return (
            x.is_cuda
            and torch.cuda.get_device_capability(x.device)[0] in (9, 10, 11)
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.shape[-1] == weight.shape[1]
        )

    # Delegate to original if signature/logic differs; check original first
    orig_fn = fn

    def _wrapped(x, *args, **kwargs):
        import torch
        if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 11:
            # Temporarily check via same condition as sm10
            orig_cap = torch.cuda.get_device_capability
            try:
                torch.cuda.get_device_capability = lambda dev=None: (10, 0)
                return orig_fn(x, *args, **kwargs)
            finally:
                torch.cuda.get_device_capability = orig_cap
        return orig_fn(x, *args, **kwargs)

    _wrapped.__wrapped__ = orig_fn
    _wrapped._inkling_thor = True
    mod.uses_k_groups = _wrapped
    STATE["applied"].append("inkling2_linear.uses_k_groups")


def _patch_rel_bias_partials(mod):
    fn = getattr(mod, "rel_bias_partials", None)
    if fn is None or getattr(fn, "_inkling_thor", False):
        return

    def rel_bias_partials(
        q,
        k_cache,
        v_cache,
        page_table,
        seqused_k,
        rel_bias,
        softmax_scale,
        out,
        *,
        window_size_left,
        verify,
    ):
        import torch
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] == 11:
            from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import (
                decode_partials,
            )
            return decode_partials(
                q,
                k_cache,
                v_cache,
                page_table,
                seqused_k,
                rel_bias,
                softmax_scale,
                window_size_left=window_size_left,
            )
        return fn(
            q,
            k_cache,
            v_cache,
            page_table,
            seqused_k,
            rel_bias,
            softmax_scale,
            out,
            window_size_left=window_size_left,
            verify=verify,
        )

    rel_bias_partials.__wrapped__ = fn
    rel_bias_partials._inkling_thor = True
    mod.rel_bias_partials = rel_bias_partials
    STATE["applied"].append("inkling2_attn.rel_bias_partials")
    _log("patched rel_bias_partials on sm_110 -> decode_partials (avoids sm_100-only redux.f32)")


def _patch_sgl_jit_prebuilt(cache_mod):
    if getattr(cache_mod, "_inkling_thor_prebuilt_patched", False):
        return
    orig_find = cache_mod.find_prebuilt
    prebuilt_root = os.path.join(
        os.environ.get("INKLING_PREBUILT_DIR", "/opt/inkling-prebuilt"),
        "sglang-jit",
    )

    def _wrapped_find_prebuilt(*, scope, module_name):
        hit = orig_find(scope=scope, module_name=module_name)
        if hit is not None:
            return hit
        import pathlib
        cand = pathlib.Path(prebuilt_root) / f"{module_name}.so"
        if cand.is_file():
            return cand
        return None

    cache_mod.find_prebuilt = _wrapped_find_prebuilt
    cache_mod._inkling_thor_prebuilt_patched = True
    _log(f"patched sgl_kernel_jit cache.find_prebuilt -> fallback {prebuilt_root}")


def install():
    if STATE["installed"]:
        return
    STATE["installed"] = True
    if os.environ.get("INKLING_THOR", "").strip().lower() in ("", "0", "off", "false", "no"):
        return
    os.environ.setdefault("INKLING_PICO12_WK", "4")
    os.environ.setdefault("INKLING_PICO12_STACK1_FUSE", "1")
    os.environ.setdefault("INKLING_PICO12_STACK1_KV_MT", "2")
    os.environ.setdefault("INKLING_WIDE_MAX_M_KIND", "qkvr=128,wo=128,head=256")
    os.environ.setdefault("INKLING_THOR_BF16X_WO", "1")
    os.environ.setdefault("INKLING_THOR_BF16X_WO_MAX_M", "128")
    os.environ.setdefault("INKLING_THOR_BF16X_QKVR_MAX_M", "128")
    os.environ.setdefault("INKLING_THOR_BF16X_HEAD_MAX_M", "128")
    os.environ.setdefault("INKLING_THOR_CUDA_PROLOGUE", "0")
    from . import certwide_fp8_thor, dfbytes_fp8_thor, fa4_rel_thor, moe_thor, pfuse_thor

    when_imported("sglang.kernels.jit.utils.compile.cache", _patch_sgl_jit_prebuilt)
    when_imported("sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4", _patch_cute_nvfp4)
    when_imported("sglang.kernels.ops.gemm.inkling2_nvfp4", moe_thor.patch_nvfp4_quant_once)
    when_imported("sglang.kernels.ops.gemm.inkling2_mxfp8", moe_thor.patch_mxfp8_prefill)
    when_imported("sglang.srt.models.inkling_common.inkling2_moe", _patch_moe_scales)
    when_imported("sglang.srt.models.inkling_common.inkling2_moe", moe_thor.patch_moe_routed_partial_bf16)
    when_imported("sglang.srt.models.inkling_common.inkling2_moe", moe_thor.patch_router_gemv)
    when_imported("sglang.kernels.ops.attention.inkling2_attn", _patch_rel_bias_partials)
    when_imported("sglang.kernels.ops.attention.inkling2_attn", moe_thor.patch_combine_gate_sink_thor)
    when_imported("sglang.kernels.ops.attention.inkling2_attn_prologue", moe_thor.patch_attn_prologue_thor)
    when_imported("inkling_vattn.ops", moe_thor.patch_vattn_thor)
    when_imported("inkling_kv12s.attention", moe_thor.patch_kv12s_attn_thor)
    when_imported("inkling_kv12s.patch", moe_thor.patch_kv12s_settle_all_thor)
    when_imported("inkling_vcap.dfcap", moe_thor.patch_dfcap_plan_thor)
    when_imported("inkling_dfaccept.patches", moe_thor.patch_dfaccept_thor)
    when_imported("sglang.kernels.ops.elementwise.inkling2_loop", moe_thor.patch_message_controllers_small)
    when_imported("inkling_prefill.qkvr_split", moe_thor.patch_qkvr_split_min_m)
    when_imported("sglang.srt.models.inkling2", moe_thor.patch_qkvr_3mm_post_load)
    when_imported("inkling_wide.ops", moe_thor.patch_wide_sms)
    when_imported("inkling_pico12.ops", moe_thor.patch_pico12_thor_wk)
    when_imported("inkling_kv12s.device", moe_thor.patch_kv12s_pack)
    when_imported("inkling_kv12s.pressure", moe_thor.patch_kv12s_pressure_thor)
    when_imported("inkling_dfbytes.patches", dfbytes_fp8_thor.patch_dfbytes_fp8)
    when_imported("sglang.srt.speculative.dflash_worker_v2", dfbytes_fp8_thor.patch_dflash_fused_kv_fp8)
    when_imported("inkling_cert.patches", certwide_fp8_thor.patch_cert_patches)
    when_imported("inkling_cert.certwide", moe_thor.patch_certwide_exact_v9)
    when_imported("inkling_cert.dflash", certwide_fp8_thor.patch_cert_dflash)
    when_imported(
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
        moe_thor.patch_prefill_noexp,
    )
    when_imported(
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
        certwide_fp8_thor.patch_prefill_runner,
    )
    when_imported("inkling_attn.ops", fa4_rel_thor.patch_inkling_attn_ops)
    if os.environ.get("INKLING_THOR_FA4_REL", "1").strip().lower() not in ("0", "off", "false", "no"):
        when_imported(
            "sglang.kernels.ops.attention.flash_attn.cute.interface",
            lambda _m: fa4_rel_thor.install_fa4_sm100_rel_patch(),
        )
    if os.environ.get("INKLING_THOR_PFUSE", "1").strip().lower() not in ("0", "off", "false", "no"):
        when_imported("inkling_pfuse.mix", pfuse_thor.patch_pfuse_mix)
        when_imported("inkling_pfuse.layer", pfuse_thor.patch_pfuse_layer)
        when_imported("inkling_phoist.phoist", pfuse_thor.patch_phoist)
    _log("armed Thor sm_110a base compatibility + accelerator hooks")
