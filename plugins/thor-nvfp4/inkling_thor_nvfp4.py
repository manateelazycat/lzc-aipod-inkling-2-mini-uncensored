"""Thor SM110a (T5000) online NVFP4 adapter plugin for Inkling-2-Mini SGLang runtime.

Reuses the published local/inkling-2-mini-uncensored-thor:0.2.0 runtime image and
the exact same 18.8 GiB model weights (zero duplicate image / zero duplicate weights).
At weight-load time (`Inkling2ForConditionalGeneration.post_load_weights`), quantizes
the remaining BF16 dense projections (`Inkling2Attention.qkvr`, `Inkling2Attention.wo_ud`)
and optionally `lm_head` (`unembed.weight`) into Blackwell SM110a tcgen05 NVFP4 via
FlashInfer (`flashinfer.fp4_quantize` + `flashinfer.mm_fp4(..., backend="cutlass")`).

Environment switches:
  INKLING_THOR_PRECISION=nvfp4          Enables this plugin (via sitecustomize.py).
  INKLING_THOR_NVFP4_DENSE=1            Quantize qkvr & wo_ud dense linears (default: 1).
  INKLING_THOR_NVFP4_WO=1               Include wo_ud in dense NVFP4 (default: 1).
  INKLING_THOR_NVFP4_WO_MAX_M=2048      Above this M (large prefill), fall back to BF16 wo_ud if kept (default: 0 = always NVFP4).
  INKLING_THOR_NVFP4_LMHEAD=1           Quantize target LM head to NVFP4 (default: 1).
  INKLING_THOR_NVFP4_LMHEAD_DTYPE=fp16  mm_fp4 output dtype for lm_head: fp16 (10-bit mantissa) or bf16 (default: fp16).
  INKLING_THOR_NVFP4_SPLIT_MIN_M=96     Stacked qkvr split threshold (M <= split-1 uses 1 stacked NVFP4 GEMM; >= split uses 3-MM split).
  INKLING_THOR_NVFP4_FREE_BF16=1        Release replaced qkvr/wo_ud BF16 storage after packing (default: 1; lm_head kept for dfbytes hot8).
"""
import copy
import functools
import importlib
import importlib.abc
import os
import sys
import time

STATE = {
    "installed": False,
    "patched": [],
    "heads": {},
    "stats": {"qkvr": 0, "wo_ud": 0, "lm_head": 0, "nvfp4_bytes": 0, "freed_bf16_bytes": 0},
}

UNQUANT = "sglang.srt.layers.quantization.unquant"
ATTN = "sglang.srt.models.inkling_common.inkling2_attn"
MODEL = "sglang.srt.models.inkling2"


def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "none", "false", "no")


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _log(msg: str) -> None:
    sys.stderr.write(f"[inkling_thor_nvfp4 pid={os.getpid()}] {msg}\n")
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
        idx = sys.meta_path.index(self)
        for finder in sys.meta_path[idx + 1 :]:
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                orig_exec = spec.loader.exec_module
                def _exec(module, _orig=orig_exec, _fn=fullname):
                    _orig(module)
                    for fn in self._callbacks.pop(_fn, ()):
                        fn(module)

                spec.loader.exec_module = _exec
                return spec
        return None


_FINDER = None


def _when_imported(fullname, cb):
    global _FINDER
    # Prefer inkling_thor's already-active hook finder if available so we never stack duplicate finders
    it = sys.modules.get("inkling_thor")
    if it is not None and hasattr(it, "when_imported"):
        it.when_imported(fullname, cb)
        return
    if _FINDER is None:
        _FINDER = _PostImportFinder()
        sys.meta_path.insert(0, _FINDER)
    _FINDER.register(fullname, cb)


class NVFP4Pack:
    """Swizzled Blackwell SM110a NVFP4 weight pack ready for flashinfer.mm_fp4(backend='cutlass').

    Uses a static activation global scale `x_gs` (default 8.0 -> unclipped block amax up to 336.0,
    normal precision down to 0.012, subnormal down to 0.0015). This simultaneously:
      1. Makes live rows 100% immune to garbage/outlier values in dead verify-cap rows.
      2. Precomputes `alpha = 1 / (x_gs * w_gs)` once at weight load, eliminating 4 glue kernels
         (abs, amax, div/clamp, alpha) per linear call (~384 kernel launches/step saved!).
    """

    __slots__ = ("n", "n_pad", "k", "wq_t", "ws_t", "w_gs", "x_gs", "alpha", "nbytes")

    def __init__(self, w_bf16, x_gs_val: float = 8.0):
        import flashinfer
        import torch

        if w_bf16.dim() != 2 or not w_bf16.is_cuda:
            raise ValueError(f"NVFP4Pack requires 2D CUDA weight, got {tuple(w_bf16.shape)} on {w_bf16.device}")
        n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        if k % 16 != 0:
            raise ValueError(f"NVFP4Pack requires K % 16 == 0, got K={k}")
        n_pad = ((n + 127) // 128) * 128
        if n_pad != n:
            w_pad = torch.zeros((n_pad, k), dtype=torch.bfloat16, device=w_bf16.device)
            w_pad[:n].copy_(w_bf16)
        else:
            w_pad = w_bf16.contiguous()
        w_gs = (2688.0 / w_pad.abs().amax().float().clamp(min=1e-6)).reshape(1)
        wq, ws = flashinfer.fp4_quantize(w_pad, w_gs, sf_vec_size=16, is_sf_swizzled_layout=True)
        x_gs = torch.tensor([float(x_gs_val)], dtype=torch.float32, device=w_bf16.device)
        alpha = (1.0 / (x_gs * w_gs)).reshape(1)
        self.n = n
        self.n_pad = n_pad
        self.k = k
        self.wq_t = wq.t()
        self.ws_t = ws.t()
        self.w_gs = w_gs
        self.x_gs = x_gs
        self.alpha = alpha
        self.nbytes = int(wq.numel() * wq.element_size() + ws.numel() * ws.element_size())


_CUDNN_MAX_M = 0


def _mm_backend(m: int) -> str:
    return "cudnn" if (_CUDNN_MAX_M > 0 and m <= _CUDNN_MAX_M) else "cutlass"


def _nvfp4_mm(x2, pack: NVFP4Pack, out_dtype):
    """CUDA-graph-safe NVFP4 matmul: x2 [M, K] BF16 -> [M, pack.n] in out_dtype (2 kernels total!)."""
    import flashinfer
    import torch

    m = int(x2.shape[0])
    if m == 0:
        return torch.empty((0, pack.n), dtype=out_dtype, device=x2.device)
    xc = x2 if x2.is_contiguous() else x2.contiguous()
    xq, xs = flashinfer.fp4_quantize(xc, pack.x_gs, sf_vec_size=16, is_sf_swizzled_layout=True)
    y_pad = flashinfer.mm_fp4(xq, pack.wq_t, xs, pack.ws_t, pack.alpha, out_dtype, backend=_mm_backend(m))
    if pack.n_pad != pack.n:
        return y_pad[:, : pack.n]
    return y_pad


def _nvfp4_mm_into(x2, pack: NVFP4Pack, out):
    """CUDA-graph-safe NVFP4 matmul writing into pre-allocated BF16 output [M, pack.n]."""
    import flashinfer
    import torch

    m = int(x2.shape[0])
    if m == 0:
        return out
    xc = x2 if x2.is_contiguous() else x2.contiguous()
    xq, xs = flashinfer.fp4_quantize(xc, pack.x_gs, sf_vec_size=16, is_sf_swizzled_layout=True)
    be = _mm_backend(m)
    if pack.n_pad == pack.n and out.is_contiguous() and out.dtype == torch.bfloat16:
        flashinfer.mm_fp4(xq, pack.wq_t, xs, pack.ws_t, pack.alpha, torch.bfloat16, out=out, backend=be)
        return out
    y_pad = flashinfer.mm_fp4(xq, pack.wq_t, xs, pack.ws_t, pack.alpha, torch.bfloat16, backend=be)
    out.copy_(y_pad[:, : pack.n])
    return out


_METHOD_CLASSES = {}


def _method_class(base):
    if getattr(base, "_thor_nvfp4_class", False):
        return base
    sub = _METHOD_CLASSES.get(base)
    if sub is not None:
        return sub
    base_apply = base.apply
    base_apply_into = getattr(base, "apply_into", None)

    def apply(self, layer, x, bias=None):
        pack = layer.__dict__.get("_thor_nvfp4")
        if pack is not None and bias is None and x.is_cuda and x.dtype == torch.bfloat16:
            max_m = layer.__dict__.get("_thor_nvfp4_max_m", 0)
            lead = x.shape[:-1]
            m = x.numel() // pack.k if pack.k > 0 else 0
            if max_m <= 0 or m <= max_m:
                y = _nvfp4_mm(x.reshape(-1, pack.k), pack, torch.bfloat16)
                return y.reshape(*lead, pack.n)
        return base_apply(self, layer, x, bias)

    import torch

    ns = {"apply": apply, "_thor_nvfp4_class": True, "__module__": __name__}
    if base_apply_into is not None:

        def apply_into(self, layer, x, output, bias=None):
            pack = layer.__dict__.get("_thor_nvfp4")
            if (
                pack is not None
                and bias is None
                and x.is_cuda
                and x.dim() == 2
                and x.dtype == torch.bfloat16
                and output.is_cuda
                and output.dtype == torch.bfloat16
                and tuple(output.shape) == (x.shape[0], pack.n)
            ):
                max_m = layer.__dict__.get("_thor_nvfp4_max_m", 0)
                if max_m <= 0 or x.shape[0] <= max_m:
                    return _nvfp4_mm_into(x, pack, output)
            return base_apply_into(self, layer, x, output, bias=bias)

        ns["apply_into"] = apply_into

    sub = type("ThorNVFP4" + base.__name__, (base,), ns)
    _METHOD_CLASSES[base] = sub
    return sub


def _free_bf16_param(layer):
    """Replace BF16 weight storage with a 2-byte expanded view preserving shape/dtype/device."""
    import torch

    w = getattr(layer, "weight", None)
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.numel() <= 1:
        return 0
    freed = int(w.numel() * w.element_size())
    stub = torch.zeros((1,), dtype=w.dtype, device=w.device).expand(tuple(w.shape))
    layer.weight = torch.nn.Parameter(stub, requires_grad=False)
    return freed


def _pack_dense_layer(layer, max_m: int = 0, free_bf16: bool = True, x_gs_val: float = 8.0):
    import torch

    w = getattr(layer, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda:
        return None, 0
    if getattr(layer, "bias", None) is not None:
        return None, 0
    pack = NVFP4Pack(w, x_gs_val=x_gs_val)
    layer.__dict__["_thor_nvfp4"] = pack
    layer.__dict__["_thor_nvfp4_max_m"] = int(max_m)
    method = getattr(layer, "quant_method", None)
    if method is not None and not getattr(type(method), "_thor_nvfp4_class", False):
        new_m = copy.copy(method)
        new_m.__class__ = _method_class(type(method))
        for attr in ("apply", "apply_into"):
            new_m.__dict__.pop(attr, None)
        layer.quant_method = new_m
    freed = 0
    if free_bf16 and max_m <= 0:
        freed = _free_bf16_param(layer)
    return pack, freed


class _StackedQKVRPlan:
    """3-MM NVFP4 split plan for large-M prefill stacked _project_sources calls."""

    __slots__ = ("n_total", "nq", "nk", "nv", "n_qrest", "rest_sizes", "pack_qrest", "pack_k", "pack_v", "nbytes")

    def __init__(self, w_bf16, split_sizes, x_gs_val: float = 8.0):
        import torch

        # split_sizes: [q_dim, k_dim, v_dim, r_dim, gate_dim, sinks_dim, ...]
        q_dim, k_dim, v_dim = int(split_sizes[0]), int(split_sizes[1]), int(split_sizes[2])
        q0, q1 = 0, q_dim
        k0, k1 = q1, q1 + k_dim
        v0, v1 = k1, k1 + v_dim
        rest_sizes = [int(s) for s in split_sizes[3:6]]
        r0 = v1
        r1 = r0 + sum(rest_sizes)
        w_qrest = torch.cat([w_bf16[q0:q1], w_bf16[r0:r1]], dim=0).contiguous()
        self.n_total = int(w_bf16.shape[0])
        self.nq = q_dim
        self.nk = k_dim
        self.nv = v_dim
        self.n_qrest = q_dim + (r1 - r0)
        self.rest_sizes = tuple(rest_sizes)
        self.pack_qrest = NVFP4Pack(w_qrest, x_gs_val=x_gs_val)
        self.pack_k = NVFP4Pack(w_bf16[k0:k1].contiguous(), x_gs_val=x_gs_val)
        self.pack_v = NVFP4Pack(w_bf16[v0:v1].contiguous(), x_gs_val=x_gs_val)
        self.nbytes = self.pack_qrest.nbytes + self.pack_k.nbytes + self.pack_v.nbytes


def _patch_vcap_nvfp4(mod):
    """Recalibrate df-SLDF-thor verify-cap theta thresholds for the faster NVFP4 target."""
    scale = _float_env("INKLING_THOR_NVFP4_VCAP_SCALE", 1.0)
    if scale == 1.0 or scale <= 0.0:
        return
    orig = getattr(mod, "load_df_policy", None)
    if orig is None or getattr(orig, "_thor_nvfp4", False):
        return

    @functools.wraps(orig)
    def load_df_policy(path: str):
        pol = orig(path)
        new_theta = tuple((b, v * scale) for b, v in pol.theta)
        new_theta_x = tuple((b, m, c, t * scale) for b, m, c, t in pol.theta_x)
        new_pol = mod.DfPolicy(
            bands=pol.bands,
            features=pol.features,
            band_calib=pol.band_calib,
            edges=pol.edges,
            calib=pol.calib,
            theta=new_theta,
            rowcost=pol.rowcost,
            bsmax=pol.bsmax,
            gamma=pol.gamma,
            theta_x=new_theta_x,
            ctx_edges=pol.ctx_edges,
        )
        _log(f"recalibrated vcap DfPolicy theta scale={scale:.2f} for NVFP4 target")
        return new_pol

    load_df_policy._thor_nvfp4 = True
    mod.load_df_policy = load_df_policy
    STATE["patched"].append("inkling_vcap.dfcap.load_df_policy")


def _patch_dfbytes_fast_nvfp4(mod):
    """Eliminate dynamic abs/amax/div glue kernels inside dfbytes_fp8_thor._nvfp4_linear on Thor NVFP4."""
    if not _on("INKLING_THOR_NVFP4_DRAFT_FAST", "1"):
        return
    if getattr(mod, "_thor_nvfp4_draft_fast", False):
        return
    mod._thor_nvfp4_draft_fast = True
    draft_xgs = _float_env("INKLING_THOR_NVFP4_XGS_DRAFT", 32.0)
    _cache = {}

    def _fast_nvfp4_linear(x2, nv4_pack):
        import flashinfer
        import torch

        wq_t, ws_t, w_gs = nv4_pack
        key = w_gs.data_ptr()
        pair = _cache.get(key)
        if pair is None:
            x_gs = torch.tensor([draft_xgs], dtype=torch.float32, device=w_gs.device)
            alpha = (1.0 / (x_gs * w_gs)).reshape(1)
            pair = (x_gs, alpha)
            _cache[key] = pair
        x_gs, alpha = pair
        xq, xs = flashinfer.fp4_quantize(x2, x_gs, sf_vec_size=16, is_sf_swizzled_layout=True)
        return flashinfer.mm_fp4(xq, wq_t, xs, ws_t, alpha, torch.bfloat16, backend=_mm_backend(int(x2.shape[0])))

    mod._nvfp4_linear = _fast_nvfp4_linear
    STATE["patched"].append("dfbytes_fp8_thor._nvfp4_linear")
    _log(f"patched dfbytes_fp8_thor._nvfp4_linear -> static x_gs={draft_xgs} (zero amax glue kernels)")


def _patch_attn(mod):
    if not _on("INKLING_THOR_NVFP4_DENSE", "1"):
        return
    cls = getattr(mod, "Inkling2Attention", None)
    if cls is None or getattr(cls._project_sources, "_thor_nvfp4", False):
        return
    inner = cls._project_sources
    split_min_m = _int_env("INKLING_THOR_NVFP4_SPLIT_MIN_M", 256)

    @functools.wraps(inner)
    def _project_sources(self, sources):
        import torch

        plan = self.__dict__.get("_thor_nvfp4_split")
        if plan is not None:
            q_in, k_in, v_in = sources.q, sources.k, sources.v
            if (
                len({id(q_in), id(k_in), id(v_in)}) == 3
                and q_in.is_cuda
                and q_in.dim() == 2
                and q_in.shape[0] >= split_min_m
                and q_in.dtype == torch.bfloat16
            ):
                m = int(q_in.shape[0])
                y_qr_pad = _nvfp4_mm(q_in, plan.pack_qrest, torch.bfloat16)
                y_k = _nvfp4_mm(k_in, plan.pack_k, torch.bfloat16)
                y_v = _nvfp4_mm(v_in, plan.pack_v, torch.bfloat16)
                # Max decode/verify batch is 48 * 8 = 384; M > 384 is 100% prefill and never hits
                # _decode_prologue's shared-stride assertion -> zero-copy saves ~7.9 GB/8K chunk!
                if m > 384:
                    q = y_qr_pad[:, : plan.nq]
                    r, gate, sinks = y_qr_pad[:, plan.nq : plan.n_qrest].split(plan.rest_sizes, dim=-1)
                    return q, y_k, y_v, r, gate, sinks
                out = torch.empty((m, plan.n_total), dtype=torch.bfloat16, device=q_in.device)
                out[:, : plan.n_qrest].copy_(y_qr_pad)
                out[:, plan.n_qrest : plan.n_qrest + plan.nk].copy_(y_k)
                out[:, plan.n_qrest + plan.nk : plan.n_qrest + plan.nk + plan.nv].copy_(y_v)
                q = out[:, : plan.nq]
                r, gate, sinks = out[:, plan.nq : plan.n_qrest].split(plan.rest_sizes, dim=-1)
                k = out[:, plan.n_qrest : plan.n_qrest + plan.nk]
                v = out[:, plan.n_qrest + plan.nk : plan.n_qrest + plan.nk + plan.nv]
                return q, k, v, r, gate, sinks
        return inner(self, sources)

    _project_sources._thor_nvfp4 = True
    cls._project_sources = _project_sources
    STATE["patched"].append("Inkling2Attention._project_sources")
    _log(f"patched Inkling2Attention._project_sources (3-MM NVFP4 split at M >= {split_min_m})")


_TRITON_EPILOGUE_FN = None


def _get_triton_lmhead_epilogue():
    global _TRITON_EPILOGUE_FN
    if _TRITON_EPILOGUE_FN is not None:
        return _TRITON_EPILOGUE_FN
    import triton
    import triton.language as tl

    @triton.jit
    def _half_softcap_mask_to_f32_kernel(
        src_ptr,
        dst_ptr,
        src_stride,
        dst_stride,
        n_cols: tl.constexpr,
        v_real: tl.constexpr,
        inv_cap: tl.constexpr,
        cap: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(src_ptr + row * src_stride + offs, mask=mask, other=0.0).to(tl.float32)
        if cap > 0.0:
            # Fast tanh(x / cap) * cap via libdevice.tanh
            y = tl.extra.cuda.libdevice.tanh(x * inv_cap) * cap
        else:
            y = x
        y = tl.where(offs < v_real, y, float("-inf"))
        tl.store(dst_ptr + row * dst_stride + offs, y, mask=mask)

    _TRITON_EPILOGUE_FN = _half_softcap_mask_to_f32_kernel
    return _TRITON_EPILOGUE_FN


def _fused_half_softcap_mask_to_f32(y_half, out, v_real: int, cap: float):
    """Single-pass Triton FP16/BF16 -> FP32 + softcap + vocab mask (-inf)."""
    import torch

    m = int(y_half.shape[0])
    n_cols = int(out.shape[1])
    if m == 0:
        return out
    kernel = _get_triton_lmhead_epilogue()
    BLOCK = 1024
    grid = (m, (n_cols + BLOCK - 1) // BLOCK)
    cap_f = float(cap) if cap else 0.0
    inv_cap = (1.0 / cap_f) if cap_f > 0.0 else 0.0
    kernel[grid](
        y_half,
        out,
        y_half.stride(0),
        out.stride(0),
        n_cols=n_cols,
        v_real=int(v_real),
        inv_cap=inv_cap,
        cap=cap_f,
        BLOCK=BLOCK,
        num_warps=8,
    )
    return out


def _patch_unquant(mod):
    if not _on("INKLING_THOR_NVFP4_LMHEAD", "1"):
        return
    if getattr(mod.sm12x_fp32_lm_head, "_thor_nvfp4", False):
        return
    orig_fn = mod.sm12x_fp32_lm_head
    orig_applies = mod.sm12x_fp32_lm_head_applies
    out_dt_name = os.environ.get("INKLING_THOR_NVFP4_LMHEAD_DTYPE", "fp16").strip().lower()

    def _pack_for(x, weight, out):
        import torch

        if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or not x.is_cuda or x.dtype != torch.bfloat16:
            return None
        pack = STATE["heads"].get(weight.data_ptr())
        if pack is None or tuple(weight.shape) != (pack.n, pack.k):
            return None
        if out is not None and (not out.is_cuda or out.dtype != torch.float32):
            return None
        return pack

    def sm12x_fp32_lm_head_applies(x, weight, out):
        if _pack_for(x, weight, out) is not None:
            return True
        return orig_applies(x, weight, out)

    def sm12x_fp32_lm_head(x, weight, out):
        import torch

        pack = _pack_for(x, weight, out)
        if pack is None:
            return orig_fn(x, weight, out)
        lead = x.shape[:-1]
        x2 = x.reshape(-1, pack.k)
        mm_dt = torch.bfloat16 if out_dt_name == "bf16" else torch.float16
        y_half = _nvfp4_mm(x2, pack, mm_dt)
        if out is not None:
            out.reshape(-1, pack.n).copy_(y_half)
            return out.view(*lead, pack.n)
        return y_half.to(torch.float32).view(*lead, pack.n)

    sm12x_fp32_lm_head.__wrapped__ = orig_fn
    sm12x_fp32_lm_head_applies.__wrapped__ = orig_applies
    sm12x_fp32_lm_head._thor_nvfp4 = True
    sm12x_fp32_lm_head_applies._thor_nvfp4 = True
    mod.sm12x_fp32_lm_head = sm12x_fp32_lm_head
    mod.sm12x_fp32_lm_head_applies = sm12x_fp32_lm_head_applies
    STATE["patched"].append("unquant.sm12x_fp32_lm_head")
    _log(f"patched unquant.sm12x_fp32_lm_head -> SM110a NVFP4 (mm_dtype={out_dt_name})")


def _patch_logits_processor(mod):
    """Fuse NVFP4 lm_head FP16/BF16 -> FP32 + softcap + vocab mask (-inf) into ONE Triton pass."""
    if not _on("INKLING_THOR_NVFP4_LMHEAD", "1") or not _on("INKLING_THOR_NVFP4_FUSED_EPILOGUE", "1"):
        return
    cls = getattr(mod, "Inkling2LogitsProcessor", None)
    if cls is None or getattr(cls._compute_lm_head, "_thor_nvfp4_fused", False):
        return
    orig_compute = cls._compute_lm_head
    orig_get_logits = cls._get_logits
    out_dt_name = os.environ.get("INKLING_THOR_NVFP4_LMHEAD_DTYPE", "fp16").strip().lower()

    @functools.wraps(orig_compute)
    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        import torch

        w = getattr(lm_head, "weight", None)
        pack = STATE["heads"].get(w.data_ptr()) if isinstance(w, torch.Tensor) else None
        if (
            pack is not None
            and embedding_bias is None
            and self.use_fp32_lm_head
            and not self.do_tensor_parallel_all_gather
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        ):
            lead = hidden_states.shape[:-1]
            x2 = hidden_states.reshape(-1, pack.k)
            m = int(x2.shape[0])
            mm_dt = torch.bfloat16 if out_dt_name == "bf16" else torch.float16
            y_half = _nvfp4_mm(x2, pack, mm_dt)
            if out is None or out.dtype != torch.float32 or tuple(out.shape) != (m, pack.n):
                out_f32 = torch.empty((m, pack.n), dtype=torch.float32, device=x2.device)
            else:
                out_f32 = out
            cap = float(self.shard_softcap) if self.shard_softcap else 0.0
            v_real = int(getattr(self.config, "vocab_size", pack.n))
            _fused_half_softcap_mask_to_f32(y_half, out_f32, v_real, cap)
            STATE["last_masked_ptr"] = out_f32.data_ptr()
            return out_f32.view(*lead, pack.n)
        return orig_compute(self, hidden_states, lm_head, embedding_bias, out=out)

    @functools.wraps(orig_get_logits)
    def _get_logits(self, hidden_states, lm_head, logits_metadata, embedding_bias=None, use_logits_buffer=True):
        STATE["last_masked_ptr"] = 0
        logits = super(cls, self)._get_logits(
            hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer
        )
        if logits.data_ptr() != STATE.get("last_masked_ptr", 0):
            logits[..., self.config.vocab_size :] = float("-inf")
        return logits

    _compute_lm_head._thor_nvfp4_fused = True
    cls._compute_lm_head = _compute_lm_head
    cls._get_logits = _get_logits
    STATE["patched"].append("Inkling2LogitsProcessor.fused_epilogue")
    _log(f"patched Inkling2LogitsProcessor -> 1-pass Triton fused FP16/BF16->FP32+softcap+mask (mm_dtype={out_dt_name})")


def _convert_mxfp8_experts_to_nvfp4(model):
    """Convert tail MXFP8 Inkling2Experts layers (layers 20..23) to native SM110a NVFP4 in-place
    BEFORE orig post_load_weights() runs swizzle_nvfp4_scales()."""
    import flashinfer
    import torch

    moe_mod = sys.modules.get("sglang.srt.models.inkling_common.inkling2_moe")
    if moe_mod is None:
        moe_mod = importlib.import_module("sglang.srt.models.inkling_common.inkling2_moe")
    experts_cls = getattr(moe_mod, "Inkling2Experts", None)
    if experts_cls is None:
        return 0, 0

    converted = 0
    freed_bytes = 0
    for module in model.modules():
        if not isinstance(module, experts_cls):
            continue
        w13 = getattr(module, "w13_weight", None)
        w2 = getattr(module, "w2_weight", None)
        if (
            not isinstance(w13, torch.Tensor)
            or not isinstance(w2, torch.Tensor)
            or w13.dtype != torch.float8_e4m3fn
            or w2.dtype != torch.float8_e4m3fn
            or not w13.is_cuda
        ):
            continue
        dev = w13.device
        denom = torch.tensor([2688.0], dtype=torch.float32, device=dev)
        for name in ("w13", "w2"):
            w_fp8 = getattr(module, name + "_weight")
            s_u8 = getattr(module, name + "_scale")
            e_dim, n_dim, k_dim = int(w_fp8.shape[0]), int(w_fp8.shape[1]), int(w_fp8.shape[2])
            old_bytes = int(w_fp8.numel() * w_fp8.element_size() + s_u8.numel() * s_u8.element_size())
            wq = torch.empty((e_dim, n_dim, k_dim // 2), dtype=torch.uint8, device=dev)
            ws = torch.empty((e_dim, n_dim, k_dim // 16), dtype=torch.float8_e4m3fn, device=dev)
            w_amax = torch.empty((e_dim,), dtype=torch.float32, device=dev)
            # Batch UE8M0 dequantization in chunks of 16 experts (fast & low peak scratch)
            chunk = 16
            for e0 in range(0, e_dim, chunk):
                e1 = min(e0 + chunk, e_dim)
                sc = torch.exp2(s_u8[e0:e1].to(torch.float32) - 127.0)
                w_blk = (
                    w_fp8[e0:e1].to(torch.float32).view(e1 - e0, n_dim, k_dim // 32, 32) * sc.unsqueeze(-1)
                ).reshape(e1 - e0, n_dim, k_dim).to(torch.bfloat16)
                amaxes = w_blk.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
                w_amax[e0:e1] = amaxes
                for i in range(e1 - e0):
                    gs = (2688.0 / amaxes[i]).reshape(1)
                    qe, se = flashinfer.fp4_quantize(w_blk[i], gs, sf_vec_size=16, is_sf_swizzled_layout=False)
                    wq[e0 + i].copy_(qe)
                    ws[e0 + i].copy_(se.view(torch.float8_e4m3fn))
            new_bytes = int(wq.numel() * wq.element_size() + ws.numel() * ws.element_size())
            freed_bytes += max(0, old_bytes - new_bytes)
            module.register_parameter(name + "_weight", torch.nn.Parameter(wq, requires_grad=False))
            module.register_parameter(name + "_scale", torch.nn.Parameter(ws, requires_grad=False))
            module.register_parameter(name + "_amax", torch.nn.Parameter(w_amax, requires_grad=False))
            module.register_parameter(
                name + "_outer_scale_denominator", torch.nn.Parameter(denom.clone(), requires_grad=False)
            )
            module._nvfp4_scale_shapes[name] = (e_dim, n_dim, k_dim // 16)
            del w_fp8, s_u8
        module._routed_kernels = torch.uint8
        converted += 1
    if converted > 0:
        torch.cuda.empty_cache()
    return converted, freed_bytes


def _patch_model(mod):
    cls = getattr(mod, "Inkling2ForConditionalGeneration", None)
    orig = getattr(cls, "post_load_weights", None) if cls is not None else None
    if orig is None or getattr(orig, "_thor_nvfp4", False):
        return

    use_dense = _on("INKLING_THOR_NVFP4_DENSE", "1")
    use_wo = _on("INKLING_THOR_NVFP4_WO", "1")
    wo_max_m = _int_env("INKLING_THOR_NVFP4_WO_MAX_M", 0)
    use_lmhead = _on("INKLING_THOR_NVFP4_LMHEAD", "1")
    use_moe = _on("INKLING_THOR_NVFP4_MOE", "1")
    free_bf16 = _on("INKLING_THOR_NVFP4_FREE_BF16", "1")
    split_min_m = _int_env("INKLING_THOR_NVFP4_SPLIT_MIN_M", 256)
    xgs_qkvr = _float_env("INKLING_THOR_NVFP4_XGS_QKVR", 32.0)
    xgs_wo = _float_env("INKLING_THOR_NVFP4_XGS_WO", 64.0)
    xgs_head = _float_env("INKLING_THOR_NVFP4_XGS_HEAD", 32.0)

    @functools.wraps(orig)
    def post_load_weights(self, *args, **kwargs):
        import torch

        t0 = time.perf_counter()
        n_moe = 0
        moe_freed = 0
        if use_moe:
            n_moe, moe_freed = _convert_mxfp8_experts_to_nvfp4(self)

        out = orig(self, *args, **kwargs)
        n_qkvr = 0
        n_wo = 0
        n_head = 0
        nv_bytes = 0
        freed_bytes = moe_freed

        if use_dense:
            attn_mod = sys.modules.get(ATTN) or importlib.import_module(ATTN)
            attn_cls = getattr(attn_mod, "Inkling2Attention", None)
            if attn_cls is not None:
                for module in self.modules():
                    if not isinstance(module, attn_cls):
                        continue
                    qkvr = getattr(module, "qkvr", None)
                    if qkvr is not None and isinstance(getattr(qkvr, "weight", None), torch.Tensor):
                        # Build 3-MM split plan BEFORE freeing BF16 qkvr.weight
                        if split_min_m > 0 and hasattr(module, "split_sizes") and len(module.split_sizes) >= 6:
                            sp = _StackedQKVRPlan(qkvr.weight, module.split_sizes, x_gs_val=xgs_qkvr)
                            module.__dict__["_thor_nvfp4_split"] = sp
                            nv_bytes += sp.nbytes
                        pk, fr = _pack_dense_layer(qkvr, max_m=0, free_bf16=free_bf16, x_gs_val=xgs_qkvr)
                        if pk is not None:
                            n_qkvr += 1
                            nv_bytes += pk.nbytes
                            freed_bytes += fr
                    if use_wo:
                        wo = getattr(module, "wo_ud", None)
                        if wo is not None and isinstance(getattr(wo, "weight", None), torch.Tensor):
                            pk, fr = _pack_dense_layer(wo, max_m=wo_max_m, free_bf16=free_bf16, x_gs_val=xgs_wo)
                            if pk is not None:
                                n_wo += 1
                                nv_bytes += pk.nbytes
                                freed_bytes += fr

        if use_lmhead:
            llm = getattr(self, "llm", None)
            lm_head = getattr(llm, "lm_head", None) if llm is not None else getattr(self, "lm_head", None)
            w = getattr(lm_head, "weight", None) if lm_head is not None else None
            if isinstance(w, torch.Tensor) and w.dim() == 2 and w.dtype == torch.bfloat16 and w.is_cuda:
                pk = NVFP4Pack(w, x_gs_val=xgs_head)
                # Keep lm_head.weight untouched so inkling_dfbytes hot8 plane keeps exact data_ptr.
                STATE["heads"][w.data_ptr()] = pk
                n_head = 1
                nv_bytes += pk.nbytes

        if freed_bytes > 0:
            torch.cuda.empty_cache()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        STATE["stats"].update(
            qkvr=n_qkvr,
            wo_ud=n_wo,
            lm_head=n_head,
            moe_mxfp8_to_nvfp4=n_moe,
            nvfp4_bytes=nv_bytes,
            freed_bf16_bytes=freed_bytes,
        )
        _log(
            f"armed NVFP4 weights in {dt_ms:.0f} ms: qkvr={n_qkvr}, wo_ud={n_wo} (max_m={wo_max_m}), "
            f"lm_head={n_head}, moe_tail={n_moe}, nvfp4={nv_bytes / 1048576:.1f} MiB, freed={freed_bytes / 1048576:.1f} MiB"
        )
        return out

    post_load_weights._thor_nvfp4 = True
    cls.post_load_weights = post_load_weights
    STATE["patched"].append("Inkling2ForConditionalGeneration.post_load_weights")
    _log("patched Inkling2ForConditionalGeneration.post_load_weights -> online SM110a NVFP4")


def install():
    global _CUDNN_MAX_M
    if STATE["installed"]:
        return
    STATE["installed"] = True
    _CUDNN_MAX_M = _int_env("INKLING_THOR_NVFP4_CUDNN_MAX_M", 0)
    # Ensure conflicting BF16 dense/cert levers stay off when NVFP4 precision is selected.
    os.environ["INKLING_THOR_QKVR_FUSE_QREST"] = "0"
    os.environ["INKLING_THOR_QKVR_SPLIT_M64"] = "0"
    _when_imported(UNQUANT, _patch_unquant)
    _when_imported(ATTN, _patch_attn)
    _when_imported(MODEL, _patch_logits_processor)
    _when_imported(MODEL, _patch_model)
    _when_imported("inkling_thor.dfbytes_fp8_thor", _patch_dfbytes_fast_nvfp4)
    _when_imported("inkling_vcap.dfcap", _patch_vcap_nvfp4)
    _log(
        f"installed Thor SM110a NVFP4 plugin (dense={int(_on('INKLING_THOR_NVFP4_DENSE', '1'))}, "
        f"wo={int(_on('INKLING_THOR_NVFP4_WO', '1'))}, lmhead={int(_on('INKLING_THOR_NVFP4_LMHEAD', '1'))})"
    )
