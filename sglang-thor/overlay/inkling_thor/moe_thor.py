"""Thor sm_110a MoE & dense accelerator hooks:
1. quant_once for sglang.kernels.ops.gemm.inkling2_nvfp4.routed_expert_matmul (T >= 256, bit-identical)
2. partial_bf16 for Inkling2Experts._forward_routed (bit-identical, eliminates FP32->BF16 round-trip)
3. inkling_wide.ops.SET.sms = 20 (matches Thor's 20 SMs instead of GB10's 48 SMs)
"""
import contextvars
import os
import sys

_OUT_DTYPE = contextvars.ContextVar("inkling_thor_partial_dtype", default=None)
_PARTIAL_KERNEL = None
_PREFILL_NOEXP = {"in_capture": False, "non_padded": None, "max_size": 256}


def _log(msg):
    sys.stderr.write(f"[inkling_thor.moe pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def patch_nvfp4_quant_once(mod):
    """Hook sglang.kernels.ops.gemm.inkling2_nvfp4.routed_expert_matmul to quantize each token ONCE
    when T >= min_t (default 256) and gather values/scales/amax via inkling_prefill._triton_quant."""
    orig = getattr(mod, "routed_expert_matmul", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return
    min_t = int(os.environ.get("INKLING_THOR_QUANT_MIN_T", "256"))

    def routed_expert_matmul(x, dst2src, top_k, weight, scales, counts, offsets, schedule):
        import torch

        rows = dst2src.numel()
        t = x.shape[0]
        width = x.shape[1]
        if (
            top_k > 1
            and t >= min_t
            and rows == t * top_k
            and x.is_cuda
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and width % 64 == 0
            and dst2src.dtype == torch.int32
            and offsets.dtype == torch.int32
            and not torch.compiler.is_compiling()
        ):
            from inkling_prefill import _triton_quant

            experts, output_size, packed_width = weight.shape
            device = x.device
            sm_count = mod._sm_count(device)
            qmod = mod.routed_quant_module(width)
            # Step 1: quantize T tokens ONCE (top_k=1, single expert)
            tok_scale_rows = (t + 127 + 127) // 128 * 128
            tok_vals = torch.empty((t, packed_width), dtype=torch.uint8, device=device)
            tok_scales = torch.empty(tok_scale_rows * (width // 16), dtype=torch.uint8, device=device)
            tok_amax = torch.empty(t, dtype=torch.float32, device=device)
            ident = torch.arange(t, dtype=torch.int32, device=device)
            one = torch.empty(2, dtype=torch.int32, device=device)
            one.fill_(t)
            one[:1].zero_()
            qmod.quantize(x, ident, tok_vals, tok_scales, tok_amax, one, 1, sm_count)
            # Step 2: gather into per-expert routed layout (bit-identical to routed_quant.cuh)
            scale_rows = (rows + 127 * experts + 127) // 128 * 128
            values = torch.empty((rows, packed_width), dtype=torch.uint8, device=device)
            x_scales = torch.empty(scale_rows * (width // 16), dtype=torch.uint8, device=device)
            amax = torch.empty(rows, dtype=torch.float32, device=device)
            c4 = width // 64
            vwords = width // 8
            _triton_quant._gather_routed[(rows,)](
                tok_vals.view(torch.int32),
                tok_scales.view(torch.int32),
                tok_amax,
                dst2src,
                offsets,
                values.view(torch.int32),
                x_scales.view(torch.int32),
                amax,
                TOP_K=top_k,
                VWORDS=vwords,
                VBLOCK=_pow2(vwords),
                C4=c4,
                CBLOCK=_pow2(c4),
                E=experts,
                SEARCH=max(1, (experts - 1).bit_length()),
            )
            _triton_quant._zero_tails[(experts,)](
                offsets, x_scales.view(torch.int32), C4=c4, CBLOCK=_pow2(c4)
            )
            # Step 3: grouped GEMM
            out = torch.empty((rows, output_size), dtype=torch.float32, device=device)
            mod.routed_swap_matmul(values, x_scales, weight, scales, counts, offsets, schedule, out)
            return out, amax
        return orig(x, dst2src, top_k, weight, scales, counts, offsets, schedule)

    routed_expert_matmul.__wrapped__ = orig
    routed_expert_matmul._inkling_thor = True
    mod.routed_expert_matmul = routed_expert_matmul
    _log(f"patched inkling2_nvfp4.routed_expert_matmul with quant_once (min_t={min_t})")


def _routed_partial_bf16(x, offsets, src2dst, top_k, *, nvfp4_scales=None):
    import torch
    import triton

    global _PARTIAL_KERNEL
    if _PARTIAL_KERNEL is None:
        from inkling_prefill import _triton_partial

        _PARTIAL_KERNEL = (_triton_partial._routed_partial_bf16, _triton_partial.PDL)
    kernel, pdl = _PARTIAL_KERNEL
    experts = offsets.numel() - 1
    out = torch.empty(
        (src2dst.numel() // top_k, x.shape[1]), device=x.device, dtype=torch.bfloat16
    )
    if out.numel():
        x_amax, w_amax, w_denominator = nvfp4_scales or (None, None, None)
        kernel[(out.shape[0], triton.cdiv(out.shape[1], 1024))](
            x,
            x_amax,
            w_amax,
            w_denominator,
            offsets,
            src2dst,
            out,
            out.shape[1],
            experts,
            top_k,
            nvfp4_scales is not None,
            1024,
            experts.bit_length(),
            launch_pdl=pdl,
        )
    return out


def _thor_combine_bf16(x, offsets, src2dst, top_k, *, nvfp4_scales=None):
    """Single-pass 288-thread uint4 CUDA combine for BF16 routed rows (209ms->66ms at 8K, 18.7ms->0.72ms at C=8!)."""
    import torch
    from . import thor_pfuse_build

    if (
        nvfp4_scales is None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[1] == 2304
        and top_k in (4, 8)
    ):
        tokens = src2dst.numel() // top_k
        out = torch.empty((tokens, 2304), device=x.device, dtype=torch.bfloat16)
        if tokens > 0:
            thor_pfuse_build.load().routed_combine_bf16(x, offsets, src2dst, out, top_k)
        return out
    return _routed_partial_bf16(x, offsets, src2dst, top_k, nvfp4_scales=nvfp4_scales)


def patch_moe_routed_partial_bf16(mod):
    """Hook Inkling2Experts.{_forward_routed,_routed_output,_forward_prefill} to use single-pass CUDA BF16 combine."""
    cls = getattr(mod, "Inkling2Experts", None)
    orig_fwd = getattr(cls, "_forward_routed", None) if cls is not None else None
    orig_rp = getattr(mod, "routed_partial", None)
    if orig_fwd is None or orig_rp is None or getattr(orig_rp, "_inkling_thor", False):
        return

    def routed_partial(x, offsets, src2dst, top_k, *, nvfp4_scales=None):
        import torch

        if _OUT_DTYPE.get() is torch.bfloat16 and x.is_cuda:
            return _thor_combine_bf16(x, offsets, src2dst, top_k, nvfp4_scales=nvfp4_scales)
        return orig_rp(x, offsets, src2dst, top_k, nvfp4_scales=nvfp4_scales)

    def _forward_routed(self, x, weights, ids, combine):
        import torch
        from . import thor_pfuse_build

        token = _OUT_DTYPE.set(x.dtype)
        try:
            if (
                _PREFILL_NOEXP["in_capture"]
                and self.num_global_experts == 128
                and ids.dim() == 2
                and ids.is_cuda
                and ids.shape[0] <= _PREFILL_NOEXP["max_size"]
                and ids.numel() <= mod.ROUTE_MAX_IDS
                and torch.cuda.is_current_stream_capturing()
            ):
                np_t = _PREFILL_NOEXP["non_padded"]
                if np_t is None or np_t.device != ids.device:
                    np_t = torch.full((1,), int(ids.shape[0]), dtype=torch.int32, device=ids.device)
                    _PREFILL_NOEXP["non_padded"] = np_t
                masked = torch.empty_like(ids, dtype=torch.int32)
                thor_pfuse_build.load().mask_prefill_ids(ids.to(torch.int32).contiguous(), np_t, masked, 128)
                orig_rm = mod.route_metadata

                def _phantom_rm(flat_ids, flat_w, start, num_local, num_global, *args, **kwargs):
                    return orig_rm(masked.flatten(), flat_w, start, num_local, 129, *args, **kwargs)

                mod.route_metadata = _phantom_rm
                try:
                    return orig_fwd(self, x, weights, ids, combine)
                finally:
                    mod.route_metadata = orig_rm
            return orig_fwd(self, x, weights, ids, combine)
        finally:
            _OUT_DTYPE.reset(token)

    routed_partial.__wrapped__ = orig_rp
    routed_partial._inkling_thor = True
    _forward_routed.__wrapped__ = orig_fwd
    _forward_routed._inkling_thor = True
    mod.routed_partial = routed_partial
    cls._forward_routed = _forward_routed

    # Replace 2-pass routed_rows + unweighted_post_reorder on EP=1 decode/verify with fast CUDA combine!
    orig_out = getattr(cls, "_routed_output", None)
    if orig_out is not None and not getattr(orig_out, "_inkling_thor", False):
        def _routed_output(self, down, offsets, src2dst, top_k, out_dtype, nvfp4_scales, combine, route):
            import torch
            from . import thor_pfuse_build
            _, _, _, exchange = route
            if (
                self.ep_size == 1
                and exchange is None
                and out_dtype == torch.bfloat16
                and down.is_cuda
            ):
                if combine:
                    return _thor_combine_bf16(down, offsets, src2dst, top_k, nvfp4_scales=nvfp4_scales)
                if nvfp4_scales is None and down.dtype == torch.bfloat16 and down.is_contiguous() and down.shape[1] == 2304:
                    thor_pfuse_build.load().zero_dead_rows_bf16(down, offsets)
                    return mod.RoutedOutput(down, src2dst, top_k)
            return orig_out(self, down, offsets, src2dst, top_k, out_dtype, nvfp4_scales, combine, route)

        _routed_output.__wrapped__ = orig_out
        _routed_output._inkling_thor = True
        cls._routed_output = _routed_output
        _log("patched Inkling2Experts._routed_output on EP=1 -> single-pass CUDA thor_routed_combine_bf16")

    # Replace 2-pass routed_rows + unweighted_post_reorder in _forward_prefill (saves ~143 ms at 8K!)
    orig_prefill = getattr(cls, "_forward_prefill", None)
    if orig_prefill is not None and not getattr(orig_prefill, "_inkling_thor", False):
        def _forward_prefill(self, x, weights, ids, exchange):
            import torch

            if exchange is None and x.dtype == torch.bfloat16 and x.is_cuda and x.shape[1] == 2304:
                num_local = self.w13_weight.shape[0]
                top_k = ids.shape[1]
                sorted_ids, dst2src = torch.sort(ids.to(torch.int16).flatten(), stable=True)
                dst2src = dst2src.int()
                src2dst = mod.get_src2dst(dst2src)
                counts, offsets, _, _ = mod.compute_grouped_gemm_metadata(
                    sorted_ids, self.num_global_experts, block_size_m=128
                )
                start, end = self.ep_rank * num_local, (self.ep_rank + 1) * num_local
                counts, offsets = counts[start:end], offsets[start : end + 1]
                gammas = weights.flatten()[dst2src]
                _, schedule = mod.compute_expert_block_metadata(
                    counts, ids.numel(), block_size_m=128
                )
                if self._routed_kernels == torch.uint8:
                    accumulator, nvfp4_scales = self._nvfp4_routed(
                        x, dst2src, top_k, gammas, counts, offsets, schedule
                    )
                else:
                    accumulator = self._mxfp8_routed(
                        x, dst2src, top_k, gammas, (counts, offsets, schedule), x.shape[0]
                    )
                    nvfp4_scales = None
                return _thor_combine_bf16(accumulator, offsets, src2dst, top_k, nvfp4_scales=nvfp4_scales)
            return orig_prefill(self, x, weights, ids, exchange)

        _forward_prefill.__wrapped__ = orig_prefill
        _forward_prefill._inkling_thor = True
        cls._forward_prefill = _forward_prefill
        _log("patched Inkling2Experts._forward_prefill on EP=1 -> single-pass CUDA thor_routed_combine_bf16")
    # Also ensure inkling2_moe.routed_expert_matmul picks up our patched inkling2_nvfp4 version!
    import sglang.kernels.ops.gemm.inkling2_nvfp4 as nv4_mod

    patch_nvfp4_quant_once(nv4_mod)
    mod.routed_expert_matmul = nv4_mod.routed_expert_matmul

    # BF16-scaled NVFP4 MoE pipeline (bit-exact): eliminates ALL 604 MB FP32 intermediates!
    if os.environ.get("INKLING_THOR_BF16_MOE", "1").strip().lower() not in ("0", "off", "false", "no"):
        orig_nvfp4 = getattr(cls, "_nvfp4_routed", None)
        if orig_nvfp4 is not None and not getattr(orig_nvfp4, "_inkling_thor", False):
            min_t = int(os.environ.get("INKLING_THOR_QUANT_MIN_T", "8"))

            def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, offsets, schedule):
                import torch
                from . import bf16_swiglu_build, nvfp4_bf16

                w13 = self.w13_weight
                w2 = self.w2_weight
                experts, n13, packed_k13 = w13.shape
                k13 = packed_k13 * 2
                n2, packed_k2 = w2.shape[1], w2.shape[2]
                k2 = packed_k2 * 2
                if (
                    x.dtype != torch.bfloat16
                    or k2 != 1152
                    or n13 != 2 * k2
                    or k13 % 64 != 0
                    or torch.compiler.is_compiling()
                ):
                    return orig_nvfp4(self, x, dst2src, top_k, gammas, counts, offsets, schedule)

                xc = x.contiguous()
                device = xc.device
                rows = dst2src.numel()
                t = xc.shape[0]
                sm_count = nv4_mod._sm_count(device)
                # Step 1: quantize x (quant_once + coalesced CUDA gather_zero when T >= min_t, bit-exact!)
                scale_rows = (rows + 127 * experts + 127) // 128 * 128
                values1 = torch.empty((rows, packed_k13), dtype=torch.uint8, device=device)
                x_scales1 = torch.empty(scale_rows * (k13 // 16), dtype=torch.uint8, device=device)
                amax1 = torch.empty(rows, dtype=torch.float32, device=device)
                qmod1 = nv4_mod.routed_quant_module(k13)
                if top_k > 1 and t >= min_t and rows == t * top_k and dst2src.dtype == torch.int32 and offsets.dtype == torch.int32:
                    tok_scale_rows = (t + 127 + 127) // 128 * 128
                    tok_vals = torch.empty((t, packed_k13), dtype=torch.uint8, device=device)
                    tok_scales = torch.empty(tok_scale_rows * (k13 // 16), dtype=torch.uint8, device=device)
                    tok_amax = torch.empty(t, dtype=torch.float32, device=device)
                    if k13 == 2304:
                        from . import thor_pfuse_build

                        tp = thor_pfuse_build.load()
                        tp.nvfp4_quant_tokens(xc, tok_vals, tok_scales, tok_amax)
                        tp.nvfp4_gather_zero_2304(
                            tok_vals, tok_scales, tok_amax, dst2src, offsets, values1, x_scales1, amax1, top_k
                        )
                    else:
                        from inkling_prefill import _triton_quant

                        ident = torch.arange(t, dtype=torch.int32, device=device)
                        one = torch.empty(2, dtype=torch.int32, device=device)
                        one.fill_(t)
                        one[:1].zero_()
                        qmod1.quantize(xc, ident, tok_vals, tok_scales, tok_amax, one, 1, sm_count)
                        c4 = k13 // 64
                        vwords = k13 // 8
                        _triton_quant._gather_routed[(rows,)](
                            tok_vals.view(torch.int32),
                            tok_scales.view(torch.int32),
                            tok_amax,
                            dst2src,
                            offsets,
                            values1.view(torch.int32),
                            x_scales1.view(torch.int32),
                            amax1,
                            TOP_K=top_k,
                            VWORDS=vwords,
                            VBLOCK=_pow2(vwords),
                            C4=c4,
                            CBLOCK=_pow2(c4),
                            E=experts,
                            SEARCH=max(1, (experts - 1).bit_length()),
                        )
                        _triton_quant._zero_tails[(experts,)](
                            offsets, x_scales1.view(torch.int32), C4=c4, CBLOCK=_pow2(c4)
                        )
                else:
                    qmod1.quantize(xc, dst2src, values1, x_scales1, amax1, offsets, top_k, sm_count)

                # Step 2: scaled BF16 w13 GEMM (Thor 128-thr async SCODES when t <= 3072: -4.0% bytes, bit-exact!)
                gate_up_bf16 = torch.empty((rows, n13), dtype=torch.bfloat16, device=device)
                sc13 = getattr(self.w13_scale, "_thor_scodes", None) if t <= 3072 else None
                if sc13 is not None:
                    nvfp4_bf16.routed_swap_matmul_bf16_scaled_scodes(
                        values1,
                        x_scales1,
                        w13,
                        self.w13_scale,
                        sc13,
                        counts,
                        offsets,
                        schedule,
                        amax1,
                        self.w13_amax,
                        self.w13_outer_scale_denominator,
                        gate_up_bf16,
                    )
                else:
                    nvfp4_bf16.routed_swap_matmul_bf16_scaled(
                        values1,
                        x_scales1,
                        w13,
                        self.w13_scale,
                        counts,
                        offsets,
                        schedule,
                        amax1,
                        self.w13_amax,
                        self.w13_outer_scale_denominator,
                        gate_up_bf16,
                    )

                # Step 3: BF16-input capped SwiGLU + NVFP4 quantize (v4: 96 threads, uint2/uint32 coalesced)
                values2 = torch.empty((rows, packed_k2), dtype=torch.uint8, device=device)
                x_scales2 = torch.empty(scale_rows * (k2 // 16), dtype=torch.uint8, device=device)
                amax2 = torch.empty(rows, dtype=torch.float32, device=device)
                bf16_swiglu_build.load().bf16_swiglu_quantize_1152(
                    gate_up_bf16,
                    gammas,
                    values2,
                    x_scales2,
                    amax2,
                    offsets,
                    float(self.gate_cap),
                    float(self.up_cap),
                    sm_count,
                )

                # Step 4: scaled BF16 w2 GEMM
                down_bf16 = torch.empty((rows, n2), dtype=torch.bfloat16, device=device)
                sc2 = getattr(self.w2_scale, "_thor_scodes", None) if t <= 3072 else None
                if sc2 is not None:
                    nvfp4_bf16.routed_swap_matmul_bf16_scaled_scodes(
                        values2,
                        x_scales2,
                        w2,
                        self.w2_scale,
                        sc2,
                        counts,
                        offsets,
                        schedule,
                        amax2,
                        self.w2_amax,
                        self.w2_outer_scale_denominator,
                        down_bf16,
                    )
                else:
                    nvfp4_bf16.routed_swap_matmul_bf16_scaled(
                        values2,
                        x_scales2,
                        w2,
                        self.w2_scale,
                        counts,
                        offsets,
                        schedule,
                        amax2,
                        self.w2_amax,
                        self.w2_outer_scale_denominator,
                        down_bf16,
                    )
                return down_bf16, None

            _nvfp4_routed.__wrapped__ = orig_nvfp4
            _nvfp4_routed._inkling_thor = True
            cls._nvfp4_routed = _nvfp4_routed
            _log("patched Inkling2Experts._nvfp4_routed with BF16-scaled CuTeDSL + bf16_swiglu_quantize")

    _log("patched Inkling2Experts._forward_routed with partial_bf16 + quant_once binding")


_MXFP8_B_CACHE = {}
_MXFP8_GATHER_KERNEL = None


def _get_mxfp8_gather_kernel():
    global _MXFP8_GATHER_KERNEL
    if _MXFP8_GATHER_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _mxfp8_swizzle_scales_kernel(
            TokQ,
            TokSc,
            Dst2Src,
            Offsets,
            CeilOff,
            OutQ,
            OutSc,
            TOP_K: tl.constexpr,
            GATHER_Q: tl.constexpr,
            K: tl.constexpr,
            SK: tl.constexpr,
            SK_PAD: tl.constexpr,
            E: tl.constexpr,
            SEARCH: tl.constexpr,
        ):
            row = tl.program_id(0)
            # Binary search expert e such that Offsets[e] <= row < Offsets[e+1]
            lo = 0
            hi = E
            for _ in tl.static_range(SEARCH):
                mid = (lo + hi) >> 1
                off_m = tl.load(Offsets + mid)
                lo = tl.where(off_m <= row, mid, lo)
                hi = tl.where(off_m <= row, hi, mid)
            e = lo
            e_start = tl.load(Offsets + e)
            local = row - e_start
            base_rows = tl.load(CeilOff + e)
            src = row
            if GATHER_Q:
                src = tl.load(Dst2Src + row) // TOP_K
                # Copy K bytes of FP8 values (K is multiple of 128)
                k_offs = tl.arange(0, 128)
                for k0 in tl.static_range(0, K, 128):
                    v = tl.load(TokQ + src.to(tl.int64) * K + k0 + k_offs)
                    tl.store(OutQ + row.to(tl.int64) * K + k0 + k_offs, v)
            # Swizzle scale row [SK] -> 128x4 MMA block-scale layout at base_rows
            c = tl.arange(0, SK_PAD)
            cmask = c < SK
            sc = tl.load(TokSc + src.to(tl.int64) * SK + c, mask=cmask, other=0)
            # swizzle_blockscale formula: ((local//128)*(SK//4) + c//4)*512 + (local%32)*16 + ((local//32)%4)*4 + c%4
            dst_off = (
                base_rows.to(tl.int64) * SK
                + ((local // 128) * (SK // 4) + (c // 4)) * 512
                + (local % 32) * 16
                + ((local // 32) % 4) * 4
                + (c % 4)
            )
            tl.store(OutSc + dst_off, sc, mask=cmask)

        _MXFP8_GATHER_KERNEL = _mxfp8_swizzle_scales_kernel
    return _MXFP8_GATHER_KERNEL


def patch_mxfp8_prefill(mod):
    """Speed up MXFP8 MoE prefill, short-prompt TTFT, and C=8 decode (T >= min_t, default 32) on Thor sm_110a:
    Use cuDNN grouped_mm_mxfp8 + uint4 CUDA gather/swizzle (bit-exact cos=1.000000, max_err=0.0).
    """
    orig = getattr(mod, "_routed_matmul", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return
    use_cudnn = os.environ.get("INKLING_THOR_CUDNN_MXFP8", "1").strip().lower() not in (
        "0", "off", "false", "no"
    )
    cudnn_min_t = int(os.environ.get("INKLING_THOR_CUDNN_MXFP8_MIN_T", "256"))

    def _routed_matmul(values, x_scales, rows, tokens, weight, scales, metadata, dst2src, top_k):
        import torch
        from triton.tools.tensor_descriptor import TensorDescriptor

        if tokens >= cudnn_min_t and rows > 0 and weight.shape[1] % 128 == 0 and weight.shape[2] % 128 == 0:
            experts, output_size, width = weight.shape
            counts, offsets, schedule = metadata
            if use_cudnn and width % 128 == 0 and (width // 32) % 4 == 0 and not torch.compiler.is_compiling():
                import flashinfer
                from sglang.srt.models.inkling_common.inkling2_moe import swizzle_blockscale
                from . import thor_pfuse_build

                sk = width // 32
                key = (scales.data_ptr(), scales.shape)
                b_sc_swz = _MXFP8_B_CACHE.get(key)
                if b_sc_swz is None:
                    b_sc_swz = swizzle_blockscale(scales)
                    if not torch.cuda.is_current_stream_capturing():
                        _MXFP8_B_CACHE[key] = b_sc_swz
                    else:
                        _log(f"WARNING: MXFP8 b_sc_swz cache miss during capture for {scales.shape}!")
                padded_cnts = ((counts + 127) // 128) * 128
                ceil_off = torch.empty(experts + 1, dtype=torch.int32, device=values.device)
                ceil_off[:1].zero_()
                torch.cumsum(padded_cnts, 0, out=ceil_off[1:])
                max_scale_rows = ((rows + 127 * experts + 127) // 128) * 128
                a_sc_swz = torch.empty((max_scale_rows, sk), dtype=torch.uint8, device=values.device)
                gather_q = top_k > 1 or values.shape[0] != rows
                a_q = (
                    torch.empty((rows, width), dtype=values.dtype, device=values.device)
                    if gather_q
                    else values
                )
                thor_pfuse_build.load().mxfp8_gather_swizzle(
                    values, x_scales, offsets if dst2src is None else dst2src, offsets, ceil_off, a_q, a_sc_swz, rows, top_k, width, gather_q
                )
                return flashinfer.grouped_mm_mxfp8(
                    a_q, weight, a_sc_swz, b_sc_swz, offsets, out_dtype=torch.bfloat16, backend="cudnn"
                )
            if tokens >= 256:
                out = torch.empty((rows, output_size), dtype=torch.bfloat16, device=values.device)
                mod._routed_swap_ab_matmul[(min(schedule.numel(), rows), output_size // 128)](
                    values,
                    x_scales,
                    TensorDescriptor.from_tensor(
                        weight.view(experts * output_size, width), [128, 256]
                    ),
                    scales,
                    out,
                    counts,
                    offsets,
                    schedule,
                    dst2src,
                    output_size,
                    width,
                    128,
                    128,
                    256,
                    top_k,
                    num_warps=8,
                    num_stages=2,
                    launch_pdl=mod.PDL,
                )
                return out
        return orig(values, x_scales, rows, tokens, weight, scales, metadata, dst2src, top_k)

    _routed_matmul.__wrapped__ = orig
    _routed_matmul._inkling_thor = True
    mod._routed_matmul = _routed_matmul
    _log(f"patched inkling2_mxfp8._routed_matmul for Thor sm_110a (cudnn={use_cudnn} at T>={cudnn_min_t})")


_PROJ_T_CACHE = {}


def patch_sheared_rel_bias(mod):
    """Hook inkling_prefill.bias_layout.sheared_rel_bias -> single-pass coalesced uint4 CUDA kernel."""
    orig = getattr(mod, "sheared_rel_bias", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return

    def sheared_rel_bias(r, proj, cu_seqlens_q, seqlens_k, local, window_left, empty=None, tile_m=None):
        import torch
        from . import thor_pfuse_build

        t, heads, d = r.shape
        rel = proj.shape[1]
        pad = rel + 256
        if (
            d == 16
            and pad % 8 == 0
            and r.is_cuda
            and r.dtype == torch.bfloat16
            and proj.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            tm = mod._bias_tile_m(r.device) if tile_m is None else int(tile_m)
            shape = (mod._round_up(t, tm), heads, pad)
            out = empty(shape, r.dtype, r.device) if empty is not None else torch.empty(
                shape, dtype=r.dtype, device=r.device
            )
            if r.stride(-1) != 1:
                r = r.contiguous()
            n_req = cu_seqlens_q.numel() - 1
            if t and n_req > 0:
                pkey = (proj.data_ptr(), proj.shape)
                pt = _PROJ_T_CACHE.get(pkey)
                if pt is None:
                    pt = proj.t().contiguous()
                    if not torch.cuda.is_current_stream_capturing():
                        _PROJ_T_CACHE[pkey] = pt
                thor_pfuse_build.load().sheared_rel_bias(
                    r, pt, out, cu_seqlens_q, seqlens_k, n_req, rel, pad,
                    bool(local), int(window_left) if local else 0, tm
                )
            mod._PRODUCED_WIDTHS.add(pad)
            return out
        return orig(r, proj, cu_seqlens_q, seqlens_k, local, window_left, empty=empty, tile_m=tile_m)

    sheared_rel_bias.__wrapped__ = orig
    sheared_rel_bias._inkling_thor = True
    mod.sheared_rel_bias = sheared_rel_bias
    _log("patched inkling_prefill.bias_layout.sheared_rel_bias -> single-pass uint4 CUDA")


def patch_kv12s_pack(mod):
    """Hook inkling_kv12s.device.DeviceLayer._launch_pack -> 100% bit-exact CUDA thor_kv12s_pack
    (29.6ms -> ~2.2ms at 8K, -27ms @ 8K / -110ms @ 32K / -440ms @ 128K!).
    """
    cls = getattr(mod, "DeviceLayer", None)
    orig = getattr(cls, "_launch_pack", None) if cls is not None else None
    if orig is None or getattr(orig, "_inkling_thor", False):
        return

    raw_cache = os.environ.get("INKLING_THOR_KV12S_RAW_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")

    def _launch_pack(self, loc, k, v, *, promote):
        import torch
        from . import thor_pfuse_build

        if (
            mod.PAGE == 128
            and mod.DIM == 128
            and loc.is_cuda
            and loc.dtype in (torch.int32, torch.int64)
            and k.is_cuda
            and v.is_cuda
            and k.stride(0) % 8 == 0
            and k.stride(1) % 8 == 0
            and v.stride(0) % 8 == 0
            and v.stride(1) % 8 == 0
            and not torch.compiler.is_compiling()
        ):
            thor_pfuse_build.load().kv12s_pack(
                loc, k, v, *self.planes, self.stage, self.overflow, self.overflow_locks, self.fail,
                self.stage_locks,
                self.pages, self.heads, self.page_stride,
                k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                self.overflow.shape[0], mod.STAGE_SHIFT, mod.STAGE_MASK,
                mod.CAP, mod.CHUNK, mod.EXP_LO, bool(promote), self.live,
                int(self.fallback_pages) if raw_cache else 0,
                bool(self.force_overflow),
            )
            return
        return orig(self, loc, k, v, promote=promote)

    _launch_pack.__wrapped__ = orig
    _launch_pack._inkling_thor = True
    cls._launch_pack = _launch_pack
    _log("patched inkling_kv12s.device.DeviceLayer._launch_pack -> coalesced CUDA thor_kv12s_pack")


def patch_prefill_noexp(mod):
    """Mask padding rows in short-prompt PrefillCudaGraphRunner (size <= 256) to phantom expert 128.

    Eliminates wasted NVFP4/MXFP8 MoE experts activated by padding tokens (e.g. T=35 padded to 48),
    saving ~12-18 ms on short-prompt TTFT with 100% mathematical exactness.
    """
    if os.environ.get("INKLING_THOR_PREFILL_NOEXP", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    cls = getattr(mod, "PrefillCudaGraphRunner", None)
    if cls is None or getattr(cls, "_inkling_thor_noexp", False):
        return
    orig_cap = getattr(cls, "capture_one_shape", None)
    orig_exec = getattr(cls, "execute", None)
    if orig_cap is None or orig_exec is None:
        return
    max_sz = int(os.environ.get("INKLING_THOR_PREFILL_NOEXP_MAX_TOKS", "256"))
    _PREFILL_NOEXP["max_size"] = max_sz

    import functools

    @functools.wraps(orig_cap)
    def capture_one_shape(self, size, *args, **kwargs):
        if getattr(getattr(self, "model_runner", None), "is_draft_worker", False) or int(size) > max_sz:
            return orig_cap(self, size, *args, **kwargs)
        prev = _PREFILL_NOEXP["in_capture"]
        _PREFILL_NOEXP["in_capture"] = True
        try:
            return orig_cap(self, size, *args, **kwargs)
        finally:
            _PREFILL_NOEXP["in_capture"] = prev

    @functools.wraps(orig_exec)
    def execute(self, *args, **kwargs):
        if not getattr(getattr(self, "model_runner", None), "is_draft_worker", False):
            np_t = _PREFILL_NOEXP["non_padded"]
            if np_t is not None:
                fb = kwargs.get("forward_batch") if "forward_batch" in kwargs else (args[0] if args else None)
                # MUST read current forward_batch token count (NOT stale self.raw_num_tokens from previous batch!)
                raw = 0
                if fb is not None and getattr(fb, "input_ids", None) is not None:
                    raw = int(fb.input_ids.shape[0])
                elif fb is not None and getattr(fb, "extend_num_tokens", None):
                    raw = int(fb.extend_num_tokens)
                np_t.fill_(raw if raw > 0 else _PREFILL_NOEXP["max_size"])
        return orig_exec(self, *args, **kwargs)

    cls.capture_one_shape = capture_one_shape
    cls.execute = execute
    cls._inkling_thor_noexp = True
    _log(f"patched PrefillCudaGraphRunner -> zero-expert padding mask (size <= {max_sz})")


_QKVR_QREST_CACHE = {}


def prebuild_qkvr_3mm_cache(model):
    """Pre-build contiguous [2304, 6552] Q+Rest weights for 3-MM SWA qkvr_split before CUDA graph capture."""
    import torch
    from inkling_prefill import qkvr_split as qs

    built = 0
    total_bytes = 0
    for m in model.modules():
        if type(m).__name__ != "Inkling2Attention":
            continue
        layer = getattr(m, "qkvr", None)
        ss = getattr(m, "split_sizes", None)
        if layer is None or ss is None:
            continue
        w = getattr(layer, "weight", None)
        if not isinstance(w, torch.Tensor) or not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
            continue
        plan = qs.column_plan(list(ss), w.shape[0])
        if plan is None:
            continue
        (q0, q1), _, _, (r0, r1) = plan
        key = (w.data_ptr(), q0, q1, r0, r1)
        if key not in _QKVR_QREST_CACHE:
            w_qr_t = torch.cat([w.data[q0:q1], w.data[r0:r1]], dim=0).t().contiguous()
            _QKVR_QREST_CACHE[key] = w_qr_t
            built += 1
            total_bytes += w_qr_t.numel() * 2
    if built:
        _log(f"pre-built 3-MM SWA qkvr Q+Rest weights for {built} layers ({total_bytes / 1e6:.1f} MB)")


def patch_qkvr_3mm_post_load(mod):
    """Hook Inkling2ForConditionalGeneration.post_load_weights to pre-build 3-MM qkvr weights before capture."""
    if os.environ.get("INKLING_THOR_QKVR_FUSE_QREST", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    cls = getattr(mod, "Inkling2ForConditionalGeneration", None)
    orig = getattr(cls, "post_load_weights", None) if cls is not None else None
    if orig is None or getattr(orig, "_inkling_thor_qkvr3", False):
        return
    import functools

    @functools.wraps(orig)
    def post_load_weights(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        prebuild_qkvr_3mm_cache(self)
        return out

    post_load_weights._inkling_thor_qkvr3 = True
    cls.post_load_weights = post_load_weights
    _log("patched Inkling2ForConditionalGeneration.post_load_weights -> pre-build 3-MM qkvr cache")


def patch_qkvr_split_min_m(mod):
    """Lower inkling_prefill.qkvr_split min_m from 128 to 49 on Thor + fuse Q+Rest into ONE GEMM (3-MM layout)!"""
    if os.environ.get("INKLING_THOR_QKVR_SPLIT_M64", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "make_project_sources", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return
    min_m = int(os.environ.get("INKLING_THOR_QKVR_SPLIT_MIN_M", "49"))
    fuse_qrest = os.environ.get("INKLING_THOR_QKVR_FUSE_QREST", "1").strip().lower() not in ("0", "off", "false", "no")

    if fuse_qrest:
        orig_sp = mod.split_project

        def split_project_3mm(xq, xk, xv, weight, plan, rest_sizes):
            import torch

            (q0, q1), (k0, k1), (v0, v1), (r0, r1) = plan
            m = xq.shape[0]
            nq = q1 - q0
            nk = k1 - k0
            nv = v1 - v0
            nr = r1 - r0
            n_qrest = nq + nr
            # Cache contiguous [K, nq+nr] weight for ONE single cuBLAS GEMM (saves -0.52ms/step on 28 SWA layers!)
            key = (weight.data_ptr(), q0, q1, r0, r1)
            w_qr_t = _QKVR_QREST_CACHE.get(key)
            if w_qr_t is None and not torch.cuda.is_current_stream_capturing():
                w_qr_t = torch.cat([weight[q0:q1], weight[r0:r1]], dim=0).t().contiguous()
                _QKVR_QREST_CACHE[key] = w_qr_t
            if w_qr_t is None or m > 96:
                return orig_sp(xq, xk, xv, weight, plan, rest_sizes)
            # Layout [q | rest | k | v]: all views still share exact row stride N with unit col stride!
            out = torch.empty((m, weight.shape[0]), dtype=xq.dtype, device=xq.device)
            torch.mm(xq, w_qr_t, out=out[:, :n_qrest])
            torch.mm(xk, weight[k0:k1].t(), out=out[:, n_qrest : n_qrest + nk])
            torch.mm(xv, weight[v0:v1].t(), out=out[:, n_qrest + nk : n_qrest + nk + nv])
            q = out[:, :nq]
            rest = out[:, nq:n_qrest]
            k = out[:, n_qrest : n_qrest + nk]
            v = out[:, n_qrest + nk : n_qrest + nk + nv]
            r, gate, sinks = rest.split(rest_sizes, dim=-1)[:3]
            return q, k, v, r, gate, sinks

        split_project_3mm.__wrapped__ = orig_sp
        mod.split_project = split_project_3mm

    def make_project_sources(prev, unquant, cfg):
        new_cfg = dict(cfg)
        if int(new_cfg.get("min_m", 128)) > min_m:
            new_cfg["min_m"] = min_m
        return orig(prev, unquant, new_cfg)

    make_project_sources._inkling_thor = True
    mod.make_project_sources = make_project_sources
    _log(f"patched inkling_prefill.qkvr_split min_m -> {min_m}, fuse_qrest={fuse_qrest} (3-MM SWA qkvr)")


def patch_message_controllers_small(mod):
    """Opt-in 2-launch CUDA message_controllers for M<=16 (off by default: Triton Tensor Core+PDL is faster cold-L2)."""
    if os.environ.get("INKLING_THOR_CTRL_SMALL", "0").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "message_controllers", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return
    stacked = mod._stacked

    def message_controllers(dests, messages, down, gain, forget, eps=1e-6):
        import torch
        from . import thor_pfuse_build

        num, rank, k = down.shape
        tokens, width = dests[0].shape
        if (
            1 <= tokens <= 16
            and width == 2304
            and rank == 64
            and k == 4608
            and down.is_cuda
            and down.dtype == torch.bfloat16
            and down.is_contiguous()
            and gain.is_contiguous()
            and forget.is_contiguous()
            and not torch.compiler.is_compiling()
        ):
            dest, dest_stride = stacked(tuple(dests))
            msg, msg_stride = stacked(tuple(messages))
            out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
            thor_pfuse_build.load().message_controllers_small(
                dest, msg, down, gain, forget, out, num, tokens, dest_stride, msg_stride, float(eps)
            )
            return out
        return orig(dests, messages, down, gain, forget, eps=eps)

    message_controllers.__wrapped__ = orig
    message_controllers._inkling_thor = True
    mod.message_controllers = message_controllers
    _log("patched inkling2_loop.message_controllers -> 2-launch PDL CUDA for M <= 16")


def patch_router_gemv(mod):
    """Replace Inkling2Gate.forward cuBLAS+splitKreduce for M<=64 with 1-launch register-cached Thor CUDA GEMV."""
    if os.environ.get("INKLING_THOR_ROUTER_GEMV", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    cls = getattr(mod, "Inkling2Gate", None)
    orig = getattr(cls, "forward", None) if cls is not None else None
    if orig is None or getattr(orig, "_inkling_thor", False):
        return
    max_m = int(os.environ.get("INKLING_THOR_ROUTER_MAX_M", "16"))
    route_topk = mod.route_topk
    renorm_topk = mod.renorm_topk_logits_scaled

    import functools

    @functools.wraps(orig)
    def forward(self, x):
        import torch
        from . import thor_pfuse_build

        if (
            x.is_cuda
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[1] == 2304
            and 1 <= x.shape[0] <= max_m
            and self.weight.dtype == torch.bfloat16
            and self.weight.is_contiguous()
            and not torch.compiler.is_compiling()
        ):
            m = x.shape[0]
            e = self.weight.shape[0]
            partials = torch.empty((1, m, e), dtype=torch.float32, device=x.device)
            thor_pfuse_build.load().bf16_router_gemv(x.contiguous(), self.weight, partials[0])
            if self.topk == 8:
                _, ids, weights = route_topk(partials, self.bias, self.topk, self.route_scale, self._one)
                return weights, ids
            logits, ids = route_topk(partials, self.bias, self.topk)
            weights, _ = renorm_topk(logits, ids, 0, self.route_scale, self._one)
            return weights, ids
        return orig(self, x)

    forward._inkling_thor = True
    cls.forward = forward
    _log(f"patched Inkling2Gate.forward -> 1-launch Thor CUDA bf16_router_gemv (M <= {max_m})")


def patch_wide_sms(mod):
    """Tune inkling_wide.ops for Thor sm_110a (20 SMs) + dispatch wo (M=17..128) to tcgen05 12-bit bf16x GEMM!"""
    s = getattr(mod, "SET", None)
    if s is None or getattr(mod, "_inkling_thor_sms", False):
        return
    try:
        import torch

        if torch.cuda.is_available():
            sms = torch.cuda.get_device_properties(0).multi_processor_count
            s.sms = sms
            s.max_m_kind["qkvr"] = int(os.environ.get("INKLING_THOR_WIDE_QKVR_MAX_M", "48"))
            s.max_m_kind["wo"] = int(os.environ.get("INKLING_THOR_WIDE_WO_MAX_M", "32"))
            mod._inkling_thor_sms = True
            _log(f"set inkling_wide.ops.SET.sms = {sms}, max_m_kind={s.max_m_kind}")
    except Exception:
        pass

    if os.environ.get("INKLING_THOR_BF16X_WO", "1").strip().lower() not in ("0", "off", "false", "no"):
        orig_in_range = getattr(mod, "in_range", None)
        orig_gemm = getattr(mod, "gemm", None)
        if orig_in_range is not None and orig_gemm is not None and not getattr(orig_gemm, "_inkling_thor_bf16x", False):
            # Thor sm_110a tcgen05 12-bit bf16x v9 (768 threads/CTA, 3 slabs, ~215-225 GB/s):
            # Beats cuBLAS AND mma.sync inkling_wide across M=17..128 on wo, qkvr, AND lm_head!
            wo_max_m = int(os.environ.get("INKLING_THOR_BF16X_WO_MAX_M", "128"))
            qkvr_min_m = int(os.environ.get("INKLING_THOR_BF16X_QKVR_MIN_M", "17"))
            qkvr_max_m = int(os.environ.get("INKLING_THOR_BF16X_QKVR_MAX_M", "128"))
            head_max_m = int(os.environ.get("INKLING_THOR_BF16X_HEAD_MAX_M", "128"))
            s.max_m_kind["wo"] = wo_max_m
            s.max_m_kind["qkvr"] = qkvr_max_m
            s.max_m_kind["head"] = max(int(s.max_m_kind.get("head", 256)), head_max_m)
            v9_caps = {}
            v9_mins = {}
            if wo_max_m >= 17:
                v9_caps["wo"] = wo_max_m
                v9_mins["wo"] = 17
            if qkvr_max_m >= qkvr_min_m:
                v9_caps["qkvr"] = qkvr_max_m
                v9_mins["qkvr"] = qkvr_min_m
            if head_max_m >= 17:
                v9_caps["head"] = head_max_m
                v9_mins["head"] = 17
            max_ctas = int(getattr(s, "sms", 20))

            def in_range(m, kind=None):
                if kind in v9_caps and v9_mins[kind] <= m <= v9_caps[kind]:
                    return True
                return orig_in_range(m, kind)

            def gemm(x2, entry, out, m, x1=None, x2b=None, regions=(mod.NO_REGION, mod.NO_REGION, mod.NO_REGION), roffs=(0, 0)):
                if (
                    entry.kind in v9_caps
                    and entry.fmt == mod.BF16X
                    and v9_mins[entry.kind] <= m <= v9_caps[entry.kind]
                    and entry.k <= 4096
                    and entry.k % 64 == 0
                    and entry.n % 8 == 0
                ):
                    from . import thor_bf16x_build

                    thor_bf16x_build.load().gemm_bf16x(
                        x2,
                        x2 if x1 is None else x1,
                        x2 if x2b is None else x2b,
                        m,
                        entry.buf,
                        entry.n,
                        entry.k,
                        regions[0],
                        regions[1],
                        regions[2],
                        roffs[0],
                        roffs[1],
                        out,
                        max_ctas,
                    )
                    return out
                return orig_gemm(x2, entry, out, m, x1=x1, x2b=x2b, regions=regions, roffs=roffs)

            in_range.__wrapped__ = orig_in_range
            gemm.__wrapped__ = orig_gemm
            gemm._inkling_thor_bf16x = True
            mod.in_range = in_range
            mod.gemm = gemm
            _log(
                f"patched inkling_wide.ops -> Thor tcgen05 bf16x v9 (768t, max_ctas={max_ctas}) on "
                f"wo(17..{wo_max_m}), qkvr({qkvr_min_m}..{qkvr_max_m}), head(17..{head_max_m})"
            )


def patch_certwide_exact_v9(mod):
    """Use Thor tcgen05 bf16x v9 (236-247 GB/s, -0.88ms/step on M=64!) for CertWide fallback dense lm_head (M<=128)."""
    if os.environ.get("INKLING_THOR_BF16X_WO", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    head_max_m = int(os.environ.get("INKLING_THOR_BF16X_HEAD_MAX_M", "128"))
    if head_max_m < 17:
        return
    cls = getattr(mod, "CertWide", None)
    if cls is None or getattr(cls, "_inkling_thor_v9_exact", False):
        return
    orig_exact = cls.exact

    def exact(self, x, fallback, v_real, settings):
        m = int(x.shape[0])
        if 17 <= m <= head_max_m and hasattr(self.wide_ext, "certwide_compact"):
            from . import thor_bf16x_build

            self.wide_ext.certwide_compact(
                x,
                self.entry.buf,
                self.sparse[:m],
                self.state,
                self.tiles,
                self.groups,
                self.entry.n,
                v_real,
                settings.pfd,
            )
            thor_bf16x_build.load().gemm_bf16x_cond(
                x,
                self.entry.buf,
                self.entry.n,
                self.entry.k,
                fallback,
                self.state,
                int(getattr(settings, "sms", 20)),
            )
            return
        return orig_exact(self, x, fallback, v_real, settings)

    exact.__wrapped__ = orig_exact
    cls.exact = exact
    cls._inkling_thor_v9_exact = True
    _log(f"patched CertWide.exact -> Thor tcgen05 bf16x v9 fallback (M=17..{head_max_m}, -0.88ms/step C=8)")


def patch_pico12_thor_wk(mod):
    """Thor sm_110a pico12 tuning: stack1_kv_mt=2 + route M=4..16 wo/qkvr_glob to faster tcgen05 bf16x v9."""
    if os.environ.get("INKLING_THOR_PICO12_WK_OPT", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    if getattr(mod, "_inkling_thor_wk", False):
        return
    mod.SET.stack1_kv_mt = 2
    orig_gemv = getattr(mod, "gemv", None)
    if (
        orig_gemv is not None
        and os.environ.get("INKLING_THOR_PICO12_V9_WO", "1").strip().lower() not in ("0", "off", "false", "no")
    ):
        def gemv(x2, pack, out):
            m = int(x2.shape[0])
            if 4 <= m <= 16 and ((pack.n == 2304 and pack.k == 3072) or (pack.n == 3328 and pack.k == 2304)):
                from . import thor_bf16x_build

                nr = 2**31 - 1
                thor_bf16x_build.load().gemm_bf16x(
                    x2, x2, x2, m, pack.buf, pack.n, pack.k, nr, nr, nr, 0, 0, out, 20, pack.n == 3328
                )
                return out
            return orig_gemv(x2, pack, out)

        gemv.__wrapped__ = orig_gemv
        mod.gemv = gemv
    mod._inkling_thor_wk = True
    _log(f"patched inkling_pico12.ops -> Thor stack1_kv_mt=2 + bf16x v9 on M=4..16 wo/qkvr_glob (wk={mod.SET.wk})")


def patch_vattn_thor(mod):
    """Thor sm_110a verify attention launch_config: bn=64, splits<=3, stg=2 for bs>=4 (215-218 GB/s cold-L2!)."""
    if os.environ.get("INKLING_THOR_VATTN_TUNE", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "launch_config", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return

    def launch_config(batch, heads_k, qlen, span, sms):
        import triton

        ctas = batch * heads_k
        if ctas >= 32 and qlen > 1:
            block_n = 64
            tiles = triton.cdiv(span, block_n)
            splits = max(1, min(3, tiles))
            return splits, block_n, 2
        return orig(batch, heads_k, qlen, span, sms)

    launch_config.__wrapped__ = orig
    launch_config._inkling_thor = True
    mod.launch_config = launch_config
    _log("patched inkling_vattn.ops.launch_config -> Thor sm_110a (bs>=4: splits<=3, bn=64, stages=2)")


def patch_kv12s_attn_thor(mod):
    """Thor sm_110a Global KV12S verify attention stock_config: bn=64 (-1.85ms/step at bs=8, -0.34ms/step at bs=1 4K)."""
    if os.environ.get("INKLING_THOR_KV12S_TUNE", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "stock_config", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return

    def stock_config(batch, heads_k, qlen, span, sms):
        import triton

        if qlen > 1:
            block_n = 64
            tiles = triton.cdiv(span, block_n)
            ctas = max(1, batch * heads_k)
            if ctas >= 32:
                splits = max(1, min(3, tiles))
            else:
                splits = max(1, min(triton.cdiv(4 * sms, ctas), 10, tiles))
            return splits, block_n
        return orig(batch, heads_k, qlen, span, sms)

    stock_config.__wrapped__ = orig
    stock_config._inkling_thor = True
    mod.stock_config = stock_config
    _log("patched inkling_kv12s.attention.stock_config -> Thor sm_110a (verify: bn=64, bs>=4 splits<=3, bs<4 splits<=10)")


def patch_kv12s_pressure_thor(mod):
    """Keep Thor's KV12S raw-BF16 fallback cache from saturating with finished radix-cache pages.

    SGLang's radix cache retains finished requests' KV pages until total KV usage nears 2.2M tokens.
    When raw-BF16 fallback slots run low (< 128 free), evict only finished unreferenced radix-cache
    pages so active decode/verify batches stay 100% on fast raw-BF16 reads (-2.0 ms/step at C=8!)
    while keeping full 2.23M-token 12-bit packed capacity for 128K/240K long context.
    """
    if os.environ.get("INKLING_THOR_KV12S_RAW_CACHE", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    cls = getattr(mod, "SideGuard", None)
    if cls is None or getattr(cls, "_inkling_thor_fb_evict", False):
        return
    orig_obs = cls._observe
    orig_rel = cls.relieve

    def _observe(self, rows):
        orig_obs(self, rows)
        try:
            self._thor_fb_free = min(self.fallback - int(r[1]) for r in rows)
        except Exception:
            self._thor_fb_free = None

    def relieve(self, scheduler, running_batch):
        orig_rel(self, scheduler, running_batch)
        fb = getattr(self, "fallback", 0)
        fb_free = getattr(self, "_thor_fb_free", None)
        if fb < 64 or fb_free is None:
            return
        low_water = max(96, fb // 4)
        if fb_free >= low_water:
            return
        tree = getattr(scheduler, "tree_cache", None)
        if tree is None:
            return
        evictable = int(tree.full_evictable_size())
        if evictable <= 0:
            return
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        target_pages = max(64, (low_water + 64) - fb_free)
        tree.evict(EvictParams(num_tokens=min(evictable, target_pages * self.page)))
        flush = getattr(scheduler.token_to_kv_pool_allocator, "flush_deferred_full_frees", None)
        if flush is not None:
            flush()
        self.measure()

    _observe.__wrapped__ = orig_obs
    relieve.__wrapped__ = orig_rel
    cls._observe = _observe
    cls.relieve = relieve
    cls._inkling_thor_fb_evict = True
    _log("patched inkling_kv12s.pressure.SideGuard -> auto-evict unreferenced radix pages on raw-BF16 fallback watermark")


def patch_combine_gate_sink_thor(mod):
    """Replace 1536-CTA Triton combine_gate_sink with 1-CTA-per-token vectorized CUDA thor_combine_gate_sink (-0.60ms C=8)."""
    if os.environ.get("INKLING_THOR_COMBINE_GS", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "combine_gate_sink", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return

    def combine_gate_sink(o_partial, m_partial, l_partial, *, gate, sinks):
        import torch
        from . import thor_pfuse_build

        splits, heads, d = o_partial.shape[0], o_partial.shape[-2], o_partial.shape[-1]
        tokens = o_partial[0].numel() // (heads * d)
        _, batch, qlen, _ = m_partial.shape
        if (
            tokens > 0
            and 1 <= splits <= 16
            and d == 128
            and heads <= 64
            and o_partial.is_cuda
            and o_partial.dtype == torch.float32
            and o_partial.is_contiguous()
            and m_partial.dtype == torch.float32
            and (l_partial is None or (l_partial.dtype == torch.float32 and l_partial.stride() == m_partial.stride()))
            and gate.dtype == torch.bfloat16
            and gate.stride(-1) == 1
            and gate.data_ptr() % 16 == 0
            and gate.stride(0) % 8 == 0
            and sinks.dtype == torch.bfloat16
            and sinks.stride(-1) == 1
            and not torch.compiler.is_compiling()
        ):
            out = torch.empty((tokens, heads * d), device=gate.device, dtype=gate.dtype)
            thor_pfuse_build.load().combine_gate_sink(
                o_partial, m_partial, l_partial, gate, sinks, out, qlen
            )
            return out
        return orig(o_partial, m_partial, l_partial, gate=gate, sinks=sinks)

    combine_gate_sink.__wrapped__ = orig
    combine_gate_sink._inkling_thor = True
    mod.combine_gate_sink = combine_gate_sink
    _log("patched inkling2_attn.combine_gate_sink -> vectorized CUDA thor_combine_gate_sink")


def patch_dfaccept_thor(mod):
    """Replace Triton inkling_dfaccept + FlashInfer OnlineSoftmax with 2-pass vectorized CUDA thor_dfaccept:
    - Fused float4 stats_f32 (with in-register softcap, skips softcap_mask_inplace -0.35ms!)
    - Exact O(K=16) algebraic identity for residual mass r_i = pp - sum_{c in C} min(pp*P(c), Q(c)) (0.002ms!)
    - Fused float4 Philox-4x32-10 race_f32 over ONLY bs bonus rows (0.04ms!)
    Total: ~0.22ms vs 1.25ms (-1.03ms/step on think_load C=8, 100% mathematically exact!).
    """
    if os.environ.get("INKLING_THOR_DFACCEPT_C8", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    if getattr(mod, "_inkling_thor_c8", False):
        return
    import functools
    import itertools

    mod.MIN_BS = int(os.environ.get("INKLING_DFLASH_FUSED_MIN_BS", "4"))
    orig_pw = mod.patch_worker

    _SEED_MIX = 0x9E3779B97F4A7C15
    _SEED_STATE = {"base": None, "cnt": itertools.count(1)}

    def _next_seed():
        import torch

        if _SEED_STATE["base"] is None:
            _SEED_STATE["base"] = int(torch.randint(0, 2**62, (1,), device="cpu"))
        return (_SEED_STATE["base"] + next(_SEED_STATE["cnt"]) * _SEED_MIX) & 0x7FFFFFFFFFFFFFFF

    def eligible(sampling_info, next_token_logits, candidates, cutoff_verify_lens):
        import torch

        if sampling_info is None or not isinstance(next_token_logits, torch.Tensor) or not next_token_logits.is_cuda:
            return False
        if candidates.shape[0] < mod.MIN_BS:
            return False
        if next_token_logits.dim() != 2 or next_token_logits.stride(-1) != 1 or next_token_logits.dtype != torch.float32:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if (
            getattr(sampling_info, "need_top_k_sampling", True)
            or getattr(sampling_info, "need_top_p_sampling", True)
            or getattr(sampling_info, "need_min_p_sampling", True)
            or getattr(sampling_info, "is_all_greedy", False)
        ):
            return False
        temps = getattr(sampling_info, "temperatures", None)
        if not isinstance(temps, torch.Tensor) or temps.numel() != candidates.shape[0]:
            return False
        return mod._tp1()

    def _thor_accept_sparse(
        *,
        candidates,
        target_logits,
        cand_ids,
        q_rows,
        t_temps,
        live_lens,
        block_verification,
        coins,
        v_real,
        cap,
    ):
        import torch
        from . import thor_pfuse_build

        tp = thor_pfuse_build.load()
        bs, S = candidates.shape
        G = S - 1
        V_stride = target_logits.shape[-1]
        dev = target_logits.device
        tl2 = target_logits.reshape(bs * S, V_stride).contiguous()
        cand = cand_ids.reshape(bs, G, -1).to(torch.int64).contiguous()
        qr = q_rows.reshape(bs, G, -1).to(torch.float32).contiguous()
        temps_f = t_temps.reshape(bs).to(torch.float32).contiguous()

        if live_lens is None:
            t_need = torch.ones((bs * S,), dtype=torch.int8, device=dev)
            ll_i64 = None
        else:
            ll_i64 = live_lens[:bs].to(device=dev, dtype=torch.int64).contiguous()
            g = (ll_i64 - 1).clamp(0, G)
            t_need = (torch.arange(S, device=dev)[None, :] <= g[:, None]).reshape(-1).to(torch.int8).contiguous()

        # Pass 1: vectorized float4 CUDA online-softmax stats (with optional fused softcap)
        mt = torch.empty((bs * S,), dtype=torch.float32, device=dev)
        lt = torch.empty((bs * S,), dtype=torch.float32, device=dev)
        tp.dfaccept_stats_f32(tl2, temps_f, t_need, mt, lt, S, int(v_real), float(cap))

        # Pass 2: single-launch fused walk + O(K) residual mass (replaces ~35 eager PyTorch ops -> -0.40ms C=8!)
        tau_i32 = torch.empty((bs,), dtype=torch.int32, device=dev)
        scale = torch.empty((bs,), dtype=torch.float32, device=dev)
        use_q = torch.empty((bs,), dtype=torch.int8, device=dev)
        tp.dfaccept_walk_f32(
            candidates.to(torch.int64).contiguous(),
            tl2,
            mt,
            lt,
            temps_f,
            cand,
            qr,
            coins.to(torch.float32).contiguous(),
            ll_i64,
            tau_i32,
            scale,
            use_q,
            S,
            int(v_real),
            float(cap),
            bool(block_verification),
        )

        # Pass 3: vectorized float4 CUDA Philox race over ONLY bs bonus rows (6.4MB -> 0.04ms!)
        bonus = torch.empty((bs,), dtype=torch.int64, device=dev)
        tp.dfaccept_race_f32(
            tl2,
            mt,
            lt,
            temps_f,
            cand,
            qr,
            tau_i32,
            scale,
            use_q,
            _next_seed(),
            bonus,
            S,
            int(v_real),
            float(cap),
        )
        return tau_i32, bonus, torch.zeros(bs, dtype=torch.int32, device=dev)

    def patch_worker(worker_mod):
        cls = getattr(worker_mod, "DFlashWorkerV2", None)
        orig = getattr(cls, "_selector_sampling_accept", None) if cls is not None else None
        if orig is None or getattr(orig, "_inkling_thor_c8", False):
            return orig_pw(worker_mod)
        base = getattr(orig, "__wrapped__", orig)

        @functools.wraps(base)
        def _selector_sampling_accept(
            self,
            *,
            candidates,
            next_token_logits,
            candidate_ids,
            q_rows,
            sampling_info,
            draft_input,
            cutoff_verify_lens=None,
        ):
            import torch
            from . import certwide_fp8_thor, thor_pfuse_build

            mod.STATE["calls"] += 1
            raw_info = certwide_fp8_thor.STATE.get("raw_f32")
            raw_meta = None
            if raw_info is not None and isinstance(next_token_logits, torch.Tensor):
                if int(next_token_logits.untyped_storage().data_ptr()) == raw_info[0]:
                    raw_meta = (raw_info[1], raw_info[2])
                    certwide_fp8_thor.STATE["raw_f32"] = None
            if not eligible(sampling_info, next_token_logits, candidates, cutoff_verify_lens):
                if raw_meta is not None:
                    thor_pfuse_build.load().softcap_mask_inplace(next_token_logits, raw_meta[0], raw_meta[1])
                return base(
                    self,
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    candidate_ids=candidate_ids,
                    q_rows=q_rows,
                    sampling_info=sampling_info,
                    draft_input=draft_input,
                    cutoff_verify_lens=cutoff_verify_lens,
                )
            bs, block = candidates.shape
            coins = torch.rand((bs, block - 1), dtype=torch.float32, device=candidates.device)
            v_real = raw_meta[0] if raw_meta is not None else int(next_token_logits.shape[-1])
            cap = raw_meta[1] if raw_meta is not None else 0.0
            accept_len, bonus, cap_trim = _thor_accept_sparse(
                candidates=candidates,
                target_logits=next_token_logits,
                cand_ids=candidate_ids[:bs],
                q_rows=q_rows[:bs],
                t_temps=sampling_info.temperatures.view(-1).float(),
                live_lens=cutoff_verify_lens,
                block_verification=bool(getattr(self, "_block_verification", False)),
                coins=coins,
                v_real=v_real,
                cap=cap,
            )
            mod.STATE["fused"] += 1
            return accept_len, bonus, cap_trim

        _selector_sampling_accept._inkling_thor_c8 = True
        setattr(_selector_sampling_accept, mod.MARK, True)
        cls._selector_sampling_accept = _selector_sampling_accept
        _log(f"patched DFlashWorkerV2._selector_sampling_accept -> Thor 2-pass CUDA dfaccept (MIN_BS={mod.MIN_BS}, O(K) mass, fused softcap)")
        return True

    mod.eligible = eligible
    mod.patch_worker = patch_worker
    mod._inkling_thor_c8 = True
    _log(f"patched inkling_dfaccept.patches -> Thor CUDA dfaccept (MIN_BS={mod.MIN_BS})")


def patch_attn_prologue_thor(mod):
    """Enable Thor sm_110a CUDA attention prologue for TP=1 (heads=24, kv_heads=8, padded_group=3|4).

    Stock SGLang _cuda_prologue only accepts kv_heads in (1, 2) and falls back to slow Triton
    _attention_prologue on TP=1 (48 layers: 0.92 ms sum C=1, 1.09 ms sum C=8). Thor's 4-slice
    CUDA prologue uses SM110 mma.sync.aligned.m16n8k16 Tensor Cores and is 100% bit-exact.
    """
    if os.environ.get("INKLING_THOR_CUDA_PROLOGUE", "0").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "_cuda_prologue", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return
    cuda_types = getattr(mod, "_CUDA_TYPES", None)

    def _cuda_prologue(
        q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv,
        k_cache, v_cache, metadata, q_scale, r_scale, rel_proj, outputs, windows,
        k_dynamic, v_dynamic, positions, tau_floor, tau_alpha, thresholds, eps, track,
        shear=None,
    ):
        import torch
        from . import thor_prologue_build

        if heads == 24 and kv_heads == 8 and padded_group in (3, 4) and shear is None:
            q, k, v, rel = outputs
            decode = windows is None
            k_window, v_window = (k_cache, v_cache) if decode else windows
            track_mask, track_indices = track or (None, None)
            dynamic = k_dynamic is not None
            width = k_sconv.shape[0] if dynamic else k_sconv.shape[1]
            tokens = q_in.shape[0]
            rel_extent = int(rel_proj.shape[1])
            tensors = (q_in, k_in, v_in, r_in, k_cache, v_cache, k_window, v_window)
            ok_types = (torch.bfloat16, torch.float32) if cuda_types is None else tuple(cuda_types.keys())
            if (
                tokens > 0
                and d_rel == 16
                and width == 4
                and 128 <= rel_extent <= 2048
                and rel_extent % 128 == 0
                and all(t.dtype == torch.bfloat16 for t in (*tensors, rel_proj, *outputs))
                and k_sconv.dtype in ok_types
                and k_sconv.dtype == v_sconv.dtype
                and k_cache.stride(2) == 1
                and k_cache.stride() == v_cache.stride()
                and (
                    decode
                    or (
                        k_window.stride(3) == 1
                        and k_window.stride() == v_window.stride()
                        and all(s % 2 == 0 for s in k_window.stride()[:3])
                    )
                )
                and rel_proj.is_contiguous()
                and q_scale.dtype == r_scale.dtype
                and q_scale.dtype in ok_types
                and q_scale.is_contiguous()
                and r_scale.is_contiguous()
                and all(t.is_contiguous() for t in outputs)
                and q_in.stride(0) % 8 == 0
                and all(t.data_ptr() % 16 == 0 for t in (q_in, r_in, q_scale, r_scale, rel_proj, *outputs))
                and all(t.data_ptr() % 4 == 0 for t in (k_in, v_in, k_cache, v_cache, k_window, v_window))
                and k_cache.stride(0) % 2 == 0
                and k_cache.stride(1) % 2 == 0
                and metadata["safe_idx"].dtype == torch.int64
                and metadata["cache_mask"].dtype == torch.bool
                and (decode or (metadata["cu"].dtype == torch.int64 and metadata["si"].dtype == torch.int32))
                and (
                    track_mask is None
                    or (
                        track_mask.dtype == torch.bool
                        and track_indices.dtype == torch.int64
                        and track_mask.is_contiguous()
                        and track_indices.is_contiguous()
                    )
                )
                and (positions is None or positions.dtype == torch.int64)
                and (shear is None or (shear[0].dtype == torch.int32 and shear[0].is_contiguous()))
                and (
                    not dynamic
                    or (
                        k_dynamic.dtype in (torch.float32, torch.bfloat16)
                        and k_dynamic.is_contiguous()
                        and v_dynamic.is_contiguous()
                        and k_dynamic.dtype == v_dynamic.dtype
                    )
                )
            ):
                dyn_groups = k_dynamic.shape[0] if (dynamic and k_dynamic.ndim == 3) else 0
                ptr = lambda t: 0 if t is None else int(t.data_ptr())
                thor_prologue_build.load().run_prologue(
                    q_in,
                    int(k_in.data_ptr()),
                    int(v_in.data_ptr()),
                    int(r_in.data_ptr()),
                    int(q_in.stride(0)),
                    int(k_sconv.data_ptr()),
                    int(v_sconv.data_ptr()),
                    int(k_sconv.stride(0)),
                    int(k_sconv.stride(1)),
                    ptr(k_dynamic),
                    ptr(v_dynamic),
                    int(dyn_groups),
                    int(k_cache.data_ptr()),
                    int(v_cache.data_ptr()),
                    int(k_cache.stride(0)),
                    int(k_cache.stride(1)),
                    int(metadata["safe_idx"].data_ptr()),
                    int(metadata["cache_mask"].data_ptr()),
                    ptr(track_mask),
                    ptr(track_indices),
                    0 if decode else int(metadata["cu"].data_ptr()),
                    0 if decode else int(metadata["si"].data_ptr()),
                    ptr(positions),
                    int(q_scale.data_ptr()),
                    int(r_scale.data_ptr()),
                    int(rel_proj.data_ptr()),
                    int(q.data_ptr()),
                    int(k.data_ptr()),
                    int(v.data_ptr()),
                    int(rel.data_ptr()),
                    0 if decode else int(k_window.data_ptr()),
                    0 if decode else int(v_window.data_ptr()),
                    0 if decode else int(k_window.stride(0)),
                    0 if decode else int(k_window.stride(1)),
                    0 if decode else int(k_window.stride(2)),
                    int(tokens),
                    int(rel_extent),
                    int(padded_group),
                    float(thresholds[0]),
                    float(thresholds[1]),
                    float(eps[0]),
                    float(eps[1]),
                    1.0 / float(tau_floor or 1),
                    float(tau_alpha or 0.0),
                    0 if shear is None else int(shear[0].data_ptr()),
                    -1 if shear is None else int(shear[1]),
                    0.0 if shear is None else float(shear[2]),
                    bool(dynamic),
                    positions is not None,
                    bool(decode),
                    k_sconv.dtype == torch.float32,
                    q_scale.dtype == torch.float32,
                    bool(dynamic and k_dynamic.dtype == torch.float32),
                )
                return True
        return orig(
            q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv,
            k_cache, v_cache, metadata, q_scale, r_scale, rel_proj, outputs, windows,
            k_dynamic, v_dynamic, positions, tau_floor, tau_alpha, thresholds, eps, track,
            shear=shear,
        )

    _cuda_prologue.__wrapped__ = orig
    _cuda_prologue._inkling_thor = True
    mod._cuda_prologue = _cuda_prologue
    _log("patched inkling2_attn_prologue._cuda_prologue -> Thor sm_110a 4-slice CUDA prologue (heads=24, kv_heads=8)")


def patch_kv12s_settle_all_thor(mod):
    """Replace 8-layer serial settle (80 launches = 1.14ms) in inkling_kv12s.patch._register_dflash
    with 3-launch fused multi-layer CUDA thor_kv12s_settle_all (~25us -> saves -1.10ms/step on C=1 & C=8!).
    """
    if os.environ.get("INKLING_THOR_KV12S_SETTLE_ALL", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig_reg = getattr(mod, "_register_dflash", None)
    if orig_reg is None or getattr(orig_reg, "_inkling_thor_settle_all", False):
        return
    raw_cache = os.environ.get("INKLING_THOR_KV12S_RAW_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")

    def _register_dflash(worker_mod):
        from inkling_kv12s.pressure import outermost
        from inkling_kv12s.static import view_of
        from inkling_kv12s import device as kv_dev

        _LANE_CACHE = {}

        def _get_lane_lists(view):
            key = id(view)
            cached = _LANE_CACHE.get(key)
            if cached is not None:
                return cached
            lanes = [l for l in view.owned_layers if isinstance(l, kv_dev.DeviceLayer)]
            if not lanes or len(lanes) > 16 or len(lanes) != len(view.owned_layers):
                return None
            first = lanes[0]
            if any(
                (l.pages != first.pages or l.heads != first.heads or l.page_stride != first.page_stride
                 or l.live != first.live or l.fallback_pages != first.fallback_pages
                 or l.overflow.shape[0] != first.overflow.shape[0] or l.force_overflow != first.force_overflow)
                for l in lanes
            ):
                return None
            cached = (
                [l.planes[0] for l in lanes],
                [l.planes[1] for l in lanes],
                [l.planes[2] for l in lanes],
                [l.planes[3] for l in lanes],
                [l.planes[4] for l in lanes],
                [l.planes[5] for l in lanes],
                [l.stage for l in lanes],
                [l.overflow for l in lanes],
                [l.stage_locks for l in lanes],
                [l.overflow_locks for l in lanes],
                [l.fail for l in lanes],
                [l.events for l in lanes],
                first,
            )
            _LANE_CACHE[key] = cached
            return cached

        def settle(original):
            def forward(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
                mode = batch.forward_mode
                decode = not (mode.is_extend() or batch.is_extend_in_batch or mode.is_idle())
                result = original(self, batch, on_publish, grammar_barrier, pp_proxy_tensors)
                view = view_of(self.target_worker.model_runner.token_to_kv_pool)
                commit = getattr(result, "accept_lens", None)
                if view is not None and commit is not None and getattr(self, "_hosts_draft", True) and decode:
                    bs = commit.numel()
                    ids = self._draft_verify_out_cache_loc_buf[:bs]
                    if ids.shape != (bs, int(self.block_size)):
                        raise RuntimeError("inkling_kv12s: unexpected DFLASH verify window")
                    packed = _get_lane_lists(view)
                    if packed is not None and int(self.block_size) <= 32 and ids.is_cuda and commit.is_cuda:
                        from . import thor_pfuse_build

                        sm_l, ex_l, esc_l, off_l, refs_l, flags_l, stg_l, ov_l, sl_l, ol_l, fail_l, ev_l, first = packed
                        thor_pfuse_build.load().kv12s_settle_all(
                            ids.contiguous(),
                            commit.contiguous(),
                            sm_l, ex_l, esc_l, off_l, refs_l, flags_l, stg_l, ov_l, sl_l, ol_l, fail_l, ev_l,
                            int(first.pages), int(first.heads), int(first.page_stride),
                            int(first.overflow.shape[0]), int(kv_dev.STAGE_SHIFT), int(kv_dev.STAGE_MASK),
                            int(kv_dev.CAP), int(kv_dev.CHUNK), int(kv_dev.EXP_LO),
                            int(first.live), int(first.fallback_pages) if raw_cache else 0,
                            bool(first.force_overflow),
                        )
                    else:
                        lanes = list(view.owned_layers)
                        prepared = lanes[0].settle_pages(ids) if lanes else None
                        for lane in lanes:
                            lane.settle(ids, commit, prepared=prepared)
                return result
            return forward

        def probe(original):
            def forward(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
                return outermost(lambda: original(self, batch, on_publish, grammar_barrier, pp_proxy_tensors), batch)
            return forward

        signature = "self batch on_publish grammar_barrier pp_proxy_tensors"
        mod._wrap(worker_mod.DFlashWorkerV2, "forward_batch_generation", signature, settle)
        mod._wrap(worker_mod.DFlashWorkerV2, "forward_batch_generation", signature, probe)
        _log("patched DFlashWorkerV2 kv12s.settle -> 3-launch fused multi-layer CUDA thor_kv12s_settle_all (-1.10ms/step!)")

    _register_dflash.__wrapped__ = orig_reg
    _register_dflash._inkling_thor_settle_all = True
    mod._register_dflash = _register_dflash
    _log("armed inkling_kv12s.patch._register_dflash -> fused multi-layer CUDA settle")


def patch_dfcap_plan_thor(mod):
    """Replace 15-op PyTorch dfcap.plan (272us) with 1-launch CUDA thor_dfcap_plan_slot_m (~10us -> -0.26ms/step!)."""
    if os.environ.get("INKLING_THOR_DFCAP_CUDA", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig_plan = getattr(mod, "plan", None)
    if orig_plan is None or getattr(orig_plan, "_inkling_thor", False):
        return

    def plan(state, *, bs, mode, arg, sampled=None, lo=1, hi=0, context=None):
        import torch
        from . import thor_pfuse_build

        if mode == "policy" and 0 < bs <= state.capacity:
            pol = arg.pol
            th = pol.theta_for(bs)
            if th <= 0:
                if not getattr(state, "src_identity", True):
                    state.src_index.copy_(state.layout.rows)
                    state.src_identity = True
                return None
            feats = state.df
            if (
                pol.features == ("slot", "m")
                and feats is not None
                and feats.m.is_cuda
                and state.live_lens.is_cuda
                and state.src_index.is_cuda
            ):
                stride = int(state.stride)
                hi_eff = int(hi) if hi > 0 else stride
                lo_eff = max(1, int(lo))
                band = int(pol.band_index(bs))
                ctx_t = None
                if arg.ctx_edges is not None and context is not None:
                    ctx_t = context.reshape(-1)[:bs].to(torch.int64).contiguous()
                samp_t = sampled.to(torch.bool).contiguous() if sampled is not None else None
                thor_pfuse_build.load().dfcap_plan_slot_m(
                    feats.m.contiguous(),
                    feats.greedy.contiguous() if samp_t is None else None,
                    samp_t,
                    arg.table.contiguous(),
                    arg.edges["m"].contiguous(),
                    arg.thr.contiguous(),
                    arg.ctx_edges.contiguous() if arg.ctx_edges is not None else None,
                    ctx_t,
                    state.live_lens,
                    state.src_index,
                    int(bs),
                    int(state.capacity),
                    stride,
                    int(pol.gamma),
                    band,
                    len(pol.bands),
                    bool(pol.band_calib),
                    lo_eff,
                    hi_eff,
                )
                state.src_identity = False
                return mod.Cutoff(state.live_lens[:bs], stride)
        return orig_plan(state, bs=bs, mode=mode, arg=arg, sampled=sampled, lo=lo, hi=hi, context=context)

    plan.__wrapped__ = orig_plan
    plan._inkling_thor = True
    mod.plan = plan
    _log("patched inkling_vcap.dfcap.plan -> 1-launch CUDA thor_dfcap_plan_slot_m (-0.26ms/step!)")
