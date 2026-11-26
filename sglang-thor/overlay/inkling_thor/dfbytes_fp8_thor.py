"""Thor sm_110a tcgen05 FP8 DFlash2 drafter linears for M > 16 (C=4 / C=8 / C=16+).

inkling_dfbytes disables MXFP8 above M=16 because Triton W8 is slower than BF16 on GB10.
On Thor sm_110a, cuBLASLt tcgen05 FP8 (torch._scaled_mm, 268.9 TFLOPS) cuts drafter large
linears (o_proj, gate_up, down) by ~1.46 ms/step at M=64 (C=8) with zero target math impact.
"""
import functools
import os
import sys

_LOGGED = False


def _log(msg: str):
    sys.stderr.write(f"[inkling_thor.dfbytes_fp8 pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _quant_weight_fp8_row(w):
    import torch

    wf = w.float()
    sc = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 448.0).contiguous()
    w_fp8 = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # _scaled_mm wants B as column-major [K, N] (i.e. [N, K].t()) and scale_b [1, N]
    return w_fp8.t(), sc.view(1, -1).contiguous()


def _quant_weight_nvfp4(w):
    import torch
    import flashinfer

    wc = w.contiguous()
    w_gs = (2688.0 / wc.abs().amax().float().clamp(min=1e-6)).reshape(1)
    wq, ws = flashinfer.fp4_quantize(wc, w_gs, sf_vec_size=16, is_sf_swizzled_layout=True)
    return wq.t(), ws.t(), w_gs


def _nvfp4_linear(x2, nv4_pack):
    import torch
    import flashinfer

    wq_t, ws_t, w_gs = nv4_pack
    x_gs = (2688.0 / x2.abs().amax().float().clamp(min=1e-6)).reshape(1)
    xq, xs = flashinfer.fp4_quantize(x2, x_gs, sf_vec_size=16, is_sf_swizzled_layout=True)
    alpha = (1.0 / (x_gs * w_gs)).reshape(1)
    return flashinfer.mm_fp4(xq, wq_t, xs, ws_t, alpha, torch.bfloat16, backend="cutlass")


def patch_dfbytes_fp8(mod):
    """Wrap inkling_dfbytes.patches.{prepare_layers,build_hot,hot_logits} for Thor sm_110a tcgen05 FP8/NVFP4."""
    if os.environ.get("INKLING_THOR_DRAFT_FP8", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig_prep = getattr(mod, "prepare_layers", None)
    if orig_prep is None or getattr(orig_prep, "_inkling_thor_fp8", False):
        return
    min_elems = int(os.environ.get("INKLING_THOR_DRAFT_FP8_MIN_ELEMS", str(2304 * 4096)))
    nv4_mode = os.environ.get("INKLING_THOR_DRAFT_NVFP4", "gate_up").strip().lower()
    nv4_max_m = int(os.environ.get("INKLING_THOR_DRAFT_NVFP4_MAX_M", "16"))
    nv4_layers = nv4_mode in ("1", "on", "true", "mlp", "mlp_o", "mlp_o_hot", "all", "all_hot", "gate_up", "gate_up_hot", "gate_up_q")
    nv4_only_gate_up = nv4_mode in ("gate_up", "gate_up_hot")
    nv4_only_mlp = nv4_mode in ("mlp",)
    nv4_gate_up_q = nv4_mode in ("gate_up_q",)
    nv4_include_qkv = nv4_mode in ("all", "all_hot")
    nv4_hot = nv4_mode in ("1", "on", "true", "hot", "mlp_o_hot", "all_hot", "gate_up_hot")
    hot6bit_on = os.environ.get("INKLING_THOR_HOT6BIT", "0").strip().lower() not in ("0", "off", "false", "no")

    @functools.wraps(orig_prep)
    def prepare_layers(model):
        import torch
        from inkling_draftbytes import patches as dbp
        from . import thor_pfuse_build

        out = orig_prep(model)
        attached = 0
        attached_nv4 = 0
        total_bytes = 0
        total_nv4_bytes = 0
        # Walk all modules with _idb_w8 attached by _prepare_draftmx8
        for name, m in model.layers.named_modules():
            pack = getattr(m, "_idb_w8", None)
            w = getattr(m, "weight", None)
            if (
                pack is None
                or not isinstance(w, torch.Tensor)
                or w.dim() != 2
                or w.dtype != torch.bfloat16
                or not w.is_cuda
            ):
                continue
            lname = name.lower()
            is_qkv = any(k in lname for k in ("qkv", "q_proj", "k_proj", "v_proj"))
            if "conv" in lname:
                continue
            n, k = int(w.shape[0]), int(w.shape[1])
            if n * k < min_elems or n % 16 != 0 or k % 64 != 0:
                continue
            is_gate_up = ("gate" in lname or "up" in lname) and "down" not in lname
            is_mlp = is_gate_up or ("down" in lname)
            is_q_only = "q_proj" in lname
            if nv4_layers and (
                is_mlp if nv4_only_mlp
                else ((is_gate_up or is_q_only) if nv4_gate_up_q
                      else (is_gate_up if nv4_only_gate_up else (nv4_include_qkv or not is_qkv)))
            ):
                nv4 = _quant_weight_nvfp4(w.data)
                m._thor_nv4 = nv4
                attached_nv4 += 1
                total_nv4_bytes += nv4[0].numel() + nv4[1].numel()
            if True:
                w_fp8_t, w_sc = _quant_weight_fp8_row(w.data)
                min_m_fp8 = int(os.environ.get("INKLING_THOR_DRAFT_FP8_MIN_M", "8"))
                m._thor_fp8 = (w_fp8_t, w_sc, min_m_fp8)
                attached += 1
                total_bytes += w_fp8_t.numel()

            qm = m.quant_method
            if not getattr(qm, "_inkling_thor_fp8_wrapped", False):
                orig_apply = qm.apply

                def _make_apply(prev):
                    def apply(self_qm, layer, x, bias=None):
                        nv4 = getattr(layer, "_thor_nv4", None)
                        if (
                            nv4 is not None
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.ndim >= 2
                        ):
                            k_dim = x.shape[-1]
                            rows = x.numel() // k_dim
                            if 8 <= rows <= nv4_max_m and rows % 8 == 0:
                                x2 = x.reshape(rows, k_dim).contiguous()
                                y = _nvfp4_linear(x2, nv4)
                                if bias is not None:
                                    y = y + bias
                                return y.view(*x.shape[:-1], nv4[0].shape[1])
                        fp8 = getattr(layer, "_thor_fp8", None)
                        if (
                            fp8 is not None
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and x.ndim >= 2
                        ):
                            k_dim = x.shape[-1]
                            rows = x.numel() // k_dim
                            w_t, w_s, min_m = fp8
                            if rows >= min_m and torch.cuda.is_current_stream_capturing():
                                mp = ((rows + 15) // 16) * 16
                                x2 = x.reshape(rows, k_dim).contiguous()
                                x_fp8 = torch.empty((mp, k_dim), dtype=torch.float8_e4m3fn, device=x.device)
                                x_sc = torch.empty((mp, 1), dtype=torch.float32, device=x.device)
                                thor_pfuse_build.load().quant_fp8_row(x2, x_fp8, x_sc)
                                y = torch._scaled_mm(
                                    x_fp8, w_t, scale_a=x_sc, scale_b=w_s, out_dtype=torch.bfloat16
                                )
                                if mp != rows:
                                    y = y[:rows]
                                if bias is not None:
                                    y = y + bias
                                return y.view(*x.shape[:-1], w_t.shape[1])
                        return prev(layer, x, bias)

                    return apply

                import types

                qm.apply = types.MethodType(_make_apply(orig_apply), qm)
                qm._inkling_thor_fp8_wrapped = True
        if attached_nv4:
            _log(f"armed tcgen05 NVFP4 (mode={nv4_mode}) on {attached_nv4} drafter linears ({total_nv4_bytes / 1e6:.1f} MB)")
        elif attached:
            _log(f"armed tcgen05 FP8 on {attached} large drafter linears for M>16 ({total_bytes / 1e6:.1f} MB)")

        # Disabled by default: quantizing drafter fc degrades DFlash2 accept_len by -5% to -7% (only saves 0.14ms).
        if os.environ.get("INKLING_THOR_DRAFT_FC_QUANT", "0").strip().lower() not in ("0", "off", "false", "no"):
            fc = getattr(model, "fc", None)
            fc_w = getattr(fc, "weight", None) if fc is not None else None
            if (
                isinstance(fc_w, torch.Tensor)
                and fc_w.dim() == 2
                and fc_w.dtype == torch.bfloat16
                and fc_w.is_cuda
                and fc_w.shape[0] % 32 == 0
                and fc_w.shape[1] % 128 == 0
                and getattr(fc, "bias", None) is None
                and not getattr(model, "_thor_fc_patched", False)
            ):
                from inkling_draftbytes import ops as db_ops, quant as db_quant, w8gemv as db_w8g

                mode = dbp.STATE.opts.draftmx8
                fc_pack = db_quant.quantize_mode(fc_w.data, mode)
                fc_w8g = db_w8g.choose_cfg(fc_pack.n, fc_pack.k, dbp.STATE.opts.w8gemv_cfg) if db_w8g.eligible_pack(fc_pack) else 0
                fc_fp8_t, fc_fp8_sc = _quant_weight_fp8_row(fc_w.data)
                fc_k = int(fc_w.shape[1])
                orig_proj = model.project_target_hidden

                def _project_target_hidden_thor(self_m, target_hidden):
                    if (
                        target_hidden.is_cuda
                        and target_hidden.dtype == torch.bfloat16
                        and target_hidden.ndim == 2
                        and int(target_hidden.shape[1]) == fc_k
                    ):
                        rows = int(target_hidden.shape[0])
                        if 1 <= rows <= 16:
                            if fc_w8g and rows <= db_w8g.MAX_ROWS:
                                projected = db_w8g.linear(target_hidden, fc_pack, None, fc_w8g)
                            else:
                                projected = db_ops.w8_linear(target_hidden, fc_pack, None, torch.bfloat16)
                            return self_m.hidden_norm(projected)
                        if 17 <= rows <= 256:
                            mp = ((rows + 15) // 16) * 16
                            x2 = target_hidden.contiguous()
                            x_fp8 = torch.empty((mp, fc_k), dtype=torch.float8_e4m3fn, device=x2.device)
                            x_sc = torch.empty((mp, 1), dtype=torch.float32, device=x2.device)
                            thor_pfuse_build.load().quant_fp8_row(x2, x_fp8, x_sc)
                            y = torch._scaled_mm(
                                x_fp8, fc_fp8_t, scale_a=x_sc, scale_b=fc_fp8_sc, out_dtype=torch.bfloat16
                            )
                            if mp != rows:
                                y = y[:rows]
                            return self_m.hidden_norm(y)
                    return orig_proj(target_hidden)

                import types

                model._thor_fc_pack = fc_pack
                model._thor_fc_fp8 = (fc_fp8_t, fc_fp8_sc)
                model.project_target_hidden = types.MethodType(_project_target_hidden_thor, model)
                model._thor_fc_patched = True
                _log(
                    f"armed block-32 MXFP8 (M<=16) + tcgen05 FP8 (M=17..256) on drafter fc {tuple(fc_w.shape)} "
                    f"({fc_w.numel() * 2 / 1e6:.1f} MB BF16 -> {fc_pack.nbytes() / 1e6:.1f} MB)"
                )
        return out

    prepare_layers._inkling_thor_fp8 = True
    mod.prepare_layers = prepare_layers

    # Direct BF16 -> NVFP4 hot64k plane (0.598->0.343ms C=1, 0.832->0.373ms C=8!)
    if nv4_hot:
        orig_bh = getattr(mod, "build_hot", None)
        if orig_bh is not None and not getattr(orig_bh, "_inkling_thor_nv4", False):
            @functools.wraps(orig_bh)
            def build_hot_nv4(model, lm_head):
                import torch

                hot = orig_bh(model, lm_head)
                w = getattr(lm_head, "weight", None)
                if (
                    isinstance(w, torch.Tensor)
                    and w.is_cuda
                    and w.dtype == torch.bfloat16
                    and hot.pack.n % 16 == 0
                    and hot.pack.k % 64 == 0
                ):
                    rows_bf16 = w.index_select(0, hot.ids64)
                    hot.pack._thor_nv4 = _quant_weight_nvfp4(rows_bf16)
                    del rows_bf16
                    nb = hot.pack._thor_nv4[0].numel() + hot.pack._thor_nv4[1].numel()
                    _log(f"armed direct BF16->NVFP4 hot plane: {hot.n} ids ({nb / 1e6:.1f} MB, 0.34ms C=1 / 0.37ms C=8)")
                return hot

            build_hot_nv4._inkling_thor_nv4 = True
            mod.build_hot = build_hot_nv4

    # Direct 6-bit INT6-g192 tcgen05 hot64k plane (~0.50ms C=1 & ~0.56ms C=8 vs 0.60/0.65ms hot8, higher top-1 acc!)
    if hot6bit_on and not nv4_hot:
        orig_bh6 = getattr(mod, "build_hot", None)
        if orig_bh6 is not None and not getattr(orig_bh6, "_inkling_thor_hot6", False):
            @functools.wraps(orig_bh6)
            def build_hot_6bit(model, lm_head):
                import torch
                from inkling_cert import quant as cq

                hot = orig_bh6(model, lm_head)
                w = getattr(lm_head, "weight", None)
                if (
                    isinstance(w, torch.Tensor)
                    and w.is_cuda
                    and w.dtype == torch.bfloat16
                    and hot.pack.n % 128 == 0
                    and hot.pack.k == 2304
                ):
                    V = int(hot.pack.n)
                    num_nblk = V // 128
                    ntiles = V // 8
                    ncta = V // 16
                    rows_bf16 = w.index_select(0, hot.ids64).contiguous()
                    tbl = cq.build_tables(rows_bf16)
                    del rows_bf16
                    q_wide = (
                        tbl["q"]
                        .view(ntiles, 12, 3, 384)
                        .view(num_nblk, 16, 12, 3, 384)
                        .permute(0, 2, 3, 1, 4)
                        .contiguous()
                    )
                    sc_c = tbl["sc"].view(12, ncta, 16).permute(1, 0, 2).contiguous()
                    sc_w = (
                        sc_c.view(num_nblk, 8, 12, 16)
                        .permute(0, 2, 1, 3)
                        .contiguous()
                        .view(num_nblk, 12, 128)
                    )
                    del tbl, sc_c
                    hot.pack._thor_hot6 = (q_wide, sc_w)
                    nb = q_wide.numel() + sc_w.numel() * 2
                    _log(
                        f"armed tcgen05 INT6-g192 hot64k plane: {hot.n} ids "
                        f"({nb / 1e6:.1f} MB, ~0.50ms C=1 / ~0.56ms C=8)"
                    )
                return hot

            build_hot_6bit._inkling_thor_hot6 = True
            mod.build_hot = build_hot_6bit

    # Exact Thor Triton tile override for hot8 at M > 16 (+ tcgen05 INT6-g192 / NVFP4 hot plane dispatch when armed)
    if os.environ.get("INKLING_THOR_HOT8_TUNE", "1").strip().lower() not in ("0", "off", "false", "no"):
        orig_hot = getattr(mod, "hot_logits", None)
        if orig_hot is not None and not getattr(orig_hot, "_inkling_thor_hot8_tune", False):
            def hot_logits_thor_tune(h, pack):
                import torch

                hot6 = getattr(pack, "_thor_hot6", None)
                if hot6 is None:
                    lazy_nb = getattr(pack, "_thor_hot6_lazy", 0)
                    if lazy_nb:
                        from . import certwide_fp8_thor

                        head = certwide_fp8_thor.STATE.get("head")
                        if head is not None and head.cw_bufs is not None:
                            hot6 = (head.cw_bufs["q"][:lazy_nb], head.cw_bufs["sc_w"][:lazy_nb])
                            pack._thor_hot6 = hot6
                            pack._thor_hot6_lazy = 0
                if (
                    hot6 is not None
                    and h.is_cuda
                    and h.dtype == torch.bfloat16
                    and h.ndim == 2
                    and 1 <= h.shape[0] <= 128
                    and h.shape[1] == 2304
                ):
                    from . import thor_bf16x_build

                    x2 = h if h.stride(-1) == 1 else h.contiguous()
                    out = torch.empty((x2.shape[0], pack.n), dtype=torch.bfloat16, device=x2.device)
                    thor_bf16x_build.load().hot64k_6bit_tcgen05(x2, hot6[0], hot6[1], out, 20)
                    return out

                nv4 = getattr(pack, "_thor_nv4", None)
                if (
                    nv4 is not None
                    and h.is_cuda
                    and h.dtype == torch.bfloat16
                    and h.ndim == 2
                    and 8 <= h.shape[0] <= nv4_max_m
                    and h.shape[0] % 8 == 0
                ):
                    x2 = h if h.stride(-1) == 1 else h.contiguous()
                    return _nvfp4_linear(x2, nv4)
                if (
                    pack.scale_kind == 1
                    and h.is_cuda
                    and h.dtype == torch.bfloat16
                    and h.ndim == 2
                    and h.shape[0] > 16
                    and pack.k % 128 == 0
                ):
                    from inkling_draftbytes import _triton as db_t

                    x2 = h if h.stride(-1) == 1 else h.contiguous()
                    out = torch.empty((x2.shape[0], pack.n), dtype=torch.bfloat16, device=x2.device)
                    db_t.w8_mm(x2, pack, None, out, bn=64, bk=128, num_warps=8, num_stages=2)
                    return out
                return orig_hot(h, pack)

            hot_logits_thor_tune.__wrapped__ = orig_hot
            hot_logits_thor_tune._inkling_thor_hot8_tune = True
            mod.hot_logits = hot_logits_thor_tune
            _log("patched inkling_dfbytes.patches.hot_logits -> Thor NVFP4/M>16 tile")

    # Disabled by default: per-row FP8 on draft hidden states h in hot_logits degrades C=8 accept_len by -0.20 (-6%)!
    if os.environ.get("INKLING_THOR_HOT_LOGITS_FP8", "0").strip().lower() not in ("0", "off", "false", "no"):
        orig_hot = getattr(mod, "hot_logits", None)
        if orig_hot is not None and not getattr(orig_hot, "_inkling_thor_fp8", False):
            def hot_logits_thor(h, pack):
                import torch
                from . import thor_pfuse_build

                if (
                    pack.scale_kind == 1
                    and pack.group == pack.k
                    and h.is_cuda
                    and h.dtype == torch.bfloat16
                    and h.ndim == 2
                    and h.shape[0] > 16
                    and pack.n % 16 == 0
                    and pack.k % 16 == 0
                ):
                    rows = int(h.shape[0])
                    mp = ((rows + 15) // 16) * 16
                    x2 = h.contiguous()
                    x_fp8 = torch.empty((mp, pack.k), dtype=torch.float8_e4m3fn, device=x2.device)
                    x_sc = torch.empty((mp, 1), dtype=torch.float32, device=x2.device)
                    thor_pfuse_build.load().quant_fp8_row(x2, x_fp8, x_sc)
                    y = torch._scaled_mm(
                        x_fp8, pack.q.t(), scale_a=x_sc, scale_b=pack.scale.view(1, -1), out_dtype=torch.bfloat16
                    )
                    return y[:rows] if mp != rows else y
                return orig_hot(h, pack)

            hot_logits_thor.__wrapped__ = orig_hot
            hot_logits_thor._inkling_thor_fp8 = True
            mod.hot_logits = hot_logits_thor
            _log("patched inkling_dfbytes.patches.hot_logits -> zero-VRAM tcgen05 FP8 for M>16 (-0.30ms C=8)")

    _log("patched inkling_dfbytes.patches.prepare_layers -> Thor tcgen05 FP8 (o_proj/mlp M>16; fc/kv/hot clean)")


def patch_dflash_fused_kv_fp8(mod):
    """Opt-in quantize DFlash2 flat_kv_weight (disabled by default: hurts DFlash2 accept_len by -5%!)."""
    if os.environ.get("INKLING_THOR_DRAFT_KV_QUANT", "0").strip().lower() in ("0", "off", "false", "no"):
        return
    orig_get = getattr(mod, "_get_fused_kv_materialize_helper", None)
    if orig_get is None or getattr(orig_get, "_inkling_thor_kv", False):
        return

    @functools.wraps(orig_get)
    def _get_fused_kv_materialize_helper():
        cls = orig_get()
        if getattr(cls, "_inkling_thor_kv", False):
            return cls
        orig_init = cls.__init__
        orig_mat = cls.materialize

        @functools.wraps(orig_init)
        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            import torch

            w = getattr(self, "flat_kv_weight", None)
            self._thor_kv_pack = None
            self._thor_kv_w8g = 0
            self._thor_kv_fp8 = None
            if (
                isinstance(w, torch.Tensor)
                and w.dim() == 2
                and w.dtype == torch.bfloat16
                and w.is_cuda
                and w.shape[0] % 32 == 0
                and w.shape[1] % 128 == 0
            ):
                try:
                    from inkling_draftbytes import patches as dbp, quant as db_quant, w8gemv as db_w8g

                    if dbp.STATE.opts is not None:
                        pack = db_quant.quantize_mode(w.data, dbp.STATE.opts.draftmx8)
                        w8g = db_w8g.choose_cfg(pack.n, pack.k, dbp.STATE.opts.w8gemv_cfg) if db_w8g.eligible_pack(pack) else 0
                        fp8_t, fp8_sc = _quant_weight_fp8_row(w.data)
                        self._thor_kv_pack = pack
                        self._thor_kv_w8g = w8g
                        self._thor_kv_fp8 = (fp8_t, fp8_sc, int(w.shape[1]))
                        _log(
                            f"armed block-32 MXFP8 (M<=16) + tcgen05 FP8 (M=17..256) on drafter flat_kv_weight {tuple(w.shape)} "
                            f"({w.numel() * 2 / 1e6:.1f} MB BF16 -> {pack.nbytes() / 1e6:.1f} MB)"
                        )
                except Exception as exc:
                    _log(f"flat_kv_weight quant skipped: {exc}")

        @functools.wraps(orig_mat)
        def materialize(self, ctx_hidden, positions, write_layer_kv):
            import torch
            from . import thor_pfuse_build

            pack = getattr(self, "_thor_kv_pack", None)
            fp8 = getattr(self, "_thor_kv_fp8", None)
            total_ctx = int(ctx_hidden.shape[0])
            if (
                total_ctx == 0
                or pack is None
                or fp8 is None
                or total_ctx > 256
                or not ctx_hidden.is_cuda
                or ctx_hidden.dtype != torch.bfloat16
            ):
                return orig_mat(self, ctx_hidden, positions, write_layer_kv)

            if positions.ndim != 1:
                positions = positions.reshape(-1)
            if ctx_hidden.device != self.device:
                ctx_hidden = ctx_hidden.to(self.device, non_blocking=True)
            if positions.device != self.device:
                positions = positions.to(device=self.device, dtype=torch.int64, non_blocking=True)
            elif positions.dtype != torch.int64:
                positions = positions.to(torch.int64)

            max_position = (
                self.max_position_hint if self.max_position_hint is not None else int(positions.max().item())
            )
            cos_sin_cache = self._ensure_rope_cache(max_position)
            self._ensure_workspace(total_ctx, ctx_hidden.dtype)

            if total_ctx <= 16:
                from inkling_draftbytes import ops as db_ops, w8gemv as db_w8g

                if self._thor_kv_w8g and total_ctx <= db_w8g.MAX_ROWS:
                    proj_out_2d = db_w8g.linear(ctx_hidden, pack, None, self._thor_kv_w8g)
                else:
                    proj_out_2d = db_ops.w8_linear(ctx_hidden, pack, None, torch.bfloat16)
            else:
                fp8_t, fp8_sc, kv_k = fp8
                mp = ((total_ctx + 15) // 16) * 16
                x2 = ctx_hidden.contiguous()
                x_fp8 = torch.empty((mp, kv_k), dtype=torch.float8_e4m3fn, device=x2.device)
                x_sc = torch.empty((mp, 1), dtype=torch.float32, device=x2.device)
                thor_pfuse_build.load().quant_fp8_row(x2, x_fp8, x_sc)
                proj_out_2d = torch._scaled_mm(
                    x_fp8, fp8_t, scale_a=x_sc, scale_b=fp8_sc, out_dtype=torch.bfloat16
                )
                if mp != total_ctx:
                    proj_out_2d = proj_out_2d[:total_ctx]

            proj_out = proj_out_2d.view(total_ctx, self.n_layers, self.layer_out_dim)
            tmp_k = self._k_workspace[:, :total_ctx]
            tmp_v = self._v_workspace[:, :total_ctx]
            import sys

            helper_mod = sys.modules[cls.__module__]
            cache_k, cache_v = helper_mod._fused_norm_rope_stacked(
                proj_out,
                self.k_norm_weights,
                self.eps_values,
                cos_sin_cache,
                positions,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_dim,
                k_out=tmp_k,
                v_out=tmp_v,
            )
            for layer_idx in range(self.n_layers):
                write_layer_kv(layer_idx, cache_k[layer_idx], cache_v[layer_idx])

        cls.__init__ = __init__
        cls.materialize = materialize
        cls._inkling_thor_kv = True
        return cls

    _get_fused_kv_materialize_helper._inkling_thor_kv = True
    mod._get_fused_kv_materialize_helper = _get_fused_kv_materialize_helper
    _log("patched dflash_worker_v2._get_fused_kv_materialize_helper -> MXFP8/FP8 flat_kv_weight")
