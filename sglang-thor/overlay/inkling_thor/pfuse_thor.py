"""Hook inkling_pfuse.{mix,layer} & inkling_phoist.phoist to use Thor sm_110a CUDA + cuBLAS kernels:
- resnorm: single-pass 288-thread uint4 CUDA (2.94x faster)
- bank_stats: 12-layer fused single-pass CUDA (3.10x faster)
- bank_down + down_visit: cuBLAS BF16 GEMMs (140 TFLOPS, eliminates 38.4 ms of Triton!)
- mix1_hoist: cuBLAS bmm + single-pass CUDA mix_apply (2.2x faster)
- mlp_input: fuse mlp_norm directly into 1-pass mix_apply (eliminates 13.4 ms RMSNormFwd + FP32 intermediate!)
"""
import os
import sys

_GF_CACHE = {}
_DOWN_MSG_CACHE = {}
_DOWN_DEST_CACHE = {}
_WN_CACHE = {}


def _get_norm_weights(norm_weights, D):
    """Cache stacked [nm, D] contiguous BF16 norm weight tensor (eliminates 72 GPU copies/step!)."""
    import torch

    if norm_weights is None:
        return None
    if len(norm_weights) == 1:
        w0 = norm_weights[0]
        if w0.is_contiguous():
            return w0.view(1, D)
    key = tuple(w.data_ptr() for w in norm_weights)
    wn = _WN_CACHE.get(key)
    if wn is None:
        wn = torch.stack([w.reshape(D) for w in norm_weights]).contiguous()
        if not torch.cuda.is_current_stream_capturing():
            _WN_CACHE[key] = wn
    return wn


def _log(msg):
    sys.stderr.write(f"[inkling_thor.pfuse pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _get_gf_weight(gain, forget):
    """Cache stacked [NM, R, 2*D] contiguous BF16 matrix for cuBLAS bmm (CUDA-graph safe)."""
    import torch

    key = (gain.data_ptr(), forget.data_ptr(), gain.shape)
    w = _GF_CACHE.get(key)
    if w is None:
        w = torch.cat([gain, forget], dim=1).transpose(1, 2).contiguous()
        if not torch.cuda.is_current_stream_capturing():
            _GF_CACHE[key] = w
    return w


def _get_down_msg_weight(down_all):
    """Cache message-half [2304, 12*4*64=3072] transposed BF16 matrix for ONE cuBLAS GEMM over all 12 layers!"""
    import torch

    key = (down_all.data_ptr(), down_all.shape)
    w = _DOWN_MSG_CACHE.get(key)
    if w is None:
        # down_all: [12, 4, 64, 4608] -> msg half [:, :, :, 2304:] -> [3072, 2304] -> transpose [2304, 3072]
        w = down_all[:, :, :, 2304:].reshape(48 * 64, 2304).t().contiguous()
        if not torch.cuda.is_current_stream_capturing():
            _DOWN_MSG_CACHE[key] = w
    return w


def _get_down_dest_weight(down_slice, shared):
    """Cache dest-half weight for cuBLAS GEMM:
    - shared (NQS=1, NM=3) or NM=1: [2304, NM*64] for torch.mm(normed[0], w)
    - unshared (NQS=3, NM=3): [3, 2304, 64] for torch.bmm(normed, w)
    """
    import torch

    key = (down_slice.data_ptr(), down_slice.shape, shared)
    w = _DOWN_DEST_CACHE.get(key)
    if w is None:
        nm, r, _ = down_slice.shape
        d_half = down_slice[:, :, :2304]  # [nm, r, 2304]
        if shared or nm == 1:
            w = d_half.reshape(nm * r, 2304).t().contiguous()  # [2304, nm*r]
        else:
            w = d_half.transpose(1, 2).contiguous()  # [nm, 2304, r]
        if not torch.cuda.is_current_stream_capturing():
            _DOWN_DEST_CACHE[key] = w
    return w


def patch_pfuse_mix(mod):
    """Replace inkling_pfuse.mix.resnorm with single-pass Thor CUDA kernel (2.94x faster at 8K)."""
    orig = getattr(mod, "resnorm", None)
    if orig is None or getattr(orig, "_inkling_thor", False):
        return

    def resnorm(sources, addend, queries, weights, eps_norm, normalize_values, out=None):
        import torch
        from . import thor_pfuse_build

        nq = queries.shape[0]
        tokens = sources[0].shape[0]
        if (
            tokens > 0
            and nq in (1, 3)
            and 1 <= len(sources) <= 8
            and queries.shape[1] == 2304
            and queries.is_cuda
            and queries.dtype == torch.float32
            and queries.is_contiguous()
        ):
            y = out if out is not None else torch.empty((nq, tokens, 2304), dtype=torch.bfloat16, device=sources[0].device)
            thor_pfuse_build.load().resnorm(
                list(sources),
                addend,
                queries,
                list(weights),
                y,
                mod.EPS_ATTN_RES,
                float(eps_norm),
                bool(normalize_values),
            )
            return y
        return orig(sources, addend, queries, weights, eps_norm, normalize_values, out=out)

    resnorm.__wrapped__ = orig
    resnorm._inkling_thor = True
    mod.resnorm = resnorm
    _log("patched inkling_pfuse.mix.resnorm -> Thor single-pass CUDA (2.9x faster)")


def patch_pfuse_layer(mod):
    """Fuse mlp_norm directly into 1-pass Thor mix_apply (eliminates 13.4ms RMSNormFwd + FP32 intermediate)."""
    orig_mlp = getattr(mod, "_fused_mlp_input", None)
    orig_attn = getattr(mod, "_fused_attention_input", None)
    if orig_mlp is None or orig_attn is None or getattr(orig_mlp, "_inkling_thor", False):
        return
    loopmix_min_rows = int(os.environ.get("INKLING_THOR_PFUSE_MIN_ROWS", "32"))
    loopmix_verify_min_rows = int(os.environ.get("INKLING_THOR_PFUSE_VERIFY_MIN_ROWS", "8"))
    resnorm_min_rows = int(os.environ.get("INKLING_THOR_RESNORM_MIN_ROWS", "8"))
    _is_verify = [False]

    def _cur_loopmix_min():
        return loopmix_verify_min_rows if _is_verify[0] else loopmix_min_rows

    def _fused_attention_input(self, state, messages, mix):
        if messages is not None and state.partial.shape[0] < _cur_loopmix_min():
            return None
        return orig_attn(self, state, messages, mix)

    def _fused_mlp_input(self, state, attention, messages, mix):
        if messages is not None:
            if state.partial.shape[0] < _cur_loopmix_min():
                return None
            if "loopmix" in mod.CFG["levers"]:
                attn_res = state.attn_res
                if attn_res.is_block_boundary(self.layer_id):
                    sources, addend = [*state.blocks, state.partial, attention], None
                else:
                    sources, addend = [*state.blocks, state.partial], attention
                if not mix._check_sources(sources, (addend,)):
                    return None
                queries = mod._state_query(attn_res, "mlp", self.layer_id)
                layer = self.layer_id - self.config.loop_core_layers.start
                down, gain, forget = (w[3:4] for w in self.controller_weights)
                bank = messages.blocks
                if len(bank) != mix.NBP or not mix._check_sources(bank) or bank[0].shape != state.partial.shape:
                    return None
                return mix.loop_mix(
                    sources,
                    addend,
                    queries,
                    attn_res.normalize_values,
                    bank,
                    messages.scaled_queries[layer, 3:4],
                    down,
                    gain,
                    forget,
                    norm_weights=[self.mlp_norm.weight],
                    eps_norm=self.mlp_norm.eps,
                )[0]
        return orig_mlp(self, state, attention, messages, mix)

    _fused_attention_input.__wrapped__ = orig_attn
    _fused_attention_input._inkling_thor = True
    _fused_mlp_input.__wrapped__ = orig_mlp
    _fused_mlp_input._inkling_thor = True
    mod._fused_attention_input = _fused_attention_input
    mod._fused_mlp_input = _fused_mlp_input
    _log(f"patched inkling_pfuse.layer -> fused 1-pass mlp_norm (resnorm>={resnorm_min_rows}, loopmix>={loopmix_min_rows})")

    # Enable Thor single-pass CUDA resnorm (M>=8) + loop_mix_hoisted (M>=32) on TARGET_VERIFY & short EXTEND!
    if os.environ.get("INKLING_THOR_PFUSE_VERIFY", "1").strip().lower() not in ("0", "off", "false", "no"):
        orig_mf = getattr(mod, "make_forward", None)
        if orig_mf is not None and not getattr(orig_mf, "_inkling_thor_verify", False):
            min_r = min(resnorm_min_rows, loopmix_min_rows, loopmix_verify_min_rows)

            def make_forward(module, stock_forward):
                from sglang.srt.model_executor.forward_mode import ForwardMode

                fn = orig_mf(module, stock_forward)
                mod._MODES = (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.TARGET_VERIFY)
                mod.CFG["min_rows"] = min(int(mod.CFG.get("min_rows", 512)), min_r)

                def _wrapped_forward(self_l, state, positions, forward_batch, pass_idx, messages):
                    prev_v = _is_verify[0]
                    _is_verify[0] = (getattr(forward_batch, "forward_mode", None) == ForwardMode.TARGET_VERIFY)
                    try:
                        return fn(self_l, state, positions, forward_batch, pass_idx, messages)
                    finally:
                        _is_verify[0] = prev_v

                _wrapped_forward.__wrapped__ = fn
                _log(
                    f"enabled Thor CUDA pfuse+phoist on TARGET_VERIFY(loopmix>={loopmix_verify_min_rows}) "
                    f"& EXTEND(loopmix>={loopmix_min_rows}, resnorm>={resnorm_min_rows})"
                )
                return _wrapped_forward

            make_forward._inkling_thor_verify = True
            mod.make_forward = make_forward


def patch_phoist(mod):
    """Replace bank_stats, bank_down, stats_dest, down_visit, and mix1_hoist with Thor CUDA + cuBLAS."""
    orig_prep = getattr(mod, "prepare", None)
    orig_mix = getattr(mod, "loop_mix_hoisted", None)
    if orig_prep is None or orig_mix is None or getattr(orig_mix, "_inkling_thor", False):
        return

    def prepare(bank, scaled_queries, down_all, tokens, variant=None):
        import torch
        from . import thor_pfuse_build

        variant = variant or mod.VARIANT["name"]
        if tokens <= 0 or variant != "a":
            return orig_prep(bank, scaled_queries, down_all, tokens, variant=variant)
        mix = mod._pf()
        dev = bank[0].device
        QP = mix.QP
        D, R, NBP = mod.D, mod.R, mod.NBP
        tp = thor_pfuse_build.load()
        prep = {"T": tokens, "bank": tuple(bank), "down_all": down_all, "variant": variant}

        # Linear cuBLAS projection of B0 and B1 against ALL 12*4=48 controllers' message halves in ONE GEMM (reads w_msg once)!
        w_msg = _get_down_msg_weight(down_all)  # [2304, 3072]
        b01_proj = torch.mm(torch.cat([bank[0], bank[1]], dim=0), w_msg, out_dtype=torch.float32)

        for side, (nm, qpm, off) in mod.SIDES.items():
            bp = torch.empty((12, tokens, NBP, QP), dtype=torch.float32, device=dev)
            bi = torch.empty((12, tokens, QP), dtype=torch.float32, device=dev)
            mr = torch.empty((12, tokens, qpm), dtype=torch.float32, device=dev)
            tp.bank_stats(
                bank[0], bank[1], scaled_queries, bp, bi, mr,
                4 * D, off * D, nm, QP, qpm, mix.EPS_ATTN_RES, mix.EPS_CTRL,
            )
            msg_h = torch.empty((12, nm, tokens, R), dtype=torch.float32, device=dev)
            tp.phoist_combine_msg(b01_proj, bp, bi, mr, msg_h, tokens, nm, off, QP, qpm)
            prep[side] = (bp, bi, mr, msg_h)
        return prep

    def loop_mix_hoisted(prep, layer, side, sources, addend, queries, normalize_values, bank, down, gain, forget,
                         norm_weights=None, eps_norm=1e-6):
        import torch
        from . import thor_pfuse_build

        tokens = sources[0].shape[0]
        nqs = queries.shape[0]
        nm, qpm, off = mod.SIDES[side]
        if tokens <= 0 or nqs not in (1, 3) or nm not in (1, 3) or not (1 <= len(sources) <= 8):
            return orig_mix(prep, layer, side, sources, addend, queries, normalize_values, bank, down, gain, forget,
                            norm_weights=norm_weights, eps_norm=eps_norm)
        mix = mod._pf()
        tp = thor_pfuse_build.load()
        down_slice = prep["down_all"][layer, off:off + nm]  # [nm, 64, 4608]
        bank = prep["bank"]
        dev = sources[0].device
        shared = nqs == 1 and nm > 1
        nd = nqs
        QP, NSP = mix.QP, mix.NSP
        D, R = mod.D, mod.R
        bp, bi, mr, msg_h = (t[layer] for t in prep[side])
        if norm_weights is not None:
            y = torch.empty((nm, tokens, D), dtype=torch.bfloat16, device=dev)
        else:
            y = torch.empty((nm, tokens, D), dtype=torch.float32, device=dev)

        sp = torch.empty((tokens, NSP, QP), dtype=torch.float32, device=dev)
        si = torch.empty((tokens, QP), dtype=torch.float32, device=dev)
        normed = torch.empty((nd, tokens, D), dtype=torch.bfloat16, device=dev)
        tp.stats_dest(
            list(sources), addend, queries, normed, sp, si,
            NSP, QP, mix.EPS_ATTN_RES, mix.EPS_CTRL, bool(normalize_values),
        )
        # Fast cuBLAS dest projection + single-kernel fused (dest_h + msg_h).to(bf16)!
        w_dest = _get_down_dest_weight(down_slice, shared)
        h = torch.empty((nm, tokens, R), dtype=torch.bfloat16, device=dev)
        if shared or nm == 1:
            dest_raw = torch.mm(normed[0], w_dest, out_dtype=torch.float32)  # [T, nm*R]
            tp.add_f32_to_bf16(dest_raw, msg_h, h, nm, tokens, nm > 1)
        else:
            dest_raw = torch.bmm(normed, w_dest, out_dtype=torch.float32)  # [nm, T, R]
            tp.add_f32_to_bf16(dest_raw, msg_h, h, nm, tokens, False)
        gf_w = _get_gf_weight(gain, forget)  # [nm, 64, 4608]
        if nm == 1:
            gf = torch.mm(h[0], gf_w[0]).unsqueeze(0)
        else:
            gf = torch.bmm(h, gf_w)  # [nm, T, 4608]
        wn = _get_norm_weights(norm_weights, D)
        tp.mix_apply(
            list(sources), addend, bank[0], bank[1], sp, si, bp, bi, gf, wn, y,
            nm, NSP, QP, shared, float(eps_norm),
        )
        return y

    prepare.__wrapped__ = orig_prep
    prepare._inkling_thor = True
    loop_mix_hoisted.__wrapped__ = orig_mix
    loop_mix_hoisted._inkling_thor = True
    mod.prepare = prepare
    mod.loop_mix_hoisted = loop_mix_hoisted
    _log("patched inkling_phoist.phoist.{prepare,loop_mix_hoisted} -> Thor CUDA + full cuBLAS down/up")
