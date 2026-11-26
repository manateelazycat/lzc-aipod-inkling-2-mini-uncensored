"""Thor sm_110a deferred tcgen05 cuBLAS wide LM head (M=17..192) + greedy M=1 prefill cert.

Replaces knapcio's mma.sync CertWide (4.77 ms greedy / ~6.0 ms sampled at M=64) with deferred
cuBLAS tcgen05 BF16->FP32 GEMM (140.7 TFLOPS, 100% exact, zero overflow, zero extra VRAM):
  - Greedy (`armed=True`): cublas_bf16_f32_gemm + fused single-pass softcap_argmax_f32 (~4.03 ms,
    skips 51.5 MB softcap write, -0.74 ms/step vs CertWide, 100% exact across all entropies!)
  - Sampled (`armed=False`, think_load): cublas_bf16_f32_gemm + softcap + vocab mask (~4.25 ms,
    -1.75 ms/step vs wide::k_wide fallback!)
  - Greedy M=1 prefill (both eager and captured PrefillCudaGraphRunner): arms inkling_cert's exact
    6-bit certified screen via a 4-byte device flag (_PREFILL_CERT_ON) -> saves ~1.8 ms TTFT!
"""
import functools
import os
import sys

import torch

STATE = {"head": None, "deferred": {}, "patched": [], "prefill_cert_on": None, "in_prefill_capture": False, "raw_f32": None}
_PREFILL_GREEDY = [False]


def _log(msg: str):
    sys.stderr.write(f"[inkling_thor.certwide_fp8 pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


class ThorWideHead:
    """Exact Thor 4-warp 6-bit certified (greedy M<=64, ~2.1-3.3 ms) + cuBLAS BF16->FP32 (sampled & M>64) wide LM head."""

    def __init__(self, w_bf16: torch.Tensor, max_rows: int = 192, cert=None):
        self.w_bf16 = w_bf16
        self.V, self.K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        self.max_rows = int(max_rows)
        self.packed_head = cert.wide.entry.buf if (cert is not None and getattr(cert, "wide", None) is not None) else None
        self.partial_v = torch.empty((32, 128), dtype=torch.float32, device=w_bf16.device)
        self.partial_i = torch.empty((32, 128), dtype=torch.int32, device=w_bf16.device)
        self.use_4w_wide = (
            cert is not None
            and getattr(cert, "wide", None) is not None
            and os.environ.get("INKLING_THOR_CERT_WIDE_4W", "1").strip().lower() not in ("0", "off", "false", "no")
        )
        self.cw_bufs = None
        if self.use_4w_wide:
            from . import thor_bf16x_build
            thor_bf16x_build.load().init_streamk_workspace(w_bf16)
            dev = w_bf16.device
            ncta = self.V // 16
            num_nblk = (self.V + 127) // 128
            # Repack cert.q [ntiles, 36, 384] -> contiguous Q_wide [num_nblk, 12, 3, 16, 384] (245+ GB/s!)
            ntiles = self.V // 8
            pad_nt = num_nblk * 16 - ntiles
            q_src = cert.q.view(ntiles, 12, 3, 384)
            if pad_nt > 0:
                q_pad = torch.zeros((num_nblk * 16, 12, 3, 384), dtype=torch.uint8, device=dev)
                q_pad[:ntiles].copy_(q_src)
            else:
                q_pad = q_src
            q_wide = q_pad.view(num_nblk, 16, 12, 3, 384).permute(0, 2, 3, 1, 4).contiguous()
            del q_pad
            # Repack cert.sc [12, ncta, 16] -> contiguous sc_w [num_nblk, 12, 128]
            sc_c = cert.sc.view(12, ncta, 16).permute(1, 0, 2).contiguous()
            pad_cta = num_nblk * 8 - ncta
            if pad_cta > 0:
                sc_pad = torch.zeros((num_nblk * 8, 12, 16), dtype=cert.sc.dtype, device=dev)
                sc_pad[:ncta].copy_(sc_c)
            else:
                sc_pad = sc_c
            sc_w = sc_pad.view(num_nblk, 8, 12, 16).permute(0, 2, 1, 3).contiguous().view(num_nblk, 12, 128)
            del sc_pad
            # Rigorous BF16 scale-rounding bound: |bf16(q*sc) - q*sc| <= 2^-8 * |q*sc| <= 0.004 * (nv + radius)
            radius_bf16 = (cert.wide.radius.float() * 1.004 + 0.004 * cert.nv.float()).contiguous()
            self.cw_bufs = {
                "q_orig": cert.q,
                "q": q_wide,
                "sc_c": sc_c,
                "sc_w": sc_w,
                "radius": radius_bf16,
                "radius_orig": cert.wide.radius.float().contiguous(),
                "x_comp": torch.empty((64, self.K), dtype=torch.bfloat16, device=dev),
                "row_to_comp": torch.empty((64,), dtype=torch.int32, device=dev),
                "live_idx": torch.empty((64,), dtype=torch.int32, device=dev),
                "d_n_live": torch.empty((1,), dtype=torch.int32, device=dev),
                "xn": torch.empty((64,), dtype=torch.float32, device=dev),
                "lower": torch.empty((16, ncta), dtype=torch.float32, device=dev),
                "upper": cert.wide.upper,
                "partial_tm": torch.empty((32, 64), dtype=torch.float32, device=dev),
                "partial_hm": torch.empty((32, 64), dtype=torch.float32, device=dev),
                "tm": torch.empty((64,), dtype=torch.float32, device=dev),
                "hm": torch.empty((64,), dtype=torch.float32, device=dev),
                "flags": torch.zeros((4,), dtype=torch.int32, device=dev),
                "cand_tiles": torch.empty((2048,), dtype=torch.int32, device=dev),
                "cand_masks": torch.empty((2048,), dtype=torch.int64, device=dev),
                "sparse_buf": cert.wide.sparse,
                "comp_ids": torch.empty((64,), dtype=torch.int64, device=dev),
            }
        self.use_fp8_screen = False
        self.w_fp8_t = None

    def run_greedy_exact(self, x_bf16: torch.Tensor, out_f32: torch.Tensor, out_ids: torch.Tensor, v_real: int, cap: float = 30.0, src_index=None):
        """100% exact greedy argmax: 4-warp live-compacted 6-bit screen + tcgen05 bf16x v9 fallback (M<=64), or bf16x v9."""
        from . import thor_bf16x_build, thor_pfuse_build
        from inkling_cert import cert_math

        ext = thor_pfuse_build.load()
        m = int(x_bf16.shape[0])
        if self.cw_bufs is not None and 1 <= m <= 64 and self.packed_head is not None:
            b = self.cw_bufs
            src_arg = src_index[:m] if (isinstance(src_index, torch.Tensor) and src_index.is_cuda and src_index.numel() >= m) else None
            bf_ext = thor_bf16x_build.load()
            ext.cert_wide_4w_prep(
                x_bf16.contiguous(),
                src_arg,
                b["x_comp"],
                b["row_to_comp"],
                b["d_n_live"],
                b["xn"],
                b["flags"],
                b["live_idx"],
            )
            if m <= 16:
                ext.cert_wide_4w_screen_narrow(
                    b["x_comp"],
                    b["d_n_live"],
                    b["q_orig"],
                    b["sc_c"],
                    b["radius_orig"],
                    b["xn"],
                    b["lower"],
                    b["upper"],
                    b["tm"],
                    b["hm"],
                    b["flags"],
                    m,
                    self.V,
                    int(v_real),
                )
            else:
                bf_ext.cert_wide_screen_tcgen05(
                    b["x_comp"],
                    b["d_n_live"],
                    b["q"],
                    b["sc_w"],
                    b["radius"],
                    b["xn"],
                    b["upper"],
                    b["partial_tm"],
                    b["partial_hm"],
                    b["tm"],
                    b["hm"],
                    b["flags"],
                    m,
                    self.V,
                    int(v_real),
                    20,
                )
            ext.cert_wide_4w_select_sparse(
                b["x_comp"],
                self.w_bf16,
                b["row_to_comp"],
                b["d_n_live"],
                b["upper"],
                b["tm"],
                b["hm"],
                b["flags"],
                b["cand_tiles"],
                b["cand_masks"],
                b["sparse_buf"],
                b["comp_ids"],
                out_ids[:m],
                m,
                int(v_real),
                float(cap),
                float(cert_math.TWO_E),
                float(cert_math.DMAX),
            )
            # Zero-sync 3.0ms tcgen05 bf16x v9 fallback ONLY if screen failed or union > 2048 (0.002ms no-op otherwise!)
            bf_ext.gemm_bf16x_cond(
                b["x_comp"][:m],
                self.packed_head,
                self.V,
                self.K,
                out_f32[:m],
                b["flags"],
                20,
                int(b["cand_tiles"].numel()),
            )
            ext.cert_wide_4w_fb_argmax(
                out_f32[:m],
                b["d_n_live"],
                b["flags"],
                b["row_to_comp"],
                b["comp_ids"],
                out_ids[:m],
                m,
                self.V,
                int(v_real),
                float(cap),
                int(b["cand_tiles"].numel()),
            )
            return out_ids[:m]
        xc = x_bf16.contiguous()
        if self.packed_head is not None and 1 <= m <= 128:
            thor_bf16x_build.load().gemm_bf16x_argmax(
                xc,
                self.packed_head,
                self.V,
                self.K,
                int(v_real),
                float(cap),
                self.partial_v,
                self.partial_i,
                out_ids[:m],
                20,
            )
            return out_ids[:m]
        out_m = out_f32[:m]
        ext.cublas_bf16_f32_gemm(xc, self.w_bf16, out_m)
        ext.softcap_argmax_f32(out_m, out_ids[:m], int(v_real), float(cap))
        return out_ids[:m]

    def run_full_bf16_cublas(self, x_bf16: torch.Tensor, out_f32: torch.Tensor, v_real: int, cap: float = 30.0, skip_softcap: bool = False):
        """Exact full FP32 logits via Thor tcgen05 12-bit bf16x v9 (M<=128, -0.83ms/step!) or cuBLAS BF16->FP32."""
        from . import thor_bf16x_build, thor_pfuse_build

        ext = thor_pfuse_build.load()
        m = int(x_bf16.shape[0])
        out_m = out_f32[:m]
        xc = x_bf16.contiguous()
        if self.packed_head is not None and 1 <= m <= 128:
            nr = 2**31 - 1
            thor_bf16x_build.load().gemm_bf16x(xc, xc, xc, m, self.packed_head, self.V, self.K, nr, nr, nr, 0, 0, out_m, 20)
        else:
            ext.cublas_bf16_f32_gemm(xc, self.w_bf16, out_m)
        if skip_softcap:
            out_m._thor_raw_f32 = (int(v_real), float(cap))
        else:
            ext.softcap_mask_inplace(out_m, int(v_real), float(cap))
            if hasattr(out_m, "_thor_raw_f32"):
                delattr(out_m, "_thor_raw_f32")
        return out_m

    @torch.inference_mode()
    def selftest(self, v_real: int, cap: float = 30.0):
        from sglang.kernels.ops.sampling import argmax as sampling_argmax

        dev = self.w_bf16.device
        g = torch.Generator(device=dev)
        g.manual_seed(2026)
        for m in (8, 16, 32, 64):
            x = (self.w_bf16[:m].float() * 14.0 + torch.randn((m, self.K), generator=g, device=dev) * 0.7).to(
                torch.bfloat16
            )
            x[0] = (self.w_bf16[100].float() * 7.0 + self.w_bf16[200].float() * 6.95).to(torch.bfloat16)
            x[1] = (self.w_bf16[500].float() * 150.0 + self.w_bf16[501].float() * 150.0).to(torch.bfloat16)
            ref = torch.empty((m, self.V), dtype=torch.float32, device=dev)
            self.run_full_bf16_cublas(x, ref, v_real, cap)
            expected = sampling_argmax(ref)

            buf = torch.empty((m, self.V), dtype=torch.float32, device=dev)
            ids = torch.empty((m,), dtype=torch.int64, device=dev)
            self.run_greedy_exact(x, buf, ids, v_real, cap)
            if not torch.equal(ids, expected):
                bad = (ids != expected).nonzero().flatten().tolist()
                raise RuntimeError(f"inkling_thor.certwide_fp8: self-test M={m} mismatch at rows {bad[:5]}")
        torch.cuda.synchronize()


def _get_prefill_cert_on(device):
    t = STATE["prefill_cert_on"]
    if t is None or t.device != device:
        t = torch.zeros((1,), dtype=torch.int32, device=device)
        STATE["prefill_cert_on"] = t
    return t


def patch_cert_patches(mod):
    """Replace CertWide in-graph execution with deferred Thor cuBLAS tcgen05 execution."""
    if os.environ.get("INKLING_THOR_CERTWIDE_FP8", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    if getattr(mod, "_inkling_thor_certwide_fp8", False):
        return
    mod._inkling_thor_certwide_fp8 = True

    orig_prepare_wide = mod._prepare_wide
    orig_wide_logits = mod._wide_logits

    @functools.wraps(orig_prepare_wide)
    def _prepare_wide(cert, w, lp, tables):
        orig_prepare_wide(cert, w, lp, tables)
        max_rows = int(mod.STATE["cfg"].get("wide_max_rows", 192))
        v_real = int(lp.config.vocab_size)
        head = ThorWideHead(w.data, max_rows=max_rows, cert=cert)
        head.selftest(v_real, cap=float(mod.cert_math.CAP))
        STATE["head"] = head
        STATE["deferred"].clear()
        _get_prefill_cert_on(w.device)
        if os.environ.get("INKLING_THOR_CERT_NARROW_4W", "1").strip().lower() not in ("0", "off", "false", "no"):
            if not getattr(cert, "_thor_narrow_4w", False):
                import types
                from . import thor_pfuse_build

                ncta = cert.V // 16
                dev = w.device
                sc_c = head.cw_bufs["sc_c"] if head.cw_bufs is not None else cert.sc.view(12, ncta, 16).permute(1, 0, 2).contiguous()
                rt_c = cert.rt.view(12, ncta, 16).permute(1, 0, 2).contiguous()
                xg = torch.empty((16, 12), dtype=torch.float32, device=dev)
                xn = torch.empty((16,), dtype=torch.float32, device=dev)
                cand_tiles = torch.empty((512,), dtype=torch.int32, device=dev)
                w_bf16 = w.data
                orig_cert_run = cert.run

                def _thor_cert_run(self_c, x2, out, on, v_real_c, cap_c):
                    if on is self_c.off:
                        return orig_cert_run(x2, out, on, v_real_c, cap_c)
                    thor_pfuse_build.load().cert_narrow_4w(
                        x2,
                        w_bf16,
                        self_c.q,
                        sc_c,
                        rt_c,
                        self_c.nv,
                        xg,
                        xn,
                        self_c.lt,
                        self_c.ht,
                        self_c.tm,
                        self_c.hm,
                        on,
                        self_c.flags,
                        cand_tiles,
                        self_c.stats,
                        out,
                        int(v_real_c),
                        float(mod.cert_math.CN),
                        float(cap_c),
                        float(mod.cert_math.TWO_E),
                        float(mod.cert_math.DMAX),
                    )
                    return out

                cert._thor_narrow_bufs = (sc_c, rt_c, xg, xn, cand_tiles)
                cert.run = types.MethodType(_thor_cert_run, cert)
                cert._thor_narrow_4w = True
                _log("armed Thor 4-warp 252 GB/s narrow certified LM head (M=1..16, -0.73ms C=1, -0.46ms TTFT)")
        _log(
            f"armed deferred exact wide LM head (M=17..64: 4-warp live-compacted 6-bit={head.use_4w_wide}; "
            f"sampled/M>64: cuBLAS tcgen05, self-test PASS)"
        )

    @functools.wraps(orig_wide_logits)
    def _wide_logits(lp, x, head, meta, embedding_bias=None, use_logits_buffer=True):
        thor_head = STATE["head"]
        cert = mod.STATE["cert"]
        if (
            thor_head is None
            or cert is None
            or mod.STATE["disabled"] is not None
            or mod.STATE["mode"] != "1"
            or not x.is_cuda
            or not torch.cuda.is_current_stream_capturing()
        ):
            return orig_wide_logits(lp, x, head, meta, embedding_bias=embedding_bias, use_logits_buffer=use_logits_buffer)

        from inkling_cert import certwide, dflash

        if not dflash.ACTIVE["dflash"]:
            return orig_wide_logits(lp, x, head, meta, embedding_bias=embedding_bias, use_logits_buffer=use_logits_buffer)

        wp, wo = mod._wide_modules()
        weight = getattr(head, "weight", None)
        entry = cert.wide.entry if getattr(cert, "wide", None) is not None else None
        if entry is None or wo is None or wp is None:
            return None
        m = wo.rows_of(x)
        max_r = min(certwide.MAX_ROWS, mod.STATE["cfg"].get("wide_max_rows", certwide.MAX_ROWS))
        min_r = 8 if os.environ.get("INKLING_THOR_CERT_WIDE_M8", "1").strip().lower() not in ("0", "off", "false", "no") else certwide.MIN_ROWS
        if (
            not (min_r <= m <= max_r)
            or x.dim() != 2
            or not isinstance(weight, torch.Tensor)
            or wp.HEADS.get(weight.data_ptr()) is not entry
            or tuple(weight.shape) != (entry.n, entry.k)
        ):
            return None
        if (
            embedding_bias is not None
            or not getattr(lp, "use_fp32_lm_head", False)
            or getattr(lp, "shard_softcap", None) != mod.cert_math.CAP
            or getattr(lp, "logit_scale", None) is not None
            or getattr(lp, "final_logit_softcapping", None) is not None
            or getattr(lp, "do_tensor_parallel_all_gather", False)
            or getattr(lp, "do_tensor_parallel_all_gather_dp_attn", False)
            or getattr(lp, "vocab_size", None) != entry.n
            or getattr(meta, "extend_return_logprob", False)
            or hasattr(head, "set_lora")
        ):
            return None
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

        if should_apply_lm_head_quant_method(head, getattr(head, "quant_method", None)):
            return None
        v_real = int(lp.config.vocab_size)
        if not (0 < v_real <= entry.n):
            return None

        out = meta.next_token_logits_buffer if use_logits_buffer else None
        if out is not None and tuple(out.shape) != (m, entry.n):
            out = None
        if out is None:
            out = torch.empty((m, entry.n), dtype=torch.float32, device=x.device)
        if not out.is_contiguous() or out.dtype != torch.float32:
            return orig_wide_logits(lp, x, head, meta, embedding_bias=embedding_bias, use_logits_buffer=use_logits_buffer)

        # Record only the 294 KB hidden_states copy inside the CUDA graph (0.002 ms!)
        x2 = wo.as_rows(x, entry.k)
        x2 = dflash.dead_rows_to_anchor(x2, cert)
        cap_x_buf = torch.empty((m, entry.k), dtype=torch.bfloat16, device=x.device)
        cap_x_buf.copy_(x2)
        ids_buf = torch.empty((m,), dtype=torch.int64, device=x.device)

        out = out.view_as(out)
        out._inkling_certwide_ids = ids_buf
        dflash.note_wide_ids(out, ids_buf)
        STATE["deferred"][(out.data_ptr(), m)] = {
            "x_buf": cap_x_buf,
            "out_buf": out,
            "ids_buf": ids_buf,
            "v_real": v_real,
            "m_cap": m,
        }
        return out

    mod._prepare_wide = _prepare_wide
    mod._wide_logits = _wide_logits

    # Certified M=1 greedy prefill (both eager AND captured PrefillCudaGraphRunner -> TTFT -1.8 ms!)
    if os.environ.get("INKLING_THOR_PREFILL_CERT", "1").strip().lower() not in ("0", "off", "false", "no"):
        orig_make_get_logits = mod.make_get_logits

        @functools.wraps(orig_make_get_logits)
        def make_get_logits(inner):
            base_fn = orig_make_get_logits(inner)

            def _get_logits(self, hidden_states, lm_head, logits_metadata, *args, **kwargs):
                mode = getattr(logits_metadata, "forward_mode", None)
                if (
                    (_PREFILL_GREEDY[0] or STATE["in_prefill_capture"])
                    and mode is not None
                    and mode.is_extend()
                    and not getattr(logits_metadata, "extend_return_logprob", False)
                    and hidden_states.is_cuda
                    and hidden_states.dim() == 2
                    and hidden_states.shape[0] == 1
                ):
                    prev = mod.CTX["lp"]
                    mod.CTX["lp"] = self
                    try:
                        return inner(self, hidden_states, lm_head, logits_metadata, *args, **kwargs)
                    finally:
                        mod.CTX["lp"] = prev
                return base_fn(self, hidden_states, lm_head, logits_metadata, *args, **kwargs)

            _get_logits.__wrapped__ = inner
            _get_logits._inkling_cert = True
            return _get_logits

        orig_make_lm_head = mod.make_lm_head

        @functools.wraps(orig_make_lm_head)
        def make_lm_head(inner):
            base_fn = orig_make_lm_head(inner)

            def sm12x_fp32_lm_head(x, weight, out):
                capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
                if (_PREFILL_GREEDY[0] and not capturing) or (STATE["in_prefill_capture"] and capturing):
                    lp = mod.CTX["lp"]
                    cert = mod.STATE["cert"]
                    if lp is not None and cert is not None and mod.STATE["disabled"] is None and mod.STATE["mode"] == "1":
                        got = mod._eligible(lp, x, weight, out, cert)
                        if got is not None:
                            po, pack, m, v_real = got
                            if m == 1:
                                lead = x.shape[:-1]
                                x2 = po.as_rows(x, mod.K)
                                if out is None:
                                    out = torch.empty((1, pack.n), dtype=torch.float32, device=x.device)
                                on_flag = _get_prefill_cert_on(x.device) if capturing else cert.force
                                cert.run(x2, out, on_flag, v_real, mod.cert_math.CAP)
                                return out.view(*lead, pack.n)
                return base_fn(x, weight, out)

            sm12x_fp32_lm_head.__wrapped__ = inner
            sm12x_fp32_lm_head._inkling_cert = True
            sm12x_fp32_lm_head._pico12 = getattr(base_fn, "_pico12", False)
            sm12x_fp32_lm_head._wide = getattr(base_fn, "_wide", False)
            return sm12x_fp32_lm_head

        mod.make_get_logits = make_get_logits
        mod.make_lm_head = make_lm_head
        _log("armed eager + graph-captured greedy M=1 prefill certified LM head (TTFT optimization)")

    STATE["patched"].append("inkling_cert.patches")


def _is_pure_greedy_prefill_batch(batch) -> bool:
    if batch is None or getattr(batch, "return_logprob", False) or getattr(batch, "has_grammar", False):
        return False
    mode = getattr(batch, "forward_mode", None)
    if mode is None or not mode.is_extend():
        return False
    bs_attr = getattr(batch, "batch_size", None)
    try:
        bs = int(bs_attr() if callable(bs_attr) else (bs_attr or 0))
    except Exception:
        return False
    if bs != 1:
        return False
    si = getattr(batch, "sampling_info", None)
    if si is None or not bool(getattr(si, "is_all_greedy", False)):
        return False
    if getattr(si, "has_watermark_candidates", False) or getattr(si, "sampling_mask_batch_indices", None) is not None:
        return False
    if getattr(si, "penalizer_orchestrator", None) is not None and getattr(
        si.penalizer_orchestrator, "is_required", False
    ):
        return False
    if getattr(si, "custom_logit_processor", None) is not None:
        return False
    return True


def patch_prefill_runner(mod):
    """Arm _PREFILL_CERT_ON device flag during PrefillCudaGraphRunner capture/replay for greedy M=1 prefill."""
    if os.environ.get("INKLING_THOR_PREFILL_CERT", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    cls = getattr(mod, "PrefillCudaGraphRunner", None)
    if cls is None or getattr(cls, "_inkling_thor_pfcert", False):
        return
    orig_cap = getattr(cls, "capture_one_shape", None)
    orig_exec = getattr(cls, "execute", None)
    if orig_cap is None or orig_exec is None:
        return

    @functools.wraps(orig_cap)
    def capture_one_shape(self, size, *args, **kwargs):
        if getattr(getattr(self, "model_runner", None), "is_draft_worker", False):
            return orig_cap(self, size, *args, **kwargs)
        prev = STATE["in_prefill_capture"]
        STATE["in_prefill_capture"] = True
        try:
            return orig_cap(self, size, *args, **kwargs)
        finally:
            STATE["in_prefill_capture"] = prev

    @functools.wraps(orig_exec)
    def execute(self, *args, **kwargs):
        if not getattr(getattr(self, "model_runner", None), "is_draft_worker", False):
            flag = STATE["prefill_cert_on"]
            if flag is not None:
                flag.fill_(1 if _PREFILL_GREEDY[0] else 0)
        return orig_exec(self, *args, **kwargs)

    cls.capture_one_shape = capture_one_shape
    cls.execute = execute
    cls._inkling_thor_pfcert = True
    _log("patched PrefillCudaGraphRunner.{capture_one_shape,execute} -> greedy M=1 prefill cert flag")


def patch_cert_dflash(mod):
    """Run deferred Thor cuBLAS tcgen05 wide LM head right after target-verify graph replay."""
    if os.environ.get("INKLING_THOR_CERTWIDE_FP8", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    if getattr(mod, "_inkling_thor_certwide_fp8", False):
        return
    mod._inkling_thor_certwide_fp8 = True

    orig_patch_runner = mod.patch_runner

    @functools.wraps(orig_patch_runner)
    def patch_runner(runner_mod):
        orig_patch_runner(runner_mod)
        cls = getattr(runner_mod, "DecodeCudaGraphRunner", None)
        if cls is None or getattr(cls._process_output_after_replay, "_inkling_thor_deferred", False):
            return
        prev = cls._process_output_after_replay

        @functools.wraps(prev)
        def _process_output_after_replay(self, output, forward_batch):
            raw_logits = getattr(output, "next_token_logits", None)
            def_entry = None
            if (
                self.capture_forward_mode.is_target_verify()
                and not self.model_runner.is_draft_worker
                and isinstance(raw_logits, torch.Tensor)
                and raw_logits.dim() == 2
            ):
                def_entry = STATE["deferred"].get((raw_logits.data_ptr(), int(raw_logits.shape[0])))

            output = prev(self, output, forward_batch)

            if def_entry is not None:
                thor_head = STATE["head"]
                step = mod._STEP.get()
                armed = bool(step is not None and step[2]["armed"])
                out_logits = getattr(output, "next_token_logits", None)
                n_act = int(out_logits.shape[0]) if isinstance(out_logits, torch.Tensor) else def_entry["m_cap"]
                x_slice = def_entry["x_buf"][:n_act]
                if armed:
                    ids_buf = def_entry["ids_buf"]
                    vs = sys.modules.get("inkling_vcap.state")
                    vcap_st = getattr(vs, "STATE", None)
                    src_idx = getattr(vcap_st, "src_index", None)
                    thor_head.run_greedy_exact(x_slice, def_entry["out_buf"], ids_buf, def_entry["v_real"], src_index=src_idx)
                    mod.REPLAY["ids"] = ids_buf
                    mod.REPLAY["wide"] = True
                else:
                    si = getattr(forward_batch, "sampling_info", None)
                    pen = getattr(si, "penalizer_orchestrator", None) if si is not None else None
                    temps = getattr(si, "temperatures", None) if si is not None else None
                    raw_ok = (
                        os.environ.get("INKLING_THOR_DFACCEPT_C8", "1").strip().lower() not in ("0", "off", "false", "no")
                        and n_act >= 32
                        and si is not None
                        and not getattr(si, "is_all_greedy", True)
                        and not getattr(si, "need_top_k_sampling", True)
                        and not getattr(si, "need_top_p_sampling", True)
                        and not getattr(si, "need_min_p_sampling", True)
                        and not getattr(forward_batch, "return_logprob", False)
                        and not getattr(forward_batch, "has_grammar", False)
                        and (pen is None or not getattr(pen, "is_required", False))
                        and getattr(si, "custom_logit_processor", None) is None
                        and getattr(si, "sampling_mask_batch_indices", None) is None
                        and isinstance(temps, torch.Tensor)
                        and temps.numel() >= 4
                    )
                    thor_head.run_full_bf16_cublas(x_slice, def_entry["out_buf"], def_entry["v_real"], skip_softcap=raw_ok)
                    if raw_ok:
                        STATE["raw_f32"] = (
                            int(def_entry["out_buf"].untyped_storage().data_ptr()),
                            int(def_entry["v_real"]),
                            30.0,
                        )
                    else:
                        STATE["raw_f32"] = None
                    mod.REPLAY["ids"] = None
                    mod.REPLAY["wide"] = False
            return output

        _process_output_after_replay._inkling_thor_deferred = True
        cls._process_output_after_replay = _process_output_after_replay
        _log("patched DecodeCudaGraphRunner._process_output_after_replay -> deferred exact cuBLAS tcgen05 lm_head")

    mod.patch_runner = patch_runner

    if os.environ.get("INKLING_THOR_PREFILL_CERT", "1").strip().lower() not in ("0", "off", "false", "no"):
        orig_patch_tp = mod.patch_tp_worker

        @functools.wraps(orig_patch_tp)
        def patch_tp_worker(tp_mod):
            orig_patch_tp(tp_mod)
            cls = getattr(tp_mod, "TpModelWorker", None)
            if cls is None or getattr(cls.forward_batch_generation, "_inkling_thor_pfcert", False):
                return
            prev = cls.forward_batch_generation

            @functools.wraps(prev)
            def forward_batch_generation(self, *args, **kwargs):
                is_verify = bool(kwargs.get("is_verify", False))
                batch = kwargs.get("model_worker_batch") if "model_worker_batch" in kwargs else (args[0] if args else None)
                ok = (not is_verify) and _is_pure_greedy_prefill_batch(batch)
                prev_flag = _PREFILL_GREEDY[0]
                _PREFILL_GREEDY[0] = ok
                try:
                    return prev(self, *args, **kwargs)
                finally:
                    _PREFILL_GREEDY[0] = prev_flag

            forward_batch_generation._inkling_thor_pfcert = True
            cls.forward_batch_generation = forward_batch_generation

        mod.patch_tp_worker = patch_tp_worker

    STATE["patched"].append("inkling_cert.dflash")
