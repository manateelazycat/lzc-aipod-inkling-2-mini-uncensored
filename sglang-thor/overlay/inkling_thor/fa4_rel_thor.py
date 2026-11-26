"""Thor sm_110a FA4 (tcgen05) with in-SMEM Tensor Core (mma.sync.m16n8k16) rel_bias + fused gate_sink epilogue.

Replaces:
  - 40x SWA prefill attention (T >= 1024): inkling_attn (4.65 ms/L gated) -> FA4 tcgen05 + in-SMEM MMA rel_bias + fused gate_sink (~3.28 ms/L, -55ms @ 8K!)
  - 8x Global prefill attention (KV12S prefix scratch): _sheared_rel_bias + TMA FA4 (8.10 ms/L) -> FA4 tcgen05 + in-SMEM MMA rel_bias (4.48 ms/L, -29ms @ 8K!)

aux_tensors protocol (score_mod=None):
  - 2 tensors: [r_u32 [T, H, 8], proj_u32 [1024, 8]] -> ungated (Global / plain SWA)
  - 4 tensors: [r_u32, proj_u32, gate_bf16 [T, H, 128], sinks_bf16 [T, H]] -> fused gate_sink epilogue directly into out!
"""
import hashlib
import importlib.util
import inspect
import os
import sys

_PATCHED_INSTALLED = False
_PROJ_U32_CACHE = {}


def _log(msg: str):
    sys.stderr.write(f"[inkling_thor.fa4_rel pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


_MMA_HELPER_SRC = """
from cutlass.cutlass_dsl import dsl_user_op, T
from cutlass._mlir.dialects import llvm as _llvm

@dsl_user_op
def _thor_mma_m16n8k16_scaled_bf16x2(
    a0: Int32, a1: Int32, a2: Int32, a3: Int32,
    b0: Int32, b1: Int32,
    inv_scale: Float32,
    *, loc=None, ip=None,
) -> Tuple[Int32, Int32]:
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [Float32(inv_scale).ir_value(loc=loc, ip=ip)],
        "{\\n\\t"
        ".reg .f32 d0, d1, d2, d3;\\n\\t"
        "mov.f32 d0, 0f00000000;\\n\\t"
        "mov.f32 d1, 0f00000000;\\n\\t"
        "mov.f32 d2, 0f00000000;\\n\\t"
        "mov.f32 d3, 0f00000000;\\n\\t"
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{d0, d1, d2, d3}, {$2, $3, $4, $5}, {$6, $7}, {d0, d1, d2, d3};\\n\\t"
        "mul.rn.f32 d0, d0, $8;\\n\\t"
        "mul.rn.f32 d1, d1, $8;\\n\\t"
        "mul.rn.f32 d2, d2, $8;\\n\\t"
        "mul.rn.f32 d3, d3, $8;\\n\\t"
        "cvt.rn.bf16x2.f32 $0, d1, d0;\\n\\t"
        "cvt.rn.bf16x2.f32 $1, d3, d2;\\n\\t"
        "}\\n",
        "=r,=r,r,r,r,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
    )
    r0 = Int32(_llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip))
    r1 = Int32(_llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip))
    return r0, r1

@dsl_user_op
def _thor_unpack_bf16x2_to_f32x2(packed: Int32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(packed).ir_value(loc=loc, ip=ip)],
        "{\\n\\t"
        ".reg .u32 lo, hi;\\n\\t"
        "shl.b32 lo, $2, 16;\\n\\t"
        "and.b32 hi, $2, 0xFFFF0000;\\n\\t"
        "mov.b32 $0, lo;\\n\\t"
        "mov.b32 $1, hi;\\n\\t"
        "}\\n",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
    )
    f0 = Float32(_llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip))
    f1 = Float32(_llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip))
    return f0, f1

@dsl_user_op
def _thor_gs_sigmoid(x: Float32, *, loc=None, ip=None) -> Float32:
    # Bit-identical to SGLang gate_sink.cuh: ex2.approx(-x * log2(e)) + 1, rcp.approx
    return Float32(
        _llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\\n\\t"
            ".reg .f32 t, e;\\n\\t"
            "mul.rn.f32 t, $1, 0fBFB8AA3B;\\n\\t"
            "ex2.approx.f32 e, t;\\n\\t"
            "add.rn.f32 e, e, 0f3F800000;\\n\\t"
            "rcp.approx.f32 $0, e;\\n\\t"
            "}\\n",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
        )
    )
"""


def install_fa4_sm100_rel_patch():
    """Patch FlashAttentionForwardSm100 in-memory (once per process) for in-SMEM MMA rel_bias + fused gate_sink."""
    global _PATCHED_INSTALLED
    if _PATCHED_INSTALLED:
        return True
    import sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm100 as orig_sm100
    import sglang.kernels.ops.attention.flash_attn.cute.interface as fa_iface

    if getattr(fa_iface.FlashAttentionForwardSm100, "_inkling_thor_rel_v2", False):
        _PATCHED_INSTALLED = True
        return True

    src = inspect.getsource(orig_sm100)

    anchor_imp = "from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait"
    assert anchor_imp in src, "fa4_rel_thor: import anchor missing"
    src = src.replace(anchor_imp, anchor_imp + "\n" + _MMA_HELPER_SRC, 1)

    # 1. Track has_thor_rel (active when score_mod is None and has_aux_tensors is True)
    src = src.replace(
        "self.q_stage = q_stage",
        "self.has_thor_rel = bool(has_aux_tensors and score_mod is None)\n        self.q_stage = q_stage",
        1,
    )
    old_ov = "        if self.overlap_sO_sQ:"
    new_ov = "        if self.has_thor_rel:\n            self.overlap_sO_sQ = True\n        if self.overlap_sO_sQ:"
    assert old_ov in src, "fa4_rel_thor: overlap_sO_sQ anchor missing"
    src = src.replace(old_ov, new_ov, 1)

    old_budget = "kv_stage = min((224 * 1024 - smem_size_q_o_bias) // smem_size_kv_per_stage, 32)"
    new_budget = "kv_stage = min((224 * 1024 - (76800 if self.has_thor_rel else 0) - smem_size_q_o_bias) // smem_size_kv_per_stage, 32)"
    assert old_budget in src, "fa4_rel_thor: kv_stage budget anchor missing"
    src = src.replace(old_budget, new_budget, 1)

    # 2. SharedStorage: sProj [1024, 8] Int32 (32 KB) + sBiasScratch [2, 4, 32, 82] BF16 (42 KB)
    old_ss = """            sBias: cute.struct.Align[
                cute.struct.MemRange[self.bias_dtype, sBias_size],
                self.buffer_align_bytes,
            ]"""
    new_ss = old_ss + """
            sProj: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, (1024 * 8) if self.has_thor_rel else 8],
                128,
            ]
            sBiasScratch: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, (2 * 4 * 32 * 82) if self.has_thor_rel else 16],
                128,
            ]"""
    assert old_ss in src, "fa4_rel_thor: SharedStorage anchor missing"
    src = src.replace(old_ss, new_ss, 1)

    src = src.replace(
        "        self.use_tmem_load_red_max = (",
        "        self.use_tmem_load_red_max = (not self.has_thor_rel) and (",
        1,
    )

    # 3. Cooperatively load sProj ONCE after pipeline_init_wait
    old_wait = "        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)"
    new_wait = old_wait + """
        sProj = storage.sProj.get_tensor(cute.make_layout((1024, 8), stride=(8, 1)))
        sBiasScratch = storage.sBiasScratch.get_tensor(cute.make_layout((2, 4, 32, 82), stride=(4 * 32 * 82, 32 * 82, 82, 1)))
        if const_expr(self.has_thor_rel and aux_data.tensors is not None):
            mProjU32 = aux_data.tensors[1]
            tidx_cta = cute.arch.thread_idx()[0]
            iters_p = (8192 + self.threads_per_cta - 1) // self.threads_per_cta
            for k_p in cutlass.range(iters_p):
                idx_p = k_p * self.threads_per_cta + tidx_cta
                if idx_p < Int32(8192):
                    row_p = idx_p >> Int32(3)
                    col_p = idx_p & Int32(7)
                    col_swz = col_p ^ (row_p & Int32(4))
                    sProj[row_p, col_swz] = mProjU32[row_p, col_p]
            cute.arch.sync_threads()"""
    assert old_wait in src, "fa4_rel_thor: pipeline_init_wait anchor missing"
    src = src.replace(old_wait, new_wait, 1)

    # 4. Thread sProj & sBiasScratch into softmax_loop and softmax_step
    old_sm_call = "                pipeline_bias=pipeline_bias,\n            )"
    new_sm_call = "                pipeline_bias=pipeline_bias,\n                sProj=sProj,\n                sBiasScratch=sBiasScratch,\n            )"
    assert src.count(old_sm_call) >= 2, "fa4_rel_thor: pipeline_bias call anchor missing"
    src = src.replace(old_sm_call, new_sm_call)

    old_sm_def = "        pipeline_bias: Optional[pipeline.PipelineAsync] = None,\n    ):"
    new_sm_def = "        pipeline_bias: Optional[pipeline.PipelineAsync] = None,\n        sProj: Optional[cute.Tensor] = None,\n        sBiasScratch: Optional[cute.Tensor] = None,\n    ):"
    assert old_sm_def in src, "fa4_rel_thor: softmax_loop def anchor missing"
    src = src.replace(old_sm_def, new_sm_def, 1)

    old_step_def = "        tStS_t2r_red: Optional[cute.Tensor] = None,\n    ) -> Tuple[cute.Int32, cute.Int32, cute.Int32]:"
    new_step_def = "        tStS_t2r_red: Optional[cute.Tensor] = None,\n        sProj: Optional[cute.Tensor] = None,\n        sBiasScratch: Optional[cute.Tensor] = None,\n        r_mma: Optional[cute.Tensor] = None,\n    ) -> Tuple[cute.Int32, cute.Int32, cute.Int32]:"
    assert old_step_def in src, "fa4_rel_thor: softmax_step def anchor missing"
    src = src.replace(old_step_def, new_step_def, 1)

    # 5. Load r_mma [8] Int32 ONCE per work_tile
    old_sm_reset = "            softmax.reset()"
    new_sm_reset = """            softmax.reset()
            r_mma = cute.make_rmem_tensor(8, Int32)
            if const_expr(self.has_thor_rel and aux_data.tensors is not None):
                mRU32 = aux_data.tensors[0]
                w_sm = tidx >> Int32(5)
                ln_sm = tidx & Int32(31)
                grp_sm = ln_sm >> Int32(2)
                t4_sm = ln_sm & Int32(3)
                q_tile_base = (self.q_stage * m_block + stage) * self.m_block_size + w_sm * Int32(32)
                off_q = seqlen.offset_q if const_expr(seqlen.has_cu_seqlens_q) else Int32(0)
                max_q = cutlass.max(Int32(0), seqlen.seqlen_q - Int32(1))
                q0a = off_q + cutlass.min(q_tile_base + grp_sm, max_q)
                q0b = off_q + cutlass.min(q_tile_base + grp_sm + Int32(8), max_q)
                r_mma[0] = mRU32[q0a, head_idx, t4_sm]
                r_mma[1] = mRU32[q0b, head_idx, t4_sm]
                r_mma[2] = mRU32[q0a, head_idx, t4_sm + Int32(4)]
                r_mma[3] = mRU32[q0b, head_idx, t4_sm + Int32(4)]
                q1a = off_q + cutlass.min(q_tile_base + Int32(16) + grp_sm, max_q)
                q1b = off_q + cutlass.min(q_tile_base + Int32(24) + grp_sm, max_q)
                r_mma[4] = mRU32[q1a, head_idx, t4_sm]
                r_mma[5] = mRU32[q1b, head_idx, t4_sm]
                r_mma[6] = mRU32[q1a, head_idx, t4_sm + Int32(4)]
                r_mma[7] = mRU32[q1b, head_idx, t4_sm + Int32(4)]"""
    assert old_sm_reset in src, "fa4_rel_thor: softmax.reset anchor missing"
    src = src.replace(old_sm_reset, new_sm_reset, 1)

    old_partial = "                sBiasScratch=sBiasScratch,\n            )\n\n            if const_expr(self.use_block_sparsity)"
    new_partial = "                sBiasScratch=sBiasScratch,\n                r_mma=r_mma,\n            )\n\n            if const_expr(self.use_block_sparsity)"
    assert old_partial in src, "fa4_rel_thor: softmax_step partial anchor missing"
    src = src.replace(old_partial, new_partial, 1)

    # 6. Inject 2x64-col shared-B mma.sync.m16n8k16 + aligned LDS.32 packed f32x2 readout
    old_apply = "        if cutlass.const_expr(self.score_mod is not None):"
    new_apply = """        if cutlass.const_expr(self.has_thor_rel and aux_data.tensors is not None):
            tidx_sm = cute.arch.thread_idx()[0] % (cute.arch.WARP_SIZE * len(self.softmax0_warp_ids))
            w_sm = tidx_sm >> Int32(5)
            ln_sm = tidx_sm & Int32(31)
            grp_sm = ln_sm >> Int32(2)
            t4_sm = ln_sm & Int32(3)
            i_loc = ln_sm & Int32(15)
            pos_q_warp = (m_block * self.m_block_size + w_sm * Int32(32)) + (seqlen.seqlen_k - seqlen.seqlen_q)
            k_base = n_block * self.n_block_size
            warp_rel_max = (pos_q_warp + Int32(31)) - k_base
            warp_rel_min = pos_q_warp - (k_base + Int32(127))
            if warp_rel_max >= Int32(0) and warp_rel_min < Int32(1024):
                inv_scale = Float32(1.4426950408889634) / softmax.scale_log2
                a0_0, a1_0, a2_0, a3_0 = r_mma[0], r_mma[1], r_mma[2], r_mma[3]
                a0_1, a1_1, a2_1, a3_1 = r_mma[4], r_mma[5], r_mma[6], r_mma[7]
                sScrU32 = cute.make_tensor(
                    cute.recast_ptr(sBiasScratch.iterator, dtype=cutlass.Int32),
                    cute.make_layout((2, 4, 32, 41), stride=(4 * 32 * 41, 32 * 41, 41, 1)),
                )
                for ch in cutlass.range_constexpr(2):
                    j0 = ch * 64
                    rel_lo0 = pos_q_warp - (k_base + Int32(j0)) - Int32(63)
                    for u in cutlass.range_constexpr(12):
                        rel_r = rel_lo0 + Int32(u * 8) + grp_sm
                        b0 = Int32(0)
                        b1 = Int32(0)
                        if rel_r >= Int32(0) and rel_r < Int32(1024):
                            sw = rel_r & Int32(4)
                            b0 = sProj[rel_r, t4_sm ^ sw]
                            b1 = sProj[rel_r, (t4_sm + Int32(4)) ^ sw]
                        if cutlass.const_expr(u < 10):
                            d01, d23 = _thor_mma_m16n8k16_scaled_bf16x2(a0_0, a1_0, a2_0, a3_0, b0, b1, inv_scale)
                            sScrU32[stage, w_sm, grp_sm, Int32(u * 4) + t4_sm] = d01
                            sScrU32[stage, w_sm, grp_sm + Int32(8), Int32(u * 4) + t4_sm] = d23
                        if cutlass.const_expr(u >= 2):
                            d01, d23 = _thor_mma_m16n8k16_scaled_bf16x2(a0_1, a1_1, a2_1, a3_1, b0, b1, inv_scale)
                            sScrU32[stage, w_sm, grp_sm + Int32(16), Int32((u - 2) * 4) + t4_sm] = d01
                            sScrU32[stage, w_sm, grp_sm + Int32(24), Int32((u - 2) * 4) + t4_sm] = d23
                    cute.arch.sync_warp()
                    p_base = i_loc >> Int32(1)
                    if (i_loc & Int32(1)) == Int32(0):
                        for k in cutlass.range_constexpr(32):
                            pk = sScrU32[stage, w_sm, ln_sm, p_base + Int32(31 - k)]
                            f_lo, f_hi = _thor_unpack_bf16x2_to_f32x2(pk)
                            tSrS_t2r[j0 + 2 * k], tSrS_t2r[j0 + 2 * k + 1] = cute.arch.add_packed_f32x2(
                                (tSrS_t2r[j0 + 2 * k], tSrS_t2r[j0 + 2 * k + 1]), (f_hi, f_lo)
                            )
                    else:
                        pk_prev = sScrU32[stage, w_sm, ln_sm, p_base + Int32(32)]
                        prev_lo, _ = _thor_unpack_bf16x2_to_f32x2(pk_prev)
                        for k in cutlass.range_constexpr(32):
                            pk = sScrU32[stage, w_sm, ln_sm, p_base + Int32(31 - k)]
                            cur_lo, cur_hi = _thor_unpack_bf16x2_to_f32x2(pk)
                            tSrS_t2r[j0 + 2 * k], tSrS_t2r[j0 + 2 * k + 1] = cute.arch.add_packed_f32x2(
                                (tSrS_t2r[j0 + 2 * k], tSrS_t2r[j0 + 2 * k + 1]), (prev_lo, cur_hi)
                            )
                            prev_lo = cur_lo
                    if cutlass.const_expr(ch < 1):
                        cute.arch.sync_warp()
        if cutlass.const_expr(self.score_mod is not None):"""
    assert old_apply in src, "fa4_rel_thor: apply_score_mod anchor missing"
    src = src.replace(old_apply, new_apply, 1)

    # 7. Fuse gate_sink directly into correction_loop + correction_epilogue when aux_data.tensors has 4 tensors!
    idx_cc = src.find("self.correction_loop(")
    assert idx_cc >= 0, "fa4_rel_thor: self.correction_loop call missing"
    old_corr_call = "                pipeline_v_mma=pipeline_v_mma,\n            )"
    new_corr_call = "                pipeline_v_mma=pipeline_v_mma,\n                aux_data=aux_data,\n            )"
    pos_cc = src.find(old_corr_call, idx_cc)
    assert pos_cc >= 0, "fa4_rel_thor: correction_loop call anchor missing"
    src = src[:pos_cc] + new_corr_call + src[pos_cc + len(old_corr_call) :]

    idx_cd = src.find("def correction_loop(")
    assert idx_cd >= 0, "fa4_rel_thor: def correction_loop missing"
    old_corr_def = "        pipeline_v_mma: Optional[pipeline.PipelineAsync] = None,\n    ):"
    new_corr_def = "        pipeline_v_mma: Optional[pipeline.PipelineAsync] = None,\n        aux_data: AuxData = AuxData(),\n    ):"
    pos_cd = src.find(old_corr_def, idx_cd)
    assert pos_cd >= 0, "fa4_rel_thor: correction_loop def anchor missing"
    src = src[:pos_cd] + new_corr_def + src[pos_cd + len(old_corr_def) :]

    # Compute sink_scale and pass mGate (Int32 packed bf16x2 [T, H, 64]), gate_row, gate_head to correction_epilogue
    old_epi_call = """                    self.correction_epilogue(
                        thr_mma_pv,
                        tOtO[None, None, None, stage],
                        tidx,
                        stage,
                        m_block,
                        seqlen.seqlen_q,
                        scale,
                        sO[None, None, stage],
                        mO_cur,
                        gO_stage,
                        gmem_tiled_copy_O,
                    )"""
    new_epi_call = """                    scale_epi = scale
                    mGate_epi = None
                    gate_row_epi = Int32(0)
                    if const_expr(self.has_thor_rel and aux_data.tensors is not None and len(aux_data.tensors) >= 4):
                        mGate_epi = aux_data.tensors[2]
                        mSink_epi = aux_data.tensors[3]
                        q_row_c = (m_block * self.q_stage + stage) * self.m_block_size + tidx
                        off_qc = seqlen.offset_q if const_expr(seqlen.has_cu_seqlens_q) else Int32(0)
                        gate_row_epi = off_qc + cutlass.min(q_row_c, cutlass.max(Int32(0), seqlen.seqlen_q - Int32(1)))
                        lse_c = (
                            (row_max * softmax_scale_log2_eff + (cute.math.log2(row_sum, fastmath=True) - max_offset))
                            * Float32(0.6931471805599453)
                            if not acc_O_mn_row_is_zero_or_nan
                            else -Float32.inf
                        )
                        sink_v = mSink_epi[gate_row_epi, head_idx].to(Float32)
                        scale_epi = scale * _thor_gs_sigmoid(lse_c - sink_v)
                    self.correction_epilogue(
                        thr_mma_pv,
                        tOtO[None, None, None, stage],
                        tidx,
                        stage,
                        m_block,
                        seqlen.seqlen_q,
                        scale_epi,
                        sO[None, None, stage],
                        mO_cur,
                        gO_stage,
                        gmem_tiled_copy_O,
                        mGate=mGate_epi,
                        gate_row=gate_row_epi,
                        gate_head=head_idx,
                    )"""
    assert old_epi_call in src, "fa4_rel_thor: correction_epilogue call anchor missing"
    src = src.replace(old_epi_call, new_epi_call, 1)

    old_epi_def = """        gmem_tiled_copy_O: Optional[cute.TiledCopy] = None,
    ):"""
    new_epi_def = """        gmem_tiled_copy_O: Optional[cute.TiledCopy] = None,
        mGate: Optional[cute.Tensor] = None,
        gate_row: Int32 = Int32(0),
        gate_head: Int32 = Int32(0),
    ):"""
    assert old_epi_def in src, "fa4_rel_thor: correction_epilogue def anchor missing"
    src = src.replace(old_epi_def, new_epi_def, 1)

    old_epi_mul = """            for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                    (tOrO_frg[j], tOrO_frg[j + 1]), (scale, scale)
                )
            copy_utils.cvt_copy(tiled_smem_store, tOrO_frg, tOsO_r2s_i)"""
    new_epi_mul = """            if const_expr(mGate is not None):
                col_base2 = (i * corr_tile_size) >> 1
                for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                    pk_g = mGate[gate_row, gate_head, col_base2 + (j >> 1)]
                    gf0, gf1 = _thor_unpack_bf16x2_to_f32x2(pk_g)
                    g0 = _thor_gs_sigmoid(gf0)
                    g1 = _thor_gs_sigmoid(gf1)
                    s0, s1 = cute.arch.mul_packed_f32x2((scale, scale), (g0, g1))
                    tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                        (tOrO_frg[j], tOrO_frg[j + 1]), (s0, s1)
                    )
            else:
                for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                    tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                        (tOrO_frg[j], tOrO_frg[j + 1]), (scale, scale)
                    )
            copy_utils.cvt_copy(tiled_smem_store, tOrO_frg, tOsO_r2s_i)"""
    assert old_epi_mul in src, "fa4_rel_thor: correction_epilogue mul anchor missing"
    src = src.replace(old_epi_mul, new_epi_mul, 1)

    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "inkling-thor")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"fa4_sm100_rel_{h}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"fa4_sm100_rel_{h}", path)
    pmod = importlib.util.module_from_spec(spec)
    pmod.__package__ = orig_sm100.__package__
    sys.modules[spec.name] = pmod
    spec.loader.exec_module(pmod)
    pmod.FlashAttentionForwardSm100._inkling_thor_rel_v2 = True
    _orig_cls = orig_sm100.FlashAttentionForwardSm100
    _rel_cls = pmod.FlashAttentionForwardSm100
    _orig_sig = inspect.signature(_orig_cls.__init__)

    class _ThorFA4Sm100Dispatch(_orig_cls):
        """Dispatch to patched FA4_MMA_v5 ONLY when has_aux_tensors=True and score_mod=None.

        Stock calls (has_aux_tensors=False or score_mod!=None) get an unmodified _orig_cls
        instance so SharedStorage stays within SM110a's 232,448-byte limit and reuses stock
        cute_aot cache entries cleanly on cold or warm cache.
        """
        _inkling_thor_rel_v2 = True

        def __new__(cls, *args, **kwargs):
            try:
                bound = _orig_sig.bind_partial(None, *args, **kwargs).arguments
            except TypeError:
                bound = kwargs
            if bound.get("has_aux_tensors", False) and bound.get("score_mod", None) is None:
                return _rel_cls(*args, **kwargs)
            return _orig_cls(*args, **kwargs)

    fa_iface.FlashAttentionForwardSm100 = _ThorFA4Sm100Dispatch
    _PATCHED_INSTALLED = True
    _log(f"patched FlashAttentionForwardSm100 with in-SMEM mma.sync rel_bias + fused gate_sink ({h}, dispatched)")
    return True


def _get_proj_u32(proj):
    import torch

    key = (proj.data_ptr(), proj.shape)
    cached = _PROJ_U32_CACHE.get(key)
    if cached is not None:
        return cached
    pt_u32 = proj.t().contiguous().view(torch.int32)
    if not torch.cuda.is_current_stream_capturing():
        _PROJ_U32_CACHE[key] = pt_u32
    return pt_u32


def _as_r_u32(r):
    import torch

    if (
        r.stride(2) == 1
        and r.stride(1) % 2 == 0
        and r.stride(0) % 2 == 0
        and r.data_ptr() % 4 == 0
    ):
        return r.view(torch.int32)
    return r.contiguous().view(torch.int32)


def run_fa4_rel_bf16(
    q,
    k_cache,
    v_cache,
    page_table,
    cu_seqlens_q,
    seqused_k,
    r,
    proj,
    softmax_scale: float,
    window_left=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    gate=None,
    sinks=None,
    out=None,
):
    """Run Thor FA4 tcgen05 + in-SMEM MMA rel_bias (+ optional fused gate_sink directly into out!)."""
    install_fa4_sm100_rel_patch()
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    r_u32 = _as_r_u32(r)
    proj_u32 = _get_proj_u32(proj)
    aux = [r_u32, proj_u32]
    if gate is not None and sinks is not None:
        import torch

        gate_u32 = gate.view(q.shape[0], q.shape[1], 128).view(torch.int32)
        aux = [r_u32, proj_u32, gate_u32, sinks]
    w_arg = (int(window_left), 0) if (window_left is not None and int(window_left) >= 0) else (-1, -1)
    mq = int(max_seqlen_q) if max_seqlen_q is not None else int(q.shape[0])
    mk = int(max_seqlen_k) if max_seqlen_k is not None else int(k_cache.shape[0] * k_cache.shape[1])
    kw = dict(
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=mq,
        max_seqlen_k=mk,
        page_table=page_table,
        seqused_k=seqused_k,
        softmax_scale=float(softmax_scale),
        causal=True,
        window_size=w_arg,
        pack_gqa=False,
        return_softmax_lse=True,
        aux_tensors=aux,
    )
    if out is not None:
        kw["out"] = out
    return flash_attn_varlen_func(q, k_cache, v_cache, **kw)


def patch_inkling_attn_ops(mod):
    """Hook inkling_attn.ops.prefill_attention so SWA/Global prefill with T >= min_t uses FA4_MMA_v5 on Thor."""
    if os.environ.get("INKLING_THOR_FA4_REL", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    orig = getattr(mod, "prefill_attention", None)
    if orig is None or getattr(orig, "_inkling_thor_fa4", False):
        return
    min_t = int(os.environ.get("INKLING_THOR_FA4_REL_MIN_T", "512"))

    def prefill_attention(
        q,
        k_cache,
        v_cache,
        page_table,
        cu_seqlens_q,
        seqused_k,
        r,
        proj,
        softmax_scale,
        window_left=None,
        *,
        out=None,
        warps=None,
        gate=None,
        sinks=None,
        y=None,
    ):
        import torch

        if (
            q.is_cuda
            and q.shape[0] >= min_t
            and q.dtype == torch.bfloat16
            and k_cache.dtype == torch.bfloat16
            and q.shape[2] == 128
            and proj.shape == (16, 1024)
            and (window_left is None or window_left < 0 or window_left == 1023)
            and not torch.compiler.is_compiling()
        ):
            if gate is not None and sinks is not None and y is not None:
                y_3d = y.view(q.shape[0], q.shape[1], 128)
                _, lse = run_fa4_rel_bf16(
                    q,
                    k_cache,
                    v_cache,
                    page_table,
                    cu_seqlens_q,
                    seqused_k,
                    r,
                    proj,
                    float(softmax_scale),
                    window_left=window_left,
                    gate=gate,
                    sinks=sinks,
                    out=y_3d,
                )
                return y, lse
            out_bf16, lse = run_fa4_rel_bf16(
                q,
                k_cache,
                v_cache,
                page_table,
                cu_seqlens_q,
                seqused_k,
                r,
                proj,
                float(softmax_scale),
                window_left=window_left,
            )
            if out is not None:
                out.copy_(out_bf16)
                return out, lse
            return out_bf16, lse
        return orig(
            q,
            k_cache,
            v_cache,
            page_table,
            cu_seqlens_q,
            seqused_k,
            r,
            proj,
            softmax_scale,
            window_left,
            out=out,
            warps=warps,
            gate=gate,
            sinks=sinks,
            y=y,
        )

    prefill_attention.__wrapped__ = orig
    prefill_attention._inkling_thor_fa4 = True
    mod.prefill_attention = prefill_attention
    _log(f"patched inkling_attn.ops.prefill_attention -> FA4_MMA_v5 + fused gate_sink (min_t={min_t})")
