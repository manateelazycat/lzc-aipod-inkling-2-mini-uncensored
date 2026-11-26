"""Thor sm_110a BF16-scaled CuTeDSL NVFP4 Grouped GEMM (bit-exact twin of inkling2_cute_grouped_nvfp4).

Reuses the existing unused SharedStorage.combine_topk (128 floats) inside Sm100BlockScaledPersistentDenseGemmKernel
to prefetch per-row scale = x_amax[row] * w_amax[expert] / (1536.0 * w_denom[0]) overlapped with MMA,
scales tTR_rAcc in registers before converting to BFloat16, and writes 302 MB BF16 instead of 604 MB FP32.
"""
import hashlib
import importlib.util
import inspect
import os
import re
import sys

_MOD = None
_COMPILED = {}
_SCODES_MOD = None
_SCODES_COMPILED = {}
_SCODES_CHECKED = set()


def _get_scaled_module():
    global _MOD
    if _MOD is not None:
        return _MOD
    import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod

    src = inspect.getsource(nvfp4_mod)
    src = src.replace(
        "self.sm_version = sm_version",
        'self.sm_version = "sm_100" if sm_version == "sm_110" else sm_version',
    )
    old_call_sig = """        offsets: cute.Tensor,
        schedule: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,"""
    new_call_sig = """        offsets: cute.Tensor,
        schedule: cute.Tensor,
        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,"""
    assert old_call_sig in src, "inkling_thor.nvfp4_bf16: call_sig mismatch"
    src = src.replace(old_call_sig, new_call_sig, 1)

    old_klaunch = """            alpha_tensor,
            offsets,
            self.cluster_layout_vmnk,"""
    new_klaunch = """            alpha_tensor,
            offsets,
            x_amax,
            w_amax,
            w_denom,
            self.cluster_layout_vmnk,"""
    assert old_klaunch in src, "inkling_thor.nvfp4_bf16: klaunch mismatch"
    src = src.replace(old_klaunch, new_klaunch, 1)

    old_ksig = """        alpha: Optional[cute.Tensor],
        offsets: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,"""
    new_ksig = """        alpha: Optional[cute.Tensor],
        offsets: cute.Tensor,
        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,"""
    assert old_ksig in src, "inkling_thor.nvfp4_bf16: ksig mismatch"
    src = src.replace(old_ksig, new_ksig, 1)

    m_smem = re.search(
        r"(        smem_out_ptrs = storage\.combine_out_ptrs\.get_tensor\(.*?\n        \))",
        src,
        re.DOTALL,
    )
    assert m_smem, "inkling_thor.nvfp4_bf16: smem_out_ptrs mismatch"
    old_smem = m_smem.group(1)
    new_smem = (
        old_smem
        + "\n"
        + old_smem.replace("smem_out_ptrs", "smem_row_scales").replace(
            "combine_out_ptrs", "combine_topk"
        )
    )
    src = src.replace(old_smem, new_smem, 1)

    old_pref = """                        smem_out_ptrs[tidx] = (
                            mC_mnl.iterator.toint()
                            + Int64(out_row) * col_size * c_dtype_bytes
                        )
                    else:
                        smem_out_ptrs[tidx] = Int64(0)"""
    new_pref = """                        smem_out_ptrs[tidx] = (
                            mC_mnl.iterator.toint()
                            + Int64(out_row) * col_size * c_dtype_bytes
                        )
                        rcp_denom = cutlass.Float32(1.0) / (cutlass.Float32(1536.0) * w_denom[0])
                        smem_row_scales[tidx] = x_amax[out_row] * w_amax[prefetch_l_idx] * rcp_denom
                    else:
                        smem_out_ptrs[tidx] = Int64(0)
                        smem_row_scales[tidx] = cutlass.Float32(0.0)"""
    assert old_pref in src, "inkling_thor.nvfp4_bf16: prefetch mismatch"
    src = src.replace(old_pref, new_pref, 1)

    old_cvt = """                    acc_vec = tTR_rAcc.load()

                    acc_vec = acc_vec.to(self.c_dtype)
                    tRS_rC.store(acc_vec)"""
    new_cvt = """                    sub_m_base = subtile_idx * epi_tile[1].shape
                    scales_ptr = cute.make_ptr(
                        cutlass.Float32,
                        smem_row_scales.iterator.toint() + sub_m_base * 4,
                        cute.AddressSpace.smem,
                    )
                    sScale_tile = cute.make_tensor(
                        scales_ptr,
                        cute.make_layout((epi_tile[0].shape, epi_tile[1].shape), stride=(0, 1)),
                    )
                    tTR_sScale = tiled_copy_t2r.get_slice(epi_tidx).partition_D(sScale_tile)
                    acc_vec = tTR_rAcc.load() * tTR_sScale.load()

                    acc_vec = acc_vec.to(self.c_dtype)
                    tRS_rC.store(acc_vec)"""
    assert old_cvt in src, "inkling_thor.nvfp4_bf16: cvt mismatch"
    src = src.replace(old_cvt, new_cvt, 1)

    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "inkling-thor")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"nvfp4_bf16_scaled_{h}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"nvfp4_bf16_scaled_{h}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MOD = mod
    return mod


def _compile_kernel(experts: int, n: int, k: int):
    key = (experts, n, k)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    mod = _get_scaled_module()

    class _ScaledBF16Gemm:
        def __init__(self, e_, n_, k_):
            self.experts, self.n, self.k = e_, n_, k_
            self.gemm = mod.Sm100BlockScaledPersistentDenseGemmKernel(
                16, (128, 128), (1, 1), "sm_100"
            )
            self.max_active_clusters = mod.utils.HardwareInfo().get_max_active_clusters(1)

        @cute.jit
        def __call__(
            self,
            weight,
            weight_scales,
            x,
            x_scales,
            out,
            counts,
            offsets,
            schedule,
            x_amax,
            w_amax,
            w_denom,
            stream,
        ):
            rows = x.shape[0]
            a = cute.make_tensor(
                cute.recast_ptr(weight.iterator, dtype=cutlass.Float4E2M1FN),
                cute.make_ordered_layout((self.n, self.k, self.experts), order=(1, 0, 2)),
            )
            b = cute.make_tensor(
                cute.recast_ptr(x.iterator, dtype=cutlass.Float4E2M1FN),
                cute.make_ordered_layout((rows, self.k, 1), order=(1, 0, 2)),
            )
            sfa = cute.make_tensor(
                cute.recast_ptr(weight_scales.iterator, dtype=cutlass.Float8E4M3FN),
                cute.make_layout(1),
            )
            sfb = cute.make_tensor(
                cute.recast_ptr(x_scales.iterator, dtype=cutlass.Float8E4M3FN),
                cute.make_layout((x_scales.shape[0], self.k, 1)),
            )
            c = cute.make_tensor(
                out.iterator,
                cute.make_ordered_layout((self.n, rows, 1), order=(0, 1, 2)),
            )
            self.gemm(
                a,
                b,
                sfa,
                sfb,
                c,
                counts,
                offsets,
                schedule,
                x_amax,
                w_amax,
                w_denom,
                self.max_active_clusters,
                stream,
            )

    g = _ScaledBF16Gemm(experts, n, k)
    rows, srows, orows, blocks = (
        cute.sym_int64(),
        cute.sym_int64(),
        cute.sym_int64(),
        cute.sym_int64(),
    )

    def fake(dt, sh, al=16):
        return make_fake_compact_tensor(
            dt, sh, stride_order=tuple(reversed(range(len(sh)))), assumed_align=al
        )

    fn = cute.compile(
        g,
        fake(cutlass.Uint8, (experts, n, k // 2)),
        fake(cutlass.Uint8, (experts * ((n + 127) // 128 * 128) * (k // 16),)),
        fake(cutlass.Uint8, (rows, k // 2)),
        fake(cutlass.Uint8, (srows, k // 16)),
        fake(cutlass.BFloat16, (orows, n)),
        fake(cutlass.Int32, (experts,), 4),
        fake(cutlass.Int32, (experts + 1,), 4),
        fake(cutlass.Int32, (blocks,), 4),
        fake(cutlass.Float32, (rows,), 4),
        fake(cutlass.Float32, (experts,), 4),
        fake(cutlass.Float32, (1,), 4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    _COMPILED[key] = fn
    sys.stderr.write(
        f"[inkling_thor.nvfp4_bf16 pid={os.getpid()}] compiled scaled BF16 CuTeDSL GEMM ({experts}, {n}, {k})\n"
    )
    sys.stderr.flush()
    return fn


def routed_swap_matmul_bf16_scaled(
    values,
    x_scales,
    weight,
    scales,
    counts,
    offsets,
    schedule,
    x_amax,
    w_amax,
    w_denom,
    out,
):
    import torch

    experts, n, packed = weight.shape
    k = packed * 2
    rows = values.shape[0]
    scale_rows = (rows + 127 * experts + 127) // 128 * 128
    fn = _compile_kernel(experts, n, k)
    if rows:
        fn(
            weight.view(torch.uint8),
            scales.view(torch.uint8).reshape(-1),
            values.view(torch.uint8),
            x_scales.view(torch.uint8)[: scale_rows * (k // 16)].view(scale_rows, k // 16),
            out,
            counts,
            offsets,
            schedule,
            x_amax,
            w_amax,
            w_denom.reshape(-1)[:1],
        )
    return out


def _get_scodes_module():
    global _SCODES_MOD
    if _SCODES_MOD is not None:
        return _SCODES_MOD
    base_mod = _get_scaled_module()
    src = inspect.getsource(base_mod)

    helper = '''
def cp_bulk_g2s_mbar(dst_smem_addr, src_gmem_addr, size_bytes, mbar_smem_addr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem_addr).ir_value(loc=loc, ip=ip),
            Int64(src_gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(size_bytes).ir_value(loc=loc, ip=ip),
            Int32(mbar_smem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
'''
    assert "def cp_bulk_store(" in src, "inkling_thor.nvfp4_bf16.scodes: cp_bulk_store mismatch"
    src = src.replace(
        "class Sm100BlockScaledPersistentDenseGemmKernel:",
        helper + "\n\nclass Sm100BlockScaledPersistentDenseGemmKernel:",
        1,
    )

    old_warps = """        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (self.mma_warp_id, self.tma_warp_id, *self.epilog_warp_id)
        )"""
    new_warps = """        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.unpack_warp_start = 6
        self.num_unpack_warps = 4
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * (
            len((self.mma_warp_id, self.tma_warp_id, *self.epilog_warp_id)) + self.num_unpack_warps
        )"""
    assert old_warps in src, "inkling_thor.nvfp4_bf16.scodes: warps mismatch"
    src = src.replace(old_warps, new_warps, 1)

    old_cs = """        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,"""
    new_cs = """        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        scodes_codes: cute.Tensor,
        scodes_bases: cute.Tensor,
        scodes_raw: cute.Tensor,
        scodes_expert_stride: cutlass.Constexpr,
        scodes_chunks: cutlass.Constexpr,
        scodes_m_blocks: cutlass.Constexpr,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,"""
    assert old_cs in src, "inkling_thor.nvfp4_bf16.scodes: call_sig mismatch"
    src = src.replace(old_cs, new_cs, 1)

    old_bytes = """        self.num_tma_load_bytes = (
            a_copy_size + b_copy_size + sfa_copy_size + sfb_copy_size
        ) * atom_thr_size"""
    new_bytes = """        self.scodes_stage_bytes = 1280
        self.num_tma_load_bytes = (
            a_copy_size + b_copy_size + self.scodes_stage_bytes + sfb_copy_size
        ) * atom_thr_size"""
    assert old_bytes in src, "inkling_thor.nvfp4_bf16.scodes: num_tma_load_bytes mismatch"
    src = src.replace(old_bytes, new_bytes, 1)

    old_mbar_b = "        mbar_helpers_bytes = 1024"
    new_mbar_b = "        mbar_helpers_bytes = 1024 + 8192"
    assert old_mbar_b in src, "inkling_thor.nvfp4_bf16.scodes: mbar_helpers_bytes mismatch"
    src = src.replace(old_mbar_b, new_mbar_b, 1)

    old_mbars = "            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]"
    new_mbars = (
        old_mbars
        + "\n            sc_ready_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]"
    )
    assert old_mbars in src, "inkling_thor.nvfp4_bf16.scodes: mbars mismatch"
    src = src.replace(old_mbars, new_mbars, 1)

    old_ssfa = """            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]"""
    new_ssfa = (
        old_ssfa
        + """
            sCodes: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint8, self.num_ab_stage * 1280
                ],
                128,
            ]"""
    )
    assert old_ssfa in src, "inkling_thor.nvfp4_bf16.scodes: sSFA struct mismatch"
    src = src.replace(old_ssfa, new_ssfa, 1)

    old_kl = """            x_amax,
            w_amax,
            w_denom,
            self.cluster_layout_vmnk,"""
    new_kl = """            x_amax,
            w_amax,
            w_denom,
            scodes_codes,
            scodes_bases,
            scodes_raw,
            scodes_expert_stride,
            scodes_chunks,
            scodes_m_blocks,
            self.cluster_layout_vmnk,"""
    assert old_kl in src, "inkling_thor.nvfp4_bf16.scodes: klaunch mismatch"
    src = src.replace(old_kl, new_kl, 1)

    old_ks = """        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,"""
    new_ks = """        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        scodes_codes: cute.Tensor,
        scodes_bases: cute.Tensor,
        scodes_raw: cute.Tensor,
        scodes_expert_stride: cutlass.Constexpr,
        scodes_chunks: cutlass.Constexpr,
        scodes_m_blocks: cutlass.Constexpr,
        cluster_layout_vmnk: cute.Layout,"""
    assert old_ks in src, "inkling_thor.nvfp4_bf16.scodes: ksig mismatch"
    src = src.replace(old_ks, new_ks, 1)

    old_get_ssfa = "        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)"
    new_get_ssfa = (
        old_get_ssfa
        + """
        sCodes = storage.sCodes.get_tensor(cute.make_layout((self.num_ab_stage * 1280,)))
        sc_ready_mbar = storage.sc_ready_mbar_ptr.data_ptr()
        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for sc_s in cutlass.range_constexpr(self.num_ab_stage):
                    cute.arch.mbarrier_init(sc_ready_mbar + sc_s, Int32(128))
            cute.arch.mbarrier_init_fence()"""
    )
    assert old_get_ssfa in src, "inkling_thor.nvfp4_bf16.scodes: get_ssfa mismatch"
    src = src.replace(old_get_ssfa, new_get_ssfa, 1)

    old_tma_sfa = """                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, ab_producer_state.count)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )"""
    new_tma_sfa = """                    with cute.arch.elect_one():
                        sc_g_off = (
                            Int64(expert) * Int64(scodes_expert_stride)
                            + Int64(mma_tile_coord_mnl[0]) * Int64(scodes_chunks * 640)
                            + Int64(ab_producer_state.count) * Int64(1280)
                        )
                        sc_s_off = Int32(ab_producer_state.index) * Int32(1280)
                        cp_bulk_g2s_mbar(
                            sCodes.iterator.toint() + sc_s_off,
                            scodes_codes.iterator.toint() + sc_g_off,
                            1280,
                            ab_pipeline.producer_get_barrier(ab_producer_state).toint(),
                        )"""
    assert old_tma_sfa in src, "inkling_thor.nvfp4_bf16.scodes: tma_sfa mismatch"
    src = src.replace(old_tma_sfa, new_tma_sfa, 1)

    old_mma_hdr = """        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:"""
    unpack_block = """        #
        # Specialized 128-thread async scodes unpack warps (warps 6..9, 1 weight row per thread)
        #
        if warp_idx >= self.unpack_warp_start:
            utid = Int32(tidx) - Int32(self.unpack_warp_start * 32)
            sc_row = ((utid & Int32(3)) * Int32(32)) + (utid >> Int32(2))
            sc_sh = cutlass.Uint32((utid & Int32(1)) * Int32(4))
            sc_sfa_u32 = cute.make_tensor(
                cute.make_ptr(cutlass.Uint32, sSFA.iterator.toint(), cute.AddressSpace.smem),
                cute.make_layout((self.num_ab_stage * 512,)),
            )
            tile_sched = MaskedScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            unp_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                sc_mblk = cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape)
                sc_exp = cur_tile_coord[2]
                sc_braw = cutlass.Uint32(
                    scodes_bases[
                        Int64(sc_exp) * Int64(scodes_m_blocks * 128)
                        + Int64(sc_mblk) * Int64(128)
                        + Int64(sc_row)
                    ]
                )
                sc_base4 = cutlass.Uint32(0x01010101) * (sc_braw & cutlass.Uint32(0x7F))
                sc_esc = (sc_braw & cutlass.Uint32(0x80)) != cutlass.Uint32(0)
                sc_raw_tile_off = (
                    Int64(sc_exp) * Int64(scodes_m_blocks) + Int64(sc_mblk)
                ) * Int64(scodes_chunks * 256)
                unp_state.reset_count()
                peek_u = cutlass.Boolean(1)
                if unp_state.count < k_block_cnt:
                    peek_u = ab_pipeline.consumer_try_wait(unp_state)
                for k_block in cutlass.range_constexpr(k_block_cnt):
                    ab_pipeline.consumer_wait(unp_state, peek_u)
                    s_idx = unp_state.index
                    for sc_c in cutlass.range_constexpr(2):
                        sc_chunk_abs = Int32(k_block * 2 + sc_c)
                        sc_in = sc_chunk_abs < Int32(scodes_chunks)
                        for sc_kg in cutlass.range_constexpr(2):
                            sc_w = Int32(sc_kg * 128) + utid
                            sc_val = cutlass.Uint32(0)
                            if sc_in:
                                sc_c_off = Int32(s_idx) * Int32(1280) + Int32(sc_c * 640) + (sc_w >> Int32(1))
                                sc_v = sc_base4
                                sc_all1 = cutlass.Uint32(0xF)
                                for sc_b in cutlass.range_constexpr(5):
                                    sc_pb = cutlass.Uint32(sCodes[sc_c_off + Int32(sc_b * 128)])
                                    sc_nib = (sc_pb >> sc_sh) & cutlass.Uint32(0xF)
                                    sc_all1 = sc_all1 & sc_nib
                                    sc_v = sc_v + (((sc_nib * cutlass.Uint32(0x00204081)) & cutlass.Uint32(0x01010101)) << cutlass.Uint32(sc_b))
                                if sc_esc and (sc_all1 != cutlass.Uint32(0)):
                                    sc_v = scodes_raw[sc_raw_tile_off + Int64(sc_chunk_abs) * Int64(256) + Int64(sc_w)]
                                sc_val = sc_v
                            sc_sfa_u32[Int32(s_idx) * Int32(512) + Int32(sc_c * 256) + sc_w] = sc_val
                    cute.arch.fence_view_async_shared()
                    cute.arch.mbarrier_arrive(sc_ready_mbar + s_idx)
                    unp_state.advance()
                    peek_u = cutlass.Boolean(1)
                    if unp_state.count < k_block_cnt:
                        peek_u = ab_pipeline.consumer_try_wait(unp_state)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

""" + old_mma_hdr
    assert old_mma_hdr in src, "inkling_thor.nvfp4_bf16.scodes: mma_hdr mismatch"
    src = src.replace(old_mma_hdr, unpack_block, 1)

    old_mma_peek0 = """                if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )"""
    new_mma_peek0 = """                if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                    peek_ab_full_status = cute.arch.mbarrier_try_wait(
                        sc_ready_mbar + ab_consumer_state.index, ab_consumer_state.phase
                    )"""
    assert old_mma_peek0 in src, "inkling_thor.nvfp4_bf16.scodes: mma_peek0 mismatch"
    src = src.replace(old_mma_peek0, new_mma_peek0, 1)

    old_mma_wait = """                        ab_pipeline.consumer_wait(
                            ab_consumer_state, peek_ab_full_status
                        )"""
    new_mma_wait = """                        if not peek_ab_full_status:
                            cute.arch.mbarrier_wait(
                                sc_ready_mbar + ab_consumer_state.index,
                                ab_consumer_state.phase,
                            )"""
    assert old_mma_wait in src, "inkling_thor.nvfp4_bf16.scodes: mma_wait mismatch"
    src = src.replace(old_mma_wait, new_mma_wait, 1)

    old_mma_peek1 = """                    if ab_consumer_state.count < k_block_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                ab_consumer_state
                            )"""
    new_mma_peek1 = """                    if ab_consumer_state.count < k_block_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = cute.arch.mbarrier_try_wait(
                                sc_ready_mbar + ab_consumer_state.index, ab_consumer_state.phase
                            )"""
    assert old_mma_peek1 in src, "inkling_thor.nvfp4_bf16.scodes: mma_peek1 mismatch"
    src = src.replace(old_mma_peek1, new_mma_peek1, 1)

    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "inkling-thor")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"nvfp4_bf16_scodes_{h}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"nvfp4_bf16_scodes_{h}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _SCODES_MOD = mod
    return mod


def _compile_scodes_kernel(experts: int, n: int, k: int):
    key = (experts, n, k)
    fn = _SCODES_COMPILED.get(key)
    if fn is not None:
        return fn
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    mod = _get_scodes_module()

    class _ScaledBF16ScodesGemm:
        def __init__(self, e_, n_, k_):
            self.experts, self.n, self.k = e_, n_, k_
            self.m_blocks = n_ // 128
            self.chunks = k_ // 128
            self.expert_stride = self.m_blocks * self.chunks * 640
            self.gemm = mod.Sm100BlockScaledPersistentDenseGemmKernel(
                16, (128, 128), (1, 1), "sm_100"
            )
            self.max_active_clusters = mod.utils.HardwareInfo().get_max_active_clusters(1)

        @cute.jit
        def __call__(
            self,
            weight,
            weight_scales,
            x,
            x_scales,
            out,
            counts,
            offsets,
            schedule,
            x_amax,
            w_amax,
            w_denom,
            sc_codes,
            sc_bases,
            sc_raw,
            stream,
        ):
            rows = x.shape[0]
            a = cute.make_tensor(
                cute.recast_ptr(weight.iterator, dtype=cutlass.Float4E2M1FN),
                cute.make_ordered_layout((self.n, self.k, self.experts), order=(1, 0, 2)),
            )
            b = cute.make_tensor(
                cute.recast_ptr(x.iterator, dtype=cutlass.Float4E2M1FN),
                cute.make_ordered_layout((rows, self.k, 1), order=(1, 0, 2)),
            )
            sfa = cute.make_tensor(
                cute.recast_ptr(weight_scales.iterator, dtype=cutlass.Float8E4M3FN),
                cute.make_layout(1),
            )
            sfb = cute.make_tensor(
                cute.recast_ptr(x_scales.iterator, dtype=cutlass.Float8E4M3FN),
                cute.make_layout((x_scales.shape[0], self.k, 1)),
            )
            c = cute.make_tensor(
                out.iterator,
                cute.make_ordered_layout((self.n, rows, 1), order=(0, 1, 2)),
            )
            self.gemm(
                a,
                b,
                sfa,
                sfb,
                c,
                counts,
                offsets,
                schedule,
                x_amax,
                w_amax,
                w_denom,
                sc_codes,
                sc_bases,
                sc_raw,
                self.expert_stride,
                self.chunks,
                self.m_blocks,
                self.max_active_clusters,
                stream,
            )

    g = _ScaledBF16ScodesGemm(experts, n, k)
    rows, srows, orows, blocks = (
        cute.sym_int64(),
        cute.sym_int64(),
        cute.sym_int64(),
        cute.sym_int64(),
    )

    def fake(dt, sh, al=16):
        return make_fake_compact_tensor(
            dt, sh, stride_order=tuple(reversed(range(len(sh)))), assumed_align=al
        )

    fn = cute.compile(
        g,
        fake(cutlass.Uint8, (experts, n, k // 2)),
        fake(cutlass.Uint8, (experts * ((n + 127) // 128 * 128) * (k // 16),)),
        fake(cutlass.Uint8, (rows, k // 2)),
        fake(cutlass.Uint8, (srows, k // 16)),
        fake(cutlass.BFloat16, (orows, n)),
        fake(cutlass.Int32, (experts,), 4),
        fake(cutlass.Int32, (experts + 1,), 4),
        fake(cutlass.Int32, (blocks,), 4),
        fake(cutlass.Float32, (rows,), 4),
        fake(cutlass.Float32, (experts,), 4),
        fake(cutlass.Float32, (1,), 4),
        fake(cutlass.Uint8, (experts * g.expert_stride + 640,), 16),
        fake(cutlass.Uint8, (experts * n,), 16),
        fake(cutlass.Uint32, (experts * n * (k // 16) // 4,), 4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    _SCODES_COMPILED[key] = fn
    sys.stderr.write(
        f"[inkling_thor.nvfp4_bf16 pid={os.getpid()}] compiled Thor 128-thr async SCODES CuTeDSL GEMM ({experts}, {n}, {k})\n"
    )
    sys.stderr.flush()
    return fn


def routed_swap_matmul_bf16_scaled_scodes(
    values,
    x_scales,
    weight,
    scales,
    scodes_pack,
    counts,
    offsets,
    schedule,
    x_amax,
    w_amax,
    w_denom,
    out,
):
    import torch

    experts, n, packed = weight.shape
    k = packed * 2
    rows = values.shape[0]
    scale_rows = (rows + 127 * experts + 127) // 128 * 128
    codes, bases_flat, raw_u32, _stride, _sn, _sk = scodes_pack
    fn = _compile_scodes_kernel(experts, n, k)
    if rows:
        key = (experts, n, k)
        do_check = key not in _SCODES_CHECKED and not torch.cuda.is_current_stream_capturing()
        fn(
            weight.view(torch.uint8),
            scales.view(torch.uint8).reshape(-1),
            values.view(torch.uint8),
            x_scales.view(torch.uint8)[: scale_rows * (k // 16)].view(scale_rows, k // 16),
            out,
            counts,
            offsets,
            schedule,
            x_amax,
            w_amax,
            w_denom.reshape(-1)[:1],
            codes,
            bases_flat,
            raw_u32,
        )
        if do_check:
            ref = torch.empty_like(out)
            routed_swap_matmul_bf16_scaled(
                values, x_scales, weight, scales, counts, offsets, schedule, x_amax, w_amax, w_denom, ref
            )
            if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                bad = int((out.view(torch.int16) != ref.view(torch.int16)).sum().item())
                raise RuntimeError(f"inkling_thor.nvfp4_bf16 scodes self-check FAILED ({experts},{n},{k}): {bad} diffs")
            _SCODES_CHECKED.add(key)
            sys.stderr.write(
                f"[inkling_thor.nvfp4_bf16 pid={os.getpid()}] scodes self-check PASS ({experts},{n},{k}, 0 bit diffs)\n"
            )
            sys.stderr.flush()
    return out
