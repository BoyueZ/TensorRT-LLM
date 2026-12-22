# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PDL weight-preloaded exact BF16 router logits kernel for SM100/SM103/SM107 (M <= 16).

Preloads router weights into SMEM via TMA (128-byte swizzle) before ``griddepcontrol.wait`` so
HBM4 weight fetch overlaps with the preceding WideResidual/AllReduce kernel via PDL, then computes
exact FP32-accumulated ``mma.sync.aligned.m16n8k16`` BF16 logits in deterministic slice order.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

MAX_M = 16
_BOX_K = 64
_W_BOX_BYTES = 8 * _BOX_K * 2
_EVICT_FIRST = 0x12F0000000000000
_MAX_W_SMEM = 192 << 10

_USE_PDL_ROUTER = os.environ.get("TLLM_SHORTCUT_PDL_ROUTER", "0") == "1"
_COMPILED: dict[tuple, object] = {}


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


def _lv(value, *, loc=None, ip=None):
    return Int64(value).ir_value(loc=loc, ip=ip)


def _fv(value, *, loc=None, ip=None):
    return Float32(value).ir_value(loc=loc, ip=ip)


def _unpack(res, ty, cls, n, *, loc=None, ip=None):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _mma_bf16(a, b0, b1, c, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(x, loc=loc, ip=ip) for x in (*a, b0, b1)] + [_fv(x, loc=loc, ip=ip) for x in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 4, loc=loc, ip=ip)


@dsl_user_op
def _st_global_f32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _fv(value, loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4_b32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _ldg_v4_b32_if(valid, addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.s32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$5];\n"
        "}",
        "=r,=r,=r,=r,r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _sts_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip)] + [_fv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4_f32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 4, loc=loc, ip=ip)


@dsl_user_op
def _st_async_v4_f32(local_addr, v0, v1, v2, v3, local_mbar, peer, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(local_addr, loc=loc, ip=ip)]
        + [_fv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)]
        + [_iv(local_mbar, loc=loc, ip=ip), _iv(peer, loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 ra, rb;\n"
        "mapa.shared::cluster.u32 ra, $0, $6;\n"
        "mapa.shared::cluster.u32 rb, $5, $6;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n"
        "}",
        "r,f,f,f,f,r,r",
        loc=loc,
        ip=ip,
    )


@cute.jit
def _mbar_wait_cluster_acquire(mbar_ptr: cute.Pointer, phase: Int32):
    while not prims.mbarrier_try_wait_parity(
        mbar_ptr, phase, scope=prims.MBarrierScope.CLUSTER, order=prims.MemOrder.RELAXED
    ):
        pass
    prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)


class ShortcutRouterExactKernel:
    """Parameterized PDL weight-preloaded exact BF16 router for M <= 16."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        num_slices: int,
        tiles: int,
        cluster: int,
        use_pdl: bool,
    ):
        assert hidden_size % (num_slices * _BOX_K) == 0
        assert num_slices % cluster == 0
        assert num_experts % (8 * tiles) == 0
        self.E = num_experts
        self.H = hidden_size
        self.num_slices = num_slices
        self.slice_k = hidden_size // num_slices
        self.chunks = self.slice_k // 32
        self.boxes_per_slice = self.slice_k // _BOX_K
        self.tiles = tiles
        self.cluster = cluster
        self.use_pdl = use_pdl
        self.slices_per_cta = num_slices // cluster
        self.num_warps = self.slices_per_cta
        self.threads = 32 * self.num_warps
        self.cluster_experts = 8 * tiles
        self.num_ctas = (num_experts // self.cluster_experts) * cluster
        self.frag_bytes = tiles * 32 * 4 * 4

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        x_addr: Int64,
        m: Int32,
        out_addr: Int64,
        stream: cuda.CUstream,
    ):
        mW = cute.make_tensor(
            w_ptr, cute.make_layout((self.E, self.H), stride=(self.H, 1))
        )
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16
        )
        w_boxes = self.slices_per_cta * self.tiles * self.boxes_per_slice
        w_layout = cute.tile_to_shape(atom, (8, _BOX_K, w_boxes), order=(0, 1, 2))
        tma_atom_w, tma_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.tile_to_shape(atom, (8, _BOX_K), order=(0, 1)),
            (8, _BOX_K),
        )
        nw = self.num_warps
        fb = self.frag_bytes

        @cute.struct
        class SharedStorage:
            w_full: cute.struct.MemRange[cutlass.Int64, nw]
            mbox_full: cutlass.Int64
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(w_layout.outer)], 1024
            ]
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, nw * fb // 4], 16]
            mbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, fb // 4], 16]

        self.shared_storage = SharedStorage
        self.kernel(tma_atom_w, tma_w, w_layout, x_addr, m, out_addr).launch(
            grid=(self.num_ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.cluster, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_w: cute.CopyAtom,
        mWt: cute.Tensor,
        w_layout: cute.ComposedLayout,
        x_addr: Int64,
        m: Int32,
        out_addr: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = (
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if cutlass.const_expr(self.cluster > 1)
            else Int32(0)
        )
        group = cta // self.cluster
        storage = cutlass.memory.SmemAllocator().allocate(self.shared_storage)
        w_full = storage.w_full.data_ptr()
        mbox_full = storage.mbox_full
        w_base = storage.sW.data_ptr().toint()
        red_base = storage.red.data_ptr().toint()
        mbox_base = storage.mbox.data_ptr().toint()
        s = rank * self.slices_per_cta + warp

        with cute.arch.elect_one():
            cute.arch.mbarrier_init(w_full + warp, 1)
        if cutlass.const_expr(self.cluster > 1):
            if warp == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mbox_full, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.cluster > 1):
            cute.arch.cluster_arrive_relaxed()

        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        gW = cute.local_tile(mWt, (8, _BOX_K), (None, None))
        tWs, tWg = cpasync.tma_partition(
            tma_atom_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                w_full + warp, self.tiles * self.boxes_per_slice * _W_BOX_BYTES
            )
        for t in cutlass.range_constexpr(self.tiles):
            for j in cutlass.range_constexpr(self.boxes_per_slice):
                cute.copy(
                    tma_atom_w,
                    tWg[(None, group * self.tiles + t, s * self.boxes_per_slice + j)],
                    tWs[(None, (warp * self.tiles + t) * self.boxes_per_slice + j)],
                    tma_bar_ptr=w_full + warp,
                    cache_policy=Int64(_EVICT_FIRST),
                )

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()
            _gdc_launch()

        g = lane >> 2
        q = lane & 3
        row0 = Int32(1) if g < m else Int32(0)
        row1 = Int32(1) if (g + 8) < m else Int32(0)
        a0_base = x_addr + Int64(g * (self.H * 2) + (s * self.slice_k + q * 8) * 2)
        a1_base = a0_base + Int64(8 * self.H * 2)
        acts = []
        for cc in cutlass.range_constexpr(self.chunks):
            a_off = Int64(cc * 64)
            acts.append(
                (_ldg_v4_b32_if(row0, a0_base + a_off), _ldg_v4_b32_if(row1, a1_base + a_off))
            )
        w_warp = w_base + warp * (self.tiles * self.boxes_per_slice * _W_BOX_BYTES)
        cute.arch.mbarrier_wait(w_full + warp, 0)
        accs = [[Float32(0.0)] * 4 for _ in range(self.tiles)]
        nxt = [self._wfrag(w_warp, g, q, t, 0) for t in range(self.tiles)]
        for cc in cutlass.range_constexpr(self.chunks):
            cur = nxt
            if cc + 1 < self.chunks:
                nxt = [self._wfrag(w_warp, g, q, t, cc + 1) for t in range(self.tiles)]
            a0, a1 = acts[cc]
            for t in cutlass.range_constexpr(self.tiles):
                bw = cur[t]
                acc = _mma_bf16((a0[0], a1[0], a0[1], a1[1]), bw[0], bw[1], accs[t])
                accs[t] = list(_mma_bf16((a0[2], a1[2], a0[3], a1[3]), bw[2], bw[3], acc))
        for t in cutlass.range_constexpr(self.tiles):
            acc = accs[t]
            _sts_v4_f32(
                red_base + warp * self.frag_bytes + (t * 32 + lane) * 16,
                acc[0],
                acc[1],
                acc[2],
                acc[3],
            )
        cute.arch.barrier()

        if cutlass.const_expr(self.cluster == 1):
            if tidx < self.tiles * 32:
                off = tidx * 16
                tot = [Float32(0.0)] * 4
                for w in cutlass.range_constexpr(self.num_warps):
                    v = _lds_v4_f32(red_base + w * self.frag_bytes + off)
                    for i in cutlass.range_constexpr(4):
                        tot[i] = tot[i] + v[i]
                t_idx = tidx >> 5
                ln = tidx & 31
                for i in cutlass.range_constexpr(4):
                    row = (ln >> 2) + (i >> 1) * 8
                    col = group * self.cluster_experts + t_idx * 8 + (ln & 3) * 2 + (i & 1)
                    if row < m:
                        _st_global_f32(out_addr + Int64((row * self.E + col) * 4), tot[i])
        else:
            cute.arch.cluster_wait()
            if rank == 1:
                if tidx == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(mbox_full, self.frag_bytes)
            if tidx < self.tiles * 32:
                off = tidx * 16
                tot = [Float32(0.0)] * 4
                if rank == 1:
                    _mbar_wait_cluster_acquire(mbox_full, 0)
                    tot = list(_lds_v4_f32(mbox_base + off))
                for w in cutlass.range_constexpr(self.num_warps):
                    v = _lds_v4_f32(red_base + w * self.frag_bytes + off)
                    for i in cutlass.range_constexpr(4):
                        tot[i] = tot[i] + v[i]
                if rank == 0:
                    _st_async_v4_f32(
                        mbox_base + off,
                        tot[0],
                        tot[1],
                        tot[2],
                        tot[3],
                        mbox_full.toint(),
                        Int32(1),
                    )
                else:
                    t_idx = tidx >> 5
                    ln = tidx & 31
                    for i in cutlass.range_constexpr(4):
                        row = (ln >> 2) + (i >> 1) * 8
                        col = group * self.cluster_experts + t_idx * 8 + (ln & 3) * 2 + (i & 1)
                        if row < m:
                            _st_global_f32(out_addr + Int64((row * self.E + col) * 4), tot[i])
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    @cute.jit
    def _wfrag(self, w_warp, g, q, t: int, cc: int):
        box = t * self.boxes_per_slice + cc // 2
        unit = (4 * (cc % 2) + q) ^ g
        return _lds_v4_b32(w_warp + box * _W_BOX_BYTES + g * 128 + (unit << 4))


ShortcutRouterExactKernel.kernel.set_name_prefix(
    ShortcutRouterExactKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _choose_config(experts: int, hidden: int) -> tuple[int, int, int] | None:
    if hidden % _BOX_K != 0 or experts % 8 != 0:
        return None
    k64 = hidden // _BOX_K
    for tiles in (2, 1):
        if experts % (8 * tiles) != 0:
            continue
        w_bytes_c1 = tiles * hidden * 8 * 2
        if w_bytes_c1 <= _MAX_W_SMEM:
            for num_slices in range(16, 3, -1):
                if k64 % num_slices == 0 and num_slices <= 16:
                    return (num_slices, tiles, 1)
    for tiles in (2, 1):
        if experts % (8 * tiles) != 0:
            continue
        w_bytes_c2 = tiles * hidden * 8
        if w_bytes_c2 <= _MAX_W_SMEM:
            for num_slices in range(16, 3, -2):
                if k64 % num_slices == 0 and (num_slices // 2) <= 16:
                    return (num_slices, tiles, 2)
    return None


def rubin_router_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """Compute exact BF16 router logits ``[M, E]`` FP32 for ``M <= 16`` with PDL weight preload."""
    if not _USE_PDL_ROUTER:
        return None
    rows, hidden = x.shape
    experts = w.shape[0]
    if rows <= 0 or rows > MAX_M or w.data_ptr() % 16 != 0 or x.data_ptr() % 16 != 0:
        return None
    cfg = _choose_config(experts, hidden)
    if cfg is None:
        return None
    num_slices, tiles, cluster = cfg
    use_pdl = get_env_enable_pdl()
    key = (experts, hidden, num_slices, tiles, cluster, use_pdl)
    fn = _COMPILED.get(key)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        kern = ShortcutRouterExactKernel(experts, hidden, num_slices, tiles, cluster, use_pdl)
        fn = _COMPILED[key] = cute.compile(
            kern,
            make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            Int64(x.data_ptr()),
            Int32(rows),
            Int64(x.data_ptr()),
            stream,
            options="--opt-level 2",
        )
    out = torch.empty((rows, experts), dtype=torch.float32, device=x.device)
    fn(
        make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int64(x.data_ptr()),
        Int32(rows),
        Int64(out.data_ptr()),
        stream,
    )
    return out
