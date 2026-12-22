# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 epilogue-fused NVFP4 low-M GEMM push + Poll-Only WideResidual (TP2/TP4).

Fuses the 128-bit NVLink 6 peer push directly into `Nvfp4LowMKernel`'s epilogue registers
via convergent 8-lane warp shuffle (`shfl.sync.down.b32` + `prmt.b32`), eliminating both:
  1. Local HBM4 partial write + readback of `[M, hidden]` between GEMM and AllReduce, and
  2. The separate peer-push pass inside WideResidual AllReduce.

Supports two transport modes with the exact same 4-slot self-clean ring layout:
  - `push_mode=1` (P2P): 128-bit `st.global.v4.b32` to each peer's IPC buffer (works on every
    NVLink node, including clusters without NVLS multicast).
  - `push_mode=2` (NVLS): single 128-bit `multimem.st.relaxed.sys.global.v4.f32` per 8 columns
    to the NVLS multicast address (NVL72).

Followed immediately by `RubinPollOnlyWideResidualKernel`, which pre-loads the 3 FP32 residual
streams overlapped with peer arrival, polls all `world` slots with inline `-0.0` self-clean,
applies WideResidual + RMSNorm (+ optional inline FP8/NVFP4 quant), and advances `ring_state`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import BFloat16, Float32, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from .. import act_quant
from ..aten_reduce import VECTOR, mean_factor
from ..moe import rubin_nvls_lamport as rnvls
from ..ptx_math import add_rn, cluster_address, fma_rn, mul_rn, rsqrt_approx, store_cluster_f32
from ..rms_norm import accumulate_squares, combine_lanes, normalize_into
from ..wide_residual import row_split
from .nvfp4_low_m import (
    EPI_THREADS,
    EPI_WARP0,
    MAX_ROWS,
    QUANT_THREADS,
    QUANT_WARP0,
    SF_VEC,
    THREADS,
    TILE_M,
    Nvfp4LowMKernel,
    _add_rn,
    _bar_sync,
    _ld_global_f32,
    _ld_shared_f32,
    _mapa,
    _mul_rn,
    _st_async_v4,
    _st_shared_v4_f32,
    default_tactic,
    supported,
    tile_k_for,
)

ENABLE_PDL = get_env_enable_pdl()
NUM_SLOTS = rnvls.NUM_SLOTS
NEG0_BF16_PAIR = 0x80008000


# ---------------------------------------------------------------------------
# PTX helpers for convergent 8-BF16 warp-shuffle packing & peer push
# ---------------------------------------------------------------------------


@dsl_user_op
def _ld_acquire_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_clean_bf16_u32(val: Float32, *, loc=None, ip=None) -> Int32:
    """Convert FP32 -> BF16 in low 16 bits of Int32, sanitizing -0.0 (0x8000 -> 0x0000)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .b16 h;\n\t"
            ".reg .b32 u;\n\t"
            ".reg .pred p;\n\t"
            "cvt.rn.bf16.f32 h, $1;\n\t"
            "cvt.u32.u16 u, h;\n\t"
            "setp.eq.u32 p, u, 0x8000;\n\t"
            "selp.u32 $0, 0, u, p;\n\t"
            "}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack8_bf16_shfl(b_u32: Int32, *, loc=None, ip=None):
    """Pack 8 consecutive lanes' clean BF16 (low 16 bits) into 4 u32 words on (lane & 7) == 0."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(b_u32).ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .b32 hi, p0;\n\t"
        "shfl.sync.down.b32 hi, $4, 1, 31, 0xffffffff;\n\t"
        "prmt.b32 p0, $4, hi, 0x5410;\n\t"
        "mov.b32 $0, p0;\n\t"
        "shfl.sync.down.b32 $1, p0, 2, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 $2, p0, 4, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 $3, p0, 6, 31, 0xffffffff;\n\t"
        "}",
        "=&r,=&r,=&r,=&r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_v4_global_b32(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Ring container (P2P IPC or NVLS Multicast)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TpPushedPending:
    """Marker for a TP4 partial already pushed into `_tp_lam_push` by `Nvfp4LowMPushKernel`."""

    add_replicated: torch.Tensor | None = None


@dataclass
class RubinTpPushRing:
    rank: int
    world: int
    max_rows: int
    hidden: int
    buf_bytes: int
    push_mode: int  # 1 = P2P unicast, 2 = NVLS multimem
    buffers: Any  # keep IPC / McastDeviceMemory alive
    local_ptr: int
    peer_ptrs: tuple[int, int, int, int]  # (p0..p3) for P2P, or (mc_base, 0, 0, 0) for NVLS
    ring_state: torch.Tensor
    ring_state_ptr: int

    def fits(self, rows: int, hidden: int) -> bool:
        return 0 < rows <= self.max_rows and hidden == self.hidden


def build_tp_p2p_push_ring(
    mapping, hidden: int, max_rows: int, device: torch.device
) -> RubinTpPushRing | None:
    """Build 4-slot self-clean P2P IPC ring for epilogue-fused TP2/TP4 push."""
    from tensorrt_llm._ipc_utils import IpcMemory, cuda as cuda_drv

    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or hidden % 64 != 0 or max_rows <= 0:
        return None
    buf_bytes = max_rows * world * hidden * 2
    total_bytes = NUM_SLOTS * buf_bytes
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    ipc = IpcMemory(mapping, total_bytes, open_ipc=True)
    if not all(dist.tp_allgather(bool(ipc.open_ipc))):
        return None
    (err,) = cuda_drv.cuMemsetD32(ipc.local_ptr, NEG0_BF16_PAIR, total_bytes // 4)
    ok = err == cuda_drv.CUresult.CUDA_SUCCESS
    if not all(dist.tp_allgather(ok)):
        return None
    torch.cuda.synchronize(device)
    dist.tp_allgather(b"")
    ring_state = torch.zeros(2, dtype=torch.int32, device=device)
    ptrs = [int(p) for p in ipc.peer_ptrs] + [0] * (4 - world)
    return RubinTpPushRing(
        rank=rank,
        world=world,
        max_rows=max_rows,
        hidden=hidden,
        buf_bytes=buf_bytes,
        push_mode=1,
        buffers=ipc,
        local_ptr=int(ipc.local_ptr),
        peer_ptrs=(ptrs[0], ptrs[1], ptrs[2], ptrs[3]),
        ring_state=ring_state,
        ring_state_ptr=int(ring_state.data_ptr()),
    )


def build_tp_nvls_push_ring(
    mapping, hidden: int, max_rows: int, device: torch.device
) -> RubinTpPushRing | None:
    """Build 4-slot self-clean NVLS multicast ring for epilogue-fused TP2/TP4 push (NVL72)."""
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or hidden % 64 != 0 or max_rows <= 0:
        return None
    ring = rnvls.build_rubin_nvls_ring(
        mapping,
        max_per_rank_words=(max_rows * hidden) // 2,
        device=device,
        bf16_sentinel=True,
        tag="tp_push",
    )
    if ring is None:
        return None
    return RubinTpPushRing(
        rank=rank,
        world=world,
        max_rows=max_rows,
        hidden=hidden,
        buf_bytes=ring.buf_bytes,
        push_mode=2,
        buffers=ring,
        local_ptr=ring.uc_base,
        peer_ptrs=(ring.mc_base, 0, 0, 0),
        ring_state=ring.ring_state,
        ring_state_ptr=ring.ring_state_ptr,
    )


def build_tp_push_ring(
    mapping, hidden: int, max_rows: int, device: torch.device
) -> RubinTpPushRing | None:
    """Build dedicated 4-slot self-clean ring for epilogue-fused TP2/TP4 push.

    Prefers NVLS multicast (NVL72) and falls back symmetrically to P2P unicast IPC across
    all TP ranks via collective consensus.
    """
    world = mapping.tp_size
    if world not in (2, 4) or mapping.is_multi_node() or world > mapping.gpus_per_node:
        return None
    if hidden % 64 != 0 or max_rows <= 0:
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    nvls_ring = None
    try:
        nvls_ring = build_tp_nvls_push_ring(mapping, hidden, max_rows, device)
    except Exception as error:  # noqa: BLE001
        logger.warning(f"Nemotron Shortcut TP push NVLS init failed: {type(error).__name__}: {error}")
        nvls_ring = None
    if all(dist.tp_allgather(nvls_ring is not None)):
        logger.info(
            f"Nemotron Shortcut TP{world} epilogue push ring active (NVLS, max_rows={max_rows})"
        )
        return nvls_ring
    nvls_ring = None
    p2p_ring = None
    try:
        p2p_ring = build_tp_p2p_push_ring(mapping, hidden, max_rows, device)
    except Exception as error:  # noqa: BLE001
        logger.warning(f"Nemotron Shortcut TP push P2P init failed: {type(error).__name__}: {error}")
        p2p_ring = None
    if all(dist.tp_allgather(p2p_ring is not None)):
        logger.info(
            f"Nemotron Shortcut TP{world} epilogue push ring active (P2P, max_rows={max_rows})"
        )
        return p2p_ring
    return None


def as_tp_push_ring(nvls_ring: rnvls.RubinNvlsRing, hidden: int) -> RubinTpPushRing:
    """Wrap an existing `RubinNvlsRing` (`self._tp_lam_main`) with zero extra NVLS memory."""
    max_rows = (nvls_ring.max_per_rank_words * 2) // hidden
    return RubinTpPushRing(
        rank=nvls_ring.rank,
        world=nvls_ring.world,
        max_rows=max_rows,
        hidden=hidden,
        buf_bytes=nvls_ring.buf_bytes,
        push_mode=2,
        buffers=nvls_ring,
        local_ptr=nvls_ring.uc_base,
        peer_ptrs=(nvls_ring.mc_base, 0, 0, 0),
        ring_state=nvls_ring.ring_state,
        ring_state_ptr=nvls_ring.ring_state_ptr,
    )


# ---------------------------------------------------------------------------
# Kernel 1: Epilogue-Fused Nvfp4LowMKernel (P2P or NVLS 128-bit register push)
# ---------------------------------------------------------------------------


class Nvfp4LowMPushKernel(Nvfp4LowMKernel):
    """`Nvfp4LowMKernel` with convergent 8-lane warp-shuffle 128-bit peer push in epilogue.

    Directly pushes sanitized BF16 vectors from epilogue registers into the 4-slot self-clean
    ring (`push_mode=1` P2P unicast or `push_mode=2` NVLS `multimem.st`), eliminating local
    HBM4 partial round-trip and separate push kernel launch.
    """

    def __init__(
        self,
        n_pad: int,
        k: int,
        tile_n: int,
        ksplit: int,
        stages: int,
        use_pdl: bool,
        world: int,
        push_mode: int,
        prequant: bool = False,
        tile_k: int | None = None,
    ):
        assert n_pad % 128 == 0 and world in (2, 4) and push_mode in (1, 2)
        assert TILE_M // ksplit >= 8 and (TILE_M // ksplit) % 8 == 0
        super().__init__(
            n_pad=n_pad,
            k=k,
            tile_n=tile_n,
            ksplit=ksplit,
            stages=stages,
            use_pdl=use_pdl,
            early_trigger=False,
            debug=False,
            act=False,
            prequant=prequant,
            tile_k=tile_k,
        )
        self.world = world
        self.push_mode = push_mode
        self.row_bytes = n_pad * 2

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        sfw_ptr: cute.Pointer,
        x_addr: Int64,
        scale_addr: Int64,
        alpha_addr: Int64,
        dq_addr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        tp_rank: Int32,
        rows: Int32,
        x_stride: Int32,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(
            w_ptr, cute.make_ordered_layout((self.n_pad, self.k, 1), order=(1, 0, 2))
        )
        self.ab_dtype = w_ptr.value_type
        self.sf_dtype = sfw_ptr.value_type
        self.major = cutlass.utils.LayoutEnum.from_tensor(a).mma_major_mode()
        sfa = cute.make_tensor(sfw_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC))
        self._setup()
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_a, mA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            (TILE_M, self.tile_n, self.tile_k),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_sfa, mSFA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa,
            sfa_smem_layout,
            (TILE_M, self.tile_n, self.tile_k),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes = cute.size_in_bytes(self.ab_dtype, a_smem_layout) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem_layout
        )
        self.kernel(
            self.tiled_mma,
            self.tiled_mma_epi,
            tma_a,
            mA,
            tma_sfa,
            mSFA,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            w_ptr.toint(),
            sfw_ptr.toint(),
            x_addr,
            scale_addr,
            alpha_addr,
            dq_addr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            tp_rank,
            rows,
            x_stride,
        ).launch(
            grid=[(self.n_pad // TILE_M) * self.ksplit, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(self.ksplit, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_epi: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        w_base: Int64,
        sfw_base: Int64,
        x_addr: Int64,
        scale_addr: Int64,
        alpha_addr: Int64,
        dq_addr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        tp_rank: Int32,
        rows: Int32,
        x_stride: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        ksplit = self.ksplit
        mt = cta // ksplit
        rank = cta % ksplit
        n_local = Int32(self.base)
        if rank < self.extra:
            n_local = n_local + 1
        t0 = rank * self.base + cutlass.min(rank, Int32(self.extra))
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)
        Stages = self.stages

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, Stages]
            empty: cute.struct.MemRange[cutlass.Int64, Stages]
            b_full: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_full: cutlass.Int64
            tmem_bar: cutlass.Int64
            mail: cutlass.Int64
            tmem_base: cutlass.Int32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        acc_full = storage.acc_full.ptr
        tmem_bar = storage.tmem_bar.ptr
        mail = storage.mail.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                    cute.arch.mbarrier_init(b_full + s, QUANT_THREADS)
                cute.arch.mbarrier_init(acc_full, 1)
                cute.arch.mbarrier_init(tmem_bar, 32 + EPI_THREADS)
                cute.arch.mbarrier_init(mail, 1)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(ksplit > 1):
            cute.arch.cluster_arrive()

        sA = smem.allocate_tensor(
            element_type=self.ab_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.ab_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfa_smem_layout_staged, byte_alignment=128
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfb_smem_layout_staged, byte_alignment=128
        )
        part = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.tile_n * TILE_M if self.ksplit > 1 else 1,)),
            byte_alignment=16,
        )
        cute.arch.barrier()

        if warp_idx == 0:
            self.load_weights(
                full,
                empty,
                tma_atom_a,
                mA_mkl,
                sA,
                tma_atom_sfa,
                mSFA_mkl,
                sSFA,
                tiled_mma,
                cluster_layout_vmnk,
                mt,
                t0,
                n_local,
                w_base,
                sfw_base,
            )
        elif warp_idx == 1:
            self.mma(
                full,
                empty,
                b_full,
                acc_full,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                n_local,
            )
        else:
            alpha = _ld_global_f32(alpha_addr)
            if cutlass.const_expr(self.prequant):
                self.load_prequant(
                    b_full,
                    empty,
                    sB.iterator.toint(),
                    sSFB.iterator.toint(),
                    tidx - QUANT_WARP0 * 32,
                    t0,
                    n_local,
                    x_addr,
                    dq_addr,
                    rows,
                )
            else:
                sf_scale = _ld_global_f32(scale_addr)
                self.quantize(
                    b_full,
                    empty,
                    sB.iterator.toint(),
                    sSFB.iterator.toint(),
                    tidx - QUANT_WARP0 * 32,
                    t0,
                    n_local,
                    x_addr,
                    sf_scale,
                    Int64(0),
                    Int64(0),
                    rows,
                    x_stride,
                )
            if warp_idx >= EPI_WARP0:
                self.drain_push(
                    acc_full,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    tiled_mma_epi,
                    tidx - EPI_WARP0 * 32,
                    part.iterator.toint(),
                    mail,
                    mt,
                    rank,
                    alpha,
                    p0,
                    p1,
                    p2,
                    p3,
                    ring_state,
                    buf_bytes,
                    tp_rank,
                    rows,
                )
        if cutlass.const_expr(ksplit > 1):
            if warp_idx < EPI_WARP0:
                cute.arch.cluster_wait()
        cute.arch.barrier()
        if warp_idx == 1:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def _push_v4(
        self,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        slot_off: Int64,
        elem_off: Int64,
        w0: Int32,
        w1: Int32,
        w2: Int32,
        w3: Int32,
    ):
        if cutlass.const_expr(self.push_mode == 2):
            rnvls._multimem_st_v4(p0 + slot_off + elem_off, w0, w1, w2, w3)
        else:
            peers = (p0, p1, p2, p3)
            for p in cutlass.range_constexpr(self.world):
                _st_v4_global_b32(peers[p] + slot_off + elem_off, w0, w1, w2, w3)

    @cute.jit
    def drain_push(
        self,
        acc_full,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        epi_tid: Int32,
        mail_base: Int32,
        mail,
        mt: Int32,
        rank: Int32,
        alpha: Float32,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        tp_rank: Int32,
        rows: Int32,
    ):
        share = TILE_M // self.ksplit
        if cutlass.const_expr(self.ksplit > 1):
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    mail, (self.ksplit - 1) * share * self.tile_n * 4
                )
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, self.tile_n)))
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.tile_n), tcgen05.Pack.NONE), Float32
        )
        epi_tile = (TILE_M, self.tile_n)
        tAcc = cute.flat_divide(
            cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[((None, None), 0, 0)], epi_tile
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc[(None, None, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tTR_cL = thr_copy_t2r.partition_D(cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile))
        rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, Float32)
        crd = tTR_cL[(None, None, None, 0, 0)]
        row, _c0 = crd[0]
        cute.arch.mbarrier_wait(acc_full, 0)
        cute.copy(tiled_copy_t2r, thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)], rAcc)
        cute.arch.fence_view_async_tmem_load()

        # Wait for upstream kernel (and its ring_state release) before acquiring slot.
        if cutlass.const_expr(self.use_pdl):
            rnvls._gdc_wait()
        slot = _ld_acquire_gpu_u32(ring_state) & Int32(NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(buf_bytes)

        if cutlass.const_expr(self.ksplit == 1):
            col = Int64(mt * TILE_M + row)
            for j in cutlass.range_constexpr(self.tile_n):
                if j < rows:
                    b_u32 = _f32_to_clean_bf16_u32(_mul_rn(rAcc[j], alpha))
                    w0, w1, w2, w3 = _pack8_bf16_shfl(b_u32)
                    if (epi_tid & Int32(7)) == Int32(0):
                        elem_off = (
                            Int64(j * self.world + tp_rank) * Int64(self.row_bytes) + col * 2
                        )
                        self._push_v4(p0, p1, p2, p3, slot_off, elem_off, w0, w1, w2, w3)
        else:
            cute.arch.cluster_wait()
            owner = row // share
            mb_slot = mail_base + (rank * share + row % share) * (self.tile_n * 4)
            if owner != rank:
                dst = _mapa(mb_slot, owner)
                bar = _mapa(mail.toint(), owner)
                for j in cutlass.range_constexpr(0, self.tile_n, 4):
                    _st_async_v4(dst + j * 4, rAcc[j], rAcc[j + 1], rAcc[j + 2], rAcc[j + 3], bar)
            else:
                for j in cutlass.range_constexpr(0, self.tile_n, 4):
                    _st_shared_v4_f32(
                        mb_slot + j * 4, rAcc[j], rAcc[j + 1], rAcc[j + 2], rAcc[j + 3]
                    )
            _bar_sync(2, EPI_THREADS)
            cute.arch.mbarrier_wait(mail, 0)
            rank_stride = share * self.tile_n * 4
            total_items = rows * share
            n_iters = (total_items + EPI_THREADS - 1) // EPI_THREADS
            for it in cutlass.range(n_iters, unroll=1):
                idx = epi_tid + it * EPI_THREADS
                val = Float32(0.0)
                if idx < total_items:
                    j = idx // share
                    i = idx % share
                    offset = mail_base + (i * self.tile_n + j) * 4
                    total = _ld_shared_f32(offset)
                    for p in cutlass.range_constexpr(1, self.ksplit):
                        total = _add_rn(total, _ld_shared_f32(offset + p * rank_stride))
                    val = _mul_rn(total, alpha)
                b_u32 = _f32_to_clean_bf16_u32(val)
                w0, w1, w2, w3 = _pack8_bf16_shfl(b_u32)
                if idx < total_items:
                    if (epi_tid & Int32(7)) == Int32(0):
                        j = idx // share
                        i = idx % share
                        col = Int64(mt * TILE_M + rank * share + i)
                        elem_off = (
                            Int64(j * self.world + tp_rank) * Int64(self.row_bytes) + col * 2
                        )
                        self._push_v4(p0, p1, p2, p3, slot_off, elem_off, w0, w1, w2, w3)


Nvfp4LowMPushKernel.kernel.set_name_prefix(
    Nvfp4LowMPushKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_COMPILED_PUSH: dict[tuple, Any] = {}


def can_nvfp4_low_m_push(
    rows: int,
    n_pad: int,
    k: int,
    ring: RubinTpPushRing | None,
    *,
    x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    tk = tile_k_for(k)
    if (
        ring is None
        or not ring.fits(rows, n_pad)
        or rows > MAX_ROWS
        or n_pad % 128 != 0
        or k % tk != 0
        or not supported(n_pad, k, rows, tk)
    ):
        return False
    prequant = x_fp4 is not None
    if prequant:
        xq, xsf = x_fp4
        if (
            not (xq.is_contiguous() and xsf.is_contiguous())
            or (xq.data_ptr() | xsf.data_ptr()) % 16 != 0
        ):
            return False
    if torch.cuda.is_current_stream_capturing():
        tile_n, ksplit, stages = default_tactic(n_pad, k, rows, tk)
        key = (
            n_pad,
            k,
            tk,
            tile_n,
            ksplit,
            stages,
            ENABLE_PDL,
            ring.world,
            ring.push_mode,
            prequant,
        )
        if key not in _COMPILED_PUSH:
            return False
        if (n_pad, ring.world, rnvls.wr_nvls_split(rows)) not in _WARMED_POLL_SPLITS:
            return False
    return True


def nvfp4_low_m_push(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    alpha: torch.Tensor,
    ring: RubinTpPushRing,
    *,
    x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    tactic: tuple[int, int, int] | None = None,
    tile_k: int | None = None,
) -> None:
    """Run NVFP4 low-M GEMM and push BF16 partials directly from epilogue registers to `ring`."""
    rows = x_fp4[0].shape[0] if x_fp4 is not None else x.shape[0]
    n_pad = weight.shape[0]
    k = weight.shape[1] * 2
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    assert ring.fits(rows, n_pad) and rows <= MAX_ROWS
    prequant = x_fp4 is not None
    tile_n, ksplit, stages = default_tactic(n_pad, k, rows, tk) if tactic is None else tactic
    assert 0 < rows <= tile_n
    p0, p1, p2, p3 = ring.peer_ptrs
    if prequant:
        xq, xsf = x_fp4
        x_addr = int(xq.data_ptr())
        dq_addr = int(xsf.data_ptr())
        scale_addr = int(alpha.data_ptr())
        x_stride = k
    else:
        xc = x if x.stride(1) == 1 else x.contiguous()
        x_addr = int(xc.data_ptr())
        dq_addr = int(alpha.data_ptr())
        scale_addr = int(input_scale.data_ptr())
        x_stride = int(xc.stride(0))
    args = (
        gmem_ptr(weight, cutlass.Float4E2M1FN, 32),
        gmem_ptr(weight_scale, cutlass.Float8E4M3FN, 16),
        Int64(x_addr),
        Int64(scale_addr),
        Int64(alpha.data_ptr()),
        Int64(dq_addr),
        Int64(p0),
        Int64(p1),
        Int64(p2),
        Int64(p3),
        Int64(ring.ring_state_ptr),
        Int32(ring.buf_bytes),
        Int32(ring.rank),
        Int32(rows),
        Int32(x_stride),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    key = (
        n_pad,
        k,
        tk,
        tile_n,
        ksplit,
        stages,
        ENABLE_PDL,
        ring.world,
        ring.push_mode,
        prequant,
    )
    fn = _COMPILED_PUSH.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile nvfp4_low_m_push before CUDA graph capture")
        kern = Nvfp4LowMPushKernel(
            n_pad=n_pad,
            k=k,
            tile_n=tile_n,
            ksplit=ksplit,
            stages=stages,
            use_pdl=ENABLE_PDL,
            world=ring.world,
            push_mode=ring.push_mode,
            prequant=prequant,
            tile_k=tk,
        )
        fn = cute.compile(kern, *args)
        _COMPILED_PUSH[key] = fn
    fn(*args)


# ---------------------------------------------------------------------------
# Kernel 2: Poll-Only WideResidual (consumes epilogue-pushed 4-slot ring)
# ---------------------------------------------------------------------------


class RubinPollOnlyWideResidualKernel:
    """Poll-Only Ring B WideResidual consuming epilogue-pushed TP2/TP4 BF16 partials.

    - ZERO local partial HBM4 read!
    - ZERO peer push!
    - Pre-loads all 3 FP32 residual streams overlapped with peer packet arrival!
    - Polls all `world` slots (0..world-1) with inline self-clean to `-0.0`, fuses exact
      deterministic rank-order sum + WideResidual + 1 or 2 RMSNorms (+ optional FP8/NVFP4 quant).
    """

    def __init__(
        self,
        hidden: int,
        world: int,
        block: int,
        split: int,
        store: bool,
        num_reads: int,
        has_add: bool = False,
        quants: tuple[int, int] = (act_quant.NONE, act_quant.NONE),
    ):
        assert (
            hidden % 64 == 0
            and split in (1, 2, 4, 8)
            and block % 32 == 0
            and 32 <= block <= 512
            and num_reads in (1, 2)
        )
        self.hidden = hidden
        self.world = world
        self.split = split
        self.store = store
        self.num_reads = num_reads
        self.has_add = has_add
        self.q0, self.q1 = quants[0], (quants[1] if num_reads == 2 else act_quant.NONE)
        self.threads = block
        self.num_warps = block // 32
        self.vectors = hidden // VECTOR
        self.vec8_total = hidden // 8
        self.vec8_per_cta = -(-((self.vec8_total + 1) // 2) // split) * 2
        self.iters8 = -(-self.vec8_per_cta // block)
        self.row_bytes = hidden * 2
        self.padded_cols = act_quant.padded_scale_cols(hidden)

    @cute.jit
    def _vec8(self, slot8, crank):
        return crank * self.vec8_per_cta + slot8

    @cute.jit
    def __call__(
        self,
        streams: cute.Tensor,
        add_ptr: Int64,
        uc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        write_f: cute.Tensor,
        retain_f: cute.Tensor,
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        read_f1: cute.Tensor,
        weight1: cute.Tensor,
        out1: cute.Tensor,
        q0_scale: cute.Tensor,
        q0_data: cute.Tensor,
        q0_sf: cute.Tensor,
        q1_scale: cute.Tensor,
        q1_data: cute.Tensor,
        q1_sf: cute.Tensor,
        factor: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        m = streams.shape[0]
        self.kernel(
            streams,
            add_ptr,
            uc_base,
            ring_state,
            buf_bytes,
            write_f,
            retain_f,
            read_f0,
            weight0,
            out0,
            read_f1,
            weight1,
            out1,
            q0_scale,
            q0_data,
            q0_sf,
            q1_scale,
            q1_data,
            q1_sf,
            m,
            factor,
            eps,
        ).launch(
            grid=(m * self.split, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split, 1, 1) if cutlass.const_expr(self.split > 1) else None,
            stream=stream,
            use_pdl=ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        streams: cute.Tensor,
        add_ptr: Int64,
        uc_base: Int64,
        ring_state: Int64,
        buf_bytes: Int32,
        write_f: cute.Tensor,
        retain_f: cute.Tensor,
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        read_f1: cute.Tensor,
        weight1: cute.Tensor,
        out1: cute.Tensor,
        q0_scale: cute.Tensor,
        q0_data: cute.Tensor,
        q0_sf: cute.Tensor,
        q1_scale: cute.Tensor,
        q1_data: cute.Tensor,
        q1_sf: cute.Tensor,
        m: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.split
        crank = cta % self.split
        warp = tid >> 5
        lane = tid & 31

        smem = cutlass.utils.SmemAllocator()
        wsum0 = smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)
        wsum1 = (
            smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)
            if cutlass.const_expr(self.num_reads == 2)
            else wsum0
        )
        gather0 = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        gather1 = (
            smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            if cutlass.const_expr(self.num_reads == 2)
            else gather0
        )
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((2,)), byte_alignment=16)

        f0 = [Float32(read_f0[k]) for k in range(3)]
        f1 = [Float32(read_f1[k]) for k in range(3)] if cutlass.const_expr(self.num_reads == 2) else f0
        gains = [Float32(write_f[k]) for k in range(3)]
        keeps = [Float32(retain_f[k]) for k in range(3)]

        w0_vecs = cute.zipped_divide(weight0, (VECTOR,))
        w1_vecs = cute.zipped_divide(weight1, (VECTOR,)) if cutlass.const_expr(self.num_reads == 2) else w0_vecs
        s_vecs = cute.zipped_divide(streams[row, None], (VECTOR,))

        w0_held = []
        w1_held = []
        s_held = []
        for it8 in cutlass.range_constexpr(self.iters8):
            slot8 = tid + it8 * self.threads
            j8 = self._vec8(slot8, crank)
            w0_a = cute.make_rmem_tensor((VECTOR,), BFloat16)
            w0_b = cute.make_rmem_tensor((VECTOR,), BFloat16)
            w1_a = cute.make_rmem_tensor((VECTOR,), BFloat16)
            w1_b = cute.make_rmem_tensor((VECTOR,), BFloat16)
            frags0 = [cute.make_rmem_tensor((VECTOR,), Float32) for _ in range(3)]
            frags1 = [cute.make_rmem_tensor((VECTOR,), Float32) for _ in range(3)]
            if slot8 < self.vec8_per_cta and j8 < self.vec8_total:
                j0 = j8 * 2
                j1 = j0 + 1
                cute.autovec_copy(w0_vecs[(None, j0)], w0_a)
                cute.autovec_copy(w0_vecs[(None, j1)], w0_b)
                if cutlass.const_expr(self.num_reads == 2):
                    cute.autovec_copy(w1_vecs[(None, j0)], w1_a)
                    cute.autovec_copy(w1_vecs[(None, j1)], w1_b)
                for k in cutlass.range_constexpr(3):
                    cute.autovec_copy(s_vecs[(None, k * self.vectors + j0)], frags0[k])
                    cute.autovec_copy(s_vecs[(None, k * self.vectors + j1)], frags1[k])
            w0_held.append((w0_a, w0_b))
            w1_held.append((w1_a, w1_b))
            s_held.append((frags0, frags1))

        qc0 = (
            act_quant.QuantConstants(self.q0, q0_scale)
            if cutlass.const_expr(self.q0 != act_quant.NONE)
            else None
        )
        qc1 = (
            act_quant.QuantConstants(self.q1, q1_scale)
            if cutlass.const_expr(self.num_reads == 2 and self.q1 != act_quant.NONE)
            else None
        )

        if cutlass.const_expr(ENABLE_PDL):
            rnvls._gdc_wait()
        gstep = _ld_acquire_gpu_u32(ring_state)
        slot = gstep & Int32(NUM_SLOTS - 1)
        slot_off = Int64(slot) * Int64(buf_bytes)
        uc_row = uc_base + slot_off + Int64(row * self.world) * Int64(self.row_bytes)
        add_row = add_ptr + Int64(row) * Int64(self.row_bytes)

        acc0 = cute.make_rmem_tensor((VECTOR,), Float32)
        acc0.fill(0.0)
        acc1 = cute.make_rmem_tensor((VECTOR,), Float32)
        acc1.fill(0.0)
        m0_held = []
        m1_held = []

        for it8 in cutlass.range_constexpr(self.iters8):
            slot8 = tid + it8 * self.threads
            j8 = self._vec8(slot8, crank)
            m0_a = cute.make_rmem_tensor((VECTOR,), BFloat16)
            m0_b = cute.make_rmem_tensor((VECTOR,), BFloat16)
            m1_a = cute.make_rmem_tensor((VECTOR,), BFloat16)
            m1_b = cute.make_rmem_tensor((VECTOR,), BFloat16)
            if slot8 < self.vec8_per_cta and j8 < self.vec8_total:
                off = Int64(j8) * 16
                words = cute.make_rmem_tensor((self.world * 4,), Int32)
                arrived = cute.make_rmem_tensor((self.world,), Int32)
                for r in cutlass.range_constexpr(self.world):
                    arrived[r] = Int32(0)
                done = Int32(0)
                while done == 0:
                    done = Int32(1)
                    for r in cutlass.range_constexpr(self.world):
                        if arrived[r] == 0:
                            paddr = uc_row + Int64(r * self.row_bytes) + off
                            pw = rnvls._ld_volatile_v4(paddr)
                            if rnvls._clean4_bf16(pw[0], pw[1], pw[2], pw[3]) != 0:
                                words[r * 4 + 0] = pw[0]
                                words[r * 4 + 1] = pw[1]
                                words[r * 4 + 2] = pw[2]
                                words[r * 4 + 3] = pw[3]
                                rnvls._st_volatile_v4_neg0_bf16(paddr)
                                arrived[r] = Int32(1)
                            else:
                                done = Int32(0)
                acc = [Float32(0.0) for _ in range(8)]
                for r in cutlass.range_constexpr(self.world):
                    acc[0], acc[1] = rnvls._acc_bf16x2(words[r * 4 + 0], acc[0], acc[1])
                    acc[2], acc[3] = rnvls._acc_bf16x2(words[r * 4 + 1], acc[2], acc[3])
                    acc[4], acc[5] = rnvls._acc_bf16x2(words[r * 4 + 2], acc[4], acc[5])
                    acc[6], acc[7] = rnvls._acc_bf16x2(words[r * 4 + 3], acc[6], acc[7])
                u_val = [rnvls._round_f32_bf16_f32(acc[e]) for e in range(8)]
                if cutlass.const_expr(self.has_add):
                    aw = rnvls._ld_v4(add_row + off)
                    for wi in cutlass.range_constexpr(4):
                        al, ah = rnvls._unpack_bf16x2(aw[wi])
                        u_val[wi * 2] = rnvls._round_f32_bf16_f32(add_rn(al, u_val[wi * 2]))
                        u_val[wi * 2 + 1] = rnvls._round_f32_bf16_f32(
                            add_rn(ah, u_val[wi * 2 + 1])
                        )
                frags0, frags1 = s_held[it8]
                for half in cutlass.range_constexpr(2):
                    frags = frags0 if half == 0 else frags1
                    j_vec = j8 * 2 + half
                    m0f = cute.make_rmem_tensor((VECTOR,), Float32)
                    m0f.fill(0.0)
                    m1f = cute.make_rmem_tensor((VECTOR,), Float32)
                    m1f.fill(0.0)
                    for k in cutlass.range_constexpr(3):
                        sv = cute.make_rmem_tensor((VECTOR,), Float32)
                        for e in cutlass.range_constexpr(4):
                            sv[e] = fma_rn(
                                u_val[half * 4 + e], gains[k], mul_rn(frags[k][e], keeps[k])
                            )
                            m0f[e] = fma_rn(sv[e], f0[k], m0f[e])
                            if cutlass.const_expr(self.num_reads == 2):
                                m1f[e] = fma_rn(sv[e], f1[k], m1f[e])
                        if cutlass.const_expr(self.store):
                            cute.autovec_copy(sv, s_vecs[(None, k * self.vectors + j_vec)])
                    mb0 = m0_a if half == 0 else m0_b
                    mb0.store(m0f.load().to(BFloat16))
                    vf0 = cute.make_rmem_tensor((VECTOR,), Float32)
                    vf0.store(mb0.load().to(Float32))
                    accumulate_squares(acc0, vf0)
                    if cutlass.const_expr(self.num_reads == 2):
                        mb1 = m1_a if half == 0 else m1_b
                        mb1.store(m1f.load().to(BFloat16))
                        vf1 = cute.make_rmem_tensor((VECTOR,), Float32)
                        vf1.store(mb1.load().to(Float32))
                        accumulate_squares(acc1, vf1)
            m0_held.append((m0_a, m0_b))
            m1_held.append((m1_a, m1_b))

        s0 = combine_lanes(acc0)
        s1 = combine_lanes(acc1) if cutlass.const_expr(self.num_reads == 2) else Float32(0.0)
        for hop in cutlass.range_constexpr(5):
            s0 = add_rn(s0, cute.arch.shuffle_sync_down(s0, offset=16 >> hop))
            if cutlass.const_expr(self.num_reads == 2):
                s1 = add_rn(s1, cute.arch.shuffle_sync_down(s1, offset=16 >> hop))
        if lane == 0:
            wsum0[warp] = s0
            if cutlass.const_expr(self.num_reads == 2):
                wsum1[warp] = s1
        cute.arch.sync_threads()

        if cutlass.const_expr(self.split == 1):
            if tid == 0:
                cs0 = wsum0[0]
                cs1 = wsum1[0] if cutlass.const_expr(self.num_reads == 2) else Float32(0.0)
                for w in cutlass.range_constexpr(1, self.num_warps):
                    cs0 = add_rn(cs0, wsum0[w])
                    if cutlass.const_expr(self.num_reads == 2):
                        cs1 = add_rn(cs1, wsum1[w])
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(cs0, factor), eps))
                if cutlass.const_expr(self.num_reads == 2):
                    scale_s[1] = rsqrt_approx(add_rn(mul_rn(cs1, factor), eps))
        else:
            if warp == 0 and lane < self.split:
                cs0 = wsum0[0]
                cs1 = wsum1[0] if cutlass.const_expr(self.num_reads == 2) else Float32(0.0)
                for w in cutlass.range_constexpr(1, self.num_warps):
                    cs0 = add_rn(cs0, wsum0[w])
                    if cutlass.const_expr(self.num_reads == 2):
                        cs1 = add_rn(cs1, wsum1[w])
                store_cluster_f32(cluster_address(gather0.iterator + crank, lane), cs0)
                if cutlass.const_expr(self.num_reads == 2):
                    store_cluster_f32(cluster_address(gather1.iterator + crank, lane), cs1)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if tid == 0:
                rs0 = gather0[0]
                rs1 = gather1[0] if cutlass.const_expr(self.num_reads == 2) else Float32(0.0)
                for r in cutlass.range_constexpr(1, self.split):
                    rs0 = add_rn(rs0, gather0[r])
                    if cutlass.const_expr(self.num_reads == 2):
                        rs1 = add_rn(rs1, gather1[r])
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(rs0, factor), eps))
                if cutlass.const_expr(self.num_reads == 2):
                    scale_s[1] = rsqrt_approx(add_rn(mul_rn(rs1, factor), eps))
        cute.arch.sync_threads()

        inv0 = scale_s[0]
        o0_vecs = cute.zipped_divide(out0[row, None], (VECTOR,))
        for it8 in cutlass.range_constexpr(self.iters8):
            slot8 = tid + it8 * self.threads
            j8 = self._vec8(slot8, crank)
            valid = slot8 < self.vec8_per_cta and j8 < self.vec8_total
            m0_a, m0_b = m0_held[it8]
            w0_a, w0_b = w0_held[it8]
            res_a = cute.make_rmem_tensor((VECTOR,), BFloat16)
            res_b = cute.make_rmem_tensor((VECTOR,), BFloat16)
            res_a.fill(0.0)
            res_b.fill(0.0)
            if valid:
                normalize_into(res_a, m0_a.load().to(Float32), inv0, w0_vecs, j8 * 2, w0_a)
                normalize_into(res_b, m0_b.load().to(Float32), inv0, w0_vecs, j8 * 2 + 1, w0_b)
                cute.autovec_copy(res_a, o0_vecs[(None, j8 * 2)])
                cute.autovec_copy(res_b, o0_vecs[(None, j8 * 2 + 1)])
            if cutlass.const_expr(self.q0 == act_quant.NVFP4):
                fa = cute.make_rmem_tensor((VECTOR,), Float32)
                fb = cute.make_rmem_tensor((VECTOR,), Float32)
                fa.store(res_a.load().to(Float32))
                fb.store(res_b.load().to(Float32))
                am = act_quant.max_f32(
                    act_quant.abs_max4(fa[0], fa[1], fa[2], fa[3]),
                    act_quant.abs_max4(fb[0], fb[1], fb[2], fb[3]),
                )
                am = act_quant.max_f32(am, cute.arch.shuffle_sync_bfly(am, offset=1))
                byte, oscale = act_quant.nvfp4_block_scale(
                    am, qc0.sf_scale, qc0.rcp_sf_scale, qc0.rcp_six
                )
                ca = act_quant.e2m1x4(fa[0], fa[1], fa[2], fa[3], oscale)
                cb = act_quant.e2m1x4(fb[0], fb[1], fb[2], fb[3], oscale)
                if valid:
                    act_quant.store_codes(act_quant.NVFP4, q0_data, row, j8 * 2, ca)
                    act_quant.store_codes(act_quant.NVFP4, q0_data, row, j8 * 2 + 1, cb)
                    if (j8 & 1) == 0:
                        act_quant.store_scale(q0_sf, row, j8 * 2, self.padded_cols, byte)
            elif cutlass.const_expr(self.q0 == act_quant.FP8):
                fa = cute.make_rmem_tensor((VECTOR,), Float32)
                fb = cute.make_rmem_tensor((VECTOR,), Float32)
                fa.store(res_a.load().to(Float32))
                fb.store(res_b.load().to(Float32))
                ca = act_quant.e4m3x4(fa[0], fa[1], fa[2], fa[3], qc0.factor)
                cb = act_quant.e4m3x4(fb[0], fb[1], fb[2], fb[3], qc0.factor)
                if valid:
                    act_quant.store_codes(act_quant.FP8, q0_data, row, j8 * 2, ca)
                    act_quant.store_codes(act_quant.FP8, q0_data, row, j8 * 2 + 1, cb)

        if cutlass.const_expr(self.num_reads == 2):
            inv1 = scale_s[1]
            o1_vecs = cute.zipped_divide(out1[row, None], (VECTOR,))
            for it8 in cutlass.range_constexpr(self.iters8):
                slot8 = tid + it8 * self.threads
                j8 = self._vec8(slot8, crank)
                valid = slot8 < self.vec8_per_cta and j8 < self.vec8_total
                m1_a, m1_b = m1_held[it8]
                w1_a, w1_b = w1_held[it8]
                res_a = cute.make_rmem_tensor((VECTOR,), BFloat16)
                res_b = cute.make_rmem_tensor((VECTOR,), BFloat16)
                res_a.fill(0.0)
                res_b.fill(0.0)
                if valid:
                    normalize_into(res_a, m1_a.load().to(Float32), inv1, w1_vecs, j8 * 2, w1_a)
                    normalize_into(res_b, m1_b.load().to(Float32), inv1, w1_vecs, j8 * 2 + 1, w1_b)
                    cute.autovec_copy(res_a, o1_vecs[(None, j8 * 2)])
                    cute.autovec_copy(res_b, o1_vecs[(None, j8 * 2 + 1)])
                if cutlass.const_expr(self.q1 == act_quant.FP8):
                    fa = cute.make_rmem_tensor((VECTOR,), Float32)
                    fb = cute.make_rmem_tensor((VECTOR,), Float32)
                    fa.store(res_a.load().to(Float32))
                    fb.store(res_b.load().to(Float32))
                    ca = act_quant.e4m3x4(fa[0], fa[1], fa[2], fa[3], qc1.factor)
                    cb = act_quant.e4m3x4(fb[0], fb[1], fb[2], fb[3], qc1.factor)
                    if valid:
                        act_quant.store_codes(act_quant.FP8, q1_data, row, j8 * 2, ca)
                        act_quant.store_codes(act_quant.FP8, q1_data, row, j8 * 2 + 1, cb)
                elif cutlass.const_expr(self.q1 == act_quant.NVFP4):
                    fa = cute.make_rmem_tensor((VECTOR,), Float32)
                    fb = cute.make_rmem_tensor((VECTOR,), Float32)
                    fa.store(res_a.load().to(Float32))
                    fb.store(res_b.load().to(Float32))
                    am = act_quant.max_f32(
                        act_quant.abs_max4(fa[0], fa[1], fa[2], fa[3]),
                        act_quant.abs_max4(fb[0], fb[1], fb[2], fb[3]),
                    )
                    am = act_quant.max_f32(am, cute.arch.shuffle_sync_bfly(am, offset=1))
                    byte, oscale = act_quant.nvfp4_block_scale(
                        am, qc1.sf_scale, qc1.rcp_sf_scale, qc1.rcp_six
                    )
                    ca = act_quant.e2m1x4(fa[0], fa[1], fa[2], fa[3], oscale)
                    cb = act_quant.e2m1x4(fb[0], fb[1], fb[2], fb[3], oscale)
                    if valid:
                        act_quant.store_codes(act_quant.NVFP4, q1_data, row, j8 * 2, ca)
                        act_quant.store_codes(act_quant.NVFP4, q1_data, row, j8 * 2 + 1, cb)
                        if (j8 & 1) == 0:
                            act_quant.store_scale(q1_sf, row, j8 * 2, self.padded_cols, byte)

        if cutlass.const_expr(self.q0 == act_quant.NVFP4):
            act_quant.zero_scale_pad(
                q0_sf, m, self.padded_cols, cta * self.threads + tid, m * self.split * self.threads
            )
        if cutlass.const_expr(self.num_reads == 2 and self.q1 == act_quant.NVFP4):
            act_quant.zero_scale_pad(
                q1_sf, m, self.padded_cols, cta * self.threads + tid, m * self.split * self.threads
            )
        cute.arch.sync_threads()
        if tid == 0:
            rnvls._advance_ring_step(ring_state, m * self.split, gstep, launch_pdl=bool(ENABLE_PDL))


RubinPollOnlyWideResidualKernel.kernel.set_name_prefix(
    RubinPollOnlyWideResidualKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_WARMED_POLL_SPLITS: set[tuple[int, int, int]] = set()


@functools.cache
def _compile_poll_only_wr(
    hidden: int,
    world: int,
    block: int,
    split: int,
    store: bool,
    num_reads: int,
    has_add: bool,
    q0: int,
    q1: int,
):
    rows = cute.sym_int()
    q0_code = Int32 if q0 == act_quant.FP8 else Int16
    q1_code = Int32 if q1 == act_quant.FP8 else Int16
    kern = RubinPollOnlyWideResidualKernel(
        hidden=hidden,
        world=world,
        block=block,
        split=split,
        store=store,
        num_reads=num_reads,
        has_add=has_add,
        quants=(q0, q1),
    )
    return cute.compile(
        kern,
        cute.runtime.make_fake_tensor(
            Float32, (rows, 3 * hidden), stride=(cute.sym_int64(divisibility=VECTOR), 1), assumed_align=16
        ),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=8),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=8),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=8),
        cute.runtime.make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, hidden), stride=(cute.sym_int64(divisibility=VECTOR), 1), assumed_align=8
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (3,), assumed_align=8),
        cute.runtime.make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, hidden), stride=(cute.sym_int64(divisibility=VECTOR), 1), assumed_align=8
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q0_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q1_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def rubin_poll_only_wide_residual(
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: list[tuple[torch.Tensor, torch.Tensor]],
    eps: float,
    ring: RubinTpPushRing,
    *,
    keep: bool = True,
    add_replicated: torch.Tensor | None = None,
    plans: tuple[Any, Any] = (None, None),
) -> tuple[torch.Tensor | None, list[torch.Tensor]]:
    """Run Poll-Only WideResidual consuming epilogue-pushed partials in `ring`."""
    rows, n_streams, hidden = streams.shape
    assert n_streams == 3 and 1 <= len(reads) <= 2 and ring.fits(rows, hidden)
    src = streams.reshape(rows, 3 * hidden)
    dev = streams.device
    has_add = add_replicated is not None
    add_c = add_replicated.contiguous() if has_add else None
    add_ptr = int(add_c.data_ptr()) if add_c is not None else 0
    split = rnvls.wr_nvls_split(rows)
    block = 256
    outs = [torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev) for _ in reads]
    q0_kind, q0_buf, q0_sc, q0_data, q0_sf = rnvls._prep_quant_args(
        plans[0] if len(plans) > 0 else None, rows, hidden, outs[0]
    )
    if len(reads) == 2:
        f1, w1 = reads[1]
        o1 = outs[1]
        q1_kind, q1_buf, q1_sc, q1_data, q1_sf = rnvls._prep_quant_args(
            plans[1] if len(plans) > 1 else None, rows, hidden, outs[1]
        )
    else:
        f1, w1, o1 = reads[0][0], reads[0][1], outs[0]
        q1_kind, q1_buf, q1_sc, q1_data, q1_sf = q0_kind, None, q0_sc, q0_data, q0_sf
    fn = _compile_poll_only_wr(
        hidden=hidden,
        world=ring.world,
        block=block,
        split=split,
        store=keep,
        num_reads=len(reads),
        has_add=has_add,
        q0=q0_kind,
        q1=q1_kind,
    )
    if not torch.cuda.is_current_stream_capturing():
        for sp in (1, 2, 4):
            if sp != split:
                _compile_poll_only_wr(
                    hidden=hidden,
                    world=ring.world,
                    block=256,
                    split=sp,
                    store=keep,
                    num_reads=len(reads),
                    has_add=has_add,
                    q0=q0_kind,
                    q1=q1_kind,
                )
            _WARMED_POLL_SPLITS.add((hidden, ring.world, sp))
    fn(
        src,
        add_ptr,
        ring.local_ptr,
        ring.ring_state_ptr,
        ring.buf_bytes,
        write_f,
        retain_f,
        reads[0][0],
        reads[0][1],
        outs[0],
        f1,
        w1,
        o1,
        q0_sc,
        q0_data,
        q0_sf,
        q1_sc,
        q1_data,
        q1_sf,
        mean_factor(rows, hidden),
        float(eps),
    )
    if q0_buf is not None:
        act_quant.attach(outs[0], q0_buf)
    if q1_buf is not None:
        act_quant.attach(outs[1], q1_buf)
    return (streams if keep else None), outs
