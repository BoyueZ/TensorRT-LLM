# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot Lamport all-gather for request-split decode index selection over TP (2 or 4 ranks).

Each rank scores, selects and sorts its share of a decode step's requests (`req % tp == rank`).
One Triton launch exchanges the contiguous int32 `[rows_local, width]` selection rows across the
TP group over CUDA IPC buffers and scatters each rank's rows to their original row positions via
`dst_rows`, bitwise identical to unsplit selection.

Buffers: `[SLOTS, max_words]` int32 per rank, initialized to `SENTINEL` (int32 min; all valid
indices and -1 padding are >= -1). The 3-slot ring rotates on device inside CUDA graphs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm.logger import logger

SLOTS = 3
SENTINEL = -(2**31)
_BLOCK = 1024
_PROGRAMS = 256

if TYPE_CHECKING:
    from tensorrt_llm._ipc_utils import IpcMemory


@dataclass(frozen=True)
class SelectionLamport:
    """Per-rank IPC buffers and device slot state for the selection all-gather."""

    rank: int
    world: int
    max_words: int
    buffers: IpcMemory
    state: torch.Tensor
    args: torch.Tensor

    def fits(self, words: int) -> bool:
        return 0 < words <= self.max_words


def build_selection_lamport(mapping, max_words: int) -> SelectionLamport | None:
    """Allocate this rank's IPC buffer and open peers over `mapping`'s TP group (one node).

    Returns None when the TP group does not support single-node CUDA IPC or world not in (2, 4).
    """
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or max_words <= 0:
        return None
    try:
        from tensorrt_llm._ipc_utils import IpcMemory, cuda
        from tensorrt_llm._torch.distributed.communicator import Distributed

        ipc = IpcMemory(mapping, SLOTS * max_words * 4, open_ipc=True)
        if not ipc.open_ipc:
            return None
        (err,) = cuda.cuMemsetD32(ipc.local_ptr, SENTINEL & 0xFFFFFFFF, SLOTS * max_words)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of selection lamport buffers failed: {err!r}")
        dev = torch.device("cuda", torch.cuda.current_device())
        state = torch.zeros(4, dtype=torch.int32, device=dev)
        peers = [int(ptr) for ptr in ipc.peer_ptrs]
        args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=dev)
        torch.cuda.synchronize()
        Distributed.get(mapping).tp_allgather(b"")
        return SelectionLamport(
            rank=rank,
            world=world,
            max_words=max_words,
            buffers=ipc,
            state=state,
            args=args,
        )
    except Exception as error:  # noqa: BLE001 (fall back to unsplit selection)
        logger.warning(
            f"Nemotron Shortcut index-split Lamport init disabled ({type(error).__name__}: {error})"
        )
        return None


@triton.jit
def _dst_words(dst_rows, g, m, width, ROW_MAP: tl.constexpr):
    if ROW_MAP:
        g32 = g.to(tl.int32)
        row = g32 // width
        to = tl.load(dst_rows + row, mask=m, other=0).to(tl.int64)
        return to * width + (g32 - row * width)
    return g


@triton.jit(do_not_specialize=["share", "rank", "slot_words", "width"])
def _lamport_allgather_kernel(
    src,
    dst,
    args,
    state,
    share,
    rank,
    slot_words,
    dst_rows,
    width,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_MAP: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    own0 = rank.to(tl.int64) * share
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        m = w < share
        out = dst + _dst_words(dst_rows, own0 + w, m, width, ROW_MAP)
        v = tl.load(src + w, mask=m, other=0)
        tl.store(out, v, mask=m)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, v, mask=m)
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], -2147483648, tl.int32),
                    mask=w < prev_share,
                )
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * share.to(tl.int64)
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                out = dst + _dst_words(dst_rows, q0 + w, m, width, ROW_MAP)
                v = tl.load(local + slot_off + q0 + w, mask=m, other=0, volatile=True)
                pending = tl.sum(((v == -2147483648) & m).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(local + slot_off + q0 + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == -2147483648) & m).to(tl.int32), axis=0)
                tl.store(out, v, mask=m)


def selection_lamport_allgather(
    src: torch.Tensor,
    lam: SelectionLamport,
    dst_rows: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather `src` `[rows_local, width]` int32 across `lam.world` ranks into `out`."""
    assert src.dtype == torch.int32 and src.is_contiguous() and src.ndim == 2
    rows, width = src.shape
    share = rows * width
    assert lam.fits(share * lam.world), (share, lam.world, lam.max_words)
    dst = (
        torch.empty([lam.world * rows, width], dtype=torch.int32, device=src.device)
        if out is None
        else out
    )
    assert dst.shape == (lam.world * rows, width) and dst.dtype == torch.int32 and dst.is_contiguous()
    if dst_rows is not None:
        assert dst_rows.dtype == torch.int32 and dst_rows.is_contiguous()
        assert dst_rows.numel() == lam.world * rows
    pdl = get_env_enable_pdl()
    _lamport_allgather_kernel[(_PROGRAMS,)](
        src,
        dst,
        lam.args,
        lam.state,
        share,
        lam.rank,
        lam.max_words,
        dst if dst_rows is None else dst_rows,
        width,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        ROW_MAP=dst_rows is not None,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return dst
