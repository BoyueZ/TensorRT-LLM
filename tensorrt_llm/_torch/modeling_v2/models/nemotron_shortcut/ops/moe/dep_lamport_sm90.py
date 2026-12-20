# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) single-node NVLink P2P one-shot Lamport collectives (4-rank and 8-rank).

Uses a 4-slot ring (SLOTS=4) with post-poll clearing of clear_slot = (slot + 2) % 4 and per-slot
word-count tracking in state[3..6], making variable-size interleaved calls mathematically race-free:
  - Call k uses slot s; peers can be at most at s-1 or s+1; clear_slot = (s+2)%4 is untouched by all
    peers for calls k-1, k, and k+1, and is only cleared AFTER polling slot s completes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._ipc_utils import IpcMemory

SLOTS = 4
SENTINEL = 0x7FC17FC1
_SENTINEL_C = tl.constexpr(0x7FC17FC1)
_FALLBACK_C = tl.constexpr(0x7FC00000)
_FALLBACK_BF16_C = tl.constexpr(0x7FC07FC0)
_PROGRAMS = 128
_BLOCK = 256
_AG_BLOCK = 512
_SM_COUNT_CACHE: dict[int, int] = {}


def _sm90_programs(device: torch.device, *, overlapped: bool = False, max_m: int = 0) -> int:
    """Single-wave Hopper SM grid count (132 on H200/H100 SXM) with non-starving overlap caps."""
    if overlapped:
        return 32 if max_m <= 1024 else 64
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT_CACHE.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sms
    return min(sms, 132) if sms >= 128 else _PROGRAMS


@dataclass(frozen=True)
class _Ring:
    rank: int
    world: int
    max_words: int
    buffers: "IpcMemory"
    state: torch.Tensor  # [0]=slot, [1]=unused, [2]=ticket, [3..6]=words_written_per_slot
    args: torch.Tensor


@dataclass(frozen=True)
class DepLamportSm90:
    rank: int
    world: int
    max_rows: int
    latent: int
    topk: int
    ag: _Ring
    rs: _Ring
    ipc_max_rows: int = 0
    ag_nvls: object = None
    rs_nvls: object = None

    def fits_rows(self, rows: int, *, require_ipc: bool = False) -> bool:
        lim = self.ipc_max_rows if (require_ipc or self.ag_nvls is None or self.rs_nvls is None) else self.max_rows
        if not (0 < rows <= lim):
            return False
        if not require_ipc and self.rs_nvls is not None and not self.rs_nvls.fits_total(self.world * rows):
            return False
        return True

    def fits_ragged(self, sizes: Sequence[int], *, require_ipc: bool = False) -> bool:
        if len(sizes) != self.world:
            return False
        mx = max(sizes)
        lim = self.ipc_max_rows if (require_ipc or self.ag_nvls is None or self.rs_nvls is None) else self.max_rows
        if not (0 < mx <= lim):
            return False
        if not require_ipc and self.rs_nvls is not None and not self.rs_nvls.fits_total(sum(sizes)):
            return False
        return True


@dataclass(frozen=True)
class DepLmHeadLamportSm90:
    rank: int
    world: int
    max_rows: int
    hidden: int
    vocab_shard: int
    elem_bytes: int
    ag: _Ring
    a2a: _Ring
    arg: _Ring

    def fits_rows(self, rows: int, elem_bytes: int = 2) -> bool:
        return 0 < rows <= self.max_rows and elem_bytes <= self.elem_bytes


@dataclass(frozen=True)
class TpLamportArSm90:
    rank: int
    world: int
    max_words_per_rank: int
    ring: _Ring
    nvls: object = None

    def fits(self, num_words: int) -> bool:
        return 0 < num_words <= self.max_words_per_rank


def _build_ring(mapping, max_words: int, device: torch.device) -> _Ring | None:
    from tensorrt_llm._ipc_utils import IpcMemory, can_access_peer, cuda

    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4, 8) or not can_access_peer(mapping):
        return None
    ipc = IpcMemory(mapping, SLOTS * max_words * 4, open_ipc=True)
    if not ipc.open_ipc:
        return None
    (err,) = cuda.cuMemsetD32(ipc.local_ptr, SENTINEL, SLOTS * max_words)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32 of SM90 Lamport ring failed: {err!r}")
    state = torch.zeros(40, dtype=torch.int32, device=device)
    peers = [int(ptr) for ptr in ipc.peer_ptrs]
    args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=device)
    return _Ring(rank=rank, world=world, max_words=max_words, buffers=ipc, state=state, args=args)


def build_dep_lamport_sm90(
    mapping, latent: int, topk: int, *, max_rows: int = 192, device: torch.device
) -> DepLamportSm90 | None:
    world = mapping.tp_size
    if world not in (2, 4, 8) or latent % 2 != 0:
        return None
    ag_nvls = None
    rs_nvls = None
    try:
        from .tp_nvls_sm90 import build_dep_nvls_ag_sm90, build_dep_nvls_rs_sm90

        ag_nvls = build_dep_nvls_ag_sm90(mapping, latent, topk, max_rows=max_rows, device=device)
        rs_nvls = build_dep_nvls_rs_sm90(
            mapping, latent, max_total_rows=world * max_rows, device=device
        )
    except Exception as exc:
        logger.warning("SM90 DEP NVLS init skipped: %s", exc)
    # When both NVLS AG and NVLS RS are active, IPC Lamport rings are only used for tiny fallback
    # shapes (total_m < 17) — shrinking them to 64 rows frees ~558 MiB/GPU for KV cache.
    ipc_max_rows = min(max_rows, 64) if (ag_nvls is not None and rs_nvls is not None) else max_rows
    ag_words_per_rank = ipc_max_rows * (latent // 2 + 2 * topk)
    rs_words_per_rank = ipc_max_rows * (latent // 2)
    ag = _build_ring(mapping, world * ag_words_per_rank, device)
    if ag is None:
        return None
    rs = _build_ring(mapping, world * rs_words_per_rank, device)
    if rs is None:
        return None
    logger.info(
        f"Nemotron Shortcut SM90 DEP{world} Lamport IPC active "
        f"(rank={mapping.tp_rank}, max_rows={max_rows}, ipc_rows={ipc_max_rows}, "
        f"slots={SLOTS}, ag_nvls={ag_nvls is not None}, rs_nvls={rs_nvls is not None})"
    )
    return DepLamportSm90(
        rank=mapping.tp_rank,
        world=world,
        max_rows=max_rows,
        latent=latent,
        topk=topk,
        ag=ag,
        rs=rs,
        ipc_max_rows=ipc_max_rows,
        ag_nvls=ag_nvls,
        rs_nvls=rs_nvls,
    )


def build_dep_lmhead_lamport_sm90(
    mapping,
    hidden: int,
    vocab_shard: int,
    *,
    max_rows: int = 64,
    elem_bytes: int = 4,
    device: torch.device,
) -> DepLmHeadLamportSm90 | None:
    world = mapping.tp_size
    if world not in (2, 4, 8) or hidden % 2 != 0 or (vocab_shard * elem_bytes) % 4 != 0:
        return None
    ag_words = world * max_rows * (hidden // 2)
    a2a_words = world * max_rows * ((vocab_shard * elem_bytes) // 4)
    arg_words = world * max_rows * 2
    ag = _build_ring(mapping, ag_words, device)
    a2a = _build_ring(mapping, a2a_words, device) if ag is not None else None
    arg = _build_ring(mapping, arg_words, device) if a2a is not None else None
    if ag is None or a2a is None or arg is None:
        return None
    logger.info(
        f"Nemotron Shortcut SM90 DEP{world} LMHead Lamport IPC active "
        f"(rank={mapping.tp_rank}, max_rows={max_rows}, shard={vocab_shard}, slots={SLOTS})"
    )
    return DepLmHeadLamportSm90(
        rank=mapping.tp_rank,
        world=world,
        max_rows=max_rows,
        hidden=hidden,
        vocab_shard=vocab_shard,
        elem_bytes=elem_bytes,
        ag=ag,
        a2a=a2a,
        arg=arg,
    )


def build_tp_lamport_ar_sm90(
    mapping, *, max_words: int = 64 * 8192, device: torch.device
) -> TpLamportArSm90 | None:
    world = mapping.tp_size
    if world not in (2, 4, 8):
        return None
    ring = _build_ring(mapping, world * max_words, device)
    if ring is None:
        return None
    nvls = None
    try:
        from .tp_nvls_sm90 import build_tp_nvls_ar_sm90

        nvls = build_tp_nvls_ar_sm90(mapping, max_rows=96, max_hidden=8192, max_latent=1024, device=device)
    except Exception as exc:
        logger.warning("SM90 NVLS init skipped: %s", exc)
    logger.info(
        f"Nemotron Shortcut SM90 TP{world} Lamport AllReduce IPC active "
        f"(rank={mapping.tp_rank}, max_words={max_words}, slots={SLOTS}, nvls={nvls is not None})"
    )
    return TpLamportArSm90(
        rank=mapping.tp_rank, world=world, max_words_per_rank=max_words, ring=ring, nvls=nvls
    )


# ---------------------------------------------------------------------------
# 1. DEP Packed AllGather (latent BF16 + ids int32 + weights FP32)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_lat", "n_kw", "share", "rank", "slot_words"])
def _dep_lamport_ag_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    n_lat,
    n_kw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_share = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    rank_stride = (slot_words // WORLD).to(tl.int64)
    own0 = rank.to(tl.int64) * rank_stride
    n_lat64 = n_lat.to(tl.int64)
    n_kw64 = n_kw.to(tl.int64)
    n_lat_kw = n_lat + n_kw

    # 1. Copy own data into dst and push packed words to all peers
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        is_lat = w < n_lat
        is_id = (~is_lat) & (w < n_lat_kw)
        is_wt = (~is_lat) & (~is_id) & mw
        v_lat = tl.load(src_lat + w, mask=is_lat, other=0)
        v_id = tl.load(src_ids + (w - n_lat), mask=is_id, other=0)
        v_wt = tl.load(src_w + (w - n_lat_kw), mask=is_wt, other=0)
        v = tl.where(is_lat, v_lat, tl.where(is_id, v_id, v_wt))
        tl.store(dst_lat + rank.to(tl.int64) * n_lat64 + w, v, mask=is_lat)
        tl.store(dst_ids + rank.to(tl.int64) * n_kw64 + (w - n_lat), v, mask=is_id)
        tl.store(dst_w + rank.to(tl.int64) * n_kw64 + (w - n_lat_kw), v, mask=is_wt)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=mw)

    # 2. Poll peers and unpack into dst_lat / dst_ids / dst_w
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * rank_stride
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                is_lat = w < n_lat
                is_id = (~is_lat) & (w < n_lat_kw)
                is_wt = (~is_lat) & (~is_id) & mw
                tl.store(dst_lat + q * n_lat64 + w, v, mask=is_lat)
                tl.store(dst_ids + q * n_kw64 + (w - n_lat), v, mask=is_id)
                tl.store(dst_w + q * n_kw64 + (w - n_lat_kw), v, mask=is_wt)

    # 3. Post-poll exact per-peer clear of clear_slot = (slot + 2) % 4 (race-free with ragged!)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            prev_q = tl.load(state + 8 + clear_slot * 8 + q)
            q0 = q * rank_stride
            for start in range(pid * BLOCK, prev_q, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_q,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, share)
        tl.store(state + 3 + clear_slot, 0)
        for q in tl.static_range(WORLD):
            tl.store(state + 8 + slot * 8 + q, share)
            tl.store(state + 8 + clear_slot * 8 + q, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


@triton.jit(
    do_not_specialize=[
        "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7",
        "my_m", "my_o", "max_share", "rank", "slot_words",
    ]
)
def _dep_lamport_ag_ragged_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    s0, s1, s2, s3, s4, s5, s6, s7,
    o0, o1, o2, o3, o4, o5, o6, o7,
    my_m,
    my_o,
    max_share,
    rank,
    slot_words,
    L_WORDS: tl.constexpr,
    TOPK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Ragged DEP packed AllGather sharing the same 4-slot fixed-stride ring as uniform AG."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_share = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    rank_stride = (slot_words // WORLD).to(tl.int64)
    own0 = rank.to(tl.int64) * rank_stride

    row_words: tl.constexpr = L_WORDS + 2 * TOPK
    my_n_lat = my_m * L_WORDS
    my_n_kw = my_m * TOPK
    my_lat_kw = my_n_lat + my_n_kw
    my_share = my_m * row_words
    my_o64 = my_o.to(tl.int64)

    # 1. Copy own share into dst and push to all peers
    for start in range(pid * BLOCK, my_share, nprog * BLOCK):
        w = start + offs
        mw = w < my_share
        is_lat = w < my_n_lat
        is_id = (~is_lat) & (w < my_lat_kw)
        is_wt = (~is_lat) & (~is_id) & mw
        v_lat = tl.load(src_lat + w, mask=is_lat, other=0)
        v_id = tl.load(src_ids + (w - my_n_lat), mask=is_id, other=0)
        v_wt = tl.load(src_w + (w - my_lat_kw), mask=is_wt, other=0)
        v = tl.where(is_lat, v_lat, tl.where(is_id, v_id, v_wt))
        tl.store(dst_lat + my_o64 * L_WORDS + w, v, mask=is_lat)
        tl.store(dst_ids + my_o64 * TOPK + (w - my_n_lat), v, mask=is_id)
        tl.store(dst_w + my_o64 * TOPK + (w - my_lat_kw), v, mask=is_wt)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=mw)

    # 2. Poll every peer with m_q > 0 and unpack into dst at row offset o_q
    for q in tl.static_range(WORLD):
        if q != rank:
            m_q = (
                s0 if q == 0 else (
                    s1 if q == 1 else (
                        s2 if q == 2 else (
                            s3 if q == 3 else (
                                s4 if q == 4 else (
                                    s5 if q == 5 else (s6 if q == 6 else s7)
                                )
                            )
                        )
                    )
                )
            )
            o_q = (
                o0 if q == 0 else (
                    o1 if q == 1 else (
                        o2 if q == 2 else (
                            o3 if q == 3 else (
                                o4 if q == 4 else (
                                    o5 if q == 5 else (o6 if q == 6 else o7)
                                )
                            )
                        )
                    )
                )
            )
            q_share = m_q * row_words
            q_n_lat = m_q * L_WORDS
            q_lat_kw = q_n_lat + m_q * TOPK
            o_q64 = o_q.to(tl.int64)
            q_base = local + slot_off + q * rank_stride
            for start in range(pid * BLOCK, q_share, nprog * BLOCK):
                w = start + offs
                mw = w < q_share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                is_lat = w < q_n_lat
                is_id = (~is_lat) & (w < q_lat_kw)
                is_wt = (~is_lat) & (~is_id) & mw
                tl.store(dst_lat + o_q64 * L_WORDS + w, v, mask=is_lat)
                tl.store(dst_ids + o_q64 * TOPK + (w - q_n_lat), v, mask=is_id)
                tl.store(dst_w + o_q64 * TOPK + (w - q_lat_kw), v, mask=is_wt)

    # 3. Post-poll exact per-peer clear of clear_slot = (slot + 2) % 4 (up to 6.4x less clear traffic!)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            prev_q = tl.load(state + 8 + clear_slot * 8 + q)
            q0 = q * rank_stride
            for start in range(pid * BLOCK, prev_q, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_q,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, max_share)
        tl.store(state + 3 + clear_slot, 0)
        for q in tl.static_range(WORLD):
            mq = (
                s0 if q == 0 else (
                    s1 if q == 1 else (
                        s2 if q == 2 else (
                            s3 if q == 3 else (
                                s4 if q == 4 else (
                                    s5 if q == 5 else (s6 if q == 6 else s7)
                                )
                            )
                        )
                    )
                )
            )
            tl.store(state + 8 + slot * 8 + q, mq * row_words)
            tl.store(state + 8 + clear_slot * 8 + q, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def dep_lamport_allgather_ragged_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: Sequence[int],
    lam: DepLamportSm90,
    *,
    overlapped: bool = False,
    use_nvls: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if use_nvls and lam.ag_nvls is not None:
        from .tp_nvls_sm90 import dep_nvls_allgather_ragged_bf16_sm90

        nvls_out = dep_nvls_allgather_ragged_bf16_sm90(
            latent, ids, weights, sizes, lam.ag_nvls, overlapped=overlapped
        )
        if nvls_out is not None:
            return nvls_out
    w = lam.world
    dev = latent.device
    sz = [int(x) for x in sizes] + [0] * (8 - w)
    offs = []
    cur = 0
    for q in range(w):
        offs.append(cur)
        cur += sz[q]
    total_m = cur
    offs_pad = offs + [0] * (8 - w)
    dst_lat = torch.empty((total_m, lam.latent), dtype=latent.dtype, device=dev)
    dst_ids = torch.empty((total_m, lam.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, lam.topk), dtype=weights.dtype, device=dev)
    l_words = lam.latent // 2
    max_m = max(sz[:w])
    assert max_m <= lam.ipc_max_rows, f"IPC AG ragged max_m={max_m} > ipc_max_rows={lam.ipc_max_rows}"
    max_share = max_m * (l_words + 2 * lam.topk)
    my_m = sz[lam.rank]
    my_o = offs_pad[lam.rank]
    src_lat = latent.contiguous().view(torch.int32).reshape(-1) if my_m > 0 else dst_lat.view(torch.int32).reshape(-1)
    src_ids = ids.contiguous().view(torch.int32).reshape(-1) if my_m > 0 else dst_ids.view(torch.int32).reshape(-1)
    src_w = weights.contiguous().view(torch.int32).reshape(-1) if my_m > 0 else dst_w.view(torch.int32).reshape(-1)
    nprog = _sm90_programs(latent.device, overlapped=overlapped, max_m=max_m)
    _dep_lamport_ag_ragged_kernel[(nprog,)](
        src_lat,
        src_ids,
        src_w,
        dst_lat.view(torch.int32).reshape(-1),
        dst_ids.view(torch.int32).reshape(-1),
        dst_w.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        sz[0], sz[1], sz[2], sz[3], sz[4], sz[5], sz[6], sz[7],
        offs_pad[0], offs_pad[1], offs_pad[2], offs_pad[3],
        offs_pad[4], offs_pad[5], offs_pad[6], offs_pad[7],
        my_m,
        my_o,
        max_share,
        lam.rank,
        lam.ag.max_words,
        L_WORDS=l_words,
        TOPK=lam.topk,
        WORLD=w,
        BLOCK=_AG_BLOCK,
        num_warps=8,
    )
    return dst_lat, dst_ids, dst_w


def dep_lamport_allgather_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamportSm90,
    *,
    overlapped: bool = False,
    use_nvls: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if use_nvls and lam.ag_nvls is not None:
        from .tp_nvls_sm90 import dep_nvls_allgather_bf16_sm90

        nvls_out = dep_nvls_allgather_bf16_sm90(
            latent, ids, weights, lam.ag_nvls, overlapped=overlapped
        )
        if nvls_out is not None:
            return nvls_out
    m = latent.shape[0]
    assert m <= lam.ipc_max_rows, f"IPC AG m={m} > ipc_max_rows={lam.ipc_max_rows}"
    w = lam.world
    dev = latent.device
    dst_lat = torch.empty((w * m, lam.latent), dtype=latent.dtype, device=dev)
    dst_ids = torch.empty((w * m, lam.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((w * m, lam.topk), dtype=weights.dtype, device=dev)
    n_lat = m * (lam.latent // 2)
    n_kw = m * lam.topk
    share = n_lat + 2 * n_kw
    nprog = _sm90_programs(latent.device, overlapped=overlapped, max_m=m)
    _dep_lamport_ag_kernel[(nprog,)](
        latent.contiguous().view(torch.int32).reshape(-1),
        ids.contiguous().view(torch.int32).reshape(-1),
        weights.contiguous().view(torch.int32).reshape(-1),
        dst_lat.view(torch.int32).reshape(-1),
        dst_ids.view(torch.int32).reshape(-1),
        dst_w.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        n_lat,
        n_kw,
        share,
        lam.rank,
        lam.ag.max_words,
        WORLD=w,
        BLOCK=_AG_BLOCK,
        num_warps=8,
    )
    return dst_lat, dst_ids, dst_w


# ---------------------------------------------------------------------------
# 1B. Wave 20: DEP FP8-Wire Packed AllGather (inline 1x128 FP8 quant + 1.87x less NVLink traffic)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["m", "total_m", "rank", "slot_words"])
def _dep_lamport_ag_fp8_kernel(
    src_lat_i64,
    src_ids,
    src_w,
    dst_xq_i32,
    dst_sx,
    dst_ids,
    dst_w,
    args,
    state,
    m,
    total_m,
    rank,
    slot_words,
    L_QUADS: tl.constexpr,
    NB: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    META_WORDS: tl.constexpr,
    META_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Uniform DEP FP8-wire AllGather sharing the 4-slot lam.ag ring.

    Each rank quantizes only its own m rows inline in registers (1x128 FP8 E4M3 + FP32 scale),
    pushes (FP8x4, scale, ids, weights) = L//4 + L//128 + 2*TOPK words/row (1.87x smaller than BF16),
    and polls all (WORLD-1)*m remote peer rows in parallel directly into DeepGEMM-ready (xq, sx).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    rank_stride = (slot_words // WORLD).to(tl.int64)
    own0 = rank.to(tl.int64) * rank_stride

    ROW_WORDS: tl.constexpr = L_QUADS + META_WORDS
    w_idx = tl.arange(0, L_QUADS)
    nb_idx = tl.arange(0, NB)
    tk_idx = tl.arange(0, TOPK_PAD)
    tk_ok = tk_idx < TOPK
    m_idx = tl.arange(0, META_PAD)
    m_ok = m_idx < META_WORDS
    total_m64 = total_m.to(tl.int64)
    my_o64 = rank.to(tl.int64) * m.to(tl.int64)

    # 1. Quantize own rows inline in registers, store to local dst, and push packed FP8 rows to peers
    for r in range(pid, m, nprog):
        r64 = r.to(tl.int64)
        v64 = tl.load(src_lat_i64 + r64 * L_QUADS + w_idx)
        x0 = (v64 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((v64 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((v64 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((v64 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x0_2 = tl.reshape(x0, [NB, 32])
        x1_2 = tl.reshape(x1, [NB, 32])
        x2_2 = tl.reshape(x2, [NB, 32])
        x3_2 = tl.reshape(x3, [NB, 32])
        m01 = tl.maximum(tl.abs(x0_2), tl.abs(x1_2))
        m23 = tl.maximum(tl.abs(x2_2), tl.abs(x3_2))
        amax = tl.maximum(tl.max(tl.maximum(m01, m23), axis=1), 1e-12)
        sc = amax * (1.0 / 448.0)
        inv_s = tl.div_rn(448.0, amax)[:, None]
        b0 = (x0_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        b1 = (x1_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        b2 = (x2_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        b3 = (x3_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        pk = tl.reshape(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24), [L_QUADS])

        dst_r = my_o64 + r64
        tl.store(dst_xq_i32 + dst_r * L_QUADS + w_idx, pk)
        tl.store(dst_sx + nb_idx.to(tl.int64) * total_m64 + dst_r, sc)

        v_id = tl.load(src_ids + r64 * TOPK + tk_idx, mask=tk_ok, other=0)
        v_wt = tl.load(src_w + r64 * TOPK + tk_idx, mask=tk_ok, other=0)
        tl.store(dst_ids + dst_r * TOPK + tk_idx, v_id, mask=tk_ok)
        tl.store(dst_w + dst_r * TOPK + tk_idx, v_wt, mask=tk_ok)

        pk_p = tl.where(pk == _SENTINEL_C, 0, pk)
        sc_i = sc.to(tl.int32, bitcast=True)
        sc_p = tl.where(sc_i == _SENTINEL_C, _FALLBACK_C, sc_i)
        id_p = tl.where(v_id == _SENTINEL_C, _FALLBACK_C, v_id)
        wt_p = tl.where(v_wt == _SENTINEL_C, _FALLBACK_C, v_wt)

        row_base = slot_off + own0 + r64 * ROW_WORDS
        for step in tl.static_range(1, WORLD):
            q = (rank + step) % WORLD
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            p_row = peer + row_base
            tl.store(p_row + w_idx, pk_p)
            tl.store(p_row + L_QUADS + nb_idx, sc_p)
            tl.store(p_row + L_QUADS + NB + tk_idx, id_p, mask=tk_ok)
            tl.store(p_row + L_QUADS + NB + TOPK + tk_idx, wt_p, mask=tk_ok)

    # 2. Poll all (WORLD - 1) * m remote peer rows in parallel across SMs
    total_remote = (WORLD - 1) * m
    for idx in range(pid, total_remote, nprog):
        p_idx = idx // m
        r = idx - p_idx * m
        q = p_idx + tl.where(p_idx >= rank, 1, 0)
        q64 = q.to(tl.int64)
        r64 = r.to(tl.int64)
        q_row = local + slot_off + q64 * rank_stride + r64 * ROW_WORDS

        pk = tl.load(q_row + w_idx, volatile=True)
        pending = tl.sum((pk == _SENTINEL_C).to(tl.int32), axis=0)
        while pending > 0:
            pk = tl.load(q_row + w_idx, volatile=True)
            pending = tl.sum((pk == _SENTINEL_C).to(tl.int32), axis=0)

        meta = tl.load(q_row + L_QUADS + m_idx, mask=m_ok, other=0, volatile=True)
        mpend = tl.sum(((meta == _SENTINEL_C) & m_ok).to(tl.int32), axis=0)
        while mpend > 0:
            meta = tl.load(q_row + L_QUADS + m_idx, mask=m_ok, other=0, volatile=True)
            mpend = tl.sum(((meta == _SENTINEL_C) & m_ok).to(tl.int32), axis=0)

        dst_r = q64 * m.to(tl.int64) + r64
        tl.store(dst_xq_i32 + dst_r * L_QUADS + w_idx, pk)
        is_sc = m_idx < NB
        is_id = (m_idx >= NB) & (m_idx < NB + TOPK)
        is_wt = (m_idx >= NB + TOPK) & m_ok
        tl.store(
            dst_sx + m_idx.to(tl.int64) * total_m64 + dst_r,
            meta.to(tl.float32, bitcast=True),
            mask=is_sc,
        )
        tl.store(dst_ids + dst_r * TOPK + (m_idx - NB), meta, mask=is_id)
        tl.store(dst_w + dst_r * TOPK + (m_idx - NB - TOPK), meta, mask=is_wt)

    # 3. Post-poll exact per-peer clear of clear_slot = (slot + 2) % 4
    offs = tl.arange(0, BLOCK)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            prev_q = tl.load(state + 8 + clear_slot * 8 + q)
            q0 = q * rank_stride
            for start in range(pid * BLOCK, prev_q, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_q,
                )

    share_words = m * ROW_WORDS
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, share_words)
        tl.store(state + 3 + clear_slot, 0)
        for q in tl.static_range(WORLD):
            tl.store(state + 8 + slot * 8 + q, share_words)
            tl.store(state + 8 + clear_slot * 8 + q, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


@triton.jit(
    do_not_specialize=[
        "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7",
        "my_m", "my_o", "total_m", "max_share", "rank", "slot_words",
    ]
)
def _dep_lamport_ag_ragged_fp8_kernel(
    src_lat_i64,
    src_ids,
    src_w,
    dst_xq_i32,
    dst_sx,
    dst_ids,
    dst_w,
    args,
    state,
    s0, s1, s2, s3, s4, s5, s6, s7,
    o0, o1, o2, o3, o4, o5, o6, o7,
    my_m,
    my_o,
    total_m,
    max_share,
    rank,
    slot_words,
    L_QUADS: tl.constexpr,
    NB: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    META_WORDS: tl.constexpr,
    META_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Ragged DEP FP8-wire AllGather sharing the 4-slot lam.ag ring."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    rank_stride = (slot_words // WORLD).to(tl.int64)
    own0 = rank.to(tl.int64) * rank_stride

    ROW_WORDS: tl.constexpr = L_QUADS + META_WORDS
    w_idx = tl.arange(0, L_QUADS)
    nb_idx = tl.arange(0, NB)
    tk_idx = tl.arange(0, TOPK_PAD)
    tk_ok = tk_idx < TOPK
    m_idx = tl.arange(0, META_PAD)
    m_ok = m_idx < META_WORDS
    total_m64 = total_m.to(tl.int64)
    my_o64 = my_o.to(tl.int64)

    # 1. Quantize own rows inline in registers, store to local dst, and push packed FP8 rows to peers
    for r in range(pid, my_m, nprog):
        r64 = r.to(tl.int64)
        v64 = tl.load(src_lat_i64 + r64 * L_QUADS + w_idx)
        x0 = (v64 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((v64 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((v64 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((v64 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x0_2 = tl.reshape(x0, [NB, 32])
        x1_2 = tl.reshape(x1, [NB, 32])
        x2_2 = tl.reshape(x2, [NB, 32])
        x3_2 = tl.reshape(x3, [NB, 32])
        m01 = tl.maximum(tl.abs(x0_2), tl.abs(x1_2))
        m23 = tl.maximum(tl.abs(x2_2), tl.abs(x3_2))
        amax = tl.maximum(tl.max(tl.maximum(m01, m23), axis=1), 1e-12)
        sc = amax * (1.0 / 448.0)
        inv_s = tl.div_rn(448.0, amax)[:, None]
        b0 = (x0_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        b1 = (x1_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        b2 = (x2_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        b3 = (x3_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        pk = tl.reshape(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24), [L_QUADS])

        dst_r = my_o64 + r64
        tl.store(dst_xq_i32 + dst_r * L_QUADS + w_idx, pk)
        tl.store(dst_sx + nb_idx.to(tl.int64) * total_m64 + dst_r, sc)

        v_id = tl.load(src_ids + r64 * TOPK + tk_idx, mask=tk_ok, other=0)
        v_wt = tl.load(src_w + r64 * TOPK + tk_idx, mask=tk_ok, other=0)
        tl.store(dst_ids + dst_r * TOPK + tk_idx, v_id, mask=tk_ok)
        tl.store(dst_w + dst_r * TOPK + tk_idx, v_wt, mask=tk_ok)

        pk_p = tl.where(pk == _SENTINEL_C, 0, pk)
        sc_i = sc.to(tl.int32, bitcast=True)
        sc_p = tl.where(sc_i == _SENTINEL_C, _FALLBACK_C, sc_i)
        id_p = tl.where(v_id == _SENTINEL_C, _FALLBACK_C, v_id)
        wt_p = tl.where(v_wt == _SENTINEL_C, _FALLBACK_C, v_wt)

        row_base = slot_off + own0 + r64 * ROW_WORDS
        for step in tl.static_range(1, WORLD):
            q = (rank + step) % WORLD
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            p_row = peer + row_base
            tl.store(p_row + w_idx, pk_p)
            tl.store(p_row + L_QUADS + nb_idx, sc_p)
            tl.store(p_row + L_QUADS + NB + tk_idx, id_p, mask=tk_ok)
            tl.store(p_row + L_QUADS + NB + TOPK + tk_idx, wt_p, mask=tk_ok)

    # 2. Poll every remote peer row
    for q in tl.static_range(WORLD):
        if q != rank:
            m_q = (
                s0 if q == 0 else (
                    s1 if q == 1 else (
                        s2 if q == 2 else (
                            s3 if q == 3 else (
                                s4 if q == 4 else (
                                    s5 if q == 5 else (s6 if q == 6 else s7)
                                )
                            )
                        )
                    )
                )
            )
            o_q = (
                o0 if q == 0 else (
                    o1 if q == 1 else (
                        o2 if q == 2 else (
                            o3 if q == 3 else (
                                o4 if q == 4 else (
                                    o5 if q == 5 else (o6 if q == 6 else o7)
                                )
                            )
                        )
                    )
                )
            )
            o_q64 = o_q.to(tl.int64)
            q_slot = local + slot_off + q * rank_stride
            for r in range(pid, m_q, nprog):
                r64 = r.to(tl.int64)
                q_row = q_slot + r64 * ROW_WORDS
                pk = tl.load(q_row + w_idx, volatile=True)
                pending = tl.sum((pk == _SENTINEL_C).to(tl.int32), axis=0)
                while pending > 0:
                    pk = tl.load(q_row + w_idx, volatile=True)
                    pending = tl.sum((pk == _SENTINEL_C).to(tl.int32), axis=0)

                meta = tl.load(q_row + L_QUADS + m_idx, mask=m_ok, other=0, volatile=True)
                mpend = tl.sum(((meta == _SENTINEL_C) & m_ok).to(tl.int32), axis=0)
                while mpend > 0:
                    meta = tl.load(q_row + L_QUADS + m_idx, mask=m_ok, other=0, volatile=True)
                    mpend = tl.sum(((meta == _SENTINEL_C) & m_ok).to(tl.int32), axis=0)

                dst_r = o_q64 + r64
                tl.store(dst_xq_i32 + dst_r * L_QUADS + w_idx, pk)
                is_sc = m_idx < NB
                is_id = (m_idx >= NB) & (m_idx < NB + TOPK)
                is_wt = (m_idx >= NB + TOPK) & m_ok
                tl.store(
                    dst_sx + m_idx.to(tl.int64) * total_m64 + dst_r,
                    meta.to(tl.float32, bitcast=True),
                    mask=is_sc,
                )
                tl.store(dst_ids + dst_r * TOPK + (m_idx - NB), meta, mask=is_id)
                tl.store(dst_w + dst_r * TOPK + (m_idx - NB - TOPK), meta, mask=is_wt)

    # 3. Post-poll exact per-peer clear of clear_slot = (slot + 2) % 4
    offs = tl.arange(0, BLOCK)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            prev_q = tl.load(state + 8 + clear_slot * 8 + q)
            q0 = q * rank_stride
            for start in range(pid * BLOCK, prev_q, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_q,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, max_share)
        tl.store(state + 3 + clear_slot, 0)
        for q in tl.static_range(WORLD):
            mq = (
                s0 if q == 0 else (
                    s1 if q == 1 else (
                        s2 if q == 2 else (
                            s3 if q == 3 else (
                                s4 if q == 4 else (
                                    s5 if q == 5 else (s6 if q == 6 else s7)
                                )
                            )
                        )
                    )
                )
            )
            tl.store(state + 8 + slot * 8 + q, mq * ROW_WORDS)
            tl.store(state + 8 + clear_slot * 8 + q, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def dep_lamport_allgather_fp8_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamportSm90,
    *,
    overlapped: bool = False,
    use_nvls: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Uniform DEP FP8-wire AllGather returning ((dst_xq [W*M, L] e4m3, dst_sx [L//128, W*M] fp32), dst_ids, dst_w)."""
    if use_nvls and lam.ag_nvls is not None:
        from .tp_nvls_sm90 import dep_nvls_allgather_fp8_sm90

        nvls_out = dep_nvls_allgather_fp8_sm90(
            latent, ids, weights, lam.ag_nvls, overlapped=overlapped
        )
        if nvls_out is not None:
            return nvls_out
    m = latent.shape[0]
    assert m <= lam.ipc_max_rows, f"IPC AG m={m} > ipc_max_rows={lam.ipc_max_rows}"
    w = lam.world
    L = lam.latent
    assert L % 128 == 0 and (L & (L - 1)) == 0
    dev = latent.device
    total_m = w * m
    nb = L // 128
    dst_xq = torch.empty((total_m, L), dtype=torch.float8_e4m3fn, device=dev)
    dst_sx = torch.empty((nb, total_m), dtype=torch.float32, device=dev)
    dst_ids = torch.empty((total_m, lam.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, lam.topk), dtype=weights.dtype, device=dev)
    meta_words = nb + 2 * lam.topk
    nprog = _sm90_programs(dev, overlapped=overlapped, max_m=m)
    _dep_lamport_ag_fp8_kernel[(nprog,)](
        latent.contiguous().view(torch.int64).reshape(-1),
        ids.contiguous().view(torch.int32).reshape(-1),
        weights.contiguous().view(torch.int32).reshape(-1),
        dst_xq.view(torch.int32).reshape(-1),
        dst_sx.reshape(-1),
        dst_ids.view(torch.int32).reshape(-1),
        dst_w.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        m,
        total_m,
        lam.rank,
        lam.ag.max_words,
        L_QUADS=L // 4,
        NB=nb,
        TOPK=lam.topk,
        TOPK_PAD=triton.next_power_of_2(lam.topk),
        META_WORDS=meta_words,
        META_PAD=triton.next_power_of_2(meta_words),
        WORLD=w,
        BLOCK=_AG_BLOCK,
        num_warps=8,
    )
    return (dst_xq, dst_sx), dst_ids, dst_w


def dep_lamport_allgather_ragged_fp8_sm90(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: Sequence[int],
    lam: DepLamportSm90,
    *,
    overlapped: bool = False,
    use_nvls: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Ragged DEP FP8-wire AllGather returning ((dst_xq [T, L] e4m3, dst_sx [L//128, T] fp32), dst_ids, dst_w)."""
    if use_nvls and lam.ag_nvls is not None:
        from .tp_nvls_sm90 import dep_nvls_allgather_ragged_fp8_sm90

        nvls_out = dep_nvls_allgather_ragged_fp8_sm90(
            latent, ids, weights, sizes, lam.ag_nvls, overlapped=overlapped
        )
        if nvls_out is not None:
            return nvls_out
    w = lam.world
    L = lam.latent
    assert L % 128 == 0 and (L & (L - 1)) == 0
    dev = latent.device
    sz = [int(x) for x in sizes] + [0] * (8 - w)
    offs = []
    cur = 0
    for q in range(w):
        offs.append(cur)
        cur += sz[q]
    total_m = cur
    offs_pad = offs + [0] * (8 - w)
    nb = L // 128
    dst_xq = torch.empty((total_m, L), dtype=torch.float8_e4m3fn, device=dev)
    dst_sx = torch.empty((nb, total_m), dtype=torch.float32, device=dev)
    dst_ids = torch.empty((total_m, lam.topk), dtype=ids.dtype, device=dev)
    dst_w = torch.empty((total_m, lam.topk), dtype=weights.dtype, device=dev)
    meta_words = nb + 2 * lam.topk
    row_words = (L // 4) + meta_words
    max_m = max(sz[:w])
    assert max_m <= lam.ipc_max_rows, f"IPC AG FP8 ragged max_m={max_m} > ipc_max_rows={lam.ipc_max_rows}"
    max_share = max_m * row_words
    my_m = sz[lam.rank]
    my_o = offs_pad[lam.rank]
    src_lat = (
        latent.contiguous().view(torch.int64).reshape(-1)
        if my_m > 0
        else dst_xq.view(torch.int64).reshape(-1)
    )
    src_ids = (
        ids.contiguous().view(torch.int32).reshape(-1)
        if my_m > 0
        else dst_ids.view(torch.int32).reshape(-1)
    )
    src_w = (
        weights.contiguous().view(torch.int32).reshape(-1)
        if my_m > 0
        else dst_w.view(torch.int32).reshape(-1)
    )
    nprog = _sm90_programs(dev, overlapped=overlapped, max_m=max_m)
    _dep_lamport_ag_ragged_fp8_kernel[(nprog,)](
        src_lat,
        src_ids,
        src_w,
        dst_xq.view(torch.int32).reshape(-1),
        dst_sx.reshape(-1),
        dst_ids.view(torch.int32).reshape(-1),
        dst_w.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        sz[0], sz[1], sz[2], sz[3], sz[4], sz[5], sz[6], sz[7],
        offs_pad[0], offs_pad[1], offs_pad[2], offs_pad[3],
        offs_pad[4], offs_pad[5], offs_pad[6], offs_pad[7],
        my_m,
        my_o,
        total_m,
        max_share,
        lam.rank,
        lam.ag.max_words,
        L_QUADS=L // 4,
        NB=nb,
        TOPK=lam.topk,
        TOPK_PAD=triton.next_power_of_2(lam.topk),
        META_WORDS=meta_words,
        META_PAD=triton.next_power_of_2(meta_words),
        WORLD=w,
        BLOCK=_AG_BLOCK,
        num_warps=8,
    )
    return (dst_xq, dst_sx), dst_ids, dst_w


# ---------------------------------------------------------------------------
# 2. DEP Fused FP32 ReduceScatter + fc2_norm RMSNorm
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "share", "rank", "slot_words", "eps", "m_pad"])
def _dep_lamport_rs_rmsnorm_kernel(
    src_f32,
    norm_w,
    dst_bf16,
    aq_ptr,
    aq_i16,
    sa_ptr,
    args,
    state,
    rows,
    share,
    rank,
    slot_words,
    eps,
    m_pad,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    WIRE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    SRC_BF16: tl.constexpr = False,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_share = tl.load(state + 3 + clear_slot)

    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    share_half64 = share64 // 2
    rank_stride = (slot_words // WORLD).to(tl.int64)
    own_off = rank.to(tl.int64) * rank_stride

    L_HALF: tl.constexpr = L // 2
    H_PAD: tl.constexpr = L_PAD // 2
    hcols = tl.arange(0, H_PAD)
    h_ok = hcols < L_HALF
    ev = hcols * 2
    od = ev + 1
    ev_ok = ev < L
    od_ok = od < L

    # 1. Push each peer's rows in rotated ring order (eliminates NVSwitch3 incast)
    for r in range(pid, rows, nprog):
        r64 = r.to(tl.int64)
        for step in tl.static_range(1, WORLD):
            q = (rank + step) % WORLD
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            if WIRE_BF16:
                if SRC_BF16:
                    pk = tl.load(
                        src_f32 + q.to(tl.int64) * share_half64 + r64 * L_HALF + hcols,
                        mask=h_ok,
                        other=0,
                    )
                else:
                    row_base = q.to(tl.int64) * share64 + r64 * L
                    v0 = (
                        tl.load(src_f32 + row_base + ev, mask=ev_ok, other=0)
                        .to(tl.float32, bitcast=True)
                        .to(tl.bfloat16)
                        .to(tl.uint16, bitcast=True)
                        .to(tl.int32)
                    )
                    v1 = (
                        tl.load(src_f32 + row_base + od, mask=od_ok, other=0)
                        .to(tl.float32, bitcast=True)
                        .to(tl.bfloat16)
                        .to(tl.uint16, bitcast=True)
                        .to(tl.int32)
                    )
                    pk = v0 | (v1 << 16)
                vp = tl.where(pk == _SENTINEL_C, _FALLBACK_BF16_C, pk)
                dst_off = r64 * L_HALF + hcols
                tl.store(peer + slot_off + own_off + dst_off, vp, mask=h_ok)
            else:
                row_off = r64 * L + cols
                v = tl.load(src_f32 + q.to(tl.int64) * share64 + row_off, mask=col_ok, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                tl.store(peer + slot_off + own_off + row_off, vp, mask=col_ok)

    # 2. Poll peers, sum in deterministic rank order, apply RMSNorm -> BF16 or inline 1x128 FP8
    if WIRE_BF16:
        nw0 = tl.load(norm_w + ev, mask=ev_ok, other=0.0).to(tl.float32)
        nw1 = tl.load(norm_w + od, mask=od_ok, other=0.0).to(tl.float32)
        for r in range(pid, rows, nprog):
            r64 = r.to(tl.int64)
            w_off = r64 * L_HALF + hcols
            row_base = rank.to(tl.int64) * share64 + r64 * L
            acc0 = tl.zeros([H_PAD], dtype=tl.float32)
            acc1 = tl.zeros([H_PAD], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    if SRC_BF16:
                        pk_own = tl.load(
                            src_f32 + rank.to(tl.int64) * share_half64 + w_off,
                            mask=h_ok,
                            other=0,
                        )
                        acc0 += (pk_own & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                        acc1 += ((pk_own >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    else:
                        acc0 += tl.load(src_f32 + row_base + ev, mask=ev_ok, other=0).to(
                            tl.float32, bitcast=True
                        )
                        acc1 += tl.load(src_f32 + row_base + od, mask=od_ok, other=0).to(
                            tl.float32, bitcast=True
                        )
                else:
                    q_ptr = local + slot_off + q * rank_stride + w_off
                    pk = tl.load(q_ptr, mask=h_ok, other=0, volatile=True)
                    pending = tl.sum(((pk == _SENTINEL_C) & h_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        pk = tl.load(q_ptr, mask=h_ok, other=0, volatile=True)
                        pending = tl.sum(((pk == _SENTINEL_C) & h_ok).to(tl.int32), axis=0)
                    lo = (pk & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    hi = ((pk >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    acc0 += lo
                    acc1 += hi
            x0 = tl.where(ev_ok, acc0.to(tl.bfloat16).to(tl.float32), 0.0)
            x1 = tl.where(od_ok, acc1.to(tl.bfloat16).to(tl.float32), 0.0)
            ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
            inv = tl.math.rsqrt(ss * (1.0 / L) + eps)
            dst_base = r64 * L
            y0_bf = ((x0 * inv) * nw0).to(tl.bfloat16)
            y1_bf = ((x1 * inv) * nw1).to(tl.bfloat16)
            if WRITE_FP8:
                NB_H: tl.constexpr = H_PAD // 64
                y0_2 = tl.reshape(y0_bf.to(tl.float32), [NB_H, 64])
                y1_2 = tl.reshape(y1_bf.to(tl.float32), [NB_H, 64])
                amax = tl.maximum(tl.max(tl.maximum(tl.abs(y0_2), tl.abs(y1_2)), axis=1), 1e-12)
                sc = amax * (1.0 / 448.0)
                inv_s = tl.div_rn(448.0, amax)[:, None]
                q0 = (y0_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                q1 = (y1_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                q16 = tl.reshape((q0 | (q1 << 8)).to(tl.int16), [H_PAD])
                tl.store(aq_i16 + w_off, q16, mask=h_ok)
                nb_i = tl.arange(0, NB_H)
                tl.store(sa_ptr + nb_i.to(tl.int64) * m_pad + r64, sc, mask=nb_i < (L // 128))
            else:
                tl.store(dst_bf16 + dst_base + ev, y0_bf, mask=ev_ok)
                tl.store(dst_bf16 + dst_base + od, y1_bf, mask=od_ok)
    else:
        nw = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
        NB: tl.constexpr = L_PAD // 128
        nb_idx = tl.arange(0, NB)
        for r in range(pid, rows, nprog):
            r64 = r.to(tl.int64)
            row_off = r64 * L + cols
            acc = tl.zeros([L_PAD], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_f32 + rank.to(tl.int64) * share64 + row_off, mask=col_ok, other=0)
                else:
                    q_ptr = local + slot_off + q * rank_stride + row_off
                    vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                acc += vq.to(tl.float32, bitcast=True)
            x_f = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
            inv = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / L) + eps)
            out_bf = ((x_f * inv) * nw).to(tl.bfloat16)
            if WRITE_FP8:
                y_2d = tl.reshape(out_bf.to(tl.float32), [NB, 128])
                amax = tl.maximum(tl.max(tl.abs(y_2d), axis=1), 1e-12)
                sc = amax * (1.0 / 448.0)
                q_1d = tl.reshape((y_2d * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv), [L_PAD])
                tl.store(aq_ptr + row_off, q_1d, mask=col_ok)
                tl.store(sa_ptr + nb_idx.to(tl.int64) * m_pad + r64, sc, mask=nb_idx < (L // 128))
            else:
                tl.store(dst_bf16 + row_off, out_bf, mask=col_ok)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4 (linear words -> race-free with FP32 & WIRE_BF16!)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for start in range(pid * L_PAD, prev_share, nprog * L_PAD):
        w = start + cols
        mw = w < prev_share
        for q in tl.static_range(WORLD):
            if q != rank:
                tl.store(
                    local + prev_off + q * rank_stride + w,
                    tl.full([L_PAD], _SENTINEL_C, tl.int32),
                    mask=mw,
                )

    my_words = rows * L_HALF if WIRE_BF16 else share
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, my_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


@triton.jit(
    do_not_specialize=[
        "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7",
        "max_m", "my_rows", "my_off", "rank", "slot_words", "eps", "m_pad",
    ]
)
def _dep_lamport_rs_rmsnorm_ragged_kernel(
    src_f32,
    norm_w,
    dst_bf16,
    aq_ptr,
    aq_i16,
    sa_ptr,
    args,
    state,
    s0, s1, s2, s3, s4, s5, s6, s7,
    o0, o1, o2, o3, o4, o5, o6, o7,
    max_m,
    my_rows,
    my_off,
    rank,
    slot_words,
    eps,
    m_pad,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    WIRE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    SRC_BF16: tl.constexpr = False,
):
    """Ragged DEP ReduceScatter + fused fc2_norm RMSNorm sharing the 4-slot RS ring.

    When WIRE_BF16=True, partials are packed as BF16x2 (2 elems per int32 word) on the NVLink4
    wire (halving RS traffic & ring clears) while still accumulating in FP32 before RMSNorm.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_share = tl.load(state + 3 + clear_slot)

    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    rank_stride = (slot_words // WORLD).to(tl.int64)
    own_off = rank.to(tl.int64) * rank_stride

    L_HALF: tl.constexpr = L // 2
    H_PAD: tl.constexpr = L_PAD // 2
    hcols = tl.arange(0, H_PAD)
    h_ok = hcols < L_HALF
    ev = hcols * 2
    od = ev + 1
    ev_ok = ev < L
    od_ok = od < L

    # 1. Fair row-interleaved push across peers (eliminates HoL blocking for decode ranks!)
    for r in range(pid, max_m, nprog):
        for q in tl.static_range(WORLD):
            if q != rank:
                m_q = (
                    s0 if q == 0 else (
                        s1 if q == 1 else (
                            s2 if q == 2 else (
                                s3 if q == 3 else (
                                    s4 if q == 4 else (
                                        s5 if q == 5 else (s6 if q == 6 else s7)
                                    )
                                )
                            )
                        )
                    )
                )
                if r < m_q:
                    o_q = (
                        o0 if q == 0 else (
                            o1 if q == 1 else (
                                o2 if q == 2 else (
                                    o3 if q == 3 else (
                                        o4 if q == 4 else (
                                            o5 if q == 5 else (o6 if q == 6 else o7)
                                        )
                                    )
                                )
                            )
                        )
                    )
                    peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                    if WIRE_BF16:
                        if SRC_BF16:
                            row_base_h = (o_q.to(tl.int64) + r) * L_HALF
                            pk = tl.load(src_f32 + row_base_h + hcols, mask=h_ok, other=0)
                        else:
                            row_base = (o_q.to(tl.int64) + r) * L
                            v0 = tl.load(src_f32 + row_base + ev, mask=ev_ok, other=0).to(
                                tl.float32, bitcast=True
                            ).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
                            v1 = tl.load(src_f32 + row_base + od, mask=od_ok, other=0).to(
                                tl.float32, bitcast=True
                            ).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
                            pk = v0 | (v1 << 16)
                        vp = tl.where(pk == _SENTINEL_C, _FALLBACK_BF16_C, pk)
                        dst_off = r.to(tl.int64) * L_HALF + hcols
                        tl.store(peer + slot_off + own_off + dst_off, vp, mask=h_ok)
                    else:
                        row_base = (o_q.to(tl.int64) + r) * L
                        v = tl.load(src_f32 + row_base + cols, mask=col_ok, other=0)
                        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                        dst_off = r.to(tl.int64) * L + cols
                        tl.store(peer + slot_off + own_off + dst_off, vp, mask=col_ok)

    # 2. Poll peers for own my_rows rows, sum in rank order in FP32, apply RMSNorm -> BF16
    if my_rows > 0:
        my_o64 = my_off.to(tl.int64)
        if WIRE_BF16:
            nw0 = tl.load(norm_w + ev, mask=ev_ok, other=0.0).to(tl.float32)
            nw1 = tl.load(norm_w + od, mask=od_ok, other=0.0).to(tl.float32)
            for r in range(pid, my_rows, nprog):
                w_off = r.to(tl.int64) * L_HALF + hcols
                row_base = (my_o64 + r) * L
                acc0 = tl.zeros([H_PAD], dtype=tl.float32)
                acc1 = tl.zeros([H_PAD], dtype=tl.float32)
                for q in tl.static_range(WORLD):
                    if q == rank:
                        if SRC_BF16:
                            row_base_h = (my_o64 + r) * L_HALF
                            pk_own = tl.load(src_f32 + row_base_h + hcols, mask=h_ok, other=0)
                            acc0 += (pk_own & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                            acc1 += ((pk_own >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                        else:
                            acc0 += tl.load(src_f32 + row_base + ev, mask=ev_ok, other=0).to(
                                tl.float32, bitcast=True
                            )
                            acc1 += tl.load(src_f32 + row_base + od, mask=od_ok, other=0).to(
                                tl.float32, bitcast=True
                            )
                    else:
                        q_ptr = local + slot_off + q * rank_stride + w_off
                        pk = tl.load(q_ptr, mask=h_ok, other=0, volatile=True)
                        pending = tl.sum(((pk == _SENTINEL_C) & h_ok).to(tl.int32), axis=0)
                        while pending > 0:
                            pk = tl.load(q_ptr, mask=h_ok, other=0, volatile=True)
                            pending = tl.sum(((pk == _SENTINEL_C) & h_ok).to(tl.int32), axis=0)
                        lo = (pk & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                        hi = ((pk >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                        acc0 += lo
                        acc1 += hi
                x0 = tl.where(ev_ok, acc0.to(tl.bfloat16).to(tl.float32), 0.0)
                x1 = tl.where(od_ok, acc1.to(tl.bfloat16).to(tl.float32), 0.0)
                ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
                inv = tl.math.rsqrt(ss * (1.0 / L) + eps)
                dst_base = r.to(tl.int64) * L
                y0_bf = ((x0 * inv) * nw0).to(tl.bfloat16)
                y1_bf = ((x1 * inv) * nw1).to(tl.bfloat16)
                if WRITE_FP8:
                    NB_H: tl.constexpr = H_PAD // 64
                    y0_2 = tl.reshape(y0_bf.to(tl.float32), [NB_H, 64])
                    y1_2 = tl.reshape(y1_bf.to(tl.float32), [NB_H, 64])
                    amax = tl.maximum(tl.max(tl.maximum(tl.abs(y0_2), tl.abs(y1_2)), axis=1), 1e-12)
                    sc = amax * (1.0 / 448.0)
                    inv_s = tl.div_rn(448.0, amax)[:, None]
                    q0 = (y0_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                    q1 = (y1_2 * inv_s).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                    q16 = tl.reshape((q0 | (q1 << 8)).to(tl.int16), [H_PAD])
                    tl.store(aq_i16 + w_off, q16, mask=h_ok)
                    nb_i = tl.arange(0, NB_H)
                    tl.store(sa_ptr + nb_i.to(tl.int64) * m_pad + r.to(tl.int64), sc, mask=nb_i < (L // 128))
                else:
                    tl.store(dst_bf16 + dst_base + ev, y0_bf, mask=ev_ok)
                    tl.store(dst_bf16 + dst_base + od, y1_bf, mask=od_ok)
        else:
            nw = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
            NB_F: tl.constexpr = L_PAD // 128
            nb_f = tl.arange(0, NB_F)
            for r in range(pid, my_rows, nprog):
                r64 = r.to(tl.int64)
                row_off = r64 * L + cols
                acc = tl.zeros([L_PAD], dtype=tl.float32)
                for q in tl.static_range(WORLD):
                    if q == rank:
                        vq = tl.load(src_f32 + (my_o64 + r) * L + cols, mask=col_ok, other=0)
                    else:
                        q_ptr = local + slot_off + q * rank_stride + row_off
                        vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                        while pending > 0:
                            vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                            pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                    acc += vq.to(tl.float32, bitcast=True)
                x_f = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
                inv = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / L) + eps)
                out_bf = ((x_f * inv) * nw).to(tl.bfloat16)
                if WRITE_FP8:
                    y_2d = tl.reshape(out_bf.to(tl.float32), [NB_F, 128])
                    amax = tl.maximum(tl.max(tl.abs(y_2d), axis=1), 1e-12)
                    sc = amax * (1.0 / 448.0)
                    q_1d = tl.reshape((y_2d * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv), [L_PAD])
                    tl.store(aq_ptr + row_off, q_1d, mask=col_ok)
                    tl.store(sa_ptr + nb_f.to(tl.int64) * m_pad + r64, sc, mask=nb_f < (L // 128))
                else:
                    tl.store(dst_bf16 + row_off, out_bf, mask=col_ok)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4 (linear words -> race-free!)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for start in range(pid * L_PAD, prev_share, nprog * L_PAD):
        w = start + cols
        mw = w < prev_share
        for q in tl.static_range(WORLD):
            if q != rank:
                tl.store(
                    local + prev_off + q * rank_stride + w,
                    tl.full([L_PAD], _SENTINEL_C, tl.int32),
                    mask=mw,
                )

    my_words = my_rows * L_HALF if WIRE_BF16 else my_rows * L
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, my_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def dep_lamport_reducescatter_rmsnorm_ragged_sm90(
    mixed: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    sizes: Sequence[int],
    lam: DepLamportSm90,
    *,
    overlapped: bool = False,
    wire_bf16: bool = True,
    return_fp8: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    w = lam.world
    sz = [int(x) for x in sizes] + [0] * (8 - w)
    offs = []
    cur = 0
    for q in range(w):
        offs.append(cur)
        cur += sz[q]
    offs_pad = offs + [0] * (8 - w)
    max_m = max(sz[:w])
    assert max_m <= lam.ipc_max_rows, f"IPC RS ragged max_m={max_m} > ipc_max_rows={lam.ipc_max_rows}"
    my_rows = sz[lam.rank]
    my_off = offs_pad[lam.rank]
    L = lam.latent
    use_wire_bf16 = bool(wire_bf16 and (L % 2 == 0))
    if not use_wire_bf16:
        assert max_m * L <= lam.rs.max_words // w, (
            f"FP32-wire RS requires max_m={max_m} <= {lam.rs.max_words // (w * L)}"
        )
    use_src_bf16 = bool(use_wire_bf16 and mixed.dtype == torch.bfloat16)
    if not use_src_bf16 and mixed.dtype != torch.float32:
        mixed = mixed.float()
    use_fp8 = bool(return_fp8 and (L % 128 == 0))
    dev = mixed.device
    m_pad = ((max(1, my_rows) + 3) // 4) * 4
    if use_fp8:
        dst = norm_w
        aq = torch.empty((max(1, my_rows), L), dtype=torch.float8_e4m3fn, device=dev)
        aq_i16 = aq.view(torch.int16).reshape(-1)
        sa = torch.empty((L // 128, m_pad), dtype=torch.float32, device=dev)
    else:
        dst = torch.empty((max(1, my_rows), L), dtype=norm_w.dtype, device=dev)
        aq = dst
        aq_i16 = dst.view(torch.int16).reshape(-1)
        sa = norm_w
    nprog = _sm90_programs(dev, overlapped=overlapped, max_m=max_m)
    _dep_lamport_rs_rmsnorm_ragged_kernel[(nprog,)](
        mixed.contiguous().view(torch.int32).reshape(-1),
        norm_w,
        dst,
        aq,
        aq_i16,
        sa,
        lam.rs.args,
        lam.rs.state,
        sz[0], sz[1], sz[2], sz[3], sz[4], sz[5], sz[6], sz[7],
        offs_pad[0], offs_pad[1], offs_pad[2], offs_pad[3],
        offs_pad[4], offs_pad[5], offs_pad[6], offs_pad[7],
        max_m,
        my_rows,
        my_off,
        lam.rank,
        lam.rs.max_words,
        float(eps),
        m_pad,
        L=L,
        L_PAD=triton.next_power_of_2(L),
        WORLD=w,
        WIRE_BF16=use_wire_bf16,
        WRITE_FP8=use_fp8,
        SRC_BF16=use_src_bf16,
        num_warps=8,
    )
    if use_fp8:
        return (aq[:my_rows], sa[:, :0]) if my_rows == 0 else (aq[:my_rows], sa)
    return dst[:my_rows]


def dep_lamport_reducescatter_rmsnorm_sm90(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamportSm90,
    *,
    overlapped: bool = False,
    wire_bf16: bool = True,
    return_fp8: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    rows = mixed.shape[0] // lam.world
    assert rows <= lam.ipc_max_rows, f"IPC RS rows={rows} > ipc_max_rows={lam.ipc_max_rows}"
    L = lam.latent
    dev = mixed.device
    use_wire_bf16 = bool(wire_bf16 and (L % 2 == 0))
    if not use_wire_bf16:
        assert rows * L <= lam.rs.max_words // lam.world, (
            f"FP32-wire RS requires rows={rows} <= {lam.rs.max_words // (lam.world * L)}"
        )
    use_src_bf16 = bool(use_wire_bf16 and mixed.dtype == torch.bfloat16)
    if not use_src_bf16 and mixed.dtype != torch.float32:
        mixed = mixed.float()
    use_fp8 = bool(return_fp8 and rows > 0 and (L % 128 == 0))
    m_pad = ((max(1, rows) + 3) // 4) * 4
    if use_fp8:
        dst = norm_weight
        aq = torch.empty((rows, L), dtype=torch.float8_e4m3fn, device=dev)
        aq_i16 = aq.view(torch.int16).reshape(-1)
        sa = torch.empty((L // 128, m_pad), dtype=torch.float32, device=dev)
    else:
        dst = torch.empty((rows, L), dtype=norm_weight.dtype, device=dev)
        aq = dst
        aq_i16 = dst.view(torch.int16).reshape(-1)
        sa = norm_weight
    share = rows * L
    nprog = _sm90_programs(dev, overlapped=overlapped, max_m=rows)
    _dep_lamport_rs_rmsnorm_kernel[(nprog,)](
        mixed.contiguous().view(torch.int32).reshape(-1),
        norm_weight,
        dst,
        aq,
        aq_i16,
        sa,
        lam.rs.args,
        lam.rs.state,
        rows,
        share,
        lam.rank,
        lam.rs.max_words,
        float(eps),
        m_pad,
        L=L,
        L_PAD=triton.next_power_of_2(L),
        WORLD=lam.world,
        WIRE_BF16=use_wire_bf16,
        WRITE_FP8=use_fp8,
        SRC_BF16=use_src_bf16,
        num_warps=8,
    )
    return (aq, sa) if use_fp8 else dst


# ---------------------------------------------------------------------------
# 3. DEP BF16 LMHead Lamport: AllGather + AllToAll Transpose + Split-V Greedy Argmax
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["share", "rank", "slot_words"])
def _dep_lmhead_ag_bf16_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_share = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own0 = rank.to(tl.int64) * share64

    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        v = tl.load(src_i32 + w, mask=mw, other=0)
        tl.store(dst_i32 + own0 + w, v, mask=mw)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=mw)

    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            q_dst = dst_i32 + q * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                tl.store(q_dst + w, v, mask=mw)

    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(local + prev_off + q0 + w, tl.full([BLOCK], _SENTINEL_C, tl.int32), mask=w < prev_share)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, share)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


@triton.jit(do_not_specialize=["m", "vw", "share", "rank", "slot_words"])
def _dep_lmhead_a2a_transpose_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    m,
    vw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    VW_ALIGNED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_share = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    cblocks = vw // BLOCK if VW_ALIGNED else (vw + BLOCK - 1) // BLOCK
    vw64 = cblocks.to(tl.int64) * BLOCK if VW_ALIGNED else vw.to(tl.int64)
    share64 = m.to(tl.int64) * vw64
    full_vw64 = WORLD * vw64
    own_slot_off = rank.to(tl.int64) * share64
    total_tiles = m * cblocks

    # 1. Push each peer's shard in rotated ring order to avoid NVSwitch incast
    for step in tl.static_range(1, WORLD):
        q = (rank + step) % WORLD
        q64 = q.to(tl.int64)
        peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
        src_q = src_i32 + q64 * share64
        dst_p = peer + slot_off + own_slot_off
        for start in range(pid * BLOCK, share, nprog * BLOCK):
            w = start + offs
            if VW_ALIGNED:
                v = tl.load(src_q + w)
                tl.store(dst_p + w, tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v))
            else:
                mw = w < share
                v = tl.load(src_q + w, mask=mw, other=0)
                tl.store(dst_p + w, tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v), mask=mw)

    # 2. Transpose-copy own shard in row-aligned tiles while remote pushes complete
    src_own = src_i32 + rank.to(tl.int64) * share64
    own_col0 = rank.to(tl.int64) * vw64
    for t_idx in range(pid, total_tiles, nprog):
        row = t_idx // cblocks
        cb = t_idx - row * cblocks
        row64 = row.to(tl.int64)
        c0_64 = cb.to(tl.int64) * BLOCK
        s_ptr = src_own + row64 * vw64 + c0_64 + offs
        d_ptr = dst_i32 + row64 * full_vw64 + own_col0 + c0_64 + offs
        if VW_ALIGNED:
            v = tl.load(s_ptr)
            tl.store(d_ptr, v)
        else:
            mc = (cb * BLOCK + offs) < vw
            v = tl.load(s_ptr, mask=mc, other=0)
            tl.store(d_ptr, v, mask=mc)

    # 3. Poll peers in rotated ring arrival order and transpose-store into dst
    for step in tl.static_range(1, WORLD):
        q = (rank + (WORLD - step)) % WORLD
        q64 = q.to(tl.int64)
        q_base = local + slot_off + q64 * share64
        q_col0 = q64 * vw64
        for t_idx in range(pid, total_tiles, nprog):
            row = t_idx // cblocks
            cb = t_idx - row * cblocks
            row64 = row.to(tl.int64)
            c0_64 = cb.to(tl.int64) * BLOCK
            q_ptr = q_base + row64 * vw64 + c0_64 + offs
            d_ptr = dst_i32 + row64 * full_vw64 + q_col0 + c0_64 + offs
            if VW_ALIGNED:
                v = tl.load(q_ptr, volatile=True)
                pending = tl.sum((v == _SENTINEL_C).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_ptr, volatile=True)
                    pending = tl.sum((v == _SENTINEL_C).to(tl.int32), axis=0)
                tl.store(d_ptr, v)
            else:
                mc = (cb * BLOCK + offs) < vw
                v = tl.load(q_ptr, mask=mc, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mc).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_ptr, mask=mc, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mc).to(tl.int32), axis=0)
                tl.store(d_ptr, v, mask=mc)

    # 4. Clear clear_slot = (slot + 2) % 4 across all CTAs using prev_share
    prev_off = clear_slot.to(tl.int64) * slot_words
    prev_share64 = prev_share.to(tl.int64)
    sent_vec = tl.full([BLOCK], _SENTINEL_C, tl.int32)
    for step in tl.static_range(1, WORLD):
        q = (rank + step) % WORLD
        q0 = q.to(tl.int64) * prev_share64
        for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
            w = start + offs
            tl.store(local + prev_off + q0 + w, sent_vec, mask=w < prev_share)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, share)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


@triton.jit
def _local_argmax_splitv_kernel(
    logits_ptr,
    val_out_ptr,
    idx_out_ptr,
    total_rows,
    v_shard,
    row_stride,
    v_offset,
    chunk_v,
    SPLITS_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Split-V local-shard argmax: launches total_rows * SPLITS_V CTAs (10-15x faster at low M)."""
    row = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1)
    if row >= total_rows:
        return
    start_c = sp * chunk_v
    end_c = tl.minimum(start_c + chunk_v, v_shard)
    offs = tl.arange(0, BLOCK)
    best_v = float("-inf")
    best_i = v_shard
    base = logits_ptr + row * row_stride
    for c0 in range(start_c, end_c, BLOCK):
        c = c0 + offs
        mask = c < end_c
        v = tl.load(base + c, mask=mask, other=float("-inf")).to(tl.float32)
        vmax = tl.max(v, axis=0)
        if vmax > best_v:
            best_v = vmax
            best_i = tl.min(tl.where(mask & (v == vmax), c, v_shard), axis=0)
    out_idx = row * SPLITS_V + sp
    tl.store(val_out_ptr + out_idx, best_v)
    tl.store(idx_out_ptr + out_idx, (best_i + v_offset).to(tl.int32))


@triton.jit(do_not_specialize=["m", "rank", "slot_words"])
def _dep_argmax_exchange_kernel(
    val_f32,
    idx_i32,
    out_tok_i32,
    args,
    state,
    m,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    SPLITS_V: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_m = tl.load(state + 3 + clear_slot)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words

    # 1. Reduce SPLITS_V and push (val_bits, idx) pairs to peers in rotated ring order
    for r in range(pid, m, nprog):
        for step in tl.static_range(1, WORLD):
            q = (rank + step) % WORLD
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            src_r = (q * m + r) * SPLITS_V
            if SPLITS_V == 1:
                bv = tl.load(val_f32 + src_r)
                bi = tl.load(idx_i32 + src_r)
            else:
                sp = tl.arange(0, SPLITS_PAD)
                sp_ok = sp < SPLITS_V
                sv = tl.load(val_f32 + src_r + sp, mask=sp_ok, other=float("-inf"))
                si = tl.load(idx_i32 + src_r + sp, mask=sp_ok, other=0x7FFFFFFF)
                bv = tl.max(sv, axis=0)
                bi = tl.min(tl.where(sp_ok & (sv == bv), si, 0x7FFFFFFF), axis=0).to(tl.int32)
            vb = bv.to(tl.int32, bitcast=True)
            vb = tl.where(vb == _SENTINEL_C, _FALLBACK_C, vb)
            ib = tl.where(bi == _SENTINEL_C, 0, bi)
            base_p = peer + slot_off + (rank * m + r) * 2
            tl.store(base_p, vb)
            tl.store(base_p + 1, ib)

    # 2. Reduce own shard, poll peers in arrival order, and write global argmax
    for r in range(pid, m, nprog):
        own_r = (rank * m + r) * SPLITS_V
        if SPLITS_V == 1:
            best_v = tl.load(val_f32 + own_r)
            best_i = tl.load(idx_i32 + own_r)
        else:
            sp = tl.arange(0, SPLITS_PAD)
            sp_ok = sp < SPLITS_V
            sv = tl.load(val_f32 + own_r + sp, mask=sp_ok, other=float("-inf"))
            si = tl.load(idx_i32 + own_r + sp, mask=sp_ok, other=0x7FFFFFFF)
            best_v = tl.max(sv, axis=0)
            best_i = tl.min(tl.where(sp_ok & (sv == best_v), si, 0x7FFFFFFF), axis=0).to(tl.int32)
        for step in tl.static_range(1, WORLD):
            q = (rank + (WORLD - step)) % WORLD
            base_q = local + slot_off + (q * m + r) * 2
            vb = tl.load(base_q, volatile=True)
            while vb == _SENTINEL_C:
                vb = tl.load(base_q, volatile=True)
            ib = tl.load(base_q + 1, volatile=True)
            while ib == _SENTINEL_C:
                ib = tl.load(base_q + 1, volatile=True)
            vf = vb.to(tl.float32, bitcast=True)
            better = (vf > best_v) | ((vf == best_v) & (ib < best_i))
            best_v = tl.where(better, vf, best_v)
            best_i = tl.where(better, ib, best_i)
        tl.store(out_tok_i32 + r, best_i)

    # 3. Clear clear_slot = (slot + 2) % 4 across all CTAs before advancing slot
    prev_off = clear_slot.to(tl.int64) * slot_words
    for r in range(pid, prev_m, nprog):
        for step in tl.static_range(1, WORLD):
            q = (rank + step) % WORLD
            base_c = local + prev_off + (q * prev_m + r) * 2
            tl.store(base_c, _SENTINEL_C)
            tl.store(base_c + 1, _SENTINEL_C)

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, m)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def dep_lmhead_allgather_bf16_sm90(x: torch.Tensor, lam: DepLmHeadLamportSm90) -> torch.Tensor:
    m, h = x.shape
    dst = torch.empty((lam.world * m, h), dtype=x.dtype, device=x.device)
    share = m * (h // 2)
    _dep_lmhead_ag_bf16_kernel[(_PROGRAMS,)](
        x.contiguous().view(torch.int32).reshape(-1),
        dst.view(torch.int32).reshape(-1),
        lam.ag.args,
        lam.ag.state,
        share,
        lam.rank,
        lam.ag.max_words,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    return dst


def dep_lmhead_alltoall_transpose_sm90(
    shard_out: torch.Tensor, lam: DepLmHeadLamportSm90
) -> torch.Tensor:
    m = shard_out.shape[0] // lam.world
    v_shard = shard_out.shape[1]
    elem_b = shard_out.element_size()
    vw = (v_shard * elem_b) // 4
    share = m * vw
    dst = torch.empty((m, lam.world * v_shard), dtype=shard_out.dtype, device=shard_out.device)
    _dep_lmhead_a2a_transpose_kernel[(_PROGRAMS,)](
        shard_out.contiguous().view(torch.int32).reshape(-1),
        dst.view(torch.int32).reshape(-1),
        lam.a2a.args,
        lam.a2a.state,
        m,
        vw,
        share,
        lam.rank,
        lam.a2a.max_words,
        WORLD=lam.world,
        BLOCK=_AG_BLOCK,
        VW_ALIGNED=(vw % _AG_BLOCK == 0),
        num_warps=8,
    )
    return dst


def _argmax_splits_v(total_rows: int, v_shard: int) -> int:
    if v_shard < 4096:
        return 1
    if total_rows <= 4:
        return 32 if v_shard >= 16384 else 16
    if total_rows <= 96:
        return 16
    if total_rows <= 512:
        return 8
    return 1


def dep_lmhead_argmax_exchange_sm90(
    shard_out: torch.Tensor, lam: DepLmHeadLamportSm90
) -> torch.Tensor:
    total_rows, v_shard = shard_out.shape
    m = total_rows // lam.world
    dev = shard_out.device
    splits_v = _argmax_splits_v(total_rows, v_shard)
    chunk_v = triton.cdiv(v_shard, splits_v)
    vals = torch.empty((total_rows * splits_v,), dtype=torch.float32, device=dev)
    idxs = torch.empty((total_rows * splits_v,), dtype=torch.int32, device=dev)
    sc = shard_out.contiguous()
    _local_argmax_splitv_kernel[(total_rows, splits_v)](
        sc,
        vals,
        idxs,
        total_rows,
        v_shard,
        sc.stride(0),
        lam.rank * v_shard,
        chunk_v,
        SPLITS_V=splits_v,
        BLOCK=1024 if splits_v >= 16 else 2048,
        num_warps=4,
    )
    out = torch.empty((m,), dtype=torch.int32, device=dev)
    splits_pad = triton.next_power_of_2(splits_v)
    nprog = max(1, min(m, _PROGRAMS))
    _dep_argmax_exchange_kernel[(nprog,)](
        vals,
        idxs,
        out,
        lam.arg.args,
        lam.arg.state,
        m,
        lam.rank,
        lam.arg.max_words,
        WORLD=lam.world,
        SPLITS_V=splits_v,
        SPLITS_PAD=splits_pad,
        num_warps=1 if splits_pad <= 32 else 2,
    )
    return out


# ---------------------------------------------------------------------------
# 4. TP4 / TP8 One-Shot NVLink P2P Lamport AllReduce (BF16 / FP32)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_words", "rank", "slot_words"])
def _tp_lamport_ar_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    n_words,
    rank,
    slot_words,
    IS_BF16: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64
    fb = _FALLBACK_BF16_C if IS_BF16 else _FALLBACK_C

    # 1. Push own share to all peers in current slot
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, fb, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    # 2. Poll all peers in current slot and sum into dst
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        if IS_BF16:
            acc_lo = tl.zeros([BLOCK], dtype=tl.float32)
            acc_hi = tl.zeros([BLOCK], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + w, mask=mw, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + w
                    vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                lo = (vq & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                hi = ((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc_lo += lo
                acc_hi += hi
            lo16 = acc_lo.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            hi16 = acc_hi.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            tl.store(dst_i32 + w, lo16 | (hi16 << 16), mask=mw)
        else:
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + w, mask=mw, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + w
                    vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=mw, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                acc += vq.to(tl.float32, bitcast=True)
            tl.store(dst_i32 + w, acc.to(tl.int32, bitcast=True), mask=mw)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4 (2 full calls away in both directions)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_words.to(tl.int64)
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def tp_lamport_allreduce_sm90(x: torch.Tensor, ar: TpLamportArSm90) -> torch.Tensor:
    is_bf16 = x.dtype == torch.bfloat16
    xc = x.contiguous()
    n_words = xc.numel() // 2 if is_bf16 else xc.numel()
    dst = torch.empty_like(xc)
    _tp_lamport_ar_kernel[(_PROGRAMS,)](
        xc.view(torch.int32).reshape(-1),
        dst.view(torch.int32).reshape(-1),
        ar.ring.args,
        ar.ring.state,
        n_words,
        ar.rank,
        ar.ring.max_words,
        IS_BF16=is_bf16,
        WORLD=ar.world,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    return dst


# ---------------------------------------------------------------------------
# 5. Wave 10B: Fused TP Lamport FP32 AllReduce + RMSNorm (for MoE fc2_norm, -37 launches/step)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "n_words", "rank", "slot_words", "eps", "m_pad"])
def _tp_lamport_ar_rmsnorm_kernel(
    src_i32,
    norm_w,
    dst_bf16,
    aq_ptr,
    sa_ptr,
    args,
    state,
    rows,
    n_words,
    rank,
    slot_words,
    eps,
    m_pad,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    # 1. Push FP32 words to all peers
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    # 2. Poll peers per row, sum FP32, round to BF16, apply RMSNorm -> BF16 or inline 1x128 FP8
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    nw = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
    NB: tl.constexpr = L_PAD // 128
    nb_idx = tl.arange(0, NB)
    for r in range(pid, rows, nprog):
        r64 = r.to(tl.int64)
        row_off = r64 * L + cols
        acc = tl.zeros([L_PAD], dtype=tl.float32)
        for q in tl.static_range(WORLD):
            if q == rank:
                vq = tl.load(src_i32 + row_off, mask=col_ok, other=0)
            else:
                q_ptr = local + slot_off + q * nw64 + row_off
                vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                while pending > 0:
                    vq = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
            acc += vq.to(tl.float32, bitcast=True)
        xf = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
        inv = tl.math.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / L) + eps)
        out_bf = ((xf * inv) * nw).to(tl.bfloat16)
        if WRITE_FP8:
            y_2d = tl.reshape(out_bf.to(tl.float32), [NB, 128])
            amax = tl.maximum(tl.max(tl.abs(y_2d), axis=1), 1e-12)
            sc = amax * (1.0 / 448.0)
            q_1d = tl.reshape((y_2d * tl.div_rn(448.0, amax)[:, None]).to(tl.float8e4nv), [L_PAD])
            tl.store(aq_ptr + row_off, q_1d, mask=col_ok)
            tl.store(sa_ptr + nb_idx.to(tl.int64) * m_pad + r64, sc, mask=nb_idx < (L // 128))
        else:
            tl.store(dst_bf16 + row_off, out_bf, mask=col_ok)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_words.to(tl.int64)
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def tp_lamport_ar_rmsnorm_sm90(
    mixed_local: torch.Tensor, norm_weight: torch.Tensor, eps: float, ar: TpLamportArSm90
) -> torch.Tensor:
    if ar.nvls is not None and mixed_local.ndim == 2 and mixed_local.shape[0] <= 4:
        from .tp_nvls_sm90 import tp_nvls_ar_rmsnorm_sm90

        nvls_out = tp_nvls_ar_rmsnorm_sm90(mixed_local, norm_weight, eps, ar.nvls)
        if nvls_out is not None:
            return nvls_out
    rows, L = mixed_local.shape
    xc = mixed_local.contiguous()
    dst = torch.empty((rows, L), dtype=norm_weight.dtype, device=xc.device)
    _tp_lamport_ar_rmsnorm_kernel[(_PROGRAMS,)](
        xc.view(torch.int32).reshape(-1),
        norm_weight,
        dst,
        dst,
        norm_weight,
        ar.ring.args,
        ar.ring.state,
        rows,
        rows * L,
        ar.rank,
        ar.ring.max_words,
        float(eps),
        0,
        L=L,
        L_PAD=triton.next_power_of_2(L),
        WORLD=ar.world,
        BLOCK=_BLOCK,
        WRITE_FP8=False,
        num_warps=4 if L <= 1024 else 8,
    )
    return dst


def tp_lamport_ar_rmsnorm_fp8_sm90(
    mixed_local: torch.Tensor, norm_weight: torch.Tensor, eps: float, ar: TpLamportArSm90
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused TP Lamport FP32 AllReduce + RMSNorm + bit-exact 1x128 FP8 col-major quant."""
    # Verified 4x H200 CUDA-Graph Pareto: NVLS wins M<=24 (1.18-1.25x), Triton wins 25<=M<=96 (1.11-1.15x).
    if ar.nvls is not None and mixed_local.ndim == 2 and mixed_local.shape[0] <= 24:
        from .tp_nvls_sm90 import tp_nvls_ar_rmsnorm_fp8_sm90

        nvls_out = tp_nvls_ar_rmsnorm_fp8_sm90(mixed_local, norm_weight, eps, ar.nvls)
        if nvls_out is not None:
            return nvls_out
    rows, L = mixed_local.shape
    if rows == 0 or (L % 128) != 0:
        return None
    xc = mixed_local.contiguous()
    dev = xc.device
    m_pad = ((rows + 3) // 4) * 4
    aq = torch.empty((rows, L), dtype=torch.float8_e4m3fn, device=dev)
    sa = torch.empty((L // 128, m_pad), dtype=torch.float32, device=dev)
    _tp_lamport_ar_rmsnorm_kernel[(_PROGRAMS,)](
        xc.view(torch.int32).reshape(-1),
        norm_weight,
        norm_weight,
        aq,
        sa,
        ar.ring.args,
        ar.ring.state,
        rows,
        rows * L,
        ar.rank,
        ar.ring.max_words,
        float(eps),
        m_pad,
        L=L,
        L_PAD=triton.next_power_of_2(L),
        WORLD=ar.world,
        BLOCK=_BLOCK,
        WRITE_FP8=True,
        num_warps=4 if L <= 1024 else 8,
    )
    return aq, sa


# ---------------------------------------------------------------------------
# 6. Wave 10A: Fused TP Lamport BF16 AllReduce (+ optional replicated add) + WideResidual + RMSNorm
#    Eliminates ~127 kernel launches/step and ~127 full [M, H] HBM round-trips!
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "n_words", "rank", "slot_words", "eps", "m_pad", "s_stride_row", "s_stride_stream", "os_stride_row", "os_stride_stream", "add_stride_row"])
def _tp_lamport_ar_wide_residual_kernel(
    src_i32,
    add_i32,
    streams_ptr,
    out_streams_ptr,
    write_f_ptr,
    retain_f_ptr,
    r0_f_ptr,
    w0_ptr,
    out0_i32,
    aq0_i16,
    sa0_ptr,
    r1_f_ptr,
    w1_ptr,
    out1_i32,
    aq1_i16,
    sa1_ptr,
    args,
    state,
    rows,
    n_words,
    rank,
    slot_words,
    s_stride_row,
    s_stride_stream,
    os_stride_row,
    os_stride_stream,
    add_stride_row,
    eps,
    m_pad,
    H: tl.constexpr,
    H_WORDS: tl.constexpr,
    H_WORDS_PAD: tl.constexpr,
    HAS_ADD: tl.constexpr,
    STORE_STREAMS: tl.constexpr,
    NUM_READS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_BF0: tl.constexpr,
    WRITE_FP0: tl.constexpr,
    WRITE_BF1: tl.constexpr,
    WRITE_FP1: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    # 1. All CTAs push BF16 packed int32 words to peers
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    # 2. Row CTAs poll row r, sum BF16 (+ optional add_replicated), update S=3 streams, RMSNorm reads
    if pid < rows:
        w_idx = tl.arange(0, H_WORDS_PAD)
        w_ok = w_idx < H_WORDS
        c_lo = w_idx * 2
        c_hi = c_lo + 1

        rt0 = tl.load(retain_f_ptr + 0)
        rt1 = tl.load(retain_f_ptr + 1)
        rt2 = tl.load(retain_f_ptr + 2)
        wr0 = tl.load(write_f_ptr + 0)
        wr1 = tl.load(write_f_ptr + 1)
        wr2 = tl.load(write_f_ptr + 2)
        f00 = tl.load(r0_f_ptr + 0)
        f01 = tl.load(r0_f_ptr + 1)
        f02 = tl.load(r0_f_ptr + 2)
        if NUM_READS == 2:
            f10 = tl.load(r1_f_ptr + 0)
            f11 = tl.load(r1_f_ptr + 1)
            f12 = tl.load(r1_f_ptr + 2)

        for r in range(pid, rows, nprog):
            r64 = r.to(tl.int64)
            row_w = r64 * H_WORDS + w_idx
            acc_lo = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            acc_hi = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + row_w, mask=w_ok, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + row_w
                    vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                acc_lo += (vq & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc_hi += ((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

            u_lo = acc_lo.to(tl.bfloat16).to(tl.float32)
            u_hi = acc_hi.to(tl.bfloat16).to(tl.float32)
            if HAS_ADD:
                av = tl.load(add_i32 + r64 * add_stride_row + w_idx, mask=w_ok, other=0)
                u_lo = (u_lo + (av & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                u_hi = (u_hi + ((av >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

            base = streams_ptr + r64 * s_stride_row
            s0_lo = tl.load(base + 0 * s_stride_stream + c_lo, mask=w_ok, other=0.0).to(tl.float32) * rt0 + u_lo * wr0
            s0_hi = tl.load(base + 0 * s_stride_stream + c_hi, mask=w_ok, other=0.0).to(tl.float32) * rt0 + u_hi * wr0
            s1_lo = tl.load(base + 1 * s_stride_stream + c_lo, mask=w_ok, other=0.0).to(tl.float32) * rt1 + u_lo * wr1
            s1_hi = tl.load(base + 1 * s_stride_stream + c_hi, mask=w_ok, other=0.0).to(tl.float32) * rt1 + u_hi * wr1
            s2_lo = tl.load(base + 2 * s_stride_stream + c_lo, mask=w_ok, other=0.0).to(tl.float32) * rt2 + u_lo * wr2
            s2_hi = tl.load(base + 2 * s_stride_stream + c_hi, mask=w_ok, other=0.0).to(tl.float32) * rt2 + u_hi * wr2

            if STORE_STREAMS:
                obase = out_streams_ptr + r64 * os_stride_row
                tl.store(obase + 0 * os_stride_stream + c_lo, s0_lo, mask=w_ok)
                tl.store(obase + 0 * os_stride_stream + c_hi, s0_hi, mask=w_ok)
                tl.store(obase + 1 * os_stride_stream + c_lo, s1_lo, mask=w_ok)
                tl.store(obase + 1 * os_stride_stream + c_hi, s1_hi, mask=w_ok)
                tl.store(obase + 2 * os_stride_stream + c_lo, s2_lo, mask=w_ok)
                tl.store(obase + 2 * os_stride_stream + c_hi, s2_hi, mask=w_ok)

            # Read 0 + RMSNorm -> load norm weights right before store (avoids register spill!)
            m0_lo = tl.where(w_ok, (s0_lo * f00 + s1_lo * f01 + s2_lo * f02).to(tl.bfloat16).to(tl.float32), 0.0)
            m0_hi = tl.where(w_ok, (s0_hi * f00 + s1_hi * f01 + s2_hi * f02).to(tl.bfloat16).to(tl.float32), 0.0)
            inv0 = tl.math.rsqrt(tl.sum(m0_lo * m0_lo + m0_hi * m0_hi, axis=0) * (1.0 / H) + eps)
            nw0_lo = tl.load(w0_ptr + c_lo, mask=w_ok, other=0.0).to(tl.float32)
            nw0_hi = tl.load(w0_ptr + c_hi, mask=w_ok, other=0.0).to(tl.float32)
            y0_lo = ((m0_lo * inv0) * nw0_lo).to(tl.bfloat16)
            y0_hi = ((m0_hi * inv0) * nw0_hi).to(tl.bfloat16)
            if WRITE_BF0:
                o0_lo = y0_lo.to(tl.uint16, bitcast=True).to(tl.int32)
                o0_hi = y0_hi.to(tl.uint16, bitcast=True).to(tl.int32)
                tl.store(out0_i32 + row_w, o0_lo | (o0_hi << 16), mask=w_ok)
            if WRITE_FP0:
                NB_P: tl.constexpr = H_WORDS_PAD // 64
                y0_l2 = tl.reshape(y0_lo.to(tl.float32), [NB_P, 64])
                y0_h2 = tl.reshape(y0_hi.to(tl.float32), [NB_P, 64])
                am0 = tl.maximum(tl.max(tl.maximum(tl.abs(y0_l2), tl.abs(y0_h2)), axis=1), 1e-12)
                sc0 = am0 * (1.0 / 448.0)
                is0 = tl.div_rn(448.0, am0)[:, None]
                q0_l = (y0_l2 * is0).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                q0_h = (y0_h2 * is0).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                q0_16 = tl.reshape((q0_l | (q0_h << 8)).to(tl.int16), [H_WORDS_PAD])
                tl.store(aq0_i16 + row_w, q0_16, mask=w_ok)
                nb0 = tl.arange(0, NB_P)
                tl.store(sa0_ptr + nb0.to(tl.int64) * m_pad + r64, sc0, mask=nb0 < (H // 128))

            if NUM_READS == 2:
                m1_lo = tl.where(w_ok, (s0_lo * f10 + s1_lo * f11 + s2_lo * f12).to(tl.bfloat16).to(tl.float32), 0.0)
                m1_hi = tl.where(w_ok, (s0_hi * f10 + s1_hi * f11 + s2_hi * f12).to(tl.bfloat16).to(tl.float32), 0.0)
                inv1 = tl.math.rsqrt(tl.sum(m1_lo * m1_lo + m1_hi * m1_hi, axis=0) * (1.0 / H) + eps)
                nw1_lo = tl.load(w1_ptr + c_lo, mask=w_ok, other=0.0).to(tl.float32)
                nw1_hi = tl.load(w1_ptr + c_hi, mask=w_ok, other=0.0).to(tl.float32)
                y1_lo = ((m1_lo * inv1) * nw1_lo).to(tl.bfloat16)
                y1_hi = ((m1_hi * inv1) * nw1_hi).to(tl.bfloat16)
                if WRITE_BF1:
                    o1_lo = y1_lo.to(tl.uint16, bitcast=True).to(tl.int32)
                    o1_hi = y1_hi.to(tl.uint16, bitcast=True).to(tl.int32)
                    tl.store(out1_i32 + row_w, o1_lo | (o1_hi << 16), mask=w_ok)
                if WRITE_FP1:
                    NB_P1: tl.constexpr = H_WORDS_PAD // 64
                    y1_l2 = tl.reshape(y1_lo.to(tl.float32), [NB_P1, 64])
                    y1_h2 = tl.reshape(y1_hi.to(tl.float32), [NB_P1, 64])
                    am1 = tl.maximum(tl.max(tl.maximum(tl.abs(y1_l2), tl.abs(y1_h2)), axis=1), 1e-12)
                    sc1 = am1 * (1.0 / 448.0)
                    is1 = tl.div_rn(448.0, am1)[:, None]
                    q1_l = (y1_l2 * is1).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                    q1_h = (y1_h2 * is1).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
                    q1_16 = tl.reshape((q1_l | (q1_h << 8)).to(tl.int16), [H_WORDS_PAD])
                    tl.store(aq1_i16 + row_w, q1_16, mask=w_ok)
                    nb1 = tl.arange(0, NB_P1)
                    tl.store(sa1_ptr + nb1.to(tl.int64) * m_pad + r64, sc1, mask=nb1 < (H // 128))

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_words.to(tl.int64)
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def tp_lamport_ar_wide_residual_sm90(
    u_local: torch.Tensor,
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    ar: TpLamportArSm90,
    *,
    add_replicated: torch.Tensor | None = None,
    store_streams: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
    """Fused TP Lamport BF16 AllReduce (+ optional replicated add) + S=3 WideResidual + 1-2 RMSNorm reads."""
    if ar.nvls is not None and u_local.ndim == 2 and u_local.shape[0] <= 16:
        from .tp_nvls_sm90 import tp_nvls_ar_wide_residual_sm90

        nvls_out = tp_nvls_ar_wide_residual_sm90(
            u_local,
            streams,
            write_f,
            retain_f,
            reads,
            eps,
            ar.nvls,
            add_replicated=add_replicated,
            store_streams=store_streams,
        )
        if nvls_out is not None:
            return nvls_out
    if (
        not streams.is_cuda
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or streams.stride(2) != 1
        or u_local.dtype != torch.bfloat16
        or len(reads) not in (1, 2)
    ):
        return None
    rows, _, H = streams.shape
    if rows == 0 or rows > 96 or H % 2 != 0 or H > 8192:
        return None
    h_words = H // 2
    n_words = rows * h_words
    if not ar.fits(n_words):
        return None

    uc = u_local.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    broadcast = streams.stride(1) == 0
    if store_streams:
        out_streams = (
            torch.empty((rows, 3, H), dtype=torch.float32, device=streams.device)
            if broadcast
            else streams
        )
    else:
        out_streams = streams

    r0_f, w0 = reads[0]
    out0 = torch.empty((rows, H), dtype=w0.dtype, device=streams.device)
    if len(reads) == 2:
        r1_f, w1 = reads[1]
        out1 = torch.empty((rows, H), dtype=w1.dtype, device=streams.device)
    else:
        r1_f, w1, out1 = r0_f, w0, out0

    dummy_i16 = out0.view(torch.int16).reshape(-1)
    _tp_lamport_ar_wide_residual_kernel[(_PROGRAMS,)](
        uc.view(torch.int32).reshape(-1),
        addc.view(torch.int32).reshape(-1),
        streams,
        out_streams,
        write_f,
        retain_f,
        r0_f,
        w0,
        out0.view(torch.int32).reshape(-1),
        dummy_i16,
        w0,
        r1_f,
        w1,
        out1.view(torch.int32).reshape(-1),
        dummy_i16,
        w1,
        ar.ring.args,
        ar.ring.state,
        rows,
        n_words,
        ar.rank,
        ar.ring.max_words,
        streams.stride(0),
        streams.stride(1),
        out_streams.stride(0),
        out_streams.stride(1),
        h_words,
        float(eps),
        0,
        H=H,
        H_WORDS=h_words,
        H_WORDS_PAD=triton.next_power_of_2(h_words),
        HAS_ADD=has_add,
        STORE_STREAMS=store_streams,
        NUM_READS=len(reads),
        WORLD=ar.world,
        BLOCK=_BLOCK,
        WRITE_BF0=True,
        WRITE_FP0=False,
        WRITE_BF1=len(reads) == 2,
        WRITE_FP1=False,
        num_warps=8,
    )
    outs = [out0, out1] if len(reads) == 2 else [out0]
    return out_streams, outs


def tp_lamport_ar_wide_residual_fp8_sm90(
    u_local: torch.Tensor,
    streams: torch.Tensor,
    write_f: torch.Tensor,
    retain_f: torch.Tensor,
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    ar: TpLamportArSm90,
    *,
    add_replicated: torch.Tensor | None = None,
    store_streams: bool = True,
    fp8_mask: tuple[bool, ...] | None = None,
    bf16_mask: tuple[bool, ...] | None = None,
    allow_triton: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor | None], list[tuple[torch.Tensor, torch.Tensor] | None]] | None:
    """Fused TP Lamport BF16 AllReduce + WideResidual + RMSNorm + selective inline 1x128 FP8 quant."""
    # Verified 4x H200 CUDA-Graph Pareto: NVLS FP8 beats BF16+2Q across M=1..96 (1.04-1.43x),
    # while Triton FP8 is slower (0.65-0.94x); only run Triton when explicitly requested for testing.
    if ar.nvls is not None and u_local.ndim == 2 and u_local.shape[0] <= 96:
        from .tp_nvls_sm90 import tp_nvls_ar_wide_residual_fp8_sm90

        nvls_out = tp_nvls_ar_wide_residual_fp8_sm90(
            u_local,
            streams,
            write_f,
            retain_f,
            reads,
            eps,
            ar.nvls,
            add_replicated=add_replicated,
            store_streams=store_streams,
            fp8_mask=fp8_mask,
            bf16_mask=bf16_mask,
        )
        if nvls_out is not None:
            return nvls_out
    if not allow_triton:
        return None
    if (
        not streams.is_cuda
        or streams.ndim != 3
        or streams.shape[1] != 3
        or streams.dtype != torch.float32
        or streams.stride(2) != 1
        or u_local.dtype != torch.bfloat16
        or len(reads) not in (1, 2)
    ):
        return None
    rows, _, H = streams.shape
    if rows == 0 or rows > 96 or (H % 128) != 0 or H > 8192:
        return None
    h_words = H // 2
    n_words = rows * h_words
    if not ar.fits(n_words):
        return None

    nr = len(reads)
    fm = (True,) * nr if fp8_mask is None else tuple(bool(x) for x in fp8_mask)
    bm = (False,) * nr if bf16_mask is None else tuple(bool(x) for x in bf16_mask)
    if len(fm) != nr or len(bm) != nr:
        return None

    uc = u_local.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    broadcast = streams.stride(1) == 0
    if store_streams:
        out_streams = (
            torch.empty((rows, 3, H), dtype=torch.float32, device=streams.device)
            if broadcast
            else streams
        )
    else:
        out_streams = streams

    dev = streams.device
    m_pad = ((rows + 3) // 4) * 4
    nb = H // 128

    r0_f, w0 = reads[0]
    out0 = torch.empty((rows, H), dtype=w0.dtype, device=dev) if bm[0] else None
    aq0 = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev) if fm[0] else None
    sa0 = torch.empty((nb, m_pad), dtype=torch.float32, device=dev) if fm[0] else None
    if nr == 2:
        r1_f, w1 = reads[1]
        out1 = torch.empty((rows, H), dtype=w1.dtype, device=dev) if bm[1] else None
        aq1 = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=dev) if fm[1] else None
        sa1 = torch.empty((nb, m_pad), dtype=torch.float32, device=dev) if fm[1] else None
    else:
        r1_f, w1 = r0_f, w0
        out1 = aq1 = sa1 = None

    dummy_i32 = uc.view(torch.int32).reshape(-1)
    dummy_i16 = uc.view(torch.int16).reshape(-1)
    _tp_lamport_ar_wide_residual_kernel[(_PROGRAMS,)](
        uc.view(torch.int32).reshape(-1),
        addc.view(torch.int32).reshape(-1),
        streams,
        out_streams,
        write_f,
        retain_f,
        r0_f,
        w0,
        out0.view(torch.int32).reshape(-1) if out0 is not None else dummy_i32,
        aq0.view(torch.int16).reshape(-1) if aq0 is not None else dummy_i16,
        sa0 if sa0 is not None else w0,
        r1_f,
        w1,
        out1.view(torch.int32).reshape(-1) if out1 is not None else dummy_i32,
        aq1.view(torch.int16).reshape(-1) if aq1 is not None else dummy_i16,
        sa1 if sa1 is not None else w1,
        ar.ring.args,
        ar.ring.state,
        rows,
        n_words,
        ar.rank,
        ar.ring.max_words,
        streams.stride(0),
        streams.stride(1),
        out_streams.stride(0),
        out_streams.stride(1),
        h_words,
        float(eps),
        m_pad,
        H=H,
        H_WORDS=h_words,
        H_WORDS_PAD=triton.next_power_of_2(h_words),
        HAS_ADD=has_add,
        STORE_STREAMS=store_streams,
        NUM_READS=nr,
        WORLD=ar.world,
        BLOCK=_BLOCK,
        WRITE_BF0=bm[0],
        WRITE_FP0=fm[0],
        WRITE_BF1=(nr == 2 and bm[1]),
        WRITE_FP1=(nr == 2 and fm[1]),
        num_warps=8,
    )
    bf_outs = [out0, out1] if nr == 2 else [out0]
    fp_outs = [
        (aq0, sa0) if aq0 is not None else None,
        (aq1, sa1) if aq1 is not None else None,
    ] if nr == 2 else [(aq0, sa0) if aq0 is not None else None]
    return out_streams, bf_outs, fp_outs


# ---------------------------------------------------------------------------
# 6B. Wave 16: Fused TP Lamport BF16 AllReduce (+ optional add_replicated) + Residual Add + RMSNorm
#     Used by MTP DraftLayer to collapse AR + add (+ add) + RMSNorm into 1 launch!
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=[
        "rows", "n_words", "rank", "slot_words", "x_stride_row", "add_stride_row", "eps",
    ]
)
def _tp_lamport_ar_add_rmsnorm_kernel(
    src_i32,
    add_i32,
    x_i32,
    x_out_i32,
    norm_w,
    norm_out_i32,
    args,
    state,
    rows,
    n_words,
    rank,
    slot_words,
    x_stride_row,
    add_stride_row,
    eps,
    H: tl.constexpr,
    H_WORDS: tl.constexpr,
    H_WORDS_PAD: tl.constexpr,
    HAS_ADD: tl.constexpr,
    STORE_X: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    # 1. Push BF16 packed int32 words to all peers
    for start in range(pid * BLOCK, n_words, nprog * BLOCK):
        w = start + offs
        mw = w < n_words
        v = tl.load(src_i32 + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_BF16_C, v)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own_off + w, vp, mask=mw)

    # 2. Poll peers per row, sum BF16 (+ optional add_replicated) + x_res, store x_out & RMSNorm
    if pid < rows:
        w_idx = tl.arange(0, H_WORDS_PAD)
        w_ok = w_idx < H_WORDS
        c_lo = w_idx * 2
        c_hi = c_lo + 1
        nw_lo = tl.load(norm_w + c_lo, mask=w_ok, other=0.0).to(tl.float32)
        nw_hi = tl.load(norm_w + c_hi, mask=w_ok, other=0.0).to(tl.float32)

        for r in range(pid, rows, nprog):
            r64 = r.to(tl.int64)
            row_w = r64 * H_WORDS + w_idx
            acc_lo = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            acc_hi = tl.zeros([H_WORDS_PAD], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    vq = tl.load(src_i32 + row_w, mask=w_ok, other=0)
                else:
                    q_ptr = local + slot_off + q * nw64 + row_w
                    vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                    pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vq = tl.load(q_ptr, mask=w_ok, other=0, volatile=True)
                        pending = tl.sum(((vq == _SENTINEL_C) & w_ok).to(tl.int32), axis=0)
                acc_lo += (vq & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                acc_hi += ((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

            u_lo = acc_lo.to(tl.bfloat16).to(tl.float32)
            u_hi = acc_hi.to(tl.bfloat16).to(tl.float32)
            if HAS_ADD:
                av = tl.load(add_i32 + r64 * add_stride_row + w_idx, mask=w_ok, other=0)
                u_lo = (u_lo + (av & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                u_hi = (u_hi + ((av >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

            xv = tl.load(x_i32 + r64 * x_stride_row + w_idx, mask=w_ok, other=0)
            x_lo = (xv & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            x_hi = ((xv >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            s_lo = tl.where(w_ok, (x_lo + u_lo).to(tl.bfloat16).to(tl.float32), 0.0)
            s_hi = tl.where(w_ok, (x_hi + u_hi).to(tl.bfloat16).to(tl.float32), 0.0)
            if STORE_X:
                sx_lo = s_lo.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
                sx_hi = s_hi.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
                tl.store(x_out_i32 + row_w, sx_lo | (sx_hi << 16), mask=w_ok)
            inv = tl.math.rsqrt(tl.sum(s_lo * s_lo + s_hi * s_hi, axis=0) * (1.0 / H) + eps)
            o_lo = ((s_lo * inv) * nw_lo).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            o_hi = ((s_hi * inv) * nw_hi).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            tl.store(norm_out_i32 + row_w, o_lo | (o_hi << 16), mask=w_ok)

    # 3. Post-poll clear of clear_slot = (slot + 2) % 4
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_words.to(tl.int64)
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def tp_lamport_ar_add_rmsnorm_sm90(
    u_local: torch.Tensor,
    x_res: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ar: TpLamportArSm90,
    *,
    add_replicated: torch.Tensor | None = None,
    store_x: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused TP Lamport BF16 AllReduce (+ optional add_replicated) + residual add + RMSNorm."""
    if ar.nvls is not None and u_local.ndim == 2 and u_local.shape[0] <= 4:
        from .tp_nvls_sm90 import tp_nvls_ar_add_rmsnorm_sm90

        nvls_out = tp_nvls_ar_add_rmsnorm_sm90(
            u_local,
            x_res,
            norm_weight,
            eps,
            ar.nvls,
            add_replicated=add_replicated,
            store_x=store_x,
        )
        if nvls_out is not None:
            return nvls_out
    if (
        not u_local.is_cuda
        or u_local.dtype != torch.bfloat16
        or x_res.dtype != torch.bfloat16
        or u_local.ndim != 2
        or x_res.shape != u_local.shape
    ):
        return None
    rows, H = u_local.shape
    if rows == 0 or rows > 96 or H % 2 != 0 or H > 8192:
        return None
    h_words = H // 2
    n_words = rows * h_words
    if not ar.fits(n_words):
        return None
    uc = u_local.contiguous()
    xc = x_res.contiguous()
    has_add = add_replicated is not None
    addc = add_replicated.contiguous() if has_add else uc
    x_out = torch.empty_like(xc) if store_x else xc
    norm_out = torch.empty((rows, H), dtype=norm_weight.dtype, device=uc.device)
    _tp_lamport_ar_add_rmsnorm_kernel[(_PROGRAMS,)](
        uc.view(torch.int32).reshape(-1),
        addc.view(torch.int32).reshape(-1),
        xc.view(torch.int32).reshape(-1),
        x_out.view(torch.int32).reshape(-1),
        norm_weight,
        norm_out.view(torch.int32).reshape(-1),
        ar.ring.args,
        ar.ring.state,
        rows,
        n_words,
        ar.rank,
        ar.ring.max_words,
        h_words,
        h_words,
        float(eps),
        H=H,
        H_WORDS=h_words,
        H_WORDS_PAD=triton.next_power_of_2(h_words),
        HAS_ADD=has_add,
        STORE_X=store_x,
        WORLD=ar.world,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return x_out, norm_out


# ---------------------------------------------------------------------------
# 7. Wave 12/16: Zero-NCCL TP4/TP8 Split-V Lamport Argmax Exchange (reuses TpLamportArSm90 ring)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["m", "n_words", "rank", "slot_words"])
def _tp_lamport_argmax_kernel(
    local_vals_f32,
    local_idxs_i32,
    out_tok_i32,
    args,
    state,
    m,
    n_words,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    SPLITS_V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce SPLITS_V partials & exchange [m] (val, global_idx) pairs across TP ranks."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    slot = tl.load(state)
    clear_slot = (slot + 2) % 4
    prev_words = tl.load(state + 3 + clear_slot)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    nw64 = n_words.to(tl.int64)
    own_off = rank.to(tl.int64) * nw64

    # 1. Reduce SPLITS_V and push (val_bits, idx) pairs for all m rows from pid 0
    if pid == 0:
        for r in range(0, m):
            base_s = r * SPLITS_V
            bv = tl.load(local_vals_f32 + base_s)
            bi = tl.load(local_idxs_i32 + base_s)
            for s in tl.static_range(1, SPLITS_V):
                sv = tl.load(local_vals_f32 + base_s + s)
                si = tl.load(local_idxs_i32 + base_s + s)
                better = (sv > bv) | ((sv == bv) & (si < bi))
                bv = tl.where(better, sv, bv)
                bi = tl.where(better, si, bi)
            vb = bv.to(tl.int32, bitcast=True)
            vb_s = tl.where(vb == _SENTINEL_C, _FALLBACK_C, vb)
            ib_s = tl.where(bi == _SENTINEL_C, _FALLBACK_C, bi)
            for q in tl.static_range(WORLD):
                if q != rank:
                    peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                    tl.store(peer + slot_off + own_off + r * 2, vb_s)
                    tl.store(peer + slot_off + own_off + r * 2 + 1, ib_s)

        # 2. Poll all peers & compute exact global argmax (tie-break: lower vocab id wins)
        for r in range(0, m):
            base_s = r * SPLITS_V
            best_v = tl.load(local_vals_f32 + base_s)
            best_i = tl.load(local_idxs_i32 + base_s)
            for s in tl.static_range(1, SPLITS_V):
                sv = tl.load(local_vals_f32 + base_s + s)
                si = tl.load(local_idxs_i32 + base_s + s)
                better = (sv > best_v) | ((sv == best_v) & (si < best_i))
                best_v = tl.where(better, sv, best_v)
                best_i = tl.where(better, si, best_i)
            for q in tl.static_range(WORLD):
                if q != rank:
                    base_q = local + slot_off + q * nw64 + r * 2
                    vb = tl.load(base_q, volatile=True)
                    while vb == _SENTINEL_C:
                        vb = tl.load(base_q, volatile=True)
                    ib = tl.load(base_q + 1, volatile=True)
                    while ib == _SENTINEL_C:
                        ib = tl.load(base_q + 1, volatile=True)
                    vf = vb.to(tl.float32, bitcast=True)
                    better = (vf > best_v) | ((vf == best_v) & (ib < best_i))
                    best_v = tl.where(better, vf, best_v)
                    best_i = tl.where(better, ib, best_i)
            tl.store(out_tok_i32 + r, best_i)

    # 3. All CTAs clear clear_slot = (slot + 2) % 4 using prev_words (100% ring-compatible!)
    prev_off = clear_slot.to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_words.to(tl.int64)
            for start in range(pid * BLOCK, prev_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_words,
                )

    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + 3 + slot, n_words)
        tl.store(state + 3 + clear_slot, 0)
        tl.store(state, (slot + 1) % 4)
        tl.store(state + 2, 0)


def tp_lamport_argmax_exchange_sm90(
    shard_out: torch.Tensor, ar: TpLamportArSm90
) -> torch.Tensor:
    """Split-V local-shard argmax + 8-byte/row Lamport exchange on TpLamportArSm90 (0 NCCL!)."""
    m, v_shard = shard_out.shape
    dev = shard_out.device
    splits_v = _argmax_splits_v(m, v_shard)
    chunk_v = triton.cdiv(v_shard, splits_v)
    vals = torch.empty((m * splits_v,), dtype=torch.float32, device=dev)
    idxs = torch.empty((m * splits_v,), dtype=torch.int32, device=dev)
    sc = shard_out.contiguous()
    _local_argmax_splitv_kernel[(m, splits_v)](
        sc,
        vals,
        idxs,
        m,
        v_shard,
        sc.stride(0),
        ar.rank * v_shard,
        chunk_v,
        SPLITS_V=splits_v,
        BLOCK=1024 if splits_v >= 16 else 2048,
        num_warps=4,
    )
    out = torch.empty((m,), dtype=torch.int32, device=dev)
    _tp_lamport_argmax_kernel[(_PROGRAMS,)](
        vals,
        idxs,
        out,
        ar.ring.args,
        ar.ring.state,
        m,
        m * 2,
        ar.rank,
        ar.ring.max_words,
        WORLD=ar.world,
        SPLITS_V=splits_v,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    return out
