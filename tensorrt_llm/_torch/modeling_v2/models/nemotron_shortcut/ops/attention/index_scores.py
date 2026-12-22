# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score every causal key of a query row against its indexer query, over the paged index-key cache.

The sparse-attention indexer has one learned query head and one key head; a key's score
is their plain dot product -- no scale, activation or position embedding -- over the bf16
projections, accumulated in fp32. Each
query row then keeps its `index_topk` best-scoring causal keys; this op produces the scores the
selection reads, row-major fp32 over the request-local key positions `[0, row_len)`.

A program takes a tile of up to `BM` consecutive rows of one request -- the rows of a prefill
chunk, or a single decode query -- and every `splits`-th key tile of its
causal extent (the tile's last row), one page (or an aligned part of one) per key tile, so the
keys are read once per row tile with `tl.dot`. Positions past a row's own length are not written.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS

from ..rubin_tcgen05 import is_sm107

_SM107_BF16_INDEX_V2 = os.environ.get("TLLM_SHORTCUT_SM107_BF16_INDEX_V2", "1") == "1"
_SM107_BF16_INDEX_PREFIX = os.environ.get("TLLM_SHORTCUT_SM107_BF16_INDEX_PREFIX", "1") == "1"
_PREFIX_BM = 64
_PREFIX_MIN_GROUP_ROWS = 16
_PREFIX_MIN_PAGES = 16
_PREFIX_MAX_ROWS = 2048
_PREFIX_WS: dict[int, tuple[torch.Tensor, ...]] = {}
_SMS_BY_DEV: dict[int, int] = {}
_PREFIX_WARMED: set[tuple[int, int, int, bool, int]] = set()


def _dev_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SMS_BY_DEV.get(idx)
    if sms is None:
        sms = torch.cuda.get_device_properties(idx).multi_processor_count
        _SMS_BY_DEV[idx] = sms
    return sms


def _get_prefix_ws(device: torch.device) -> tuple[torch.Tensor, ...]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _PREFIX_WS.get(idx)
    if ws is None:
        max_g = _PREFIX_MAX_ROWS // _PREFIX_MIN_GROUP_ROWS
        i32 = dict(dtype=torch.int32, device=device)
        ws = (
            torch.empty(_PREFIX_MAX_ROWS, **i32),
            torch.empty(_PREFIX_MAX_ROWS, **i32),
            torch.empty(_PREFIX_MAX_ROWS, **i32),
            torch.empty(max_g, **i32),
            torch.empty(max_g, **i32),
            torch.empty(max_g, **i32),
            torch.empty(1, **i32),
        )
        _PREFIX_WS[idx] = ws
    return ws


@triton.jit
def _max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min_i32(a, b):
    return tl.minimum(a, b)


@triton.jit
def _sort_rows_prefix_kernel(
    row_req,
    row_len,
    offsets,
    offsets_stride,
    num_reqs,
    max_pages,
    slot_scale,
    order_out,
    slot0_sorted_out,
    row_start_page,
    num_rows,
    TPB: tl.constexpr,
    MIN_PREFIX_PAGES: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
):
    """1-CTA vectorized sort by (slot0, slot_mid, row_id) and zero row_start_page."""
    i = tl.arange(0, PADDED_ROWS)
    ok = i < num_rows
    safe_i = tl.minimum(i, num_rows - 1)
    req = tl.load(row_req + safe_i).to(tl.int64)
    req_ok = ok & (req >= 0) & (req < num_reqs)
    safe_req = tl.where(req_ok, req, 0)
    rlen = tl.load(row_len + safe_i)
    off0 = tl.load(offsets + safe_req * offsets_stride, mask=req_ok, other=-1)
    s0_valid = req_ok & (off0 >= 0) & (rlen >= MIN_PREFIX_PAGES * TPB)
    s0_key = tl.where(s0_valid, (off0 // slot_scale).to(tl.int64) & 0x3FFFFFF, 0x3FFFFFF)
    pg_mid = tl.maximum(tl.minimum(rlen // (2 * TPB), max_pages - 1), 0)
    off_mid = tl.load(offsets + safe_req * offsets_stride + pg_mid, mask=req_ok, other=-1)
    sm_key = tl.where(
        req_ok & (off_mid >= 0), (off_mid // slot_scale).to(tl.int64) & 0xFFFFFF, 0xFFFFFF
    )

    key = tl.where(
        ok,
        (s0_key << 36) | (sm_key << 12) | i.to(tl.int64),
        0x7FFFFFFFFFFFFFFF,
    )
    skey = tl.sort(key)
    s_row = (skey & 0xFFF).to(tl.int32)
    s_s0_raw = ((skey >> 36) & 0x3FFFFFF).to(tl.int32)
    s_slot0 = tl.where(ok & (s_s0_raw != 0x3FFFFFF), s_s0_raw, -1)
    tl.store(order_out + i, s_row, mask=ok)
    tl.store(slot0_sorted_out + i, s_slot0, mask=ok)
    tl.store(row_start_page + i, 0, mask=ok)


@triton.jit
def _build_boundary_groups_kernel(
    slot0_sorted,
    group_row0,
    group_nrows,
    group_common,
    num_groups_ptr,
    num_rows,
    max_groups,
    BM: tl.constexpr,
    MIN_GROUP_ROWS: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
):
    """1-CTA loop-free balanced boundary-aware prefix grouping via forward+reverse associative_scan."""
    i = tl.arange(0, PADDED_ROWS)
    ok = i < num_rows
    slot0 = tl.load(slot0_sorted + i, mask=ok, other=-1)
    prev_slot0 = tl.load(slot0_sorted + i - 1, mask=ok & (i > 0), other=-2)
    next_slot0 = tl.load(slot0_sorted + i + 1, mask=(i + 1) < num_rows, other=-2)

    same_as_prev = ok & (i > 0) & (slot0 == prev_slot0) & (slot0 >= 0)
    run_start = tl.associative_scan(tl.where(same_as_prev, 0, i), axis=0, combine_fn=_max_i32)
    same_as_next = ok & ((i + 1) < num_rows) & (next_slot0 == slot0) & (slot0 >= 0)
    run_end = tl.associative_scan(
        tl.where(same_as_next, PADDED_ROWS, i), axis=0, combine_fn=_min_i32, reverse=True
    )
    pos_in_run = i - run_start
    run_len = tl.maximum(run_end - run_start + 1, 1)
    num_chunks = (run_len + BM - 1) // BM
    chunk_sz = tl.maximum((run_len + num_chunks - 1) // num_chunks, 1)

    is_grp_start = ok & ((pos_in_run % chunk_sz) == 0)
    grp_start_i = tl.associative_scan(tl.where(is_grp_start, i, 0), axis=0, combine_fn=_max_i32)
    is_grp_end = ok & ((i == run_end) | (((pos_in_run + 1) % chunk_sz) == 0))
    grp_len = i - grp_start_i + 1
    valid_grp = is_grp_end & (grp_len >= MIN_GROUP_ROWS) & (grp_len <= BM)
    compact_g = tl.cumsum(valid_grp.to(tl.int32), axis=0) - 1
    store_ok = valid_grp & (compact_g >= 0) & (compact_g < max_groups)

    tl.store(group_row0 + compact_g, grp_start_i, mask=store_ok)
    tl.store(group_nrows + compact_g, grp_len, mask=store_ok)
    tl.store(group_common + compact_g, 0x7FFFFFFF, mask=store_ok)

    total_g = tl.minimum(tl.sum(store_ok.to(tl.int32), axis=0), max_groups)
    tl.store(num_groups_ptr, total_g)


@triton.jit
def _scan_common_prefix_parallel_kernel(
    order,
    row_req,
    row_len,
    offsets,
    offsets_stride,
    num_reqs,
    max_pages,
    num_rows,
    group_row0,
    group_nrows,
    group_common,
    num_groups_ptr,
    scan_splits,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    PG_CHUNK: tl.constexpr,
):
    """Exact parallel atomic_min prefix scanner across (max_groups, scan_splits) CTAs."""
    g = tl.program_id(0)
    if g >= tl.load(num_groups_ptr):
        return
    split = tl.program_id(1)
    g_start = tl.load(group_row0 + g)
    g_len = tl.load(group_nrows + g)
    if g_len <= 0:
        if split == 0:
            tl.atomic_min(group_common + g, 0)
        return
    g_len = tl.minimum(g_len, BM)

    r_off = tl.arange(0, BM)
    r_ok = r_off < g_len
    safe_idx = tl.minimum(tl.maximum(g_start + tl.minimum(r_off, g_len - 1), 0), num_rows - 1)
    rows = tl.minimum(tl.maximum(tl.load(order + safe_idx).to(tl.int64), 0), num_rows - 1)
    reqs = tl.load(row_req + rows).to(tl.int64)
    req_ok = r_ok & (reqs >= 0) & (reqs < num_reqs)
    safe_reqs = tl.where(req_ok, reqs, 0)
    lens = tl.load(row_len + rows, mask=req_ok, other=0x7FFFFFFF)
    max_full_pages = tl.minimum(tl.maximum(tl.min(lens, axis=0) // TPB, 0), max_pages)
    if split == 0:
        tl.atomic_min(group_common + g, max_full_pages)
    if max_full_pages <= 0:
        return

    num_chunks = tl.cdiv(max_full_pages, PG_CHUNK)
    c0 = (split * num_chunks) // scan_splits
    c1 = ((split + 1) * num_chunks) // scan_splits
    if c0 >= c1:
        return

    safe_g0 = tl.minimum(tl.maximum(g_start, 0), num_rows - 1)
    row0 = tl.minimum(tl.maximum(tl.load(order + safe_g0).to(tl.int64), 0), num_rows - 1)
    req0 = tl.load(row_req + row0).to(tl.int64)
    req0_ok = (req0 >= 0) & (req0 < num_reqs)
    safe_req0 = tl.where(req0_ok, req0, 0)
    pg_offs = tl.arange(0, PG_CHUNK)
    done = False
    for ci in range(c0, c1):
        if not done:
            pg0 = ci * PG_CHUNK
            pgs = pg0 + pg_offs
            pg_ok = pgs < max_full_pages
            ref_slots = tl.load(
                offsets + safe_req0 * offsets_stride + pgs, mask=req0_ok & pg_ok, other=-1
            )
            slots = tl.load(
                offsets + safe_reqs[:, None] * offsets_stride + pgs[None, :],
                mask=req_ok[:, None] & pg_ok[None, :],
                other=-1,
            )
            eq = (~r_ok[:, None]) | (req_ok[:, None] & (slots == ref_slots[None, :]))
            page_match = (tl.min(eq.to(tl.int32), axis=0) == 1) & pg_ok & (ref_slots >= 0)
            first_bad = tl.min(tl.where(page_match, PG_CHUNK, pg_offs), axis=0)
            if first_bad < PG_CHUNK:
                tl.atomic_min(group_common + g, pg0 + first_bad)
                done = True


@triton.jit
def _scatter_row_start_page_kernel(
    order,
    group_row0,
    group_nrows,
    group_common,
    num_groups_ptr,
    row_start_page,
    num_rows,
    BM: tl.constexpr,
    MIN_PREFIX_PAGES: tl.constexpr,
):
    g = tl.program_id(0)
    if g >= tl.load(num_groups_ptr):
        return
    cp = tl.load(group_common + g)
    if cp < MIN_PREFIX_PAGES:
        tl.store(group_common + g, 0)
        return
    g_start = tl.load(group_row0 + g)
    g_len = tl.load(group_nrows + g)
    if g_len <= 0:
        tl.store(group_common + g, 0)
        return
    g_len = tl.minimum(g_len, BM)
    r_off = tl.arange(0, BM)
    r_ok = r_off < g_len
    safe_idx = tl.minimum(tl.maximum(g_start + tl.minimum(r_off, g_len - 1), 0), num_rows - 1)
    rows = tl.minimum(tl.maximum(tl.load(order + safe_idx).to(tl.int64), 0), num_rows - 1)
    tl.store(row_start_page + rows, cp, mask=r_ok)


@triton.jit
def _p1_prefix_2page_32col(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    order,
    row_req,
    group_row0,
    group_nrows,
    group_common,
    num_groups_ptr,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    g = tl.program_id(0)
    if g >= tl.load(num_groups_ptr):
        return
    c_pages = tl.load(group_common + g)
    if c_pages <= 0:
        return
    split = tl.program_id(1)
    total_pairs = tl.cdiv(c_pages, 2)
    p0 = (split * total_pairs) // num_splits
    p1 = ((split + 1) * total_pairs) // num_splits
    if p0 >= p1:
        return

    g_start = tl.load(group_row0 + g)
    g_len = tl.load(group_nrows + g)
    r_off = tl.arange(0, BM)
    r_ok = r_off < g_len
    safe_idx = g_start + tl.minimum(r_off, g_len - 1)
    rows = tl.load(order + safe_idx).to(tl.int64)
    row0 = tl.load(order + g_start).to(tl.int64)
    req0 = tl.load(row_req + row0).to(tl.int64)

    d = tl.arange(0, D)
    qt = tl.load(q + rows[:, None] * q_stride + d[None, :], mask=r_ok[:, None], other=0.0)
    tok = tl.arange(0, TPB)
    for pair_idx in range(p0, p1):
        pg0 = pair_idx * 2
        pg1 = pg0 + 1
        off0 = tl.load(offsets + req0 * offsets_stride + pg0)
        slot0 = (off0 // slot_scale).to(tl.int64)
        k0 = tl.load(
            cache + slot0 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :]
        )
        has_pg1 = pg1 < c_pages
        off1 = tl.load(offsets + req0 * offsets_stride + pg1, mask=has_pg1, other=0)
        slot1 = (off1 // slot_scale).to(tl.int64)
        k1 = tl.load(
            cache + slot1 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
            mask=has_pg1,
            other=0.0,
        )
        s0 = tl.dot(qt, tl.trans(k0))
        s1 = tl.dot(qt, tl.trans(k1))
        if OUT_FP16:
            s0 = s0.to(tl.float16)
            s1 = s1.to(tl.float16)
        cols0 = pg0 * TPB + tok
        tl.store(
            logits + rows[:, None] * logits_stride + cols0[None, :],
            s0,
            mask=r_ok[:, None],
            eviction_policy="evict_first",
        )
        if has_pg1:
            cols1 = pg1 * TPB + tok
            tl.store(
                logits + rows[:, None] * logits_stride + cols1[None, :],
                s1,
                mask=r_ok[:, None],
                eviction_policy="evict_first",
            )


@triton.jit
def _p1_prefix_1d_4page(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    order,
    row_req,
    group_row0,
    group_nrows,
    group_common,
    num_groups_ptr,
    logits,
    logits_stride,
    slot_scale,
    grid_x,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    """1D persistent-wave shared-prefix scorer: zero wasted CTAs across dynamic group counts."""
    ng = tl.load(num_groups_ptr)
    if ng <= 0:
        return
    pid = tl.program_id(0)
    g = pid % ng
    split = pid // ng
    num_splits = (grid_x - 1 - g) // ng + 1
    c_pages = tl.load(group_common + g)
    if c_pages <= 0:
        return
    PAGES_PER_TILE: tl.constexpr = BN // TPB
    total_tiles = tl.cdiv(c_pages, PAGES_PER_TILE)
    t0 = (split * total_tiles) // num_splits
    t1 = ((split + 1) * total_tiles) // num_splits
    if t0 >= t1:
        return

    g_start = tl.load(group_row0 + g)
    g_len = tl.load(group_nrows + g)
    if g_len <= 0:
        return
    g_len = tl.minimum(g_len, BM)
    r_off = tl.arange(0, BM)
    r_ok = r_off < g_len
    safe_idx = g_start + tl.minimum(r_off, g_len - 1)
    rows = tl.load(order + safe_idx).to(tl.int64)
    row0 = tl.load(order + g_start).to(tl.int64)
    req0 = tl.load(row_req + row0).to(tl.int64)

    d = tl.arange(0, D)
    qt = tl.load(q + rows[:, None] * q_stride + d[None, :], mask=r_ok[:, None], other=0.0)
    c_off = tl.arange(0, BN)
    pg_rel = c_off // TPB
    tok = c_off % TPB
    c_limit = c_pages * TPB
    for ti in range(t0, t1):
        pg0 = ti * PAGES_PER_TILE
        pg = pg0 + pg_rel
        pg_ok = pg < c_pages
        offs = tl.load(offsets + req0 * offsets_stride + pg, mask=pg_ok, other=-1)
        slot_ok = pg_ok & (offs >= 0)
        slots = tl.where(slot_ok, offs // slot_scale, 0).to(tl.int64)
        k_ptr = (
            cache
            + slots[:, None] * cache_slot_stride
            + tok[:, None] * cache_token_stride
            + d[None, :]
        )
        k = tl.load(k_ptr, mask=slot_ok[:, None], other=0.0)
        s = tl.dot(qt, tl.trans(k))
        if OUT_FP16:
            s = s.to(tl.float16)
        cols = pg0 * TPB + c_off
        tl.store(
            logits + rows[:, None] * logits_stride + cols[None, :],
            s,
            mask=r_ok[:, None] & (cols[None, :] < c_limit),
            eviction_policy="evict_first",
        )


@triton.jit
def _p2_suffix_v2_2page(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    row_start_page,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    if nrows <= 0:
        return
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    if extent <= 0:
        return
    starts = tl.load(row_start_page + rows, mask=row_ok, other=0x7FFFFFFF)
    start_pg = tl.min(starts, axis=0)
    total_pages = tl.cdiv(extent, TPB)
    rem_pages = total_pages - start_pg
    if rem_pages <= 0:
        return
    total_pairs = tl.cdiv(rem_pages, 2)
    p0 = (split * total_pairs) // num_splits
    p1 = ((split + 1) * total_pairs) // num_splits
    if p0 >= p1:
        return

    d = tl.arange(0, D)
    qt = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    tok = tl.arange(0, TPB)
    for pair_idx in range(p0, p1):
        pg0 = start_pg + pair_idx * 2
        pg1 = pg0 + 1
        off0 = tl.load(offsets + b * offsets_stride + pg0)
        ok0 = off0 >= 0
        slot0 = tl.where(ok0, off0 // slot_scale, 0).to(tl.int64)
        n0 = pg0 * TPB
        k0 = tl.load(
            cache + slot0 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
            mask=ok0 & ((n0 + tok)[:, None] < extent),
            other=0.0,
        )
        has_pg1 = pg1 < total_pages
        off1 = tl.load(offsets + b * offsets_stride + pg1, mask=has_pg1, other=-1)
        ok1 = has_pg1 & (off1 >= 0)
        slot1 = tl.where(ok1, off1 // slot_scale, 0).to(tl.int64)
        n1 = pg1 * TPB
        k1 = tl.load(
            cache + slot1 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
            mask=ok1 & ((n1 + tok)[:, None] < extent),
            other=0.0,
        )
        s0 = tl.dot(qt, tl.trans(k0))
        s1 = tl.dot(qt, tl.trans(k1))
        if OUT_FP16:
            s0 = s0.to(tl.float16)
            s1 = s1.to(tl.float16)
        cols0 = n0 + tok
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + cols0[None, :],
            s0,
            mask=row_ok[:, None] & (cols0[None, :] < lens[:, None]),
            eviction_policy="evict_first",
        )
        if has_pg1:
            cols1 = n1 + tok
            tl.store(
                logits + rows[:, None].to(tl.int64) * logits_stride + cols1[None, :],
                s1,
                mask=row_ok[:, None] & (cols1[None, :] < lens[:, None]),
                eviction_policy="evict_first",
            )


def supports_prefix_index_scores(
    q: torch.Tensor,
    cache: torch.Tensor,
    tile_row0: torch.Tensor,
    logits: torch.Tensor,
    block_m: int,
    k_offsets: torch.Tensor | None = None,
) -> bool:
    """Whether SM107 prefix-grouped BF16 index_scores applies to this call."""
    return (
        _SM107_BF16_INDEX_V2
        and _SM107_BF16_INDEX_PREFIX
        and is_sm107(q.device)
        and cache.shape[1] == 32
        and block_m <= 16
        and tile_row0.numel() >= 16
        and 64 <= q.shape[0] <= _PREFIX_MAX_ROWS
        and logits.shape[1] >= 16384
        and (k_offsets is None or k_offsets.shape[1] >= 1)
    )


def build_prefix_plan(
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tpb: int = 32,
) -> tuple[tuple[torch.Tensor, ...], int, int, int]:
    """Compute reusable per-step prefix grouping metadata into the device workspace."""
    row_req = row_req.contiguous()
    row_len = row_len.contiguous()
    num_rows = int(row_req.shape[0])
    p_bm = 128 if num_rows >= 128 else _PREFIX_BM
    padded_rows = triton.next_power_of_2(max(64, num_rows))
    max_groups = min(
        max(1, num_rows // _PREFIX_MIN_GROUP_ROWS),
        _PREFIX_MAX_ROWS // _PREFIX_MIN_GROUP_ROWS,
    )
    num_reqs = int(k_offsets.shape[0])
    n_pages = int(k_offsets.shape[1])
    scan_splits = 32 if n_pages >= 256 else 4
    sort_warps = 8 if padded_rows >= 2048 else 4
    ws = _get_prefix_ws(row_req.device)
    order, slot0_sorted, row_start_page, group_row0, group_nrows, group_common, num_groups = ws

    _sort_rows_prefix_kernel[(1,)](
        row_req,
        row_len,
        k_offsets,
        k_offsets.stride(0),
        num_reqs,
        n_pages,
        slot_scale,
        order,
        slot0_sorted,
        row_start_page,
        num_rows,
        TPB=tpb,
        MIN_PREFIX_PAGES=_PREFIX_MIN_PAGES,
        PADDED_ROWS=padded_rows,
        num_warps=sort_warps,
    )
    _build_boundary_groups_kernel[(1,)](
        slot0_sorted,
        group_row0,
        group_nrows,
        group_common,
        num_groups,
        num_rows,
        max_groups,
        BM=p_bm,
        MIN_GROUP_ROWS=_PREFIX_MIN_GROUP_ROWS,
        PADDED_ROWS=padded_rows,
        num_warps=sort_warps,
    )
    _scan_common_prefix_parallel_kernel[(max_groups, scan_splits)](
        order,
        row_req,
        row_len,
        k_offsets,
        k_offsets.stride(0),
        num_reqs,
        n_pages,
        num_rows,
        group_row0,
        group_nrows,
        group_common,
        num_groups,
        scan_splits,
        TPB=tpb,
        BM=p_bm,
        PG_CHUNK=32,
        num_warps=4,
    )
    _scatter_row_start_page_kernel[(max_groups,)](
        order,
        group_row0,
        group_nrows,
        group_common,
        num_groups,
        row_start_page,
        num_rows,
        BM=p_bm,
        MIN_PREFIX_PAGES=_PREFIX_MIN_PAGES,
        num_warps=2,
    )
    return ws, max_groups, num_rows, p_bm


def warm_prefix_index_scores(
    device: torch.device,
    tpb: int,
    d: int,
    out_fp16: bool,
    max_rows: int,
    block_m: int = 16,
) -> None:
    """Pre-allocate workspace and compile prefix-grouped Triton kernels before graph capture."""
    if not (_SM107_BF16_INDEX_V2 and _SM107_BF16_INDEX_PREFIX and is_sm107(device) and tpb == 32):
        return
    if max_rows < 64 or torch.cuda.is_current_stream_capturing():
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = triton.next_power_of_2(min(max_rows, _PREFIX_MAX_ROWS))
    key = (dev_idx, tpb, d, out_fp16, cap)
    if key in _PREFIX_WARMED:
        return
    ws = _get_prefix_ws(device)
    order, slot0_sorted, row_start_page, group_row0, group_nrows, group_common, num_groups = ws
    i32 = dict(dtype=torch.int32, device=device)
    req = torch.zeros(cap, **i32)
    rlen = torch.full((cap,), tpb, **i32)
    k_off = torch.zeros((1, 2), **i32)
    bms = (64, 128) if max_rows >= 128 else (64,)
    p = 64
    while p <= cap:
        sw = 8 if p >= 2048 else 4
        p_bm = 128 if p >= 128 else 64
        nr = min(p, max_rows)
        mg = max(1, nr // _PREFIX_MIN_GROUP_ROWS)
        _sort_rows_prefix_kernel[(1,)](
            req,
            rlen,
            k_off,
            k_off.stride(0),
            1,
            2,
            1,
            order,
            slot0_sorted,
            row_start_page,
            nr,
            TPB=tpb,
            MIN_PREFIX_PAGES=_PREFIX_MIN_PAGES,
            PADDED_ROWS=p,
            num_warps=sw,
        )
        _build_boundary_groups_kernel[(1,)](
            slot0_sorted,
            group_row0,
            group_nrows,
            group_common,
            num_groups,
            nr,
            mg,
            BM=p_bm,
            MIN_GROUP_ROWS=_PREFIX_MIN_GROUP_ROWS,
            PADDED_ROWS=p,
            num_warps=sw,
        )
        p *= 2
    q_w = torch.zeros((128, d), dtype=torch.bfloat16, device=device)
    c_w = torch.zeros((1, tpb, 1, d), dtype=torch.bfloat16, device=device)
    l_w = torch.zeros((128, tpb * 4), dtype=torch.float16 if out_fp16 else torch.float32, device=device)
    tr0 = torch.zeros((1,), **i32)
    trs = torch.ones((1,), **i32)
    for p_bm in bms:
        _scan_common_prefix_parallel_kernel[(1, 1)](
            order,
            req,
            rlen,
            k_off,
            k_off.stride(0),
            1,
            2,
            cap,
            group_row0,
            group_nrows,
            group_common,
            num_groups,
            1,
            TPB=tpb,
            BM=p_bm,
            PG_CHUNK=32,
            num_warps=4,
        )
        _scatter_row_start_page_kernel[(1,)](
            order,
            group_row0,
            group_nrows,
            group_common,
            num_groups,
            row_start_page,
            cap,
            BM=p_bm,
            MIN_PREFIX_PAGES=_PREFIX_MIN_PAGES,
            num_warps=2,
        )
        _p1_prefix_1d_4page[(1,)](
            q_w, q_w.stride(0), c_w, c_w.stride(0), c_w.stride(1),
            k_off, k_off.stride(0), order, req,
            group_row0, group_nrows, group_common, num_groups,
            l_w, l_w.stride(0), 1, 1,
            TPB=tpb, BM=p_bm, BN=128, D=d, OUT_FP16=out_fp16, num_warps=4, num_stages=3,
        )
    _p2_suffix_v2_2page[(1, 1)](
        q_w, q_w.stride(0), c_w, c_w.stride(0), c_w.stride(1),
        k_off, k_off.stride(0), req, rlen, tr0, trs, row_start_page,
        l_w, l_w.stride(0), 1, 1,
        TPB=tpb, BM=block_m, D=d, OUT_FP16=out_fp16, num_warps=4, num_stages=4,
    )
    torch.cuda.synchronize()
    _PREFIX_WARMED.add(key)


@triton.jit
def _index_scores_bf16_v1_cs_contig(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    d = tl.arange(0, D)
    qt = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :], mask=row_ok[:, None], other=0.0
    )
    total_tiles = tl.cdiv(extent, BN)
    kt0 = (split * total_tiles) // num_splits
    kt1 = ((split + 1) * total_tiles) // num_splits
    n_local = tl.arange(0, BN)
    for kt in range(kt0, kt1):
        n0 = kt * BN
        page_offset = tl.load(offsets + b * offsets_stride + n0 // TPB)
        slot = (page_offset // slot_scale).to(tl.int64)
        key_ptr = (
            cache
            + slot * cache_slot_stride
            + ((n0 % TPB) + n_local)[:, None] * cache_token_stride
            + d[None, :]
        )
        k = tl.load(
            key_ptr,
            mask=(n0 + n_local)[:, None] < extent,
            other=0.0,
            eviction_policy="evict_first",
        )
        s = tl.dot(qt, tl.trans(k))
        if OUT_FP16:
            s = s.to(tl.float16)
        cols = n0 + n_local
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
            s,
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
            eviction_policy="evict_first",
        )


@triton.jit
def _index_scores_bf16_v2_2page_cs(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
    EVICT_FIRST: tl.constexpr = True,
    KEEP_LOGITS_L2: tl.constexpr = False,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    d = tl.arange(0, D)
    qt = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :], mask=row_ok[:, None], other=0.0
    )
    total_pages = tl.cdiv(extent, TPB)
    total_pairs = tl.cdiv(total_pages, 2)
    p0 = (split * total_pairs) // num_splits
    p1 = ((split + 1) * total_pairs) // num_splits
    tok = tl.arange(0, TPB)
    for pair_idx in range(p0, p1):
        pg0 = pair_idx * 2
        pg1 = pg0 + 1
        off0 = tl.load(offsets + b * offsets_stride + pg0)
        slot0 = (off0 // slot_scale).to(tl.int64)
        n0 = pg0 * TPB
        if EVICT_FIRST:
            k0 = tl.load(
                cache + slot0 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
                mask=(n0 + tok)[:, None] < extent,
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            k0 = tl.load(
                cache + slot0 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
                mask=(n0 + tok)[:, None] < extent,
                other=0.0,
            )
        has_pg1 = pg1 < total_pages
        off1 = tl.load(offsets + b * offsets_stride + pg1, mask=has_pg1, other=0)
        slot1 = (off1 // slot_scale).to(tl.int64)
        n1 = pg1 * TPB
        if EVICT_FIRST:
            k1 = tl.load(
                cache + slot1 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
                mask=has_pg1 & ((n1 + tok)[:, None] < extent),
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            k1 = tl.load(
                cache + slot1 * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
                mask=has_pg1 & ((n1 + tok)[:, None] < extent),
                other=0.0,
            )
        s0 = tl.dot(qt, tl.trans(k0))
        s1 = tl.dot(qt, tl.trans(k1))
        if OUT_FP16:
            s0 = s0.to(tl.float16)
            s1 = s1.to(tl.float16)
        cols0 = n0 + tok
        if KEEP_LOGITS_L2:
            tl.store(
                logits + rows[:, None].to(tl.int64) * logits_stride + cols0[None, :],
                s0,
                mask=row_ok[:, None] & (cols0[None, :] < lens[:, None]),
            )
            if has_pg1:
                cols1 = n1 + tok
                tl.store(
                    logits + rows[:, None].to(tl.int64) * logits_stride + cols1[None, :],
                    s1,
                    mask=row_ok[:, None] & (cols1[None, :] < lens[:, None]),
                )
        else:
            tl.store(
                logits + rows[:, None].to(tl.int64) * logits_stride + cols0[None, :],
                s0,
                mask=row_ok[:, None] & (cols0[None, :] < lens[:, None]),
                eviction_policy="evict_first",
            )
            if has_pg1:
                cols1 = n1 + tok
                tl.store(
                    logits + rows[:, None].to(tl.int64) * logits_stride + cols1[None, :],
                    s1,
                    mask=row_ok[:, None] & (cols1[None, :] < lens[:, None]),
                    eviction_policy="evict_first",
                )


@triton.jit
def _index_scores_kernel(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    d = tl.arange(0, D)
    qt = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :], mask=row_ok[:, None], other=0.0
    )
    n_local = tl.arange(0, BN)
    for kt in range(split, tl.cdiv(extent, BN), num_splits):
        n0 = kt * BN
        page_offset = tl.load(offsets + b * offsets_stride + n0 // TPB)
        slot = (page_offset // slot_scale).to(tl.int64)
        key_ptr = (
            cache
            + slot * cache_slot_stride
            + ((n0 % TPB) + n_local)[:, None] * cache_token_stride
            + d[None, :]
        )
        k = tl.load(key_ptr, mask=(n0 + n_local)[:, None] < extent, other=0.0)
        s = tl.dot(qt, tl.trans(k))
        cols = n0 + n_local
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
            s,
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
        )


@triton.jit
def _index_scores_bf16_fast_1d_4page(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_tiles,
    grid_x,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    """1D persistent 4-page (BN=128) tiled BF16 index-scores kernel with unmasked interior loop."""
    pid = tl.program_id(0)
    t = pid % num_tiles
    split = pid // num_tiles
    num_splits = (grid_x - 1 - t) // num_tiles + 1
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    if nrows <= 0:
        return
    r_off = tl.arange(0, BM)
    row_ok = r_off < nrows
    rows = (row0 + r_off).to(tl.int64)
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    min_len = tl.min(tl.where(row_ok, lens, 0x7FFFFFFF), axis=0)
    extent = tl.max(lens, axis=0)
    if extent <= 0:
        return
    PAGES_PER_TILE: tl.constexpr = BN // TPB
    total_pages = tl.cdiv(extent, TPB)
    total_blocks = tl.cdiv(total_pages, PAGES_PER_TILE)
    b0 = (split * total_blocks) // num_splits
    b1 = ((split + 1) * total_blocks) // num_splits
    if b0 >= b1:
        return

    d = tl.arange(0, D)
    qt = tl.load(
        q + rows[:, None] * q_stride + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    c_off = tl.arange(0, BN)
    pg_rel = c_off // TPB
    tok = c_off % TPB
    full_tile = nrows == BM
    full_blocks = min_len // BN
    fast_end = tl.minimum(b1, full_blocks)
    for bi in range(b0, fast_end):
        pg0 = bi * PAGES_PER_TILE
        pg = pg0 + pg_rel
        offs = tl.load(offsets + b * offsets_stride + pg)
        slots = (offs // slot_scale).to(tl.int64)
        k = tl.load(
            cache
            + slots[:, None] * cache_slot_stride
            + tok[:, None] * cache_token_stride
            + d[None, :]
        )
        s = tl.dot(qt, tl.trans(k))
        if OUT_FP16:
            s = s.to(tl.float16)
        cols = pg0 * TPB + c_off
        if full_tile:
            tl.store(
                logits + rows[:, None] * logits_stride + cols[None, :],
                s,
                eviction_policy="evict_first",
            )
        else:
            tl.store(
                logits + rows[:, None] * logits_stride + cols[None, :],
                s,
                mask=row_ok[:, None],
                eviction_policy="evict_first",
            )
    tail_start = tl.maximum(b0, full_blocks)
    for bi in range(tail_start, b1):
        pg0 = bi * PAGES_PER_TILE
        pg = pg0 + pg_rel
        pg_ok = pg < total_pages
        offs = tl.load(offsets + b * offsets_stride + pg, mask=pg_ok, other=-1)
        slot_ok = pg_ok & (offs >= 0)
        slots = tl.where(slot_ok, offs // slot_scale, 0).to(tl.int64)
        cols = pg0 * TPB + c_off
        k = tl.load(
            cache
            + slots[:, None] * cache_slot_stride
            + tok[:, None] * cache_token_stride
            + d[None, :],
            mask=slot_ok[:, None] & (cols[:, None] < extent),
            other=0.0,
        )
        s = tl.dot(qt, tl.trans(k))
        if OUT_FP16:
            s = s.to(tl.float16)
        tl.store(
            logits + rows[:, None] * logits_stride + cols[None, :],
            s,
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
            eviction_policy="evict_first",
        )


@triton.jit
def _index_scores_bf16_v3_4page_cs(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    d = tl.arange(0, D)
    qt = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :], mask=row_ok[:, None], other=0.0
    )
    total_pages = tl.cdiv(extent, TPB)
    total_quads = tl.cdiv(total_pages, 4)
    q0 = (split * total_quads) // num_splits
    q1 = ((split + 1) * total_quads) // num_splits
    tok = tl.arange(0, TPB)
    for qi in range(q0, q1):
        pg0 = qi * 4
        for sub in tl.static_range(0, 4):
            pg = pg0 + sub
            has_pg = pg < total_pages
            off = tl.load(offsets + b * offsets_stride + pg, mask=has_pg, other=0)
            slot = (off // slot_scale).to(tl.int64)
            n0 = pg * TPB
            k = tl.load(
                cache + slot * cache_slot_stride + tok[:, None] * cache_token_stride + d[None, :],
                mask=has_pg & ((n0 + tok)[:, None] < extent),
                other=0.0,
            )
            s = tl.dot(qt, tl.trans(k))
            if OUT_FP16:
                s = s.to(tl.float16)
            if has_pg:
                cols = n0 + tok
                tl.store(
                    logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
                    s,
                    mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
                    eviction_policy="evict_first",
                )


class IndexScores(OpWrapper):
    """In place: `logits[r, n] = sum_d q[r, d] * key(row_req[r], n)[d]` in fp32 for every
    `n < row_len[r]`, where `key(b, n)` is request b's cached index key at position n
    (page `n // tpb` at slot `k_offsets[b, n // tpb] // slot_scale` of `cache`). Returns
    `logits`; columns at or past a row's length are left as they were.

    `q` `[N, D]` bf16, unit last-dim stride. `cache` `[slots, tpb, 1, D]` bf16 (see
    ``index_key_store``), every position below a row's length written. `row_req` and
    `row_len` int32 `[N]`. The row tiles (`tile_row0`, `tile_rows`, int32 `[T]`) partition
    the rows into runs of at most `block_m` consecutive rows of one request, each run in
    increasing length order, so its last row bounds the run's keys. `logits` fp32 `[N, ld]`
    with `ld` at least every row's length. `splits` programs share a row tile's keys.
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: one row per request",
            spec=dict(tpb=32, rows=(1, 1, 1), past=(5, 600, 2100), splits=4),
        ),
        Cell(
            why="short chunks from two requests",
            spec=dict(tpb=64, rows=(3, 3), past=(700, 1500), splits=8),
        ),
        Cell(
            why="prefill chunks after a prefix",
            spec=dict(tpb=128, rows=(300, 70), past=(0, 900), splits=2),
        ),
    )

    note = """
    The dot runs on the tensor cores over bf16 operands with fp32 accumulation;
    every product of two bf16 values is exact in fp32, so the result differs
    from an fp32 reference only in summation order. A key tile never crosses a
    page: `block_n` divides the page size.
    """

    def __call__(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        prefix_plan: tuple | None = None,
    ) -> torch.Tensor:
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return logits
        tpb = cache.shape[1]
        out_fp16 = logits.dtype == torch.float16
        if _SM107_BF16_INDEX_V2 and is_sm107(q.device) and tpb == 32:
            if supports_prefix_index_scores(q, cache, tile_row0, logits, block_m, k_offsets):
                row_req = row_req.contiguous()
                row_len = row_len.contiguous()
                if prefix_plan is None:
                    prefix_plan = build_prefix_plan(k_offsets, slot_scale, row_req, row_len, tpb)
                if len(prefix_plan) == 4:
                    ws, _, _, p_bm = prefix_plan
                else:
                    ws, _, _ = prefix_plan
                    p_bm = _PREFIX_BM
                order, _, row_start_page, group_row0, group_nrows, group_common, num_groups = ws
                sms = _dev_sms(q.device)
                grid_x = 2 * sms
                base_p2 = max(1, (2 * sms + num_tiles - 1) // num_tiles)
                sp2 = max(splits, base_p2)
                if num_tiles >= 256 and sp2 >= 4:
                    sp2 = max(1, sp2 // 2)
                _p1_prefix_1d_4page[(grid_x,)](
                    q,
                    q.stride(0),
                    cache,
                    cache.stride(0),
                    cache.stride(1),
                    k_offsets,
                    k_offsets.stride(0),
                    order,
                    row_req,
                    group_row0,
                    group_nrows,
                    group_common,
                    num_groups,
                    logits,
                    logits.stride(0),
                    slot_scale,
                    grid_x,
                    TPB=tpb,
                    BM=p_bm,
                    BN=128,
                    D=q.shape[1],
                    OUT_FP16=out_fp16,
                    num_warps=4,
                    num_stages=3,
                )
                _p2_suffix_v2_2page[(num_tiles, sp2)](
                    q,
                    q.stride(0),
                    cache,
                    cache.stride(0),
                    cache.stride(1),
                    k_offsets,
                    k_offsets.stride(0),
                    row_req,
                    row_len,
                    tile_row0,
                    tile_rows,
                    row_start_page,
                    logits,
                    logits.stride(0),
                    slot_scale,
                    sp2,
                    TPB=tpb,
                    BM=block_m,
                    D=q.shape[1],
                    OUT_FP16=out_fp16,
                    num_warps=4,
                    num_stages=4,
                )
                return logits
            if block_m >= 64 and logits.shape[1] >= 4096:
                sms = _dev_sms(q.device)
                wave_mult = 4 if num_tiles >= 64 else 2
                grid_x = max(wave_mult * sms, num_tiles)
                _index_scores_bf16_fast_1d_4page[(grid_x,)](
                    q,
                    q.stride(0),
                    cache,
                    cache.stride(0),
                    cache.stride(1),
                    k_offsets,
                    k_offsets.stride(0),
                    row_req,
                    row_len,
                    tile_row0,
                    tile_rows,
                    logits,
                    logits.stride(0),
                    slot_scale,
                    num_tiles,
                    grid_x,
                    TPB=tpb,
                    BM=block_m,
                    BN=128,
                    D=q.shape[1],
                    OUT_FP16=out_fp16,
                    num_warps=4,
                    num_stages=3,
                )
                return logits
            use_2pg = block_m <= 16 and logits.shape[1] >= 4096
            if use_2pg:
                _index_scores_bf16_v2_2page_cs[(num_tiles, splits)](
                    q,
                    q.stride(0),
                    cache,
                    cache.stride(0),
                    cache.stride(1),
                    k_offsets,
                    k_offsets.stride(0),
                    row_req,
                    row_len,
                    tile_row0,
                    tile_rows,
                    logits,
                    logits.stride(0),
                    slot_scale,
                    splits,
                    TPB=tpb,
                    BM=block_m,
                    D=q.shape[1],
                    OUT_FP16=out_fp16,
                    EVICT_FIRST=False,
                    num_warps=4,
                    num_stages=4,
                )
                return logits
        _index_scores_kernel[(num_tiles, splits)](
            q,
            q.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            k_offsets,
            k_offsets.stride(0),
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            logits.stride(0),
            slot_scale,
            splits,
            TPB=tpb,
            BN=min(tpb, 64),
            BM=block_m,
            D=q.shape[1],
            num_warps=4,
        )
        return logits

    def reference(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
    ) -> torch.Tensor:
        out = logits.clone()
        tpb = cache.shape[1]
        for r, (b, n) in enumerate(zip(row_req.tolist(), row_len.tolist())):
            pos = torch.arange(n, device=q.device)
            slots = k_offsets[b, pos // tpb].long() // slot_scale
            keys = cache[slots, pos % tpb, 0].float()
            out[r, :n] = keys @ q[r].float()
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
    ) -> None:
        tpb = cache.shape[1]
        assert (
            q.dim() == 2
            and q.stride(1) == 1
            and q.dtype == cache.dtype == torch.bfloat16
            and cache.dim() == 4
            and cache.shape[2] == 1
            and cache.shape[3] == q.shape[1]
            and cache.stride(3) == 1
            and tpb & (tpb - 1) == 0
            and tpb >= 16
            and logits.dtype in (torch.float16, torch.float32)
            and logits.stride(1) == 1
            and int(row_len.max()) <= logits.shape[1]
            and int(tile_rows.max()) <= block_m
            and block_m >= 16
            and splits >= 1
        ), "IndexScores received unsupported inputs"


index_scores = IndexScores()
