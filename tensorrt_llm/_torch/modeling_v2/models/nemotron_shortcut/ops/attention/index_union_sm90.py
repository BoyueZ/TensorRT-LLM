# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) token-sparse membership bitmaps and ascending tile unions.

Provides:
- ``mtp_union_smem_sm90``: O(1)-in-seqlen SMEM ascending union and compact uint8 row-membership
  masks for MTP decode-verify tiles (W <= 4 rows per request).
- ``index_union_sm90``: Exact ascending union and 32-bit per-row membership words for multi-row
  prefill tiles (BQ consecutive rows of one request).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _popc(x):
    return tl.inline_asm_elementwise(
        "popc.b32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _merge_pos_mask(p0, m0, p1, m1):
    same = p0 == p1
    return p1, tl.where(same, m0 | m1, m1)


@triton.jit
def _mtp_union_smem_kernel(
    indices,
    indices_stride,
    scratch,
    union,
    union_stride,
    union_mask,
    mask_stride,
    union_count,
    W: tl.constexpr,
    TOPK: tl.constexpr,
    CAP: tl.constexpr,
):
    """O(1)-in-seqlen SMEM ascending union + uint8 row mask for W <= 4 decode verify rows."""
    t = tl.program_id(0).to(tl.int64)
    row0 = t * W
    i = tl.arange(0, CAP)
    r = i // TOPK
    k = i - r * TOPK
    in_w = r < W
    idx = tl.load(
        indices + (row0 + tl.minimum(r, W - 1)) * indices_stride + k,
        mask=in_w,
        other=-1,
    )
    sentinel = 0x7FFFFFFF
    valid = in_w & (idx >= 0)
    key = tl.where(valid, (idx << 2) | r, sentinel)
    skey = tl.sort(key)
    svalid = skey != sentinel
    pos = tl.where(svalid, skey >> 2, -1)
    rbit = tl.where(svalid, 1 << (skey & 3), 0).to(tl.int32)
    _, rev_mask = tl.associative_scan((pos, rbit), axis=0, combine_fn=_merge_pos_mask, reverse=True)
    sc_base = scratch + t * CAP
    tl.store(sc_base + i, pos)
    tl.debug_barrier()
    prev_pos = tl.load(sc_base + i - 1, mask=i > 0, other=-2)
    is_first = svalid & (pos != prev_pos)
    out_idx = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
    tl.store(union + t * union_stride + out_idx, pos, mask=is_first)
    tl.store(union_mask + t * mask_stride + out_idx, rev_mask.to(tl.uint8), mask=is_first)
    tl.store(union_count + t, tl.sum(is_first.to(tl.int32), axis=0))


def mtp_union_smem_sm90(
    indices: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    w: int,
) -> torch.Tensor:
    """Compute O(1)-in-seqlen sorted union and uint8 membership masks for w <= 4 rows/request."""
    n_rows, topk = indices.shape
    num_tiles = n_rows // w
    if num_tiles == 0:
        return union_count
    cap = triton.next_power_of_2(w * topk)
    _mtp_union_smem_kernel[(num_tiles,)](
        indices,
        indices.stride(0),
        scratch,
        union,
        union.stride(0),
        union_mask,
        union_mask.stride(0),
        union_count,
        W=w,
        TOPK=topk,
        CAP=cap,
        num_warps=16,
    )
    return union_count


@triton.jit
def _index_bits_kernel(
    indices,
    indices_stride,
    row_len,
    tile_row0,
    tile_rows,
    bits,
    bits_stride,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Per-row bitmap builder for multi-row prefill tiles."""
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    nrows = tl.load(tile_rows + t)
    if j >= nrows:
        return
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    row_bits = bits + (row0 + j) * bits_stride
    e_local = tl.arange(0, BLOCK_E)
    for e0 in range(0, words, BLOCK_E):
        e = e0 + e_local
        tl.store(row_bits + e, tl.zeros([BLOCK_E], tl.int32), mask=e < words)
    tl.debug_barrier()
    for e0 in range(0, TOPK, BLOCK_E):
        e = e0 + e_local
        idx = tl.load(indices + (row0 + j) * indices_stride + e, mask=e < TOPK, other=-1)
        safe = tl.maximum(idx, 0)
        tl.atomic_or(row_bits + (safe >> 5), 1 << (safe & 31), mask=idx >= 0, sem="relaxed")


@triton.jit
def _index_union_kernel(
    indices,
    indices_stride,
    row_len,
    tile_row0,
    tile_rows,
    bits,
    bits_stride,
    scratch,
    scratch_stride,
    union,
    union_stride,
    union_mask,
    mask_stride,
    union_count,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EXPAND: tl.constexpr,
    BITS_DONE: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    e_local = tl.arange(0, BLOCK_E)
    entries = nrows * TOPK
    if not BITS_DONE:
        cleared = nrows * words
        for e0 in range(0, cleared, BLOCK_E):
            e = e0 + e_local
            r = e // words
            tl.store(
                bits + (row0 + r) * bits_stride + (e - r * words),
                tl.zeros([BLOCK_E], tl.int32),
                mask=e < cleared,
            )
        tl.debug_barrier()
        for e0 in range(0, entries, BLOCK_E):
            e = e0 + e_local
            r = e // TOPK
            idx = tl.load(
                indices + (row0 + r) * indices_stride + (e - r * TOPK), mask=e < entries, other=-1
            )
            safe = tl.maximum(idx, 0)
            tl.atomic_or(
                bits + (row0 + r) * bits_stride + (safe >> 5),
                1 << (safe & 31),
                mask=idx >= 0,
                sem="relaxed",
            )
        tl.debug_barrier()
    out = union + t * union_stride
    um_out = union_mask + t * mask_stride
    w_local = tl.arange(0, BLOCK_W)
    carry = 0
    if EXPAND:
        bit = tl.arange(0, 32)
        below_mask = (1 << bit) - 1
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            mask_bits = tl.zeros([BLOCK_W, 32], dtype=tl.int32)
            for r in range(nrows):
                br = tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
                u |= br
                if HAS_MASK:
                    mask_bits |= ((br[:, None] >> bit[None, :]) & 1) << r
            count = _popc(u)
            first = tl.cumsum(count, 0) - count + carry
            chosen = ((u[:, None] >> bit[None, :]) & 1) != 0
            rank = _popc(u[:, None] & below_mask[None, :])
            dst = first[:, None] + rank
            tl.store(
                out + dst,
                w[:, None] * 32 + bit[None, :],
                mask=chosen & w_ok[:, None],
            )
            if HAS_MASK:
                tl.store(
                    um_out + dst,
                    mask_bits.to(um_out.dtype.element_ty),
                    mask=chosen & w_ok[:, None],
                )
            carry += tl.sum(count, 0)
    else:
        union_words = scratch + t * scratch_stride
        prefix = union_words + words
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            for r in range(nrows):
                u |= tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
            count = _popc(u)
            tl.store(union_words + w, u, mask=w_ok)
            tl.store(prefix + w, tl.cumsum(count, 0) - count + carry, mask=w_ok)
            carry += tl.sum(count, 0)
        if HAS_MASK:
            for e0 in range(0, carry, BLOCK_E):
                e = e0 + e_local
                tl.store(um_out + e, tl.zeros([BLOCK_E], tl.int32), mask=e < carry)
        tl.debug_barrier()
        for e0 in range(0, entries, BLOCK_E):
            e = e0 + e_local
            r = e // TOPK
            idx = tl.load(
                indices + (row0 + r) * indices_stride + (e - r * TOPK), mask=e < entries, other=-1
            )
            ok = idx >= 0
            safe = tl.maximum(idx, 0)
            word = tl.load(union_words + (safe >> 5), mask=ok, other=0, cache_modifier=".cg")
            before = tl.load(prefix + (safe >> 5), mask=ok, other=0, cache_modifier=".cg")
            rank = before + _popc(word & ((1 << (safe & 31)) - 1))
            tl.store(out + rank, idx, mask=ok)
            if HAS_MASK:
                tl.atomic_or(um_out + rank, 1 << r, mask=ok, sem="relaxed")
    tl.store(union_count + t, carry)


def index_union_sm90(
    indices: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    bits: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_count: torch.Tensor,
    *,
    union_mask: torch.Tensor | None = None,
    expand: bool = False,
    row_programs: int = 0,
) -> torch.Tensor:
    """Build per-row membership words, ascending tile unions, and optional compact masks on SM90."""
    num_tiles = tile_row0.numel()
    if num_tiles == 0:
        return union_count
    topk = indices.shape[1]
    if row_programs:
        _index_bits_kernel[(num_tiles, row_programs)](
            indices,
            indices.stride(0),
            row_len,
            tile_row0,
            tile_rows,
            bits,
            bits.stride(0),
            TOPK=topk,
            BLOCK_E=256,
            num_warps=4,
        )
    has_mask = union_mask is not None
    um_ptr = union if union_mask is None else union_mask
    um_stride = 0 if union_mask is None else union_mask.stride(0)
    _index_union_kernel[(num_tiles,)](
        indices,
        indices.stride(0),
        row_len,
        tile_row0,
        tile_rows,
        bits,
        bits.stride(0),
        scratch,
        scratch.stride(0),
        union,
        union.stride(0),
        um_ptr,
        um_stride,
        union_count,
        TOPK=topk,
        BLOCK_E=256,
        BLOCK_W=64 if expand else 256,
        EXPAND=expand,
        BITS_DONE=bool(row_programs),
        HAS_MASK=has_mask,
        num_warps=4,
    )
    return union_count
