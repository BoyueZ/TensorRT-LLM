# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) BF16 tile-union sparse GQA and dense causal paged attention.

Groups BQ consecutive query rows of one request into a single Tensor-Core MMA tile
(M_PAD = next_pow2(BQ * GROUP) <= 64 to keep the FP32 [M_PAD, 256] accumulator inside
Hopper's 256 KB register file with zero register spill), reading each key in the tile's
deduplicated union once from HND BF16 KV pages.

Supports three exact modes:
1. Causal fast-path (``causal=True``): attends directly to ``[0, row_len[r])`` without running
   indexer scoring, top-k, or union construction whenever ``max_kv_len <= topk``.
2. Multi-row prefill union (``compact_mask=False``): uses 32-bit per-row membership words
   ``bits[row, pos >> 5]`` from ``index_union_sm90``.
3. MTP decode-verify union (``compact_mask=True``): uses O(1)-in-seqlen ``uint8`` row bitmasks
   from ``mtp_union_smem_sm90`` for W <= 4 verify rows per request (CUDA-graph safe).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2_E = tl.constexpr(1.4426950408889634)


def sm90_union_bq(group_size: int, head_dim: int = 128) -> int:
    """Choose BQ so M_PAD = BQ * group_size <= 64 (native Hopper WGMMA m64n*k16 tile)."""
    del head_dim
    if group_size <= 0:
        return 1
    return max(1, 64 // group_size)


@triton.jit(do_not_specialize=["softmax_scale", "num_splits", "m_pad"])
def _union_sparse_attention_bf16_sm90_kernel(
    q,
    q_stride_r,
    q_stride_h,
    k_cache,
    k_stride_p,
    k_stride_h,
    k_stride_t,
    v_cache,
    v_stride_p,
    v_stride_h,
    v_stride_t,
    block_table,
    bt_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    union,
    union_stride,
    union_count,
    bits,
    bits_stride,
    out,
    out_stride_r,
    out_stride_h,
    aq_ptr,
    sa_ptr,
    aq_stride_r,
    m_pad,
    partial_out,
    po_stride_t,
    po_stride_h,
    po_stride_s,
    po_stride_m,
    partial_lse,
    pl_stride_t,
    pl_stride_h,
    pl_stride_s,
    softmax_scale,
    num_splits,
    TPB: tl.constexpr,
    LOG2_TPB: tl.constexpr,
    GROUP: tl.constexpr,
    BQ: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT: tl.constexpr,
    CAUSAL: tl.constexpr,
    COMPACT_MASK: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2).to(tl.int64)

    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    req = tl.load(row_req + row0).to(tl.int64)

    m = tl.arange(0, M_PAD)
    local = m // GROUP
    head_in_g = m - local * GROUP
    row_ok = (local < nrows) & (m < BQ * GROUP)
    rows = row0 + tl.minimum(local, nrows - 1)
    q_heads = kv_head * GROUP + tl.minimum(head_in_g, GROUP - 1)

    d = tl.arange(0, HEAD_DIM)
    q_tile = tl.load(
        q + rows[:, None] * q_stride_r + q_heads[:, None] * q_stride_h + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    if CAUSAL:
        count = tl.load(row_len + row0 + nrows - 1)
        lens = tl.load(row_len + rows, mask=row_ok, other=0)
    else:
        count = tl.load(union_count + t)
        lens = tl.zeros([M_PAD], dtype=tl.int32)

    if SPLIT:
        total_blocks = tl.cdiv(count, BLOCK_N)
        blocks_per_split = tl.cdiv(total_blocks, num_splits)
        lo = split * blocks_per_split * BLOCK_N
        hi = tl.minimum(lo + blocks_per_split * BLOCK_N, count)
    else:
        lo = 0
        hi = count

    score_scale = softmax_scale * _LOG2_E
    running_max = tl.full([M_PAD], -float("inf"), tl.float32)
    running_sum = tl.zeros([M_PAD], tl.float32)
    acc = tl.zeros([M_PAD, HEAD_DIM], tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    bt_row = block_table + req * bt_stride
    k_head_base = k_cache + kv_head * k_stride_h
    v_head_base = v_cache + kv_head * v_stride_h

    for c0 in range(lo, hi, BLOCK_N):
        cols = c0 + n_offs
        col_ok = cols < hi
        if CAUSAL:
            pos = cols
            valid_pos = col_ok
        else:
            pos = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            valid_pos = col_ok & (pos >= 0)

        safe_pos = tl.where(valid_pos, pos, 0)
        if LOG2_TPB >= 0:
            page = tl.load(bt_row + (safe_pos >> LOG2_TPB), mask=valid_pos, other=0).to(tl.int64)
            slot = (safe_pos & (TPB - 1)).to(tl.int64)
        else:
            page = tl.load(bt_row + (safe_pos // TPB), mask=valid_pos, other=0).to(tl.int64)
            slot = (safe_pos % TPB).to(tl.int64)

        k_tile = tl.load(
            k_head_base + page[:, None] * k_stride_p + slot[:, None] * k_stride_t + d[None, :],
            mask=valid_pos[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        v_tile = tl.load(
            v_head_base + page[:, None] * v_stride_p + slot[:, None] * v_stride_t + d[None, :],
            mask=valid_pos[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(k_tile)) * score_scale

        if CAUSAL:
            keep = valid_pos[None, :] & (pos[None, :] < lens[:, None])
        elif COMPACT_MASK:
            um = tl.load(bits + t * bits_stride + cols, mask=valid_pos, other=0).to(tl.int32)
            keep = valid_pos[None, :] & (((um[None, :] >> local[:, None]) & 1) != 0)
        else:
            word_idx = (safe_pos >> 5).to(tl.int64)
            bit_pos = safe_pos & 31
            w = tl.load(
                bits + rows[:, None] * bits_stride + word_idx[None, :],
                mask=row_ok[:, None] & valid_pos[None, :],
                other=0,
            )
            keep = valid_pos[None, :] & (((w >> bit_pos[None, :]) & 1) != 0)

        scores = tl.where(keep, scores, -float("inf"))
        tile_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        has_max = new_max > -float("inf")
        alpha = tl.where(
            has_max & (running_max > -float("inf")),
            tl.math.exp2(running_max - new_max),
            0.0,
        )
        p = tl.where(keep, tl.math.exp2(scores - new_max[:, None]), 0.0)
        running_sum = running_sum * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.bfloat16), v_tile, acc * alpha[:, None])
        running_max = new_max

    has_val = running_sum > 0.0
    inv_sum = tl.where(has_val, 1.0 / running_sum, 0.0)
    norm_acc = acc * inv_sum[:, None]

    if SPLIT:
        lse = tl.where(has_val, running_max + tl.math.log2(running_sum), -float("inf"))
        po_base = partial_out + t * po_stride_t + kv_head * po_stride_h + split * po_stride_s
        pl_base = partial_lse + t * pl_stride_t + kv_head * pl_stride_h + split * pl_stride_s
        tl.store(po_base + m[:, None] * po_stride_m + d[None, :], norm_acc, mask=row_ok[:, None])
        tl.store(pl_base + m, lse, mask=row_ok)
    elif WRITE_FP8:
        val = norm_acc.to(tl.bfloat16).to(tl.float32)
        if HEAD_DIM == 128:
            amax = tl.maximum(tl.max(tl.abs(val), axis=1), 1e-12)
            sc = amax * (1.0 / 448.0)
            inv_sc = tl.div_rn(448.0, amax)
            q_fp8 = (val * inv_sc[:, None]).to(tl.float8e4nv)
            tl.store(
                aq_ptr + rows[:, None] * aq_stride_r + q_heads[:, None] * 128 + d[None, :],
                q_fp8,
                mask=row_ok[:, None],
            )
            tl.store(sa_ptr + q_heads.to(tl.int64) * m_pad + rows, sc, mask=row_ok)
        else:
            GROUPS_D: tl.constexpr = HEAD_DIM // 128
            val3 = tl.reshape(val, (M_PAD, GROUPS_D, 128))
            amax = tl.maximum(tl.max(tl.abs(val3), axis=2), 1e-12)
            sc = amax * (1.0 / 448.0)
            inv_sc = tl.div_rn(448.0, amax)
            q_fp8 = tl.reshape((val3 * inv_sc[:, :, None]).to(tl.float8e4nv), (M_PAD, HEAD_DIM))
            tl.store(
                aq_ptr + rows[:, None] * aq_stride_r + q_heads[:, None] * HEAD_DIM + d[None, :],
                q_fp8,
                mask=row_ok[:, None],
            )
            g_offs = tl.arange(0, GROUPS_D)
            tl.store(
                sa_ptr + (q_heads[:, None] * GROUPS_D + g_offs[None, :]).to(tl.int64) * m_pad + rows[:, None],
                sc,
                mask=row_ok[:, None],
            )
    else:
        tl.store(
            out + rows[:, None] * out_stride_r + q_heads[:, None] * out_stride_h + d[None, :],
            norm_acc.to(out.dtype.element_ty),
            mask=row_ok[:, None],
        )


@triton.jit(do_not_specialize=["num_splits", "m_pad"])
def _merge_splits_bf16_sm90_kernel(
    tile_row0,
    tile_rows,
    partial_out,
    po_stride_t,
    po_stride_h,
    po_stride_s,
    po_stride_m,
    partial_lse,
    pl_stride_t,
    pl_stride_h,
    pl_stride_s,
    out,
    out_stride_r,
    out_stride_h,
    aq_ptr,
    sa_ptr,
    aq_stride_r,
    m_pad,
    num_splits,
    GROUP: tl.constexpr,
    BQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    m = tl.program_id(2)

    nrows = tl.load(tile_rows + t)
    local = m // GROUP
    if local >= nrows or m >= BQ * GROUP:
        return
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    row = row0 + local
    q_head = kv_head * GROUP + (m - local * GROUP)

    pl_base = partial_lse + t * pl_stride_t + kv_head * pl_stride_h + m
    po_base = partial_out + t * po_stride_t + kv_head * po_stride_h + m * po_stride_m
    d = tl.arange(0, HEAD_DIM)

    max_lse = -float("inf")
    for s in range(0, num_splits):
        lse = tl.load(pl_base + s * pl_stride_s)
        max_lse = tl.maximum(max_lse, lse)

    acc = tl.zeros([HEAD_DIM], tl.float32)
    denom = 0.0
    if max_lse > -float("inf"):
        for s in range(0, num_splits):
            lse = tl.load(pl_base + s * pl_stride_s)
            w = tl.where(lse > -float("inf"), tl.math.exp2(lse - max_lse), 0.0)
            po = tl.load(po_base + s * po_stride_s + d)
            acc += w * po
            denom += w
    inv = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    merged = acc * inv
    if WRITE_FP8:
        val = merged.to(tl.bfloat16).to(tl.float32)
        if HEAD_DIM == 128:
            amax = tl.maximum(tl.max(tl.abs(val), axis=0), 1e-12)
            sc = amax * (1.0 / 448.0)
            inv_sc = tl.div_rn(448.0, amax)
            q_fp8 = (val * inv_sc).to(tl.float8e4nv)
            tl.store(aq_ptr + row * aq_stride_r + q_head * 128 + d, q_fp8)
            tl.store(sa_ptr + q_head * m_pad + row, sc)
        else:
            GROUPS_D: tl.constexpr = HEAD_DIM // 128
            val2 = tl.reshape(val, (GROUPS_D, 128))
            amax = tl.maximum(tl.max(tl.abs(val2), axis=1), 1e-12)
            sc = amax * (1.0 / 448.0)
            inv_sc = tl.div_rn(448.0, amax)
            q_fp8 = tl.reshape((val2 * inv_sc[:, None]).to(tl.float8e4nv), (HEAD_DIM,))
            tl.store(aq_ptr + row * aq_stride_r + q_head * HEAD_DIM + d, q_fp8)
            g_offs = tl.arange(0, GROUPS_D)
            tl.store(sa_ptr + (q_head * GROUPS_D + g_offs) * m_pad + row, sc)
    else:
        tl.store(out + row * out_stride_r + q_head * out_stride_h + d, merged.to(out.dtype.element_ty))



def union_sparse_attention_bf16_sm90(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    union: torch.Tensor | None,
    union_count: torch.Tensor | None,
    bits: torch.Tensor | None,
    out: torch.Tensor | None,
    tokens_per_block: int,
    softmax_scale: float,
    bq: int,
    *,
    splits: int = 1,
    causal: bool = False,
    compact_mask: bool = False,
    partial_out: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    out_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run SM90 BF16 tile-union sparse (or dense causal) paged GQA into ``out`` or inline FP8."""
    num_tiles = tile_row0.numel()
    write_fp8 = out_fp8 is not None
    if num_tiles == 0:
        return out_fp8 if write_fp8 else out
    _, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    m_active = bq * group
    m_pad = max(16, triton.next_power_of_2(m_active))
    if block_n is None:
        block_n = 128 if head_dim <= 128 else 64
    if num_warps is None:
        num_warps = 8 if m_pad >= 128 else 4
    if num_stages is None:
        num_stages = 1 if (causal or block_n >= 128) else 2
    log2_tpb = (
        (tokens_per_block.bit_length() - 1)
        if (tokens_per_block > 0 and (tokens_per_block & (tokens_per_block - 1)) == 0)
        else -1
    )

    if write_fp8:
        assert head_dim % 128 == 0
        aq, sa = out_fp8
        sa_m_pad = sa.stride(0)
        out_t = q
    else:
        assert out is not None
        aq = out
        sa = out
        sa_m_pad = 0
        out_t = out

    use_split = splits > 1
    if use_split:
        if partial_out is None or partial_out.shape[:4] != (
            num_tiles,
            num_kv_heads,
            splits,
            m_active,
        ):
            partial_out = torch.empty(
                (num_tiles, num_kv_heads, splits, m_active, head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            partial_lse = torch.empty(
                (num_tiles, num_kv_heads, splits, m_active),
                dtype=torch.float32,
                device=q.device,
            )
        po = partial_out
        pl = partial_lse
    else:
        po = out_t
        pl = out_t

    u_ptr = tile_row0 if union is None else union
    uc_ptr = tile_rows if union_count is None else union_count
    b_ptr = tile_row0 if bits is None else bits
    u_stride = 0 if union is None else union.stride(0)
    b_stride = 0 if bits is None else bits.stride(0)

    _union_sparse_attention_bf16_sm90_kernel[(num_tiles, num_kv_heads, splits)](
        q,
        q.stride(0),
        q.stride(1),
        k_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache,
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_table,
        block_table.stride(0),
        row_req,
        row_len,
        tile_row0,
        tile_rows,
        u_ptr,
        u_stride,
        uc_ptr,
        b_ptr,
        b_stride,
        out_t,
        out_t.stride(0),
        out_t.stride(1),
        aq,
        sa,
        aq.stride(0) if write_fp8 else 0,
        sa_m_pad,
        po,
        po.stride(0) if use_split else 0,
        po.stride(1) if use_split else 0,
        po.stride(2) if use_split else 0,
        po.stride(3) if use_split else 0,
        pl,
        pl.stride(0) if use_split else 0,
        pl.stride(1) if use_split else 0,
        pl.stride(2) if use_split else 0,
        softmax_scale,
        splits,
        TPB=tokens_per_block,
        LOG2_TPB=log2_tpb,
        GROUP=group,
        BQ=bq,
        M_PAD=m_pad,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SPLIT=use_split,
        CAUSAL=causal,
        COMPACT_MASK=compact_mask,
        WRITE_FP8=write_fp8,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if use_split:
        _merge_splits_bf16_sm90_kernel[(num_tiles, num_kv_heads, m_active)](
            tile_row0,
            tile_rows,
            po,
            po.stride(0),
            po.stride(1),
            po.stride(2),
            po.stride(3),
            pl,
            pl.stride(0),
            pl.stride(1),
            pl.stride(2),
            out_t,
            out_t.stride(0),
            out_t.stride(1),
            aq,
            sa,
            aq.stride(0) if write_fp8 else 0,
            sa_m_pad,
            splits,
            GROUP=group,
            BQ=bq,
            HEAD_DIM=head_dim,
            WRITE_FP8=write_fp8,
            num_warps=4,
        )
    return out_fp8 if write_fp8 else out
