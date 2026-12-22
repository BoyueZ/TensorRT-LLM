# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse GQA over an NVFP4 paged pool for tiles of rows that share their keys.

A row tile is up to `BQ` consecutive rows of one request: the verify rows of a generation
request, or a run of prefill rows. The tile reads each key of the union of its rows'
selections once (``index_union``) and every query head of every row in one MMA tile, so the
query rows share both the K/V gather and the NVFP4 decode; a row's membership word masks the
keys it did not select. In causal mode the keys are every position below the tile's last row
length and each row attends to its own causal prefix, with no selection at all: the dense
attention of rows whose context fits the selection budget.

The K/V decode and the MMA operand precision are those of the catalog's NVFP4 sparse GQA
(`qsa_paged_sparse_gqa_nvfp4`): e2m1 times its e4m3 block scale is exact in f16, q is converted
to f16, P is rounded to f16 before P.V, and the second-level scales act on the scores and the
normalized output. Keys are reduced in ascending position order, in `BLOCK_N` chunks; split-K
programs cover contiguous chunk ranges, merged with the catalog's arithmetic by a kernel that takes
the split count at run time.

For context steps the K/V of the step's requests can first be decoded once into an f16 buffer
(``decode_kv_nvfp4``), each token's even elements then its odd ones, so every tile loads its
MMA operands directly. The values and the dot shapes are the same, so the result is bitwise the
same as decoding in the tile loop.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from .. import act_quant
from .qsa_paged_sparse_gqa_nvfp4 import (
    _dequantize_tokens,
    _e4m3_u8_to_f16,
    _load_halves,
    _nvfp4_halves_exact,
    _nvfp4_merge_mh4_kernel,
)
from .sparse_gqa_merge_nvfp4 import sparse_gqa_merge_cute, supports_cute_merge

_SM107_UNION_CUTE_MERGE = os.environ.get("TLLM_SHORTCUT_SM107_SGQA_CUTE_MERGE", "0") == "1"

#: Largest split-K count the merge takes.
MAX_SPLITS = 64

#: Query rows (rows times query heads per KV head) of the tallest tile the kernel takes: one
#: 128-row tensor-core tile, whose fp32 scores and output accumulators fit tensor memory and whose
#: f16 operands at 128-key steps fit a CTA's shared memory for the family's head dimension. A
#: taller tile overflows tensor memory, and a taller one still shared memory as well.
TILE_QUERY_ROWS = 128


def rows_per_tile(heads_per_kv: int) -> int:
    """The most rows of one request a tile takes when each row brings `heads_per_kv` query
    heads (a rank's share under tensor parallelism, every head under attention DP): a power of
    two, with at most ``TILE_QUERY_ROWS`` query rows unless one row alone has more heads."""
    return 1 << max(0, (TILE_QUERY_ROWS // max(1, heads_per_kv)).bit_length() - 1)


_LOG2_E = tl.constexpr(1.4426950408889634)


@triton.jit(do_not_specialize=["requests", "lengths", "bases"])
def _decode_kv_kernel(
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    block_table,
    requests,
    lengths,
    bases,
    k_out,
    v_out,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NATURAL: tl.constexpr,
):
    page = tl.program_id(0)
    i = tl.program_id(1)
    kv_head = tl.program_id(2)
    num_kv_heads = tl.num_programs(2)
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16
    length = tl.load(lengths + i)
    if page * TOKENS_PER_BLOCK >= length:
        return
    request = tl.load(requests + i).to(tl.int64)
    base = tl.load(bases + i).to(tl.int64)
    within = tl.arange(0, TOKENS_PER_BLOCK)
    valid = page * TOKENS_PER_BLOCK + within < length
    slot = tl.load(block_table + request * block_table_stride + page).to(tl.int64)
    pages = tl.zeros([TOKENS_PER_BLOCK], tl.int64) + slot
    k_even, k_odd = _load_halves(
        k_cache,
        k_scale_cache + pages * ks_stride_page + kv_head * ks_stride_head + within * GROUPS,
        pages,
        kv_head,
        within,
        valid,
        k_stride_page,
        k_stride_head,
        k_stride_token,
        1,
        TOKENS_PER_BLOCK,
        HEAD_DIM,
    )
    v_even, v_odd = _load_halves(
        v_cache,
        v_scale_cache
        + pages * vs_stride_page
        + kv_head * vs_stride_head
        + (within // 4) * (4 * GROUPS)
        + within % 4,
        pages,
        kv_head,
        within,
        valid,
        v_stride_page,
        v_stride_head,
        v_stride_token,
        4,
        TOKENS_PER_BLOCK,
        HEAD_DIM,
    )
    rows = (base + page * TOKENS_PER_BLOCK + within) * num_kv_heads + kv_head
    if NATURAL:
        col = tl.arange(0, HEAD_DIM)
        dst = rows[:, None] * HEAD_DIM + col[None, :]
        k = tl.reshape(tl.join(k_even, k_odd), [TOKENS_PER_BLOCK, HEAD_DIM])
        v = tl.reshape(tl.join(v_even, v_odd), [TOKENS_PER_BLOCK, HEAD_DIM])
        tl.store(k_out + dst, k, mask=valid[:, None])
        tl.store(v_out + dst, v, mask=valid[:, None])
    else:
        half = tl.arange(0, HALF)
        dst = rows[:, None] * HEAD_DIM + half[None, :]
        tl.store(k_out + dst, k_even, mask=valid[:, None])
        tl.store(k_out + dst + HALF, k_odd, mask=valid[:, None])
        tl.store(v_out + dst, v_even, mask=valid[:, None])
        tl.store(v_out + dst + HALF, v_odd, mask=valid[:, None])


# Integer arguments that change from call to call, and the int32 step tables that a pass slices
# at any row (their alignment changes), are not specialized: every distinct specialization is
# one more JIT compile in the middle of serving.
@triton.jit(
    do_not_specialize=[
        "tile_row0",
        "tile_rows",
        "tile_request",
        "tile_kv_base",
        "row_len",
        "union",
        "union_count",
        "bits",
        "num_rows",
        "num_splits",
        "union_stride",
        "bits_stride",
    ]
)
def _union_sparse_attention_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    tile_row0,
    tile_rows,
    tile_request,
    tile_kv_base,
    row_len,
    union,
    union_count,
    bits,
    partial_output,
    partial_lse,
    output,
    softmax_scale,
    num_rows,
    num_splits,
    num_kv_heads,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride,
    union_stride,
    bits_stride,
    output_stride_row,
    output_stride_head,
    GROUP: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    BQ: tl.constexpr,
    M_PAD: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    DENSE_KV: tl.constexpr,
    COMPACT_MASK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    M: tl.constexpr = M_PAD
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16

    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    request = tl.load(tile_request + t).to(tl.int64)
    m = tl.arange(0, M)
    local = m // GROUP
    row_ok = (m < BQ * GROUP) & (local < nrows)
    rows = row0 + local
    heads = kv_head * GROUP + m % GROUP
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    # The global scales scale the scores and the normalized output, not each element.
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    half = tl.arange(0, HALF)
    q_ptr = q + rows[:, None] * q_stride_row + heads[:, None] * q_stride_head + 2 * half[None, :]
    q_even = tl.load(q_ptr, mask=row_ok[:, None], other=0.0).to(tl.float16)
    q_odd = tl.load(q_ptr + 1, mask=row_ok[:, None], other=0.0).to(tl.float16)
    if DENSE_KV:
        kv_base = tl.load(tile_kv_base + t).to(tl.int64)

    if CAUSAL:
        count = tl.load(row_len + row0 + nrows - 1)
    else:
        count = tl.load(union_count + t)
    chunks = tl.cdiv(count, BLOCK_N)
    per_split = tl.cdiv(chunks, num_splits) * BLOCK_N
    lo = split * per_split
    hi = tl.minimum(count, lo + per_split)

    running_max = tl.full([M], -float("inf"), tl.float32)
    running_sum = tl.zeros([M], tl.float32)
    acc_even = tl.zeros([M, HALF], tl.float32)
    acc_odd = tl.zeros([M, HALF], tl.float32)
    offsets = tl.arange(0, BLOCK_N)
    for c0 in range(lo, hi, BLOCK_N):
        cols = c0 + offsets
        col_ok = cols < hi
        if CAUSAL:
            tokens = cols
            member = tokens[None, :] < lens[:, None]
        elif COMPACT_MASK:
            tokens = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            masks = tl.load(bits + t * bits_stride + cols, mask=col_ok, other=0).to(tl.int32)
            member = row_ok[:, None] & (((masks[None, :] >> local[:, None]) & 1) != 0)
        else:
            tokens = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            words = tl.load(
                bits + rows[:, None] * bits_stride + (tokens >> 5)[None, :],
                mask=row_ok[:, None] & col_ok[None, :],
                other=0,
            )
            member = ((words >> (tokens & 31)[None, :]) & 1) != 0
        if DENSE_KV:
            valid = col_ok
            kv_rows = (kv_base + tokens) * num_kv_heads + kv_head
            k_ptr = k_cache + kv_rows[:, None] * HEAD_DIM + half[None, :]
            k_even = tl.load(k_ptr, mask=valid[:, None], other=0.0)
            k_odd = tl.load(k_ptr + HALF, mask=valid[:, None], other=0.0)
        else:
            pages = tl.load(
                block_table + request * block_table_stride + tokens // TOKENS_PER_BLOCK,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            valid = col_ok & (pages >= 0)
            pages = tl.maximum(pages, 0)
            within = tokens % TOKENS_PER_BLOCK
            k_even, k_odd = _load_halves(
                k_cache,
                k_scale_cache + pages * ks_stride_page + kv_head * ks_stride_head + within * GROUPS,
                pages,
                kv_head,
                within,
                valid,
                k_stride_page,
                k_stride_head,
                k_stride_token,
                1,
                BLOCK_N,
                HEAD_DIM,
            )
        scores = tl.dot(q_even, tl.trans(k_even))
        scores = tl.dot(q_odd, tl.trans(k_odd), scores)
        keep = member & valid[None, :]
        scores = tl.where(keep, scores * score_scale, -float("inf"))
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        # A row with no key yet keeps a zero state instead of exp2(-inf - -inf).
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.math.exp2(running_max - safe_max)
        probabilities = tl.where(keep, tl.math.exp2(scores - safe_max[:, None]), 0.0)
        if DENSE_KV:
            v_ptr = v_cache + kv_rows[:, None] * HEAD_DIM + half[None, :]
            v_even = tl.load(v_ptr, mask=valid[:, None], other=0.0)
            v_odd = tl.load(v_ptr + HALF, mask=valid[:, None], other=0.0)
        else:
            v_even, v_odd = _load_halves(
                v_cache,
                v_scale_cache
                + pages * vs_stride_page
                + kv_head * vs_stride_head
                + (within // 4) * (4 * GROUPS)
                + within % 4,
                pages,
                kv_head,
                within,
                valid,
                v_stride_page,
                v_stride_head,
                v_stride_token,
                4,
                BLOCK_N,
                HEAD_DIM,
            )
        weights = probabilities.to(tl.float16)
        acc_even = tl.dot(weights, v_even, acc_even * correction[:, None])
        acc_odd = tl.dot(weights, v_odd, acc_odd * correction[:, None])
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        running_max = next_max

    has_values = running_sum > 0
    denominator = tl.maximum(running_sum[:, None], 1.0e-20)
    even = tl.where(has_values[:, None], acc_even / denominator, 0.0) * v_global
    odd = tl.where(has_values[:, None], acc_odd / denominator, 0.0) * v_global
    if num_splits == 1:
        out_ptr = (
            output
            + rows[:, None] * output_stride_row
            + heads[:, None] * output_stride_head
            + 2 * half[None, :]
        )
        tl.store(out_ptr, even, mask=row_ok[:, None])
        tl.store(out_ptr + 1, odd, mask=row_ok[:, None])
    else:
        slot = (split * num_rows + rows) * NUM_QUERY_HEADS + heads
        part_ptr = partial_output + slot[:, None] * HEAD_DIM + 2 * half[None, :]
        tl.store(part_ptr, even, mask=row_ok[:, None])
        tl.store(part_ptr + 1, odd, mask=row_ok[:, None])
        lse = tl.where(
            has_values,
            running_max + tl.math.log2(tl.maximum(running_sum, 1.0e-20)),
            -float("inf"),
        )
        tl.store(partial_lse + slot, lse, mask=row_ok)


@triton.jit(
    do_not_specialize=[
        "tile_row0",
        "tile_rows",
        "tile_request",
        "row_len",
        "union",
        "union_count",
        "bits",
        "num_rows",
        "num_splits",
        "union_stride",
        "bits_stride",
    ]
)
def _union_sparse_attention_v3_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    tile_row0,
    tile_rows,
    tile_request,
    row_len,
    union,
    union_count,
    bits,
    partial_output,
    partial_lse,
    output,
    fp8_out,
    fp8_scale,
    softmax_scale,
    num_rows,
    num_splits,
    num_kv_heads,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride,
    union_stride,
    bits_stride,
    output_stride_row,
    output_stride_head,
    GROUP: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    BQ: tl.constexpr,
    M_PAD: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    COMPACT_MASK: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """SM107 V3 HALF64 quarter-split paged NVFP4 union sparse GQA (+ inline FP8 + PDL)."""
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    t = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    M: tl.constexpr = M_PAD
    QTR: tl.constexpr = HEAD_DIM // 4
    GROUPS: tl.constexpr = HEAD_DIM // 16
    HGROUPS: tl.constexpr = GROUPS // 2

    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    request = tl.load(tile_request + t).to(tl.int64)
    m = tl.arange(0, M)
    local = m // GROUP
    row_ok = (m < BQ * GROUP) & (local < nrows)
    rows = row0 + local
    heads = kv_head * GROUP + m % GROUP
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    qtr = tl.arange(0, QTR)
    hg = tl.arange(0, HGROUPS)
    q_base = q + rows[:, None] * q_stride_row + heads[:, None] * q_stride_head
    q0e = tl.load(q_base + 2 * qtr[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
    q0o = tl.load(q_base + 2 * qtr[None, :] + 1, mask=row_ok[:, None], other=0.0).to(tl.float16)
    q1e = tl.load(q_base + 2 * (QTR + qtr[None, :]), mask=row_ok[:, None], other=0.0).to(tl.float16)
    q1o = tl.load(q_base + 2 * (QTR + qtr[None, :]) + 1, mask=row_ok[:, None], other=0.0).to(tl.float16)

    if CAUSAL:
        count = tl.load(row_len + row0 + nrows - 1)
    else:
        count = tl.load(union_count + t)
    chunks = tl.cdiv(count, BLOCK_N)
    per_split = tl.cdiv(chunks, num_splits) * BLOCK_N
    lo = split * per_split
    hi = tl.minimum(count, lo + per_split)

    running_max = tl.full([M], -float("inf"), tl.float32)
    running_sum = tl.zeros([M], tl.float32)
    acc0e = tl.zeros([M, QTR], tl.float32)
    acc0o = tl.zeros([M, QTR], tl.float32)
    acc1e = tl.zeros([M, QTR], tl.float32)
    acc1o = tl.zeros([M, QTR], tl.float32)
    offsets = tl.arange(0, BLOCK_N)
    for c0 in tl.range(lo, hi, BLOCK_N, num_stages=LOOP_STAGES):
        cols = c0 + offsets
        col_ok = cols < hi
        if CAUSAL:
            tokens = cols
            member = tokens[None, :] < lens[:, None]
        elif COMPACT_MASK:
            tokens = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            masks = tl.load(bits + t * bits_stride + cols, mask=col_ok, other=0).to(tl.int32)
            member = row_ok[:, None] & (((masks[None, :] >> local[:, None]) & 1) != 0)
        else:
            tokens = tl.load(union + t * union_stride + cols, mask=col_ok, other=0)
            words = tl.load(
                bits + rows[:, None] * bits_stride + (tokens >> 5)[None, :],
                mask=row_ok[:, None] & col_ok[None, :],
                other=0,
            )
            member = ((words >> (tokens & 31)[None, :]) & 1) != 0
        pages = tl.load(
            block_table + request * block_table_stride + tokens // TOKENS_PER_BLOCK,
            mask=col_ok,
            other=0,
        ).to(tl.int64)
        valid = col_ok & (pages >= 0)
        pages = tl.maximum(pages, 0)
        t64 = (tokens % TOKENS_PER_BLOCK).to(tl.int64)
        kv_mask = valid[:, None]

        k_row_base = (
            k_cache
            + pages[:, None] * k_stride_page
            + kv_head * k_stride_head
            + t64[:, None] * k_stride_token
        )
        ks_row_base = (
            k_scale_cache
            + pages[:, None] * ks_stride_page
            + kv_head * ks_stride_head
            + t64[:, None] * GROUPS
        )
        k0_p = tl.load(k_row_base + qtr[None, :], mask=kv_mask, other=0, eviction_policy="evict_first")
        k0_su8 = tl.load(ks_row_base + hg[None, :], mask=kv_mask, other=0, eviction_policy="evict_first")
        k0_sf = tl.reshape(
            tl.broadcast_to(tl.reshape(_e4m3_u8_to_f16(k0_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]),
            [BLOCK_N, QTR],
        )
        k0e, k0o = _nvfp4_halves_exact(k0_p, k0_sf)
        scores = tl.dot(q0e, tl.trans(k0e))
        scores = tl.dot(q0o, tl.trans(k0o), scores)

        k1_p = tl.load(k_row_base + (QTR + qtr[None, :]), mask=kv_mask, other=0, eviction_policy="evict_first")
        k1_su8 = tl.load(ks_row_base + (HGROUPS + hg[None, :]), mask=kv_mask, other=0, eviction_policy="evict_first")
        k1_sf = tl.reshape(
            tl.broadcast_to(tl.reshape(_e4m3_u8_to_f16(k1_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]),
            [BLOCK_N, QTR],
        )
        k1e, k1o = _nvfp4_halves_exact(k1_p, k1_sf)
        scores = tl.dot(q1e, tl.trans(k1e), scores)
        scores = tl.dot(q1o, tl.trans(k1o), scores)

        keep = member & valid[None, :]
        scores = tl.where(keep, scores * score_scale, -float("inf"))
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.where(running_max > -float("inf"), tl.math.exp2(running_max - safe_max), 0.0)
        probabilities = tl.where(keep, tl.math.exp2(scores - safe_max[:, None]), 0.0)
        running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
        acc0e = acc0e * correction[:, None]
        acc0o = acc0o * correction[:, None]
        acc1e = acc1e * correction[:, None]
        acc1o = acc1o * correction[:, None]
        running_max = next_max
        p_f16 = probabilities.to(tl.float16)

        v_row_base = (
            v_cache
            + pages[:, None] * v_stride_page
            + kv_head * v_stride_head
            + t64[:, None] * v_stride_token
        )
        vs_row_base = (
            v_scale_cache
            + pages[:, None] * vs_stride_page
            + kv_head * vs_stride_head
            + ((t64 // 4) * (4 * GROUPS) + (t64 % 4))[:, None]
        )
        v0_p = tl.load(v_row_base + qtr[None, :], mask=kv_mask, other=0, eviction_policy="evict_first")
        v0_su8 = tl.load(vs_row_base + 4 * hg[None, :], mask=kv_mask, other=0, eviction_policy="evict_first")
        v0_sf = tl.reshape(
            tl.broadcast_to(tl.reshape(_e4m3_u8_to_f16(v0_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]),
            [BLOCK_N, QTR],
        )
        v0e, v0o = _nvfp4_halves_exact(v0_p, v0_sf)
        acc0e = tl.dot(p_f16, v0e, acc0e)
        acc0o = tl.dot(p_f16, v0o, acc0o)

        v1_p = tl.load(v_row_base + (QTR + qtr[None, :]), mask=kv_mask, other=0, eviction_policy="evict_first")
        v1_su8 = tl.load(vs_row_base + 4 * (HGROUPS + hg[None, :]), mask=kv_mask, other=0, eviction_policy="evict_first")
        v1_sf = tl.reshape(
            tl.broadcast_to(tl.reshape(_e4m3_u8_to_f16(v1_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]),
            [BLOCK_N, QTR],
        )
        v1e, v1o = _nvfp4_halves_exact(v1_p, v1_sf)
        acc1e = tl.dot(p_f16, v1e, acc1e)
        acc1o = tl.dot(p_f16, v1o, acc1o)

    has_values = running_sum > 0
    inv_denom = tl.where(has_values, v_global / tl.maximum(running_sum, 1.0e-20), 0.0)[:, None]
    e0 = acc0e * inv_denom
    o0 = acc0o * inv_denom
    e1 = acc1e * inv_denom
    o1 = acc1o * inv_denom
    if num_splits == 1:
        out_base = output + rows[:, None] * output_stride_row + heads[:, None] * output_stride_head
        tl.store(out_base + 2 * qtr[None, :], e0, mask=row_ok[:, None])
        tl.store(out_base + 2 * qtr[None, :] + 1, o0, mask=row_ok[:, None])
        tl.store(out_base + 2 * (QTR + qtr[None, :]), e1, mask=row_ok[:, None])
        tl.store(out_base + 2 * (QTR + qtr[None, :]) + 1, o1, mask=row_ok[:, None])
        if QUANT_FP8:
            inv_s = tl.math.div_rn(1.0, tl.load(fp8_scale))
            fp8_base = fp8_out + rows[:, None] * output_stride_row + heads[:, None] * output_stride_head
            tl.store(
                fp8_base + 2 * qtr[None, :],
                tl.clamp(e0.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True),
                mask=row_ok[:, None],
            )
            tl.store(
                fp8_base + 2 * qtr[None, :] + 1,
                tl.clamp(o0.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True),
                mask=row_ok[:, None],
            )
            tl.store(
                fp8_base + 2 * (QTR + qtr[None, :]),
                tl.clamp(e1.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True),
                mask=row_ok[:, None],
            )
            tl.store(
                fp8_base + 2 * (QTR + qtr[None, :]) + 1,
                tl.clamp(o1.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True),
                mask=row_ok[:, None],
            )
    else:
        slot = (split * num_rows + rows) * NUM_QUERY_HEADS + heads
        part_base = partial_output + slot[:, None] * HEAD_DIM
        tl.store(part_base + 2 * qtr[None, :], e0, mask=row_ok[:, None])
        tl.store(part_base + 2 * qtr[None, :] + 1, o0, mask=row_ok[:, None])
        tl.store(part_base + 2 * (QTR + qtr[None, :]), e1, mask=row_ok[:, None])
        tl.store(part_base + 2 * (QTR + qtr[None, :]) + 1, o1, mask=row_ok[:, None])
        lse = tl.where(
            has_values,
            running_max + tl.math.log2(tl.maximum(running_sum, 1.0e-20)),
            -float("inf"),
        )
        tl.store(partial_lse + slot, lse, mask=row_ok)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows", "num_splits"])
def _union_merge_kernel(
    partial_output,
    partial_lse,
    output,
    num_rows,
    num_splits,
    output_stride_row,
    output_stride_head,
    NUM_QUERY_HEADS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """The catalog split-K merge with the split count as a runtime value."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, MAX_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < num_splits
    lse = tl.load(
        partial_lse + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    max_lse = tl.max(lse, axis=0)
    has_values = max_lse > -float("inf")
    weights = tl.math.exp2(tl.where(split_mask & has_values, lse - max_lse, -float("inf")))
    denominator = tl.sum(weights, axis=0)
    partials = tl.load(
        partial_output
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partials * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(output + row * output_stride_row + head * output_stride_head + dim_offsets, merged)


class DecodeKvNvfp4(OpWrapper):
    """Decode the first `lengths[i]` K and V tokens of request `requests[i]` from the NVFP4 pool
    into f16 rows `bases[i] + p` of `(k, v)` `[rows, Hkv, D]`, each token's D/2 even elements
    then its D/2 odd ones, exactly (e2m1 times its e4m3 scale); the second-level scales are not
    applied. Returns `(k, v)`; with `natural`, the elements in their own order, in one
    `[2, rows, Hkv, D]` tensor of K then V that is returned instead."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one prompt and a prompt after a cached prefix", spec=dict(lens=(8400, 3000))),
    )

    def __call__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        bases: torch.Tensor,
        total_rows: int,
        max_length: int,
        natural: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        _, num_kv_heads, tokens_per_block, packed = k_cache.shape
        head_dim = 2 * packed
        kv = torch.empty(
            2, total_rows, num_kv_heads, head_dim, dtype=torch.float16, device=k_cache.device
        )
        k, v = kv[0], kv[1]
        result = kv if natural else (k, v)
        if total_rows == 0 or requests.numel() == 0:
            return result
        grid = (triton.cdiv(max_length, tokens_per_block), requests.numel(), num_kv_heads)
        _decode_kv_kernel[grid](
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            block_table,
            requests,
            lengths,
            bases,
            k,
            v,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            k_scale_cache.stride(0),
            k_scale_cache.stride(1),
            v_scale_cache.stride(0),
            v_scale_cache.stride(1),
            block_table.stride(0),
            TOKENS_PER_BLOCK=tokens_per_block,
            HEAD_DIM=head_dim,
            NATURAL=natural,
            num_warps=4,
        )
        return result

    def reference(
        self,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        block_table,
        requests,
        lengths,
        bases,
        total_rows,
        max_length,
        natural=False,
    ):
        """The decoded rows in torch; rows no request covers are zero. `max_length` only bounds
        the launch."""
        tokens_per_block = k_cache.shape[2]
        one = torch.ones((), dtype=torch.float32, device=k_cache.device)
        outs = []
        for cache, scales, grouped in (
            (k_cache, k_scale_cache, False),
            (v_cache, v_scale_cache, True),
        ):
            out = torch.zeros(
                total_rows,
                cache.shape[1],
                2 * cache.shape[3],
                dtype=torch.float16,
                device=cache.device,
            )
            for b, n, base in zip(requests.tolist(), lengths.tolist(), bases.tolist()):
                pos = torch.arange(n, device=cache.device)
                pages = block_table[b, pos // tokens_per_block].long()
                values = _dequantize_tokens(
                    cache, scales, pages, pos % tokens_per_block, one, grouped
                )
                if not natural:
                    values = torch.cat((values[..., 0::2], values[..., 1::2]), -1)
                out[base : base + n] = values.half()
            outs.append(out)
        return torch.stack(outs) if natural else tuple(outs)


class UnionSparseAttentionNvfp4(OpWrapper):
    """Sparse GQA over the NVFP4 HND paged pool for row tiles that share their keys.

    Tile `t` covers rows `tile_row0[t] ..` + `tile_rows[t]` (at most `rows_per_tile`) of
    request `tile_request[t]`, in increasing length order. For row `r`, query head `h` (KV head
    `h // (Hq // Hkv)`) and every key position `p` the row attends to::

        page   = block_table[request, p // tokens_per_block]
        s_p    = (q[r, h] . K[p]) * softmax_scale * kv_scale_quant_orig[1]
        out[r, h] = kv_scale_quant_orig[2] * sum_p softmax(s)_p * V[p]

    with K and V decoded as in ``qsa_paged_sparse_gqa_nvfp4``. With `causal`, row `r` attends to
    the positions below `row_len[r]`; otherwise to the positions of `union[t, :union_count[t]]`
    whose bit is set in its membership words `bits[r]` (``index_union``). With `dense_kv =
    (k, v, tile_kv_base)` the K/V of tile `t` are rows `tile_kv_base[t] + p` of the f16
    buffers of ``decode_kv_nvfp4`` instead of the pool. Returns `output` (a fresh `[rows, Hq, D]`
    tensor of `q.dtype` when not given); a row that attends to nothing returns zeros.

    `splits > 1` divides each tile's key chunks into contiguous ranges and merges the partial
    results with the catalog's split-K merge.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: verify rows of 4 requests over their union, split-K",
            spec=dict(rows_per_tile=4, lens=(9000, 6000, 2500, 3000), width=3, splits=8),
        ),
        Cell(
            why="prefill: 16-row tiles over their union and causal tiles below the top-k",
            spec=dict(rows_per_tile=16, prompt=8400, causal_rows="top-k", splits=1),
        ),
        Cell(
            why="prefill over decoded f16 K/V, bitwise the pool-reading result",
            spec=dict(rows_per_tile=16, prompt=8400, dense_kv=True, splits=1),
        ),
    )

    note = """
    Numerics follow the catalog NVFP4 sparse GQA (f16 MMA operands, fp32 accumulation, P
    rounded to f16, base-2 online softmax), but keys are reduced in ascending position order
    over the tile's union in `block_n` chunks, so a row's result is not bitwise equal to the
    catalog kernel's, whose chunks hold only the row's own keys. Calls are deterministic, and a
    row's result does not depend on the other tiles of the call; it depends on the splits.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        tile_request: torch.Tensor,
        row_len: torch.Tensor,
        union: torch.Tensor | None,
        union_count: torch.Tensor | None,
        bits: torch.Tensor | None,
        tokens_per_block: int,
        softmax_scale: float,
        rows_per_tile: int,
        causal: bool = False,
        splits: int = 1,
        block_n: int = 64,
        num_warps: int | None = None,
        num_stages: int | None = None,
        output: torch.Tensor | None = None,
        dense_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        compact_mask: bool = False,
        use_v3: bool = False,
        fp8_out: torch.Tensor | None = None,
        fp8_scale: torch.Tensor | None = None,
        nvfp4_out: torch.Tensor | None = None,
        nvfp4_sf: torch.Tensor | None = None,
        nvfp4_scale: torch.Tensor | None = None,
        use_pdl: bool = False,
        use_cute_merge: bool | None = None,
    ) -> torch.Tensor:
        rows, num_q_heads, head_dim = q.shape
        num_kv_heads = k_cache.shape[1]
        group = num_q_heads // num_kv_heads
        if output is None:
            output = torch.empty_like(q, memory_format=torch.contiguous_format)
        num_tiles = tile_row0.numel()
        if rows == 0 or num_tiles == 0:
            return output
        # tl.dot needs at least 16 rows and a power-of-two M tile: pad with masked rows.
        bq = max(triton.next_power_of_2(rows_per_tile), triton.cdiv(16, group))
        m_pad = triton.next_power_of_2(bq * group)
        if num_warps is None or num_stages is None:
            # 128-row tiles run on tcgen05 with the accumulators in tensor memory: 8 warps keep
            # the rest in registers, and one stage leaves shared memory to the MMA operands.
            wide = m_pad >= 128
            num_warps = num_warps or (8 if wide else 4)
            num_stages = num_stages or (1 if wide else 2)
        if not 1 <= splits <= MAX_SPLITS:
            raise ValueError(f"Union sparse attention takes 1 to {MAX_SPLITS} splits, got {splits}")
        # fp32 partials even without a split, so the pointer types never change the kernel.
        partial_shape = (splits, rows, num_q_heads) if splits > 1 else (1,)
        partial_output = torch.empty(
            (*partial_shape, head_dim) if splits > 1 else (1,),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(partial_shape, dtype=torch.float32, device=q.device)
        if causal:
            union = union_count = bits = row_len
            union_stride = bits_stride = 0
        else:
            union_stride, bits_stride = union.stride(0), bits.stride(0)
        k_src, v_src, kv_base = k_cache, v_cache, tile_row0
        if dense_kv is not None:
            k_src, v_src, kv_base = dense_kv
        quant_fp8 = fp8_out is not None and fp8_scale is not None
        quant_nvfp4 = nvfp4_out is not None and nvfp4_sf is not None and nvfp4_scale is not None
        want_cute = _SM107_UNION_CUTE_MERGE if use_cute_merge is None else bool(use_cute_merge)
        if quant_nvfp4 and splits <= 1:
            raise ValueError("Union sparse attention: inline NVFP4 merge requires splits >= 2")
        if use_v3 and dense_kv is None and head_dim >= 128 and head_dim % 32 == 0:
            _union_sparse_attention_v3_kernel[(num_tiles, num_kv_heads, splits)](
                q,
                k_cache,
                v_cache,
                k_scale_cache,
                v_scale_cache,
                kv_scale_quant_orig,
                block_table,
                tile_row0,
                tile_rows,
                tile_request,
                row_len,
                union,
                union_count,
                bits,
                partial_output,
                partial_lse,
                output,
                fp8_out.view(torch.uint8) if quant_fp8 else output.view(torch.uint8),
                fp8_scale if quant_fp8 else kv_scale_quant_orig,
                softmax_scale,
                rows,
                splits,
                num_kv_heads,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                k_scale_cache.stride(0),
                k_scale_cache.stride(1),
                v_scale_cache.stride(0),
                v_scale_cache.stride(1),
                block_table.stride(0),
                union_stride,
                bits_stride,
                output.stride(0),
                output.stride(1),
                GROUP=group,
                NUM_QUERY_HEADS=num_q_heads,
                BQ=bq,
                M_PAD=m_pad,
                TOKENS_PER_BLOCK=tokens_per_block,
                BLOCK_N=block_n,
                HEAD_DIM=head_dim,
                CAUSAL=causal,
                COMPACT_MASK=compact_mask,
                QUANT_FP8=quant_fp8 and splits == 1,
                LOOP_STAGES=num_stages,
                USE_PDL=use_pdl,
                num_warps=num_warps,
                num_stages=num_stages,
                launch_pdl=use_pdl,
            )
            if splits > 1:
                if (quant_nvfp4 or want_cute) and supports_cute_merge(
                    output, num_q_heads, head_dim, splits
                ):
                    if quant_nvfp4:
                        sparse_gqa_merge_cute(
                            partial_output,
                            partial_lse,
                            output,
                            quant=act_quant.NVFP4,
                            q_scale=nvfp4_scale,
                            q_data=nvfp4_out,
                            q_sf=nvfp4_sf,
                            use_pdl=use_pdl,
                        )
                    elif quant_fp8:
                        sparse_gqa_merge_cute(
                            partial_output,
                            partial_lse,
                            output,
                            quant=act_quant.FP8,
                            q_scale=fp8_scale,
                            q_data=fp8_out,
                            use_pdl=use_pdl,
                        )
                    else:
                        sparse_gqa_merge_cute(
                            partial_output,
                            partial_lse,
                            output,
                            quant=act_quant.NONE,
                            use_pdl=use_pdl,
                        )
                elif quant_nvfp4:
                    raise ValueError(
                        "Union sparse attention: inline NVFP4 merge not supported for this output"
                    )
                elif num_q_heads % 4 == 0:
                    block_splits = max(2, triton.next_power_of_2(splits))
                    _nvfp4_merge_mh4_kernel[(rows, num_q_heads // 4)](
                        partial_output,
                        partial_lse,
                        output,
                        fp8_out.view(torch.uint8) if quant_fp8 else output.view(torch.uint8),
                        fp8_scale if quant_fp8 else kv_scale_quant_orig,
                        rows,
                        output.stride(0),
                        output.stride(1),
                        NUM_QUERY_HEADS=num_q_heads,
                        NUM_SPLITS=splits,
                        BLOCK_SPLITS=block_splits,
                        HEAD_DIM=head_dim,
                        HEADS_PER_CTA=4,
                        QUANT_FP8=quant_fp8,
                        USE_PDL=use_pdl,
                        num_warps=4,
                        num_stages=1,
                        launch_pdl=use_pdl,
                    )
                else:
                    _union_merge_kernel[(rows, num_q_heads)](
                        partial_output,
                        partial_lse,
                        output,
                        rows,
                        splits,
                        output.stride(0),
                        output.stride(1),
                        NUM_QUERY_HEADS=num_q_heads,
                        MAX_SPLITS=MAX_SPLITS,
                        HEAD_DIM=head_dim,
                        num_warps=4,
                        num_stages=1,
                    )
            return output
        _union_sparse_attention_kernel[(num_tiles, num_kv_heads, splits)](
            q,
            k_src,
            v_src,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            block_table,
            tile_row0,
            tile_rows,
            tile_request,
            kv_base,
            row_len,
            union,
            union_count,
            bits,
            partial_output,
            partial_lse,
            output,
            softmax_scale,
            rows,
            splits,
            num_kv_heads,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            k_scale_cache.stride(0),
            k_scale_cache.stride(1),
            v_scale_cache.stride(0),
            v_scale_cache.stride(1),
            block_table.stride(0),
            union_stride,
            bits_stride,
            output.stride(0),
            output.stride(1),
            GROUP=group,
            NUM_QUERY_HEADS=num_q_heads,
            BQ=bq,
            M_PAD=m_pad,
            TOKENS_PER_BLOCK=tokens_per_block,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            CAUSAL=causal,
            DENSE_KV=dense_kv is not None,
            COMPACT_MASK=compact_mask,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if splits > 1:
            if (quant_nvfp4 or want_cute) and supports_cute_merge(
                output, num_q_heads, head_dim, splits
            ):
                if quant_nvfp4:
                    sparse_gqa_merge_cute(
                        partial_output,
                        partial_lse,
                        output,
                        quant=act_quant.NVFP4,
                        q_scale=nvfp4_scale,
                        q_data=nvfp4_out,
                        q_sf=nvfp4_sf,
                        use_pdl=False,
                    )
                elif quant_fp8:
                    sparse_gqa_merge_cute(
                        partial_output,
                        partial_lse,
                        output,
                        quant=act_quant.FP8,
                        q_scale=fp8_scale,
                        q_data=fp8_out,
                        use_pdl=False,
                    )
                else:
                    sparse_gqa_merge_cute(
                        partial_output,
                        partial_lse,
                        output,
                        quant=act_quant.NONE,
                        use_pdl=False,
                    )
            elif quant_nvfp4:
                raise ValueError(
                    "Union sparse attention: inline NVFP4 merge not supported for this output"
                )
            else:
                _union_merge_kernel[(rows, num_q_heads)](
                    partial_output,
                    partial_lse,
                    output,
                    rows,
                    splits,
                    output.stride(0),
                    output.stride(1),
                    NUM_QUERY_HEADS=num_q_heads,
                    MAX_SPLITS=MAX_SPLITS,
                    HEAD_DIM=head_dim,
                    num_warps=4,
                    num_stages=1,
                )
        return output

    def reference(
        self,
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scale_quant_orig,
        block_table,
        tile_row0,
        tile_rows,
        tile_request,
        row_len,
        union,
        union_count,
        bits,
        tokens_per_block,
        softmax_scale,
        rows_per_tile,
        causal=False,
        splits=1,
        block_n=64,
        num_warps=None,
        num_stages=None,
        output=None,
        dense_kv=None,
    ) -> torch.Tensor:
        """fp32 attention of every row over its own keys, K and V rounded to `q`'s dtype.

        `rows_per_tile`, `splits`, `block_n`, `num_warps`, `num_stages`, `output` and
        `dense_kv` (a decoded copy of the same pool) only change the schedule or the source.
        """
        rows, num_q_heads, head_dim = q.shape
        num_kv_heads = k_cache.shape[1]
        groups = num_q_heads // num_kv_heads
        out = torch.zeros(rows, num_q_heads, head_dim, dtype=torch.float32, device=q.device)
        for t in range(tile_row0.numel()):
            row0, n = int(tile_row0[t]), int(tile_rows[t])
            request = int(tile_request[t])
            if causal:
                keys = torch.arange(int(row_len[row0 + n - 1]), device=q.device)
            else:
                keys = union[t, : int(union_count[t])].long()
            pages = block_table[request, keys // tokens_per_block].long()
            within = keys % tokens_per_block
            k = _dequantize_tokens(
                k_cache, k_scale_cache, pages, within, kv_scale_quant_orig[1], False
            )
            v = _dequantize_tokens(
                v_cache, v_scale_cache, pages, within, kv_scale_quant_orig[2], True
            )
            k = k.to(q.dtype).float()
            v = v.to(q.dtype).float()
            for r in range(row0, row0 + n):
                if causal:
                    member = keys < int(row_len[r])
                else:
                    words = bits[r, keys // 32]
                    member = ((words >> (keys % 32)) & 1) != 0
                grouped = q[r].reshape(num_kv_heads, groups, head_dim).float()
                scores = torch.einsum("hgd,khd->hgk", grouped, k) * softmax_scale
                scores = scores.masked_fill(~member[None, None, :], float("-inf"))
                weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
                out[r] = torch.einsum("hgk,khd->hgd", weights, v).reshape(num_q_heads, head_dim)
        return out.to(q.dtype)

    def is_valid(
        self,
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scale_quant_orig,
        block_table,
        tile_row0,
        tile_rows,
        tile_request,
        row_len,
        union,
        union_count,
        bits,
        tokens_per_block,
        softmax_scale,
        rows_per_tile,
        causal=False,
        splits=1,
        block_n=64,
        num_warps=None,
        num_stages=None,
        output=None,
        dense_kv=None,
    ) -> None:
        rows, num_q_heads, head_dim = q.shape
        assert (
            q.dtype in (torch.bfloat16, torch.float16)
            and q.stride(2) == 1
            and head_dim >= 32
            and head_dim & (head_dim - 1) == 0
            and num_q_heads % k_cache.shape[1] == 0
            and tokens_per_block % 4 == 0
            and block_table.dtype == torch.int32
            and block_table.stride(1) == 1
            and row_len.dtype == torch.int32
            and int(tile_rows.max()) <= rows_per_tile
            and (causal or (union.dtype == torch.int32 and bits.dtype == torch.int32))
            and (dense_kv is None or dense_kv[0].dtype == torch.float16)
        ), "UnionSparseAttentionNvfp4 received unsupported inputs"


decode_kv_nvfp4 = DecodeKvNvfp4()
union_sparse_attention_nvfp4 = UnionSparseAttentionNvfp4()
