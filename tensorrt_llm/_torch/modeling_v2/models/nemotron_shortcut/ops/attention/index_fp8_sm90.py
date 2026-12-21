# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) page-half FP8 E4M3 paged index-key store and linear dot-product scoring.

Packs per-token FP8 E4M3 keys (bytes [0, TPB * D)) and per-token FP32 scales
(bytes [TPB * D, TPB * (D + 4))) inside each existing BF16 index-key cache page
([slots, TPB, 1, D] bf16 = TPB * 2 * D bytes/page). This halves HBM read traffic
(1.94x) and doubles Hopper Tensor-Core throughput (1,979 vs 989 TFLOPS) on
long-context (8K-700K) prefill and decode without altering KV cache manager
page layouts, prefix-cache reuse, or host-cache offload.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FP8_E4M3_MAX = tl.constexpr(448.0)
_INV_FP8_MAX = tl.constexpr(1.0 / 448.0)


@triton.jit(do_not_specialize=["slot_scale", "n_rows"])
def _index_key_store_fp8_sm90_kernel(
    keys,
    keys_stride,
    cache_fp8,
    slot_fp8_stride,
    cache_f32,
    slot_f32_stride,
    offsets,
    offsets_stride,
    row_req,
    row_pos,
    slot_scale,
    n_rows,
    TPB: tl.constexpr,
    LOG2_TPB: tl.constexpr,
    D: tl.constexpr,
    SCALE_OFF_F32: tl.constexpr,
    USE_UNSCALED_BT: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= n_rows:
        return
    b = tl.load(row_req + r).to(tl.int64)
    pos = tl.load(row_pos + r)
    if LOG2_TPB >= 0:
        page_idx = pos >> LOG2_TPB
        tok = (pos & (TPB - 1)).to(tl.int64)
    else:
        page_idx = pos // TPB
        tok = (pos % TPB).to(tl.int64)
    page_offset = tl.load(offsets + b * offsets_stride + page_idx)
    slot = page_offset.to(tl.int64) if USE_UNSCALED_BT else (page_offset // slot_scale).to(tl.int64)
    d = tl.arange(0, D)
    kf = tl.load(keys + r.to(tl.int64) * keys_stride + d).to(tl.float32)
    amax = tl.max(tl.abs(kf), axis=0)
    scale = tl.maximum(amax, 1e-12) * _INV_FP8_MAX
    inv_scale = 1.0 / scale
    k_fp8 = tl.clamp(kf * inv_scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(tl.float8e4nv)
    tl.store(cache_fp8 + slot * slot_fp8_stride + tok * D + d, k_fp8)
    tl.store(cache_f32 + slot * slot_f32_stride + SCALE_OFF_F32 + tok, scale)


@triton.jit(do_not_specialize=["slot_scale", "num_splits"])
def _index_scores_fp8_sm90_kernel(
    q,
    q_stride,
    cache_fp8,
    slot_fp8_stride,
    cache_f32,
    slot_f32_stride,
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
    LOG2_TPB: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    SCALE_OFF_F32: tl.constexpr,
    USE_UNSCALED_BT: tl.constexpr,
    OUT_BF16: tl.constexpr,
    CONTIG_SPLIT: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    extent = tl.load(row_len + row0 + nrows - 1)
    n_tiles = tl.cdiv(extent, BN)
    if CONTIG_SPLIT:
        tps = tl.cdiv(n_tiles, num_splits)
        kt0 = split * tps
        if kt0 >= n_tiles:
            return
        kt1 = tl.minimum(n_tiles, kt0 + tps)
    else:
        if split > 0 and split >= n_tiles:
            return
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    d = tl.arange(0, D)

    qf = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :], mask=row_ok[:, None], other=0.0
    ).to(tl.float32)
    q_amax = tl.max(tl.abs(qf), axis=1)
    q_scale = tl.maximum(q_amax, 1e-12) * _INV_FP8_MAX
    q_inv = 1.0 / q_scale
    qt = tl.clamp(qf * q_inv[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(tl.float8e4nv)

    n_local = tl.arange(0, BN)
    bt_row = offsets + b * offsets_stride
    if CONTIG_SPLIT:
        min_len = tl.min(tl.where(row_ok, lens, extent), axis=0)
        full_tiles = (min_len // BN) if LOG2_TPB >= 0 else 0
        full_end = tl.minimum(kt1, full_tiles)
        for kt in range(kt0, full_end):
            n0 = kt * BN
            page_idx = n0 >> LOG2_TPB
            tok0 = n0 & (TPB - 1)
            page_offset = tl.load(bt_row + page_idx)
            slot = (
                page_offset.to(tl.int64)
                if USE_UNSCALED_BT
                else (page_offset // slot_scale).to(tl.int64)
            )
            k_fp8 = tl.load(
                cache_fp8 + slot * slot_fp8_stride + (tok0 + n_local)[:, None] * D + d[None, :]
            )
            k_scale = tl.load(cache_f32 + slot * slot_f32_stride + SCALE_OFF_F32 + tok0 + n_local)
            s = tl.dot(qt, tl.trans(k_fp8), out_dtype=tl.float32)
            s = s * (q_scale[:, None] * k_scale[None, :])
            out_s = s.to(tl.bfloat16) if OUT_BF16 else s
            tl.store(
                logits + rows[:, None].to(tl.int64) * logits_stride + (n0 + n_local)[None, :],
                out_s,
                mask=row_ok[:, None],
            )
        tail_start = tl.maximum(kt0, full_end)
        for kt in range(tail_start, kt1):
            n0 = kt * BN
            if LOG2_TPB >= 0:
                page_idx = n0 >> LOG2_TPB
                tok0 = n0 & (TPB - 1)
            else:
                page_idx = n0 // TPB
                tok0 = n0 % TPB
            page_offset = tl.load(bt_row + page_idx)
            slot = (
                page_offset.to(tl.int64)
                if USE_UNSCALED_BT
                else (page_offset // slot_scale).to(tl.int64)
            )
            cols = n0 + n_local
            col_ok = cols < extent
            k_fp8 = tl.load(
                cache_fp8 + slot * slot_fp8_stride + (tok0 + n_local)[:, None] * D + d[None, :],
                mask=col_ok[:, None],
                other=0.0,
            )
            k_scale = tl.load(
                cache_f32 + slot * slot_f32_stride + SCALE_OFF_F32 + tok0 + n_local,
                mask=col_ok,
                other=0.0,
            )
            s = tl.dot(qt, tl.trans(k_fp8), out_dtype=tl.float32)
            s = s * (q_scale[:, None] * k_scale[None, :])
            out_s = s.to(tl.bfloat16) if OUT_BF16 else s
            tl.store(
                logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
                out_s,
                mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
            )
    else:
        for kt in range(split, n_tiles, num_splits):
            n0 = kt * BN
            if LOG2_TPB >= 0:
                page_idx = n0 >> LOG2_TPB
                tok0 = n0 & (TPB - 1)
            else:
                page_idx = n0 // TPB
                tok0 = n0 % TPB
            page_offset = tl.load(bt_row + page_idx)
            slot = (
                page_offset.to(tl.int64)
                if USE_UNSCALED_BT
                else (page_offset // slot_scale).to(tl.int64)
            )
            cols = n0 + n_local
            col_ok = cols < extent
            k_fp8 = tl.load(
                cache_fp8 + slot * slot_fp8_stride + (tok0 + n_local)[:, None] * D + d[None, :],
                mask=col_ok[:, None],
                other=0.0,
            )
            k_scale = tl.load(
                cache_f32 + slot * slot_f32_stride + SCALE_OFF_F32 + tok0 + n_local,
                mask=col_ok,
                other=0.0,
            )
            s = tl.dot(qt, tl.trans(k_fp8), out_dtype=tl.float32)
            s = s * (q_scale[:, None] * k_scale[None, :])
            out_s = s.to(tl.bfloat16) if OUT_BF16 else s
            tl.store(
                logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
                out_s,
                mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
            )


@triton.jit(do_not_specialize=["slot_scale", "num_splits"])
def _index_scores_fp8_gather_sm90_kernel(
    q,
    q_stride,
    cache_fp8,
    slot_fp8_stride,
    cache_f32,
    slot_f32_stride,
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
    LOG2_TPB: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    SCALE_OFF_F32: tl.constexpr,
    USE_UNSCALED_BT: tl.constexpr,
    OUT_BF16: tl.constexpr,
    EVICT_FIRST_K: tl.constexpr,
):
    """Multi-page BN=128 FP8 index-score kernel with 4-page contiguous loads and streaming .cs stores."""
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    extent = tl.load(row_len + row0 + nrows - 1)
    n_tiles = tl.cdiv(extent, BN)
    tps = tl.cdiv(n_tiles, num_splits)
    kt0 = split * tps
    if kt0 >= n_tiles:
        return
    kt1 = tl.minimum(n_tiles, kt0 + tps)

    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    d = tl.arange(0, D)

    qf = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    q_amax = tl.max(tl.abs(qf), axis=1)
    q_scale = tl.maximum(q_amax, 1e-12) * _INV_FP8_MAX
    q_inv = 1.0 / q_scale
    qt = tl.clamp(qf * q_inv[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(tl.float8e4nv)

    n_local = tl.arange(0, BN)
    pages_per_bn: tl.constexpr = BN // TPB
    p_in_bn = tl.arange(0, pages_per_bn)
    t_in_page = tl.arange(0, TPB).to(tl.int64)
    bt_row = offsets + b * offsets_stride

    min_len = tl.minimum(tl.min(tl.where(row_ok, lens, extent), axis=0), extent)
    full_tiles = min_len // BN
    full_end = tl.minimum(kt1, full_tiles)

    for kt in range(kt0, full_end):
        n0 = kt * BN
        p0 = n0 >> LOG2_TPB
        page_offsets = tl.load(bt_row + p0 + p_in_bn)
        slots = (
            page_offsets.to(tl.int64)
            if USE_UNSCALED_BT
            else (page_offsets // slot_scale).to(tl.int64)
        )
        if EVICT_FIRST_K:
            k_fp8_3d = tl.load(
                cache_fp8
                + slots[:, None, None] * slot_fp8_stride
                + t_in_page[None, :, None] * D
                + d[None, None, :],
                eviction_policy="evict_first",
            )
            k_scale_2d = tl.load(
                cache_f32
                + slots[:, None] * slot_f32_stride
                + SCALE_OFF_F32
                + t_in_page[None, :],
                eviction_policy="evict_first",
            )
        else:
            k_fp8_3d = tl.load(
                cache_fp8
                + slots[:, None, None] * slot_fp8_stride
                + t_in_page[None, :, None] * D
                + d[None, None, :],
            )
            k_scale_2d = tl.load(
                cache_f32
                + slots[:, None] * slot_f32_stride
                + SCALE_OFF_F32
                + t_in_page[None, :],
            )
        k_fp8 = tl.reshape(k_fp8_3d, (BN, D))
        k_scale = tl.reshape(k_scale_2d, (BN,))
        s = tl.dot(qt, tl.trans(k_fp8), out_dtype=tl.float32)
        s = s * (q_scale[:, None] * k_scale[None, :])
        out_s = s.to(tl.bfloat16) if OUT_BF16 else s
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + (n0 + n_local)[None, :],
            out_s,
            mask=row_ok[:, None],
            cache_modifier=".cs",
        )

    tail_start = tl.maximum(kt0, full_end)
    t_in_page_i32 = tl.arange(0, TPB)
    for kt in range(tail_start, kt1):
        n0 = kt * BN
        cols = n0 + n_local
        p0 = n0 >> LOG2_TPB
        page_ok = (p0 + p_in_bn) * TPB < extent
        page_offsets = tl.load(bt_row + p0 + p_in_bn, mask=page_ok, other=0)
        slots = (
            page_offsets.to(tl.int64)
            if USE_UNSCALED_BT
            else (page_offsets // slot_scale).to(tl.int64)
        )
        tok_ok = ((p0 + p_in_bn[:, None]) * TPB + t_in_page_i32[None, :]) < extent
        k_fp8_3d = tl.load(
            cache_fp8
            + slots[:, None, None] * slot_fp8_stride
            + t_in_page[None, :, None] * D
            + d[None, None, :],
            mask=tok_ok[:, :, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        k_scale_2d = tl.load(
            cache_f32
            + slots[:, None] * slot_f32_stride
            + SCALE_OFF_F32
            + t_in_page[None, :],
            mask=tok_ok,
            other=0.0,
            eviction_policy="evict_first",
        )
        k_fp8 = tl.reshape(k_fp8_3d, (BN, D))
        k_scale = tl.reshape(k_scale_2d, (BN,))
        s = tl.dot(qt, tl.trans(k_fp8), out_dtype=tl.float32)
        s = s * (q_scale[:, None] * k_scale[None, :])
        out_s = s.to(tl.bfloat16) if OUT_BF16 else s
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
            out_s,
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
            cache_modifier=".cs",
        )


@triton.jit(do_not_specialize=["slot_scale", "num_reqs"])
def _index_scores_fp8_balanced_decode_sm90_kernel(
    q,
    q_stride,
    cache_fp8,
    slot_fp8_stride,
    cache_f32,
    slot_f32_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_reqs,
    NUM_CTAS: tl.constexpr,
    TPB: tl.constexpr,
    LOG2_TPB: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    SCALE_OFF_F32: tl.constexpr,
    USE_UNSCALED_BT: tl.constexpr,
    OUT_BF16: tl.constexpr,
    EVICT_FIRST_K: tl.constexpr,
):
    """Persistent flat-tile balanced FP8 index-score decode across heterogeneous request lengths."""
    pid = tl.program_id(0).to(tl.int64)
    total_tiles = tl.zeros((), dtype=tl.int64)
    for r in range(0, num_reqs):
        r0 = tl.load(tile_row0 + r)
        nr = tl.load(tile_rows + r)
        if nr > 0:
            ext = tl.maximum(tl.load(row_len + r0 + nr - 1), 0)
            total_tiles += tl.cdiv(ext, BN).to(tl.int64)
    if total_tiles == 0:
        return
    g0 = (pid * total_tiles) // NUM_CTAS
    g1 = ((pid + 1) * total_tiles) // NUM_CTAS
    if g0 >= g1:
        return

    d = tl.arange(0, D)
    n_local = tl.arange(0, BN)
    pages_per_bn: tl.constexpr = BN // TPB
    p_in_bn = tl.arange(0, pages_per_bn)
    t_in_page = tl.arange(0, TPB).to(tl.int64)
    t_in_page_i32 = tl.arange(0, TPB)

    cum = tl.zeros((), dtype=tl.int64)
    for r in range(0, num_reqs):
        r0 = tl.load(tile_row0 + r)
        nr = tl.load(tile_rows + r)
        if nr > 0:
            ext = tl.maximum(tl.load(row_len + r0 + nr - 1), 0)
            nt = tl.cdiv(ext, BN).to(tl.int64)
            r_end = cum + nt
            if r_end > g0 and cum < g1:
                kt0 = tl.maximum(g0 - cum, 0).to(tl.int32)
                kt1 = tl.minimum(g1 - cum, nt).to(tl.int32)

                rows = r0 + tl.arange(0, BM)
                row_ok = tl.arange(0, BM) < nr
                b = tl.load(row_req + r0).to(tl.int64)
                lens = tl.load(row_len + rows, mask=row_ok, other=0)

                qf = tl.load(
                    q + rows[:, None].to(tl.int64) * q_stride + d[None, :],
                    mask=row_ok[:, None],
                    other=0.0,
                ).to(tl.float32)
                q_amax = tl.max(tl.abs(qf), axis=1)
                q_scale = tl.maximum(q_amax, 1e-12) * _INV_FP8_MAX
                q_inv = 1.0 / q_scale
                qt = tl.clamp(qf * q_inv[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                    tl.float8e4nv
                )
                qt_t = tl.trans(qt)

                bt_row = offsets + b * offsets_stride
                min_len = tl.minimum(tl.min(tl.where(row_ok, lens, ext), axis=0), ext)
                full_tiles = min_len // BN
                full_end = tl.minimum(kt1, full_tiles)

                for kt in range(kt0, full_end):
                    n0 = kt * BN
                    p0 = n0 >> LOG2_TPB
                    page_offsets = tl.load(bt_row + p0 + p_in_bn)
                    slots = (
                        page_offsets.to(tl.int64)
                        if USE_UNSCALED_BT
                        else (page_offsets // slot_scale).to(tl.int64)
                    )
                    if EVICT_FIRST_K:
                        k_fp8_3d = tl.load(
                            cache_fp8
                            + slots[:, None, None] * slot_fp8_stride
                            + t_in_page[None, :, None] * D
                            + d[None, None, :],
                            eviction_policy="evict_first",
                        )
                        k_scale_2d = tl.load(
                            cache_f32
                            + slots[:, None] * slot_f32_stride
                            + SCALE_OFF_F32
                            + t_in_page[None, :],
                            eviction_policy="evict_first",
                        )
                    else:
                        k_fp8_3d = tl.load(
                            cache_fp8
                            + slots[:, None, None] * slot_fp8_stride
                            + t_in_page[None, :, None] * D
                            + d[None, None, :],
                        )
                        k_scale_2d = tl.load(
                            cache_f32
                            + slots[:, None] * slot_f32_stride
                            + SCALE_OFF_F32
                            + t_in_page[None, :],
                        )
                    k_fp8 = tl.reshape(k_fp8_3d, (BN, D))
                    k_scale = tl.reshape(k_scale_2d, (BN,))
                    s = tl.trans(tl.dot(k_fp8, qt_t, out_dtype=tl.float32))
                    s = s * (q_scale[:, None] * k_scale[None, :])
                    out_s = s.to(tl.bfloat16) if OUT_BF16 else s
                    tl.store(
                        logits
                        + rows[:, None].to(tl.int64) * logits_stride
                        + (n0 + n_local)[None, :],
                        out_s,
                        mask=row_ok[:, None],
                        cache_modifier=".cs",
                    )

                tail_start = tl.maximum(kt0, full_end)
                for kt in range(tail_start, kt1):
                    n0 = kt * BN
                    cols = n0 + n_local
                    p0 = n0 >> LOG2_TPB
                    page_ok = (p0 + p_in_bn) * TPB < ext
                    page_offsets = tl.load(bt_row + p0 + p_in_bn, mask=page_ok, other=0)
                    slots = (
                        page_offsets.to(tl.int64)
                        if USE_UNSCALED_BT
                        else (page_offsets // slot_scale).to(tl.int64)
                    )
                    tok_ok = ((p0 + p_in_bn[:, None]) * TPB + t_in_page_i32[None, :]) < ext
                    k_fp8_3d = tl.load(
                        cache_fp8
                        + slots[:, None, None] * slot_fp8_stride
                        + t_in_page[None, :, None] * D
                        + d[None, None, :],
                        mask=tok_ok[:, :, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    k_scale_2d = tl.load(
                        cache_f32
                        + slots[:, None] * slot_f32_stride
                        + SCALE_OFF_F32
                        + t_in_page[None, :],
                        mask=tok_ok,
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    k_fp8 = tl.reshape(k_fp8_3d, (BN, D))
                    k_scale = tl.reshape(k_scale_2d, (BN,))
                    s = tl.trans(tl.dot(k_fp8, qt_t, out_dtype=tl.float32))
                    s = s * (q_scale[:, None] * k_scale[None, :])
                    out_s = s.to(tl.bfloat16) if OUT_BF16 else s
                    tl.store(
                        logits + rows[:, None].to(tl.int64) * logits_stride + cols[None, :],
                        out_s,
                        mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
                        cache_modifier=".cs",
                    )
            cum = r_end


def _check_fp8_page_cache(cache: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    tpb = cache.shape[1]
    if cache.dtype == torch.uint8:
        if (
            cache.dim() != 4
            or cache.shape[3] != head_dim + 4
            or cache.stride(3) != 1
            or cache.stride(1) != head_dim + 4
            or head_dim < 16
            or head_dim % 4 != 0
            or cache.stride(0) % 4 != 0
        ):
            raise ValueError(
                "index_fp8_sm90 compact cache requires [slots, tpb, 1, D+4] uint8 index-key cache"
            )
    elif (
        cache.dtype != torch.bfloat16
        or cache.dim() != 4
        or cache.stride(3) != 1
        or cache.stride(1) != head_dim
        or head_dim < 16
        or head_dim % 4 != 0
        or cache.stride(0) % 2 != 0
    ):
        raise ValueError(
            "index_fp8_sm90 requires [slots, tpb, 1, D] bf16 or [slots, tpb, 1, D+4] uint8 index-key cache"
        )
    cache_fp8 = cache.view(torch.float8_e4m3fn)
    cache_f32 = cache.view(torch.float32)
    scale_off_f32 = (tpb * head_dim) // 4
    log2_tpb = (tpb.bit_length() - 1) if (tpb > 0 and (tpb & (tpb - 1)) == 0) else -1
    return cache_fp8, cache_f32, scale_off_f32, log2_tpb


def index_key_store_fp8_sm90(
    keys: torch.Tensor,
    cache: torch.Tensor,
    offsets_or_bt: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    unscaled_bt: bool = False,
) -> None:
    """Quantize BF16 index keys to per-token FP8 E4M3 + FP32 scale inside each page."""
    n, d = keys.shape
    if n == 0:
        return
    cache_fp8, cache_f32, scale_off_f32, log2_tpb = _check_fp8_page_cache(cache, d)
    _index_key_store_fp8_sm90_kernel[(n,)](
        keys,
        keys.stride(0),
        cache_fp8,
        cache_fp8.stride(0),
        cache_f32,
        cache_f32.stride(0),
        offsets_or_bt,
        offsets_or_bt.stride(0),
        row_req,
        row_pos,
        slot_scale,
        n,
        TPB=cache.shape[1],
        LOG2_TPB=log2_tpb,
        D=d,
        SCALE_OFF_F32=scale_off_f32,
        USE_UNSCALED_BT=unscaled_bt,
        num_warps=4,
    )


def index_scores_fp8_sm90(
    q: torch.Tensor,
    cache: torch.Tensor,
    offsets_or_bt: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    logits: torch.Tensor,
    splits: int = 1,
    block_m: int = 16,
    *,
    unscaled_bt: bool = False,
    num_stages: int | None = None,
    decode_max_rows: int = 0,
    contig_split: bool = True,
    force_splits: bool = False,
) -> torch.Tensor:
    """Score causal index keys over page-half FP8 cache using SM90 FP8 Tensor Cores."""
    num_tiles = tile_row0.numel()
    if num_tiles == 0:
        return logits
    d = q.shape[1]
    tpb = cache.shape[1]
    cache_fp8, cache_f32, scale_off_f32, log2_tpb = _check_fp8_page_cache(cache, d)
    out_bf16 = logits.dtype == torch.bfloat16
    if contig_split and log2_tpb >= 0 and tpb <= 128 and (128 % tpb) == 0:
        is_decode = 1 <= decode_max_rows <= 4
        use_bn256 = (
            not is_decode
            and block_m <= 64
            and logits.shape[1] >= 16384
            and tpb <= 256
            and (256 % tpb) == 0
        )
        bn = 256 if use_bn256 else 128
        max_tiles = max(1, triton.cdiv(logits.shape[1], bn))
        if is_decode:
            if logits.shape[1] >= 131072 and 1 <= num_tiles <= 32:
                bal_bn = 128
                bal_ctas = 528
                bal_stages = (5 if num_tiles >= 14 else 4) if num_stages is None else num_stages
                _index_scores_fp8_balanced_decode_sm90_kernel[(bal_ctas,)](
                    q,
                    q.stride(0),
                    cache_fp8,
                    cache_fp8.stride(0),
                    cache_f32,
                    cache_f32.stride(0),
                    offsets_or_bt,
                    offsets_or_bt.stride(0),
                    row_req,
                    row_len,
                    tile_row0,
                    tile_rows,
                    logits,
                    logits.stride(0),
                    slot_scale,
                    num_tiles,
                    NUM_CTAS=bal_ctas,
                    TPB=tpb,
                    LOG2_TPB=log2_tpb,
                    BN=bal_bn,
                    BM=16,
                    D=d,
                    SCALE_OFF_F32=scale_off_f32,
                    USE_UNSCALED_BT=unscaled_bt,
                    OUT_BF16=out_bf16,
                    EVICT_FIRST_K=True,
                    num_warps=4,
                    num_stages=bal_stages,
                )
                return logits
            eff_bm = 16
            if force_splits:
                eff_splits = max(1, int(splits))
            else:
                eff_splits = max(int(splits), min(264, triton.cdiv(528, max(1, num_tiles))))
                cta_cap = 1536 if num_tiles >= 16 else 1056
                if eff_splits > 192 and num_tiles * eff_splits > 2112:
                    eff_splits = max(triton.cdiv(cta_cap, max(1, num_tiles)), eff_splits // 4)
            eff_splits = max(1, min(eff_splits, max_tiles))
            warps = 4
            stages = 3 if num_stages is None else num_stages
        else:
            eff_bm = block_m
            eff_splits = (
                max(1, int(splits))
                if force_splits
                else max(int(splits), min(64, triton.cdiv(264, max(1, num_tiles))))
            )
            if num_tiles >= 32 and logits.shape[1] <= 16384:
                eff_splits = min(eff_splits, max(1, triton.cdiv(264, max(1, num_tiles))))
            eff_splits = max(1, min(eff_splits, max_tiles))
            warps = 8 if eff_bm >= 128 else 4
            stages = (4 if use_bn256 else 3) if num_stages is None else num_stages
        _index_scores_fp8_gather_sm90_kernel[(num_tiles, eff_splits)](
            q,
            q.stride(0),
            cache_fp8,
            cache_fp8.stride(0),
            cache_f32,
            cache_f32.stride(0),
            offsets_or_bt,
            offsets_or_bt.stride(0),
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            logits.stride(0),
            slot_scale,
            eff_splits,
            TPB=tpb,
            LOG2_TPB=log2_tpb,
            BN=bn,
            BM=eff_bm,
            D=d,
            SCALE_OFF_F32=scale_off_f32,
            USE_UNSCALED_BT=unscaled_bt,
            OUT_BF16=out_bf16,
            EVICT_FIRST_K=(1 <= decode_max_rows <= 4),
            num_warps=warps,
            num_stages=stages,
        )
        return logits

    bn = min(tpb, 64)
    if 1 <= decode_max_rows <= 4:
        # Use SM90 FP8 Tensor Cores (BM=16, zero register spill) with >=4 SM waves (528 CTAs).
        eff_bm = 16
        eff_splits = (
            max(1, int(splits))
            if force_splits
            else max(int(splits), min(264, triton.cdiv(528, max(1, num_tiles))))
        )
        warps = 4
        stages = 3 if num_stages is None else num_stages
    else:
        eff_bm = block_m
        # Keep 132 H200 SMs saturated (>=2 full waves) even when BM=64/128 reduces num_tiles.
        eff_splits = (
            max(1, int(splits))
            if force_splits
            else max(int(splits), min(64, triton.cdiv(264, max(1, num_tiles))))
        )
        warps = 8 if eff_bm >= 128 else 4
        stages = (3 if eff_bm <= 64 else 4) if num_stages is None else num_stages
    _index_scores_fp8_sm90_kernel[(num_tiles, eff_splits)](
        q,
        q.stride(0),
        cache_fp8,
        cache_fp8.stride(0),
        cache_f32,
        cache_f32.stride(0),
        offsets_or_bt,
        offsets_or_bt.stride(0),
        row_req,
        row_len,
        tile_row0,
        tile_rows,
        logits,
        logits.stride(0),
        slot_scale,
        eff_splits,
        TPB=tpb,
        LOG2_TPB=log2_tpb,
        BN=bn,
        BM=eff_bm,
        D=d,
        SCALE_OFF_F32=scale_off_f32,
        USE_UNSCALED_BT=unscaled_bt,
        OUT_BF16=out_bf16,
        CONTIG_SPLIT=contig_split,
        num_warps=warps,
        num_stages=stages,
    )
    return logits
