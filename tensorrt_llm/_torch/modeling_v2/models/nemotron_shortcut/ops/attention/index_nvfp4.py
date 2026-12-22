# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 paged index-key storage and scoring (E2M1 data + E4M3 per-16 block scales).

Each page of `TPB` tokens stores a structure-of-arrays layout inside its contiguous
`TPB * (D // 2 + D // 16)`-byte `Role.INDEX_KEY` buffer:
  - bytes `[0, TPB * D // 2)`: packed E2M1 nibbles `[TPB, D // 2]` uint8 (even in low nibble)
  - bytes `[TPB * D // 2, TPB * (D // 2 + D // 16))`: E4M3 scales `[TPB, D // 16]` uint8

Scoring keeps queries in FP16 and dequantizes cached keys into exact FP16 even/odd halves
(`e2m1 * e4m3` is exact in FP16), computing `dot(q_even, k_even) + dot(q_odd, k_odd)` in FP32.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_UNIT_SCALES: dict[torch.device, torch.Tensor] = {}

#: Opt-out switch for SM103 tcgen05 NVFP4 index scoring.
#: Why it exists: selects the hardware tcgen05.mma.kind::mxf4nvf4 paged index kernel over Triton.
#: Default: on ("1"). Set to "0" to force the Triton fallback for numeric A/B checks.
_NVFP4_IDX_TCGEN05 = os.environ.get("TLLM_SHORTCUT_NVFP4_IDX_TCGEN05", "1") == "1"
_TCGEN05_SCORES_FN = None


def _tcgen05_scores_fn():
    global _TCGEN05_SCORES_FN
    if _TCGEN05_SCORES_FN is None:
        from .index_nvfp4_tcgen05 import index_scores_nvfp4_tcgen05

        _TCGEN05_SCORES_FN = index_scores_nvfp4_tcgen05
    return _TCGEN05_SCORES_FN


def _unit_scale(device: torch.device) -> torch.Tensor:
    s = _UNIT_SCALES.get(device)
    if s is None:
        s = torch.ones((1,), dtype=torch.float32, device=device)
        _UNIT_SCALES[device] = s
    return s

from ..rubin_tcgen05 import is_tcgen05_supported
from .qsa_paged_kv_store_nvfp4 import (
    _e2m1x2,
    _rcp_approx,
)
from .qsa_paged_sparse_gqa_nvfp4 import (
    _nvfp4_halves,
)

_E4M3_MAX = tl.constexpr(448.0)


@triton.jit(do_not_specialize=["keys_stride", "cache_slot_stride", "offsets_stride", "slot_scale"])
def _index_key_store_nvfp4_kernel(
    keys,
    keys_stride,
    cache,
    cache_slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_pos,
    slot_scale,
    TPB: tl.constexpr,
    D: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    GROUPS: tl.constexpr = D // 16
    r = tl.program_id(0)
    b = tl.load(row_req + r)
    pos = tl.load(row_pos + r)
    page_offset = tl.load(offsets + b.to(tl.int64) * offsets_stride + pos // TPB)
    slot = (page_offset // slot_scale).to(tl.int64)
    pairs = tl.arange(0, HALF)
    base_k = keys + r.to(tl.int64) * keys_stride
    lo = tl.load(base_k + 2 * pairs).to(tl.float32)
    hi = tl.load(base_k + 2 * pairs + 1).to(tl.float32)
    pair_max = tl.maximum(tl.abs(lo), tl.abs(hi))
    block_max = tl.max(tl.reshape(pair_max, [GROUPS, 8]), axis=1)
    sf_value = tl.minimum(
        block_max * _rcp_approx(tl.full([GROUPS], 6.0, tl.float32)), _E4M3_MAX
    )
    sf_code = sf_value.to(tl.float8e4nv)
    sf_rounded = sf_code.to(tl.float32)
    out_scale = tl.where(sf_rounded > 0.0, _rcp_approx(sf_rounded), 0.0)
    lo_scaled = tl.reshape(tl.reshape(lo, [GROUPS, 8]) * out_scale[:, None], [HALF])
    hi_scaled = tl.reshape(tl.reshape(hi, [GROUPS, 8]) * out_scale[:, None], [HALF])
    packed = (_e2m1x2(lo_scaled, hi_scaled) & 0xFF).to(tl.uint8)
    sf_u8 = sf_code.to(tl.uint8, bitcast=True)
    tok = pos % TPB
    page_base = cache + slot * cache_slot_stride
    tl.store(page_base + tok * HALF + pairs, packed)
    tl.store(page_base + TPB * HALF + tok * GROUPS + tl.arange(0, GROUPS), sf_u8)


@triton.jit(
    do_not_specialize=[
        "q_stride",
        "cache_slot_stride",
        "offsets_stride",
        "logits_stride",
        "slot_scale",
        "num_splits",
    ]
)
def _index_scores_nvfp4_kernel(
    q,
    q_stride,
    cache,
    cache_slot_stride,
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
    HALF: tl.constexpr = D // 2
    GROUPS: tl.constexpr = D // 16
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    half_d = tl.arange(0, HALF)
    grp = tl.arange(0, GROUPS)
    q_base = q + rows[:, None].to(tl.int64) * q_stride
    q_even = tl.load(q_base + (2 * half_d)[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
    q_odd = tl.load(q_base + (2 * half_d + 1)[None, :], mask=row_ok[:, None], other=0.0).to(
        tl.float16
    )
    n_local = tl.arange(0, BN)
    for kt in tl.range(split, tl.cdiv(extent, BN), num_splits, num_stages=3):
        n0 = kt * BN
        page_off = tl.load(offsets + b * offsets_stride + n0 // TPB)
        slot = (page_off // slot_scale).to(tl.int64)
        page_base = cache + slot * cache_slot_stride
        within = (n0 % TPB) + n_local
        pos = n0 + n_local
        valid = pos < extent
        packed = tl.load(
            page_base + within[:, None] * HALF + half_d[None, :],
            mask=valid[:, None],
            other=0,
        )
        sf_raw = tl.load(
            page_base + TPB * HALF + within[:, None] * GROUPS + grp[None, :],
            mask=valid[:, None],
            other=0,
        )
        sf = tl.reshape(tl.broadcast_to(sf_raw[:, :, None], [BN, GROUPS, 8]), [BN, HALF])
        k_even, k_odd = _nvfp4_halves(packed, sf)
        s = tl.dot(q_even, tl.trans(k_even))
        s = tl.dot(q_odd, tl.trans(k_odd), acc=s)
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + pos[None, :],
            s,
            mask=row_ok[:, None] & (pos[None, :] < lens[:, None]),
        )


def index_key_store_nvfp4(
    keys: torch.Tensor,
    cache: torch.Tensor,
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_pos: torch.Tensor,
) -> None:
    n, d = keys.shape
    if n == 0:
        return
    bpt = d // 2 + d // 16
    assert cache.dtype == torch.uint8 and cache.shape[3] == bpt and cache.stride(1) == bpt
    _index_key_store_nvfp4_kernel[(n,)](
        keys,
        keys.stride(0),
        cache,
        cache.stride(0),
        k_offsets,
        k_offsets.stride(0),
        row_req,
        row_pos,
        slot_scale,
        TPB=cache.shape[1],
        D=d,
    )


@triton.jit
def _load_page_nvfp4(
    k_cache_ptr,
    k_stride_slot,
    req_off,
    page_idx,
    max_pages,
    slot_scale,
    within,
    half_d,
    grp,
    TPB: tl.constexpr,
    HALF: tl.constexpr,
    GROUPS: tl.constexpr,
):
    safe_page = tl.minimum(page_idx, max_pages - 1)
    valid_page = page_idx < max_pages
    slot = (tl.load(req_off + safe_page) // slot_scale).to(tl.int64)
    page_base = k_cache_ptr + slot * k_stride_slot
    kv = tl.load(
        page_base + within[:, None] * HALF + half_d[None, :],
        mask=valid_page,
        other=0,
    )
    ks = tl.load(
        page_base + TPB * HALF + within[:, None] * GROUPS + grp[None, :],
        mask=valid_page,
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    return kv, ks


@triton.jit
def _index_scores_nvfp4_tcgen05_kernel(
    q_fp4_ptr,
    q_fp4_stride,
    q_sf_ptr,
    q_sf_stride,
    k_cache_ptr,
    k_stride_slot,
    k_offsets_ptr,
    k_offsets_stride,
    slot_scale,
    row_req_ptr,
    row_len_ptr,
    tile_row0_ptr,
    tile_rows_ptr,
    logits_ptr,
    logits_stride,
    num_splits,
    D: tl.constexpr,
    TPB: tl.constexpr,
    BM: tl.constexpr,
):
    """Hardware tcgen05.mma.kind::mxf4nvf4 (M=128, N=BM, K=D) via K @ Q.T over 4 pages/step."""
    HALF: tl.constexpr = D // 2
    GROUPS: tl.constexpr = D // 16
    BN: tl.constexpr = 128
    tile = tl.program_id(0)
    split = tl.program_id(1)

    row0 = tl.load(tile_row0_ptr + tile)
    nrows = tl.load(tile_rows_ptr + tile)
    b = tl.load(row_req_ptr + row0).to(tl.int64)
    extent = tl.load(row_len_ptr + row0 + nrows - 1)
    max_pages = tl.cdiv(extent, TPB)

    rm = tl.arange(0, BM)
    rm_ok = rm < nrows
    rows = row0 + tl.where(rm_ok, rm, 0)
    rlen = tl.load(row_len_ptr + rows)

    half_d = tl.arange(0, HALF)
    grp = tl.arange(0, GROUPS)
    q_vals = tl.load(
        q_fp4_ptr + rows[:, None].to(tl.int64) * q_fp4_stride + half_d[None, :],
        mask=rm_ok[:, None],
        other=0,
    )
    q_scales = tl.load(
        q_sf_ptr + rows[:, None].to(tl.int64) * q_sf_stride + grp[None, :],
        mask=rm_ok[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    q_vals_t = tl.trans(q_vals)

    within = tl.arange(0, TPB)
    cn = tl.arange(0, BN)
    req_off = k_offsets_ptr + b * k_offsets_stride
    for kt in range(split, tl.cdiv(extent, BN), num_splits):
        n0 = kt * BN
        p0 = n0 // TPB
        if TPB == 32:
            k0, s0 = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
            k1, s1 = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0 + 1, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
            k2, s2 = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0 + 2, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
            k3, s3 = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0 + 3, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
            k01 = tl.reshape(tl.permute(tl.join(k0, k1), (2, 0, 1)), [64, HALF])
            k23 = tl.reshape(tl.permute(tl.join(k2, k3), (2, 0, 1)), [64, HALF])
            k_vals = tl.reshape(tl.permute(tl.join(k01, k23), (2, 0, 1)), [128, HALF])
            s01 = tl.reshape(tl.permute(tl.join(s0, s1), (2, 0, 1)), [64, GROUPS])
            s23 = tl.reshape(tl.permute(tl.join(s2, s3), (2, 0, 1)), [64, GROUPS])
            k_scales = tl.reshape(tl.permute(tl.join(s01, s23), (2, 0, 1)), [128, GROUPS])
        elif TPB == 64:
            k0, s0 = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
            k1, s1 = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0 + 1, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
            k_vals = tl.reshape(tl.permute(tl.join(k0, k1), (2, 0, 1)), [128, HALF])
            k_scales = tl.reshape(tl.permute(tl.join(s0, s1), (2, 0, 1)), [128, GROUPS])
        else:
            k_vals, k_scales = _load_page_nvfp4(
                k_cache_ptr, k_stride_slot, req_off, p0, max_pages, slot_scale,
                within, half_d, grp, TPB, HALF, GROUPS,
            )
        s_t = tl.dot_scaled(
            k_vals,
            k_scales,
            "e2m1",
            q_vals_t,
            q_scales,
            "e2m1",
            acc=tl.zeros((BN, BM), dtype=tl.float32),
            fast_math=True,
            rhs_k_pack=True,
        )
        s = tl.trans(s_t)
        pos = n0 + cn
        valid = rm_ok[:, None] & (pos[None, :] < rlen[:, None])
        tl.store(
            logits_ptr + rows[:, None].to(tl.int64) * logits_stride + pos[None, :],
            s,
            mask=valid,
        )


def index_scores_nvfp4(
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
    num_tiles = tile_row0.numel()
    if num_tiles == 0:
        return logits
    d = q.shape[1]
    tpb = cache.shape[1]
    bpt = d // 2 + d // 16
    assert cache.dtype == torch.uint8 and cache.shape[3] == bpt and cache.stride(1) == bpt
    if (
        _NVFP4_IDX_TCGEN05
        and is_tcgen05_supported(q.device)
        and block_m <= 64
        and d in (64, 128, 256)
        and tpb in (32, 64, 128)
        and q.data_ptr() % 16 == 0
        and cache.data_ptr() % 16 == 0
    ):
        tile_n = 8 if block_m <= 8 else (16 if block_m <= 16 else (32 if block_m <= 32 else 64))
        return _tcgen05_scores_fn()(
            q,
            cache,
            k_offsets,
            slot_scale,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            splits,
            tile_n=tile_n,
        )
    _index_scores_nvfp4_kernel[(num_tiles, splits)](
        q,
        q.stride(0),
        cache,
        cache.stride(0),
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
        TPB=cache.shape[1],
        BN=min(cache.shape[1], 64),
        BM=block_m,
        D=d,
        num_warps=4,
    )
    return logits
