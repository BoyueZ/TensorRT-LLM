# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused MTP front-end: embedding lookup + enorm || hnorm + concat (+ inline FP8/NVFP4 quant)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from . import act_quant
from .moe.dep_lamport import _E4M3_MAX_C, _e2m1x2, _rcp_approx


@triton.jit(do_not_specialize=["rows", "padded_rows", "vocab", "h_stride", "eps"])
def _mtp_embed_eh_norm_kernel(
    ids_ptr,
    embed_ptr,
    hidden_ptr,
    enorm_ptr,
    hnorm_ptr,
    gs_ptr,
    out_bf16,
    out_q,
    out_sf,
    rows,
    padded_rows,
    vocab,
    h_stride,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Grid (padded_rows, 2): half 0 does enorm(embed[id]), half 1 does hnorm(hidden[row])."""
    N_BLK: tl.constexpr = H // 16
    N_BLK_PAD: tl.constexpr = H_PAD // 16
    HALF_H: tl.constexpr = H // 2
    HALF_H_PAD: tl.constexpr = H_PAD // 2
    TOTAL_BLK: tl.constexpr = 2 * N_BLK

    row = tl.program_id(0)
    half = tl.program_id(1)
    row64 = row.to(tl.int64)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    if row >= rows:
        if QUANT_NVFP4:
            blk = tl.arange(0, N_BLK_PAD)
            blk_ok = blk < N_BLK
            gblk = half * N_BLK + blk
            sf_off = (
                (gblk % 4)
                + (gblk // 4) * 512
                + (row64 % 32) * 16
                + ((row64 % 128) // 32) * 4
                + (row64 // 128) * (128 * TOTAL_BLK)
            )
            tl.store(out_sf + sf_off, tl.zeros([N_BLK_PAD], tl.uint8), mask=blk_ok)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    cols = tl.arange(0, H_PAD)
    col_ok = cols < H
    if half == 0:
        tok = tl.load(ids_ptr + row64).to(tl.int64)
        tok = tl.where((tok >= 0) & (tok < vocab), tok, 0)
        x_bf = tl.load(embed_ptr + tok * H + cols, mask=col_ok, other=0.0)
        w_f = tl.load(enorm_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)
    else:
        x_bf = tl.load(hidden_ptr + row64 * h_stride + cols, mask=col_ok, other=0.0)
        w_f = tl.load(hnorm_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)

    x_f = tl.where(col_ok, x_bf.to(tl.float32), 0.0)
    inv = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / H) + eps)
    out_bf = ((x_f * inv) * w_f).to(tl.bfloat16)

    dst_col_off = row64 * (2 * H) + half * H + cols
    tl.store(out_bf16 + dst_col_off, out_bf, mask=col_ok)

    if QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(gs_ptr))
        q_fp8 = tl.clamp(out_bf.to(tl.float32) * inv_s, -_E4M3_MAX_C, _E4M3_MAX_C).to(tl.float8e4nv)
        tl.store(out_q + dst_col_off, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok)
    elif QUANT_NVFP4:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        blk = tl.arange(0, N_BLK_PAD)
        blk_ok = blk < N_BLK
        half_cols = tl.arange(0, HALF_H_PAD)
        half_ok = half_cols < HALF_H
        v_blk = tl.reshape(tl.where(col_ok, out_bf.to(tl.float32), 0.0), [N_BLK_PAD, 16])
        block_max = tl.max(tl.abs(v_blk), axis=1)
        sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
        sf_code = sf_val.to(tl.float8e4nv)
        sf_rnd = sf_code.to(tl.float32)
        out_sc = tl.where((block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0)
        v_sc = v_blk * out_sc[:, None]
        v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_H_PAD, 2]))
        codes = (_e2m1x2(v_even, v_odd) & 0xFF).to(tl.uint8)
        tl.store(out_q + row64 * H + half * HALF_H + half_cols, codes, mask=half_ok)
        sf_u8 = sf_code.to(tl.uint8, bitcast=True)
        gblk = half * N_BLK + blk
        sf_off = (
            (gblk % 4)
            + (gblk // 4) * 512
            + (row64 % 32) * 16
            + ((row64 % 128) // 32) * 4
            + (row64 // 128) * (128 * TOTAL_BLK)
        )
        tl.store(out_sf + sf_off, sf_u8, mask=blk_ok)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def mtp_embed_eh_norm(
    input_ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    eps: float,
    plan=None,
) -> torch.Tensor | None:
    """Fused `concat(rmsnorm(embed[ids], enorm), rmsnorm(hidden, hnorm))` (+ inline quant)."""
    rows, h = hidden_states.shape
    if (
        rows <= 0
        or h % 64 != 0
        or h > 8192
        or hidden_states.dtype != torch.bfloat16
        or embed_tokens.dtype != torch.bfloat16
        or enorm.dtype != torch.bfloat16
        or hnorm.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or not embed_tokens.is_contiguous()
        or not enorm.is_contiguous()
        or not hnorm.is_contiguous()
        or not input_ids.is_contiguous()
        or input_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None
    dev = hidden_states.device
    out_bf16 = torch.empty((rows, 2 * h), dtype=torch.bfloat16, device=dev)
    quant_nvfp4 = plan is not None and plan.kind == act_quant.NVFP4 and plan.wants(rows)
    quant_fp8 = plan is not None and plan.kind == act_quant.FP8 and plan.wants(rows)
    if quant_nvfp4:
        qbuf = act_quant.buffers(plan, rows, 2 * h, dev)
        out_q = qbuf.data
        out_sf = qbuf.scales
        gs_ptr = plan.scale
        p_rows = act_quant.padded_rows(rows)
    elif quant_fp8:
        qbuf = act_quant.buffers(plan, rows, 2 * h, dev)
        out_q = qbuf.data.view(torch.uint8)
        out_sf = out_bf16.view(torch.uint8)
        gs_ptr = plan.scale
        p_rows = rows
    else:
        qbuf = None
        out_q = out_bf16.view(torch.uint8)
        out_sf = out_bf16.view(torch.uint8)
        gs_ptr = enorm
        p_rows = rows
    h_pad = triton.next_power_of_2(h)
    pdl = get_env_enable_pdl()
    _mtp_embed_eh_norm_kernel[(p_rows, 2)](
        input_ids,
        embed_tokens,
        hidden_states,
        enorm,
        hnorm,
        gs_ptr,
        out_bf16,
        out_q,
        out_sf,
        rows,
        p_rows,
        embed_tokens.shape[0],
        hidden_states.stride(0),
        float(eps),
        H=h,
        H_PAD=h_pad,
        QUANT_FP8=quant_fp8,
        QUANT_NVFP4=quant_nvfp4,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    if qbuf is not None:
        act_quant.attach(out_bf16, qbuf)
    return out_bf16
