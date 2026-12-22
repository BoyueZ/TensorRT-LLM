# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP with packed prefill substeps and indexed per-request decode state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from tensorrt_llm._torch.modules.fla.fused_recurrent import fused_recurrent_gated_delta_rule_update

from .attention_metadata import generation_width
from .gdp_replay import gdp_replay_decode, seed_conv_ring
from .ops.gdp_chunked import (
    can_use_chunked_qk_l2norm,
    chunked_prefill,
    gather_state_to_fp32,
    scatter_fp32_to_state,
    supports_chunked_prefill,
    try_cake_prefill_native,
)
from .ops.gdp_conv_prefill import (
    build_compact_conv_chunks,
    can_fuse_conv_qk_l2norm,
    fast_causal_conv1d_fwd,
)
from .ops.gdp_norm import gated_rmsnorm, supports_gated_rmsnorm
from .ops.gdp_recurrent import ordered_prefill, supports_ordered_prefill


@dataclass(frozen=True)
class GdpStep:
    contexts: int
    ctx_tokens: int
    decodes: int
    width: int
    slots: torch.Tensor
    resumed: torch.Tensor | None
    offsets: torch.Tensor | None
    bounds: torch.Tensor | None
    intermediate_rows: torch.Tensor | None


def prepare_gdp_step(md: Any, rows: int) -> GdpStep:
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    meta = md.mamba_metadata
    slots = meta.state_indices[: md.seq_lens.shape[0]]
    decodes = slots.shape[0] - contexts
    width = generation_width(rows - ctx_tokens, decodes)
    return GdpStep(
        contexts,
        ctx_tokens,
        decodes,
        width,
        slots,
        meta.has_initial_states[:contexts] if contexts else None,
        meta.query_start_loc[: contexts + 1] if contexts else None,
        meta.query_start_loc_long[: contexts + 1] if contexts else None,
        md.kv_cache_manager.intermediate_state_indices[:decodes] if decodes and width > 1 else None,
    )


@triton.jit
def _gdp_decay_beta_kernel(
    time_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    log_decay_ptr,
    g_lin_ptr,
    beta_out_ptr,
    T,
    time_stride,
    beta_stride,
    g_clamp,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_T: tl.constexpr,
    H_PAD: tl.constexpr,
    MH_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < T
    h = tl.arange(0, H_PAD)
    h_mask = h < H
    a = tl.exp(tl.load(a_log_ptr + h, mask=h_mask, other=0.0).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    tm = tl.load(
        time_ptr + t[:, None] * time_stride + h[None, :],
        mask=t_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    z = tm + dt_b[None, :]
    sp = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
    ld = tl.maximum(-a[None, :] * sp, -g_clamp)
    gl = tl.exp(ld)
    out_off = t[:, None] * H + h[None, :]
    tl.store(log_decay_ptr + out_off, ld, mask=t_mask[:, None] & h_mask[None, :])
    tl.store(g_lin_ptr + out_off, gl, mask=t_mask[:, None] & h_mask[None, :])
    mh = tl.arange(0, MH_PAD)
    mh_mask = mh < (M * H)
    bv = tl.load(
        beta_ptr + t[:, None] * beta_stride + mh[None, :],
        mask=t_mask[:, None] & mh_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bs = 1.0 / (1.0 + tl.exp(-bv))
    tl.store(
        beta_out_ptr + t[:, None] * (M * H) + mh[None, :],
        bs,
        mask=t_mask[:, None] & mh_mask[None, :],
    )


def _fused_decay_beta(time, beta, a_log, dt_bias, g_clamp, m, h):
    """Compute (log_decay [T,H] fp32, exp(log_decay) [T,H] fp32, sigmoid(beta) [T,M,H]) in 1 launch."""
    T = time.shape[0]
    dev = time.device
    log_decay = torch.empty((T, h), dtype=torch.float32, device=dev)
    g_lin = torch.empty((T, h), dtype=torch.float32, device=dev)
    beta_out = torch.empty((T, m * h), dtype=beta.dtype, device=dev)
    block_t = 16
    _gdp_decay_beta_kernel[(triton.cdiv(T, block_t),)](
        time,
        beta,
        a_log,
        dt_bias,
        log_decay,
        g_lin,
        beta_out,
        T,
        time.stride(0),
        beta.stride(0),
        float(g_clamp),
        H=h,
        M=m,
        BLOCK_T=block_t,
        H_PAD=triton.next_power_of_2(h),
        MH_PAD=triton.next_power_of_2(m * h),
        num_warps=4,
    )
    return log_decay, g_lin, beta_out.view(T, m, h)


def _try_nc_gated_rmsnorm(
    out: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    core,
    out_buf: torch.Tensor | None = None,
    *,
    plan=None,
    qbuf=None,
    row_offset: int = 0,
    pad_row: int | None = None,
):
    if (
        core.batch_invariant
        or not out.is_cuda
        or out.device.index != torch.cuda.current_device()
        or torch.cuda.get_device_capability(out.device)[0] != 10
        or out.ndim != 3
        or out.shape[1] == 0
        or out.shape[2] != 64
        or gate.device != out.device
        or weight.device != out.device
        or not (out.dtype == gate.dtype == weight.dtype == torch.bfloat16)
        or not (out.is_contiguous() and weight.is_contiguous())
        or out.shape[0] * out.shape[1] >= (1 << 28)
        or gate.shape != (out.shape[0], out.shape[1] * 64)
        or gate.stride(1) != 1
        or weight.shape != (out.shape[1] * 64,)
        or (out.data_ptr() | gate.data_ptr() | weight.data_ptr()) % 16 != 0
        or (gate.stride(0) * 2) % 16 != 0
    ):
        return None
    from .ops import act_quant
    from .ops.ssm.gdp_conv_replay import gdp_conv_replay_kernels as gdp_op

    out_2d = out.flatten(1)
    dst = out_2d
    if (
        out_buf is not None
        and out_buf.is_cuda
        and out_buf.device == out.device
        and out_buf.dtype == out.dtype
        and out_buf.is_contiguous()
        and out_buf.shape == out_2d.shape
        and out_buf.data_ptr() % 16 == 0
    ):
        dst = out_buf
    res = gdp_op.gated_rmsnorm(
        out_2d,
        gate,
        weight,
        core.gdp_eps,
        out=dst,
        enable_pdl=True,
        plan=plan,
        qbuf=qbuf,
        row_offset=row_offset,
        pad_row=pad_row,
    )
    if qbuf is not None:
        act_quant.attach(res, qbuf)
    return res


@triton.jit
def _decode_update(
    Q,
    K,
    V,
    DECAY,
    BETA,
    POOL,
    SLOTS,
    OUT,
    INTERMEDIATE,
    ROWS,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    INTER_ROW_STRIDE: tl.constexpr,
    INTER_TOKEN_STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + seq).to(tl.int64)
    k_col = tl.arange(0, DK)
    v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    address = POOL + slot * SLOT_STRIDE + head * HEAD_STRIDE + v_row[:, None] * DK + k_col[None, :]
    live = (slot >= 0) & (v_row < DV)
    state = tl.load(address, mask=live[:, None], other=0.0).to(tl.float32)
    if TOKENS > 1:
        row = tl.load(ROWS + seq).to(tl.int64)
        scratch = INTERMEDIATE + row * INTER_ROW_STRIDE + head * DV * DK
        scratch += v_row[:, None] * DK + k_col[None, :]
    for t in tl.static_range(TOKENS):
        token_head = (seq * TOKENS + t) * H + head
        state *= tl.load(DECAY + token_head)
        for j in tl.static_range(M):
            offset = ((seq * TOKENS + t) * M + j) * H + head
            key = tl.load(K + offset * DK + k_col).to(tl.float32)
            key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
            value = tl.load(V + offset * DV + v_row, v_row < DV, 0.0).to(tl.float32)
            beta = tl.load(BETA + offset).to(tl.float32)
            delta = (value - tl.sum(state * key[None, :], axis=1)) * beta
            state += delta[:, None] * key[None, :]
        if TOKENS > 1:
            tl.store(scratch + t * INTER_TOKEN_STRIDE, state, mask=live[:, None])
        else:
            tl.store(address, state, mask=live[:, None])
        query = tl.load(Q + token_head * DK + k_col).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * (DK**-0.5)
        value = tl.sum(state * query[None, :], axis=1)
        tl.store(OUT + token_head * DV + v_row, value, mask=v_row < DV)


def _verify_conv(raw, weight, cache, slots, intermediate_rows, width):
    """Keep the committed window intact until the executor selects an accepted candidate."""
    batch, channels = slots.numel(), raw.shape[-1]
    windows = cache.conv.index_select(0, slots.clamp_min(0).long())
    local = torch.arange(batch, device=slots.device, dtype=slots.dtype)
    local = torch.where(slots >= 0, local, -1)
    rows = intermediate_rows.long()
    candidates = raw.reshape(batch, width, channels)
    outputs = []
    for step in range(width):
        token = candidates[:, step].clone(memory_format=torch.contiguous_format)
        torch.ops.trtllm.causal_conv1d_update(
            token.unsqueeze(-1), windows, weight, None, True, None, local, -1
        )
        cache.intermediate_conv_window[:, step].index_copy_(0, rows, windows)
        outputs.append(token)
    return torch.stack(outputs, dim=1).flatten(0, 1)


def _prefill(q, k, v, log_decay, beta, pool, slots, resumed, bounds, *, use_qk_l2norm=True):
    tokens, heads, key_dim = q.shape
    steps = v.shape[1]
    queries = q.new_zeros(tokens, steps, heads, key_dim)
    queries[:, -1] = q
    gates = log_decay.new_zeros(tokens, steps, heads)
    gates[:, 0] = log_decay
    initial = torch.where(resumed[:, None, None, None].bool(), pool[slots], 0.0)
    local_slots = torch.arange(slots.numel(), device=slots.device, dtype=torch.int64)
    output = fused_recurrent_gated_delta_rule_update(
        q=queries.flatten(0, 1).unsqueeze(0),
        k=k.flatten(0, 1).unsqueeze(0),
        v=v.flatten(0, 1).unsqueeze(0),
        g=gates.flatten(0, 1).unsqueeze(0),
        beta=beta.flatten(0, 1).float().unsqueeze(0),
        scale=key_dim**-0.5,
        initial_state_source=initial,
        initial_state_indices=local_slots,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        cu_seqlens=bounds * steps,
    )
    pool[slots] = initial
    return output.squeeze(0).unflatten(0, (tokens, steps))[:, -1]


def gdp_mixer(
    core,
    layer,
    x,
    md,
    layer_idx,
    *,
    step: GdpStep | None = None,
    projection: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    qbuf=None,
):
    from .ops import act_quant

    if projection is None:
        if x.shape[0] == 0:
            return x.new_empty((0, core.gdp_v))
        projection = core.mm(x, layer["gdp_in"])
    elif projection.shape[0] == 0:
        return out_buf if out_buf is not None else projection.new_empty((0, core.gdp_v))
    total_rows = projection.shape[0]
    cache = md.kv_cache_manager.mamba_layer_cache(layer_idx)
    if getattr(cache, "replay", None) is None:
        return _recurrent_rows(
            core,
            layer,
            projection,
            md,
            cache,
            md.seq_lens.shape[0],
            out_buf=out_buf,
            plan=layer.get("plan_gdp_out") if (out_buf is None and qbuf is None) else None,
            qbuf=qbuf,
            row_offset=0,
            pad_row=total_rows,
        )
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    decodes = md.seq_lens.shape[0] - contexts
    plan_g = layer.get("plan_gdp_out")
    from .gdp_replay import _DIRECT_EPILOGUE_MAX_M, _DIRECT_EPILOGUE_NVFP4

    if (
        qbuf is None
        and out_buf is None
        and contexts
        and decodes
        and plan_g is not None
        and plan_g.kind == act_quant.NVFP4
        and plan_g.wants(total_rows)
        and not core.batch_invariant
        and core.gdp_dv == 64
        and projection.is_cuda
        and projection.device.index == torch.cuda.current_device()
        and torch.cuda.get_device_capability(projection.device)[0] == 10
        and projection.dtype == torch.bfloat16
        and (projection.stride(0) * 2) % 16 == 0
        and layer["gdp_norm"].data_ptr() % 16 == 0
    ):
        qbuf = act_quant.buffers(plan_g, total_rows, core.gdp_v, projection.device)
    pure_plan = (
        plan_g if (out_buf is None and qbuf is None and not (contexts and decodes)) else None
    )
    full_out = (
        out_buf
        if out_buf is not None
        else (
            projection.new_empty((total_rows, core.gdp_v))
            if (contexts and decodes)
            else None
        )
    )
    dec_buf = full_out[ctx_tokens:] if full_out is not None else None
    decoded = (
        gdp_replay_decode(
            core,
            layer,
            projection[ctx_tokens:],
            cache,
            decodes,
            out_buf=dec_buf,
            plan=pure_plan if not contexts else None,
            qbuf=qbuf,
            row_offset=ctx_tokens,
            pad_row=total_rows,
        )
        if decodes
        else None
    )
    if not contexts:
        if full_out is not None and decoded.data_ptr() != full_out.data_ptr():
            full_out.copy_(decoded)
            if qbuf is not None and getattr(decoded, act_quant._ATTR, None) is qbuf:
                act_quant.attach(full_out, qbuf)
            return full_out
        return decoded
    ctx_buf = full_out[:ctx_tokens] if full_out is not None else None
    seed_ring = not cache.replay.own_slots
    dec_ok = (not decodes) or (
        qbuf is not None and getattr(decoded, act_quant._ATTR, None) is qbuf
    )
    prefilled = _recurrent_rows(
        core,
        layer,
        projection[:ctx_tokens],
        md,
        cache,
        contexts,
        out_buf=ctx_buf,
        seed_ring=seed_ring,
        plan=pure_plan if not decodes else None,
        qbuf=qbuf if dec_ok else None,
        row_offset=0,
        pad_row=-1 if (decodes and dec_ok) else total_rows,
    )
    if full_out is None:
        return prefilled
    if prefilled.data_ptr() != ctx_buf.data_ptr():
        ctx_buf.copy_(prefilled)
    if decodes and decoded.data_ptr() != dec_buf.data_ptr():
        dec_buf.copy_(decoded)
    if qbuf is not None and dec_ok:
        ctx_ok = getattr(prefilled, act_quant._ATTR, None) is qbuf
        if ctx_ok:
            act_quant.attach(full_out, qbuf)
    return full_out


def _recurrent_rows(
    core,
    layer,
    projection,
    md,
    cache,
    num_rows,
    out_buf=None,
    *,
    seed_ring=False,
    plan=None,
    qbuf=None,
    row_offset: int = 0,
    pad_row: int | None = None,
):
    """Conv, recurrence and gated RMSNorm of the first ``num_rows`` requests' rows."""
    gate, raw, beta, time = projection.split(
        (core.gdp_v, core.gdp_conv, core.m * core.gdp_heads, core.gdp_heads), dim=-1
    )
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    meta = md.mamba_metadata
    slots = meta.state_indices[:num_rows]
    decodes = slots.shape[0] - contexts
    tokens_per_decode = generation_width(projection.shape[0] - ctx_tokens, decodes)
    rows = raw
    longest = 0
    cu_cpu = None
    if contexts:
        ctx_lens_cpu = md.seq_lens[:contexts]
        lens_key = (contexts, ctx_tokens, tuple(ctx_lens_cpu.tolist()), raw.device)
        ctx_cache = getattr(md, "_gdp_ctx_cu_cache", None)
        if ctx_cache is not None and ctx_cache[0] == lens_key:
            longest, cu_cpu, compact_chunks = ctx_cache[1], ctx_cache[2], ctx_cache[3]
        else:
            longest = int(ctx_lens_cpu.max())
            compact_chunks = None
            if not core.batch_invariant:
                cu_cpu = torch.zeros(contexts + 1, dtype=torch.int32)
                torch.cumsum(ctx_lens_cpu.to(dtype=torch.int32), 0, out=cu_cpu[1:])
                compact_chunks = build_compact_conv_chunks(ctx_lens_cpu, longest, raw.device)
            md._gdp_ctx_cu_cache = (lens_key, longest, cu_cpu, compact_chunks)
        offsets = meta.query_start_loc[: contexts + 1]
        resumed = meta.has_initial_states[:contexts]
        conv_scratch = getattr(md, "_gdp_conv_scratch", None)
        if (
            conv_scratch is None
            or conv_scratch.shape[0] < ctx_tokens
            or conv_scratch.shape[1] != raw.shape[1]
            or conv_scratch.dtype != raw.dtype
            or conv_scratch.device != raw.device
        ):
            conv_scratch = torch.empty(
                (ctx_tokens, raw.shape[1]), dtype=raw.dtype, device=raw.device
            )
            md._gdp_conv_scratch = conv_scratch
        convolved = conv_scratch[:ctx_tokens]
        ring_dst = getattr(cache, "conv_ring", None) if seed_ring else None
        qk_start = core.m * core.gdp_heads * core.gdp_dv
        want_fused_qk_l2 = (
            (not core.batch_invariant)
            and can_use_chunked_qk_l2norm(convolved, cache.temporal, longest)
            and can_fuse_conv_qk_l2norm(
                raw[:ctx_tokens], layer["gdp_conv"], cache.conv, convolved, qk_start, core.gdp_dk
            )
        )
        used_fast_conv = (not core.batch_invariant) and fast_causal_conv1d_fwd(
            raw[:ctx_tokens],
            layer["gdp_conv"],
            cache.conv,
            offsets,
            slots[:contexts],
            resumed,
            convolved,
            longest,
            conv_ring=ring_dst,
            compact_chunks=compact_chunks,
            qk_start=qk_start if want_fused_qk_l2 else -1,
            dk=core.gdp_dk if want_fused_qk_l2 else 0,
        )
        qk_l2normed = bool(used_fast_conv and want_fused_qk_l2)
        if not used_fast_conv:
            torch.ops.trtllm.causal_conv1d_fwd(
                raw[:ctx_tokens].T,
                layer["gdp_conv"],
                None,
                cache.conv,
                offsets,
                slots[:contexts],
                resumed,
                True,
                -1,
                convolved.T,
            )
            if seed_ring:
                seed_conv_ring(cache, slots[:contexts])
        rows = convolved
    else:
        qk_l2normed = False
    if decodes:
        tail = raw[ctx_tokens:]
        if tokens_per_decode > 1:
            intermediate_rows = md.kv_cache_manager.intermediate_state_indices[:decodes]
            tail = _verify_conv(
                tail,
                layer["gdp_conv"],
                cache,
                slots[contexts:],
                intermediate_rows,
                tokens_per_decode,
            )
        else:
            torch.ops.trtllm.causal_conv1d_update(
                tail.unsqueeze(-1),
                cache.conv,
                layer["gdp_conv"],
                None,
                True,
                None,
                slots[contexts:],
                -1,
            )
    h, m, dv, dk = core.gdp_heads, core.m, core.gdp_dv, core.gdp_dk
    if (
        not core.batch_invariant
        and time.is_cuda
        and time.stride(-1) == 1
        and beta.stride(-1) == 1
        and projection.shape[0] > 0
    ):
        log_decay, g_lin, beta = _fused_decay_beta(
            time, beta, layer["gdp_a_log"], layer["gdp_dt_bias"], core.gdp_g_clamp_value, m, h
        )
    else:
        log_decay = -layer["gdp_a_log"].float().exp() * F.softplus(
            time.float() + layer["gdp_dt_bias"]
        )
        log_decay = log_decay.clamp_min(-core.gdp_g_clamp_value)
        g_lin = None
        beta = beta.sigmoid().view(-1, m, h)
    out = None if (contexts and not decodes) else projection.new_empty((projection.shape[0], h, dv))
    if contexts:
        vc, kc, qc = convolved.split((m * h * dv, m * h * dk, h * dk), dim=-1)
        vc = vc.reshape(-1, m, h, dv)
        kc = kc.reshape(-1, m, h, dk)
        qc = qc.reshape(-1, h, dk)
        prefilled = None
        use_qk_l2 = not qk_l2normed
        if not core.batch_invariant:
            prefilled = try_cake_prefill_native(
                qc,
                kc,
                vc,
                log_decay[:ctx_tokens],
                beta[:ctx_tokens],
                cache.temporal,
                slots[:contexts],
                resumed,
                offsets,
                meta.use_initial_states,
                cu_seqlens_cpu=cu_cpu,
                longest=longest,
                g_lin=g_lin[:ctx_tokens] if g_lin is not None else None,
                use_qk_l2norm=use_qk_l2,
            )
        if prefilled is None and not core.batch_invariant:
            native_ctx = (qc, kc, vc, log_decay[:ctx_tokens], beta[:ctx_tokens], cache.temporal)
            if supports_chunked_prefill(*native_ctx, longest):
                prefilled = chunked_prefill(
                    *native_ctx,
                    slots[:contexts],
                    resumed,
                    offsets,
                    meta.use_initial_states,
                    cu_seqlens_cpu=cu_cpu,
                    longest=longest,
                    g_lin=g_lin[:ctx_tokens] if g_lin is not None else None,
                    skip_zero=False,
                    use_qk_l2norm=use_qk_l2,
                )
        if prefilled is None:
            pool, pool_slots = cache.temporal, slots[:contexts]
            using_scratch = False
            if pool.dtype != torch.float32:
                scratch_info = getattr(md, "_gdp_fp32_scratch", None)
                if (
                    scratch_info is not None
                    and scratch_info[0] == contexts
                    and scratch_info[1].shape[1:] == pool.shape[1:]
                ):
                    pool_scratch, scratch_slots = scratch_info[1], scratch_info[2]
                else:
                    pool_scratch = torch.empty(
                        (contexts, *pool.shape[1:]), dtype=torch.float32, device=pool.device
                    )
                    scratch_slots = torch.arange(contexts, dtype=torch.int32, device=pool.device)
                    md._gdp_fp32_scratch = (contexts, pool_scratch, scratch_slots)
                gather_state_to_fp32(
                    pool, pool_scratch, pool_slots, resumed, bool(meta.use_initial_states)
                )
                pool = pool_scratch
                pool_slots = scratch_slots
                using_scratch = True
            context = (qc, kc, vc, log_decay[:ctx_tokens], beta[:ctx_tokens], pool)
            if not core.batch_invariant and supports_chunked_prefill(*context, longest):
                prefilled = chunked_prefill(
                    *context,
                    pool_slots,
                    resumed,
                    offsets,
                    meta.use_initial_states,
                    cu_seqlens_cpu=cu_cpu,
                    longest=longest,
                    g_lin=g_lin[:ctx_tokens] if g_lin is not None else None,
                    skip_zero=using_scratch,
                    use_qk_l2norm=use_qk_l2,
                )
            if prefilled is None:
                if (not qk_l2normed) and supports_ordered_prefill(*context):
                    prefilled = ordered_prefill(
                        *context,
                        pool_slots.long(),
                        resumed,
                        meta.query_start_loc_long[: contexts + 1],
                    )
                else:
                    prefilled = _prefill(
                        *context,
                        pool_slots.long(),
                        resumed,
                        meta.query_start_loc_long[: contexts + 1],
                        use_qk_l2norm=use_qk_l2,
                    )
            if using_scratch:
                scatter_fp32_to_state(pool, cache.temporal, slots[:contexts])
        if out is None:
            out = prefilled
        else:
            out[:ctx_tokens] = prefilled
    if decodes:
        vd, kd, qd = tail.split((m * h * dv, m * h * dk, h * dk), dim=-1)
        vd = vd.reshape(-1, m, h, dv)
        kd = kd.reshape(-1, m, h, dk)
        qd = qd.reshape(-1, h, dk)
        state = cache.temporal
        intermediate = cache.intermediate_ssm if tokens_per_decode > 1 else None
        g_dec = g_lin[ctx_tokens:] if g_lin is not None else log_decay[ctx_tokens:].exp()
        _decode_update[(decodes, h, triton.cdiv(dv, 8))](
            qd.contiguous(),
            kd.contiguous(),
            vd.contiguous(),
            g_dec.contiguous(),
            beta[ctx_tokens:].contiguous(),
            state,
            slots[contexts:],
            out[ctx_tokens:],
            intermediate,
            intermediate_rows if tokens_per_decode > 1 else None,
            state.stride(0),
            state.stride(1),
            intermediate.stride(0) if intermediate is not None else 0,
            intermediate.stride(1) if intermediate is not None else 0,
            tokens_per_decode,
            m,
            h,
            dk,
            dv,
            8,
        )
    normed = _try_nc_gated_rmsnorm(
        out,
        gate,
        layer["gdp_norm"],
        core,
        out_buf=out_buf,
        plan=plan,
        qbuf=qbuf,
        row_offset=row_offset,
        pad_row=pad_row,
    )
    if normed is not None:
        return normed
    if supports_gated_rmsnorm(out, gate, layer["gdp_norm"]):
        return gated_rmsnorm(out, gate, layer["gdp_norm"], core.gdp_eps)
    gated = out.float() * F.silu(gate.float().reshape_as(out))
    normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + core.gdp_eps)
    return (normalized.flatten(1) * layer["gdp_norm"].float()).to(projection.dtype)
