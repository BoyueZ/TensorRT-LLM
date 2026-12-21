# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP with packed prefill substeps and indexed per-request decode state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from .attention_metadata import generation_width
from .ops.gdp_norm import gated_rmsnorm, gated_rmsnorm_fp8_sm90, supports_gated_rmsnorm
from .ops.gemm.mxfp8_sm90 import quant_fp8_1x128_colmajor_into
from .ops.gdp_recurrent import ordered_prefill, supports_ordered_prefill
from .ops.ssm.causal_conv import causal_conv_prefill, causal_conv_update
from .ops.ssm.gdp import gdp_decode, gdp_recurrent
from .ops.ssm.gdp_conv_prefill_sm90 import fast_causal_conv1d_fwd_sm90
from .ops.ssm.gdp_sm90 import (
    can_chunked_gdp_prefill_sm90,
    chunked_gdp_prefill_sm90,
    fused_decay_beta,
    fused_verify_conv_sm90,
    gdp_conv_decode_sm90,
    gdp_decode_strided,
    gdp_decode_strided_inline_db_sm90,
)


def _verify_conv(
    raw: torch.Tensor,
    weight: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    intermediate_rows: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Keep the committed window intact until the executor selects an accepted candidate."""
    batch, channels = slots.numel(), raw.shape[-1]
    windows = cache.conv.index_select(0, slots.clamp_min(0).long())
    local = torch.arange(batch, device=slots.device, dtype=slots.dtype)
    local = torch.where(slots >= 0, local, -1)
    rows = intermediate_rows.long()
    candidates = raw.reshape(batch, width, channels)
    outputs = []
    for step in range(width):
        # causal_conv1d_update overwrites its input with the convolved result.
        token = candidates[:, step].clone(memory_format=torch.contiguous_format)
        causal_conv_update(token.unsqueeze(-1), weight, windows, local)
        cache.intermediate_conv_window[:, step].index_copy_(0, rows, windows)
        outputs.append(token)
    return torch.stack(outputs, dim=1).flatten(0, 1)


def _prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    tokens, heads, key_dim = q.shape
    steps = v.shape[1]
    queries = q.new_zeros(tokens, steps, heads, key_dim)
    queries[:, -1] = q
    # The first Householder update applies the token's log decay. The other
    # updates retain all prior state. Pass log gates directly to avoid an
    # epsilon offset when converting very small linear gates back to logs.
    gates = log_decay.new_zeros(tokens, steps, heads)
    gates[:, 0] = log_decay
    initial = torch.where(resumed[:, None, None, None].bool(), pool[slots].float(), 0.0)
    # The recurrent op reads and writes a contiguous [request, head, V, K] pool.
    # The cache manager may expose a strided plane, so scatter the final states back.
    local_slots = torch.arange(slots.numel(), device=slots.device, dtype=torch.int64)
    output = gdp_recurrent(
        q=queries.flatten(0, 1).unsqueeze(0),
        k=k.flatten(0, 1).unsqueeze(0),
        v=v.flatten(0, 1).unsqueeze(0),
        g=gates.flatten(0, 1).unsqueeze(0),
        beta=beta.flatten(0, 1).float().unsqueeze(0),
        scale=key_dim**-0.5,
        state=initial,
        slots=local_slots,
        cu_seqlens=bounds * steps,
    )
    pool[slots] = initial.to(pool.dtype)
    return output.squeeze(0).unflatten(0, (tokens, steps))[:, -1]


@dataclass(frozen=True)
class GdpStep:
    contexts: int
    ctx_tokens: int
    decodes: int
    width: int
    slots: torch.Tensor
    resumed: torch.Tensor | None
    bounds: torch.Tensor | None
    long_bounds: torch.Tensor | None
    intermediate_rows: torch.Tensor | None
    longest_context: int = 0
    virt_bounds: torch.Tensor | None = None
    fla_chunk_indices: torch.Tensor | None = None
    fla_chunk_indices_16: torch.Tensor | None = None
    fla_chunk_offsets: torch.Tensor | None = None
    active_long_seqs: int = 0


def prepare_gdp_step(md: Any, n_rows: int, m: int = 1) -> GdpStep:
    """Read host-side batch geometry once, before a Target's captured forward."""
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    meta = md.mamba_metadata
    slots = meta.state_indices[: md.seq_lens.shape[0]]
    decodes = slots.shape[0] - contexts
    width = generation_width(n_rows - ctx_tokens, decodes)
    ctx_lens = md.seq_lens[:contexts] if contexts else None
    longest = int(ctx_lens.max()) if contexts else 0
    long_bounds = meta.query_start_loc_long[: contexts + 1] if contexts else None
    virt_bounds = (long_bounds * m) if (long_bounds is not None and m > 1) else long_bounds
    fla_chunk_indices = None
    fla_chunk_indices_16 = None
    fla_chunk_offsets = None
    active_long_seqs = 0
    if contexts and long_bounds is not None and longest >= 128 and not torch.cuda.is_current_stream_capturing():
        lens_list = ctx_lens.tolist() if hasattr(ctx_lens, "tolist") else [int(x) for x in ctx_lens]
        min_active = max(64, longest // 4)
        active_long_seqs = sum(1 for x in lens_list if int(x) >= min_active)
        pairs = []
        pairs16 = []
        offsets = [0]
        for req_i, seq_len in enumerate(lens_list):
            vlen = int(seq_len) * m
            n_chunks = (vlen + 63) // 64
            offsets.append(offsets[-1] + n_chunks)
            for chunk_i in range(n_chunks):
                pairs.append((req_i, chunk_i))
            n_chunks16 = (vlen + 15) // 16
            for chunk_i in range(n_chunks16):
                pairs16.append((req_i, chunk_i))
        if pairs:
            dev = long_bounds.device
            fla_chunk_indices = torch.tensor(pairs, dtype=torch.long, device=dev)
            fla_chunk_indices_16 = torch.tensor(pairs16, dtype=torch.long, device=dev)
            fla_chunk_offsets = torch.tensor(offsets, dtype=torch.long, device=dev)
    return GdpStep(
        contexts,
        ctx_tokens,
        decodes,
        width,
        slots,
        meta.has_initial_states[:contexts] if contexts else None,
        meta.query_start_loc[: contexts + 1] if contexts else None,
        long_bounds,
        md.kv_cache_manager.intermediate_state_indices[:decodes] if decodes and width > 1 else None,
        longest,
        virt_bounds,
        fla_chunk_indices,
        fla_chunk_indices_16,
        fla_chunk_offsets,
        active_long_seqs,
    )


def gdp_mixer(
    core: Any,
    layer: Mapping[str, Any],
    x: torch.Tensor | None,
    md: Any,
    layer_idx: int,
    *,
    step: GdpStep | None = None,
    projection: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    out_fp8_buf: tuple[torch.Tensor, torch.Tensor] | None = None,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_fp8: bool = False,
) -> Any:
    rows = (
        projection.shape[0]
        if projection is not None
        else (x_fp8[0].shape[0] if x_fp8 is not None else x.shape[0])
    )
    if rows == 0:
        if out_fp8_buf is not None:
            return out_fp8_buf
        if out_buf is not None:
            return out_buf[:0]
        src = projection if projection is not None else (x if x is not None else x_fp8[0])
        return src.new_empty((0, core.gdp_v), dtype=core.dtype)
    if projection is None:
        if x_fp8 is not None:
            projection = core.mm_fp8(x_fp8, layer["gdp_in"])
        else:
            projection = core.mm(x, layer["gdp_in"])
    gate, raw, beta, time = projection.split(
        (core.gdp_v, core.gdp_conv, core.m * core.gdp_heads, core.gdp_heads), dim=-1
    )
    step = prepare_gdp_step(md, rows, m=core.m) if step is None else step
    contexts, ctx_tokens, decodes = step.contexts, step.ctx_tokens, step.decodes
    tokens_per_decode, slots = step.width, step.slots
    cache = md.kv_cache_manager.mamba_layer_cache(layer_idx)
    replay_k = getattr(cache, "replay_k", None)
    use_replay_verify = tokens_per_decode > 1 and replay_k is not None
    convolved = None
    tail = None
    h, m, dv, dk = core.gdp_heads, core.m, core.gdp_dv, core.gdp_dk
    fused_conv_dec = False
    out = None
    if (
        not core.batch_invariant
        and not use_replay_verify
        and contexts == 0
        and decodes > 0
        and decodes * h <= 64
        and time.is_cuda
        and time.stride(-1) == 1
        and beta.stride(-1) == 1
    ):
        out = projection.new_empty((rows, h, dv))
        fused_conv_dec = gdp_conv_decode_sm90(
            raw,
            layer["gdp_conv"],
            cache.conv,
            cache.intermediate_conv_window if tokens_per_decode > 1 else None,
            time,
            beta,
            layer["gdp_a_log"],
            layer["gdp_dt_bias"],
            core.gdp_g_clamp_value,
            cache.temporal,
            slots,
            out,
            cache.intermediate_ssm if tokens_per_decode > 1 else None,
            step.intermediate_rows if tokens_per_decode > 1 else None,
            tokens_per_decode,
            m,
            h,
            dk,
            dv,
        )

    if not fused_conv_dec:
        if contexts:
            offsets = step.bounds
            resumed = step.resumed
            raw_ctx = raw[:ctx_tokens]
            if torch.cuda.is_current_stream_capturing():
                convolved = torch.empty_like(raw_ctx, memory_format=torch.contiguous_format)
            else:
                conv_buf = getattr(core, "_gdp_conv_scratch", None)
                if (
                    conv_buf is None
                    or conv_buf.device != raw_ctx.device
                    or conv_buf.dtype != raw_ctx.dtype
                    or conv_buf.shape[1] != raw_ctx.shape[1]
                    or conv_buf.shape[0] < ctx_tokens
                ):
                    conv_buf = torch.empty_like(raw_ctx, memory_format=torch.contiguous_format)
                    core._gdp_conv_scratch = conv_buf
                convolved = conv_buf[:ctx_tokens]
            if core.batch_invariant or not fast_causal_conv1d_fwd_sm90(
                raw_ctx,
                layer["gdp_conv"],
                cache.conv,
                offsets,
                slots[:contexts],
                resumed,
                convolved,
                step.longest_context,
            ):
                causal_conv_prefill(
                    raw_ctx.T,
                    layer["gdp_conv"],
                    cache.conv,
                    offsets,
                    slots[:contexts],
                    resumed,
                    convolved.T,
                )
        if decodes:
            tail = raw[ctx_tokens:]
            if tokens_per_decode > 1:
                intermediate_rows = step.intermediate_rows
                fused = (
                    None
                    if core.batch_invariant
                    else fused_verify_conv_sm90(
                        tail,
                        layer["gdp_conv"],
                        cache.conv,
                        cache.intermediate_conv_window,
                        slots[contexts:],
                        intermediate_rows,
                        tokens_per_decode,
                    )
                )
                tail = (
                    fused
                    if fused is not None
                    else _verify_conv(
                        tail,
                        layer["gdp_conv"],
                        cache,
                        slots[contexts:],
                        intermediate_rows,
                        tokens_per_decode,
                    )
                )
            else:
                causal_conv_update(tail.unsqueeze(-1), layer["gdp_conv"], cache.conv, slots[contexts:])

        inline_dec_db = (
            not core.batch_invariant
            and 0 < decodes <= 64
            and time.is_cuda
            and time.stride(-1) == 1
            and beta.stride(-1) == 1
        )
        inline_ctx_db = (
            not core.batch_invariant
            and contexts > 0
            and time.is_cuda
            and time.stride(-1) == 1
            and beta.stride(-1) == 1
            and can_chunked_gdp_prefill_sm90(convolved.dtype, dk, dv, cache.temporal, step.longest_context)
        )
        log_decay = g_lin = beta_proc = None
        log_decay_d = g_lin_d = beta_d = None
        if not inline_ctx_db and (not inline_dec_db or contexts > 0):
            if (
                not core.batch_invariant
                and time.is_cuda
                and time.stride(-1) == 1
                and beta.stride(-1) == 1
            ):
                log_decay, g_lin, beta_proc = fused_decay_beta(
                    time, beta, layer["gdp_a_log"], layer["gdp_dt_bias"], core.gdp_g_clamp_value, m, h
                )
            else:
                log_decay = -layer["gdp_a_log"].float().exp() * F.softplus(
                    time.float() + layer["gdp_dt_bias"]
                )
                log_decay = log_decay.clamp_min(-core.gdp_g_clamp_value)
                beta_proc = beta.sigmoid().view(-1, m, h)
        elif inline_ctx_db and decodes > 0 and not inline_dec_db:
            log_decay_d, g_lin_d, beta_d = fused_decay_beta(
                time[ctx_tokens:],
                beta[ctx_tokens:],
                layer["gdp_a_log"],
                layer["gdp_dt_bias"],
                core.gdp_g_clamp_value,
                m,
                h,
            )

        out = None if (contexts and not decodes) else projection.new_empty((rows, h, dv))
        if contexts:
            assert convolved is not None
            vc, kc, qc = convolved.split((m * h * dv, m * h * dk, h * dk), dim=-1)
            vc, kc, qc = vc.reshape(-1, m, h, dv), kc.reshape(-1, m, h, dk), qc.reshape(-1, h, dk)
            prefilled = None
            if not core.batch_invariant:
                prefilled = chunked_gdp_prefill_sm90(
                    qc,
                    kc,
                    vc,
                    None if inline_ctx_db else log_decay[:ctx_tokens],
                    None if inline_ctx_db else beta_proc[:ctx_tokens],
                    cache.temporal,
                    slots[:contexts],
                    resumed,
                    step.long_bounds,
                    step.longest_context,
                    virt_bounds=step.virt_bounds,
                    out_buf=out[:ctx_tokens] if out is not None else None,
                    raw_time=time[:ctx_tokens] if inline_ctx_db else None,
                    raw_beta=beta[:ctx_tokens] if inline_ctx_db else None,
                    a_log=layer["gdp_a_log"] if inline_ctx_db else None,
                    dt_bias=layer["gdp_dt_bias"] if inline_ctx_db else None,
                    g_clamp=core.gdp_g_clamp_value,
                    chunk_indices=step.fla_chunk_indices,
                    chunk_indices_16=step.fla_chunk_indices_16,
                    chunk_offsets=step.fla_chunk_offsets,
                    active_long_seqs=step.active_long_seqs,
                )
            if prefilled is None:
                if log_decay is None:
                    log_decay, g_lin, beta_proc = fused_decay_beta(
                        time, beta, layer["gdp_a_log"], layer["gdp_dt_bias"], core.gdp_g_clamp_value, m, h
                    )
                ctx_args = (qc, kc, vc, log_decay[:ctx_tokens], beta_proc[:ctx_tokens], cache.temporal)
                if not core.batch_invariant and supports_ordered_prefill(*ctx_args):
                    prefilled = ordered_prefill(
                        *ctx_args, slots[:contexts].long(), resumed, step.long_bounds
                    )
                else:
                    prefilled = _prefill(
                        *ctx_args, slots[:contexts].long(), resumed, step.long_bounds
                    )
            if out is None:
                out = prefilled
            elif prefilled.data_ptr() != out[:ctx_tokens].data_ptr():
                out[:ctx_tokens] = prefilled

        if decodes:
            assert tail is not None
            vd, kd, qd = tail.split((m * h * dv, m * h * dk, h * dk), dim=-1)
            vd, kd, qd = vd.reshape(-1, m, h, dv), kd.reshape(-1, m, h, dk), qd.reshape(-1, h, dk)
            state = cache.temporal
            intermediate = cache.intermediate_ssm if tokens_per_decode > 1 else None
            if use_replay_verify:
                from .ops.ssm.gdp_cute_sm90 import gdp_decode_replay_verify_cute_sm90

                ok = gdp_decode_replay_verify_cute_sm90(
                    qd,
                    kd,
                    vd,
                    time[ctx_tokens:],
                    beta[ctx_tokens:],
                    layer["gdp_a_log"],
                    layer["gdp_dt_bias"],
                    core.gdp_g_clamp_value,
                    state,
                    slots[contexts:],
                    out[ctx_tokens:],
                    replay_k,
                    cache.replay_v,
                    cache.replay_g,
                    cache.replay_beta,
                    step.intermediate_rows,
                    tokens_per_decode,
                )
                if not ok:
                    ok = gdp_decode_replay_verify_cute_sm90(
                        qd.contiguous(),
                        kd.contiguous(),
                        vd.contiguous(),
                        time[ctx_tokens:].contiguous(),
                        beta[ctx_tokens:].contiguous(),
                        layer["gdp_a_log"].contiguous(),
                        layer["gdp_dt_bias"].contiguous(),
                        core.gdp_g_clamp_value,
                        state,
                        slots[contexts:].contiguous(),
                        out[ctx_tokens:],
                        replay_k,
                        cache.replay_v,
                        cache.replay_g,
                        cache.replay_beta,
                        step.intermediate_rows.contiguous(),
                        tokens_per_decode,
                    )
                if not ok:
                    raise RuntimeError("SM90 CuTe GDP replay verify kernel rejected tensor layout")
            elif inline_dec_db and qd.is_cuda:
                gdp_decode_strided_inline_db_sm90(
                    qd,
                    kd,
                    vd,
                    time[ctx_tokens:],
                    beta[ctx_tokens:],
                    layer["gdp_a_log"],
                    layer["gdp_dt_bias"],
                    core.gdp_g_clamp_value,
                    state,
                    slots[contexts:],
                    out[ctx_tokens:],
                    intermediate,
                    step.intermediate_rows if tokens_per_decode > 1 else None,
                    tokens_per_decode,
                )
            elif not core.batch_invariant and qd.is_cuda:
                if g_lin_d is not None:
                    g_dec, b_dec = g_lin_d, beta_d
                else:
                    g_dec = g_lin[ctx_tokens:] if g_lin is not None else log_decay[ctx_tokens:].exp().contiguous()
                    b_dec = beta_proc[ctx_tokens:]
                gdp_decode_strided(
                    qd,
                    kd,
                    vd,
                    g_dec,
                    b_dec,
                    state,
                    slots[contexts:],
                    out[ctx_tokens:],
                    intermediate,
                    step.intermediate_rows if tokens_per_decode > 1 else None,
                    tokens_per_decode,
                )
            else:
                g_dec = g_lin[ctx_tokens:] if g_lin is not None else log_decay[ctx_tokens:].exp().contiguous()
                b_dec = beta_proc[ctx_tokens:] if beta_proc is not None else beta[ctx_tokens:]
                gdp_decode(
                    qd.contiguous(),
                    kd.contiguous(),
                    vd.contiguous(),
                    g_dec.contiguous(),
                    b_dec.contiguous(),
                    state,
                    slots[contexts:],
                    out[ctx_tokens:],
                    intermediate,
                    step.intermediate_rows if tokens_per_decode > 1 else None,
                    tokens_per_decode,
                )

    if not core.batch_invariant and supports_gated_rmsnorm(out, gate, layer["gdp_norm"]):
        if out_fp8_buf is not None:
            fp8 = gated_rmsnorm_fp8_sm90(
                out, gate, layer["gdp_norm"], core.gdp_eps, out_fp8=out_fp8_buf
            )
            if fp8 is not None:
                return fp8
        elif return_fp8 and out_buf is None:
            fp8 = gated_rmsnorm_fp8_sm90(out, gate, layer["gdp_norm"], core.gdp_eps)
            if fp8 is not None:
                return fp8
        if out_fp8_buf is None:
            return gated_rmsnorm(out, gate, layer["gdp_norm"], core.gdp_eps, out=out_buf)
    gated = out.float() * F.silu(gate.float().reshape_as(out))
    normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + core.gdp_eps)
    res = (normalized.flatten(1) * layer["gdp_norm"].float()).to(projection.dtype)
    if out_fp8_buf is not None:
        quant_fp8_1x128_colmajor_into(res, out_fp8_buf[0], out_fp8_buf[1])
        return out_fp8_buf
    if out_buf is not None:
        out_buf.copy_(res)
        return out_buf
    return res
