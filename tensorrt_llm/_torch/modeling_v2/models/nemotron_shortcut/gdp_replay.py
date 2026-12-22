# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP decode rows through the replay op: conv, gates, recurrence and gated RMSNorm in one call.

The op reads the in_proj output in place: the gate z, the conv channels V | K | Q and the gate
logits b | a are column windows of the same rows. Only the decay logits change before the call:
they are clamped so that the log decay keeps the layer's floor, which the op does not apply.
"""

import os

import torch

_INLINE_CLAMP = os.environ.get("TLLM_SHORTCUT_GDP_INLINE_CLAMP", "1") == "1"
_INLINE_NVFP4 = os.environ.get("TLLM_SHORTCUT_GDP_INLINE_NVFP4", "1") == "1"
_DIRECT_EPILOGUE_NVFP4 = os.environ.get("TLLM_SHORTCUT_GDP_DIRECT_NVFP4", "1") == "1"
_DIRECT_EPILOGUE_MAX_M = int(os.environ.get("TLLM_SHORTCUT_GDP_DIRECT_MAX_M", "512"))
_SM107_FUSED_MAX_ITEMS = int(os.environ.get("TLLM_SHORTCUT_GDP_SM107_FUSED_MAX_ITEMS", "-1"))


def decay_logit_bound(a_log: torch.Tensor, dt_bias: torch.Tensor, clamp) -> torch.Tensor:
    """Largest BF16 decay logit ``a`` with ``-exp(a_log) * softplus(a + dt_bias) >= -clamp``.

    Clamping ``a`` to this bound before the op leaves every log decay at or above ``-clamp``;
    a clamped decay lands within one BF16 step of the floor, where it scales the state by
    about exp(-clamp). The bound is rounded towards minus infinity.
    """
    if clamp is None:
        return torch.full_like(a_log, float("inf"), dtype=torch.bfloat16)
    target = float(clamp) * torch.exp(-a_log.double())
    # softplus^-1(y) = y + log(1 - exp(-y)), the identity above the softplus threshold.
    bound = target + torch.log(-torch.expm1(-target)) - dt_bias.double()
    rounded = bound.to(torch.bfloat16)
    bits = rounded.view(torch.int16)
    value = rounded.double()
    above = value > bound
    step_down = torch.where(value > 0, bits - 1, bits + 1)
    step_down = torch.where(value == 0, torch.full_like(bits, -32767), step_down)
    return torch.where(above, step_down, bits).view(torch.bfloat16)


def prepare_replay_weights(layer: dict, clamp) -> None:
    """Pack the per-layer gate parameters the op takes, once at load."""
    a_log, dt_bias = layer["gdp_a_log"], layer["gdp_dt_bias"]
    layer["gdp_gate_params"] = torch.stack((a_log.float(), dt_bias.float())).contiguous()
    layer["gdp_a_max"] = decay_logit_bound(a_log, dt_bias, clamp)


def gdp_replay_decode(
    core,
    layer,
    projection,
    cache,
    decodes,
    out_buf=None,
    *,
    plan=None,
    qbuf=None,
    row_offset: int = 0,
    pad_row: int | None = None,
):
    """Normalized GDP outputs, BF16 [decodes * T, V * H], of the decode rows of ``projection``.

    ``cache.replay`` holds the rows staged for this step: slot -1 marks CUDA-graph padding and
    dummy requests, whose outputs are zero and whose state is untouched.
    """
    replay = cache.replay
    spec = replay.spec
    tokens = projection.shape[0] // decodes
    if tokens != spec.tokens or decodes > replay.slots.numel():
        raise RuntimeError(
            f"GDP replay was set up for {spec.tokens} tokens and {replay.slots.numel()} rows "
            f"per step, not {tokens} and {decodes}"
        )
    if not replay.compiled_rows and not torch.cuda.is_current_stream_capturing():
        _compile_row_counts(core, layer, projection, cache)
    if not _INLINE_CLAMP:
        value = core.gdp_heads * core.gdp_dv
        conv_end = value + core.gdp_conv
        projection[
            :, conv_end + core.m * core.gdp_heads : conv_end + (core.m + 1) * core.gdp_heads
        ].clamp_(max=layer["gdp_a_max"])
    metadata = (replay.slots, replay.base, replay.hist_len, replay.ring_bank, replay.valid_len)
    return _replay(
        core,
        layer,
        projection,
        cache,
        decodes,
        metadata,
        out_buf=out_buf,
        plan=plan,
        qbuf=qbuf,
        row_offset=row_offset,
        pad_row=pad_row,
    )


def _replay(
    core,
    layer,
    projection,
    cache,
    decodes,
    metadata,
    out_buf=None,
    *,
    plan=None,
    qbuf=None,
    row_offset: int = 0,
    pad_row: int | None = None,
):
    from .ops import act_quant
    from .ops.ssm.gdp_conv_replay import gdp_conv_replay_kernels as gdp_op

    replay = cache.replay
    tokens = projection.shape[0] // decodes
    slots, base, hist_len, ring_bank, valid_len = (words[:decodes] for words in metadata)
    value = core.gdp_heads * core.gdp_dv
    conv_end = value + core.gdp_conv
    rows_here = projection.shape[0]
    normed = (
        out_buf
        if out_buf is not None
        and out_buf.is_contiguous()
        and out_buf.shape == (rows_here, value)
        and out_buf.dtype == projection.dtype
        else projection.new_empty((rows_here, value))
    )
    plan_g = layer.get("plan_gdp_out")
    eff_plan = qbuf.plan if qbuf is not None else (plan if plan is not None else plan_g)
    want_nvfp4 = (
        _INLINE_NVFP4
        and plan_g is not None
        and plan_g.kind == act_quant.NVFP4
        and (
            (qbuf is not None and qbuf.plan.kind == act_quant.NVFP4)
            or plan_g.wants(rows_here)
        )
        and core.gdp_dv == 64
        and (projection[:, :value].stride(0) * 2) % 16 == 0
        and layer["gdp_norm"].data_ptr() % 16 == 0
    )
    use_direct_nvfp4 = (
        want_nvfp4 and _DIRECT_EPILOGUE_NVFP4 and rows_here <= _DIRECT_EPILOGUE_MAX_M
    )
    attach_qbuf = None
    copy_tail_src = None
    if use_direct_nvfp4:
        sf_cols = act_quant.padded_scale_cols(value)
        sf_bytes = act_quant.padded_rows(rows_here) * sf_cols
        can_use_shared_qbuf = (
            qbuf is not None
            and qbuf.plan.kind == act_quant.NVFP4
            and row_offset % 128 == 0
            and (pad_row is None or pad_row == row_offset + rows_here)
            and row_offset + rows_here <= qbuf.data.shape[0]
            and row_offset * sf_cols + sf_bytes <= qbuf.scales.numel()
        )
        if can_use_shared_qbuf:
            sf_start = row_offset * sf_cols
            nvfp4_out = (
                qbuf.plan.scale,
                qbuf.data[row_offset : row_offset + rows_here].view(torch.int32),
                qbuf.scales[sf_start : sf_start + sf_bytes].view(torch.int8),
            )
            attach_qbuf = qbuf
        elif (
            qbuf is None
            and plan is not None
            and plan.kind == act_quant.NVFP4
            and row_offset == 0
            and (pad_row is None or pad_row == rows_here)
        ):
            direct_qbuf = act_quant.buffers(plan, rows_here, value, projection.device)
            nvfp4_out = (
                plan.scale,
                direct_qbuf.data[:rows_here].view(torch.int32),
                direct_qbuf.scales[:sf_bytes].view(torch.int8),
            )
            attach_qbuf = direct_qbuf
        else:
            # Keep the exact pre-compiled direct-epilogue kernel signature on non-128-aligned
            # mixed steps and warmup calls so gdp_conv_replay never JIT-compiles during serving.
            scratch_qbuf = act_quant.buffers(plan_g, rows_here, value, projection.device)
            nvfp4_out = (
                plan_g.scale,
                scratch_qbuf.data[:rows_here].view(torch.int32),
                scratch_qbuf.scales[:sf_bytes].view(torch.int8),
            )
            if (
                qbuf is not None
                and qbuf.plan.kind == act_quant.NVFP4
                and row_offset + rows_here <= qbuf.data.shape[0]
            ):
                copy_tail_src = scratch_qbuf
                attach_qbuf = qbuf
    else:
        nvfp4_out = None
    from .ops.rubin_tcgen05 import is_sm107

    sm107_fused = (
        False
        if (
            _SM107_FUSED_MAX_ITEMS >= 0
            and tokens >= 3
            and decodes * core.gdp_heads > _SM107_FUSED_MAX_ITEMS
            and is_sm107(projection.device)
        )
        else None
    )
    gdp_op.gdp_conv_replay(
        projection[:, value:conv_end],
        projection[:, conv_end : conv_end + (core.m + 1) * core.gdp_heads],
        layer["gdp_conv"],
        cache.conv_ring,
        slots,
        layer["gdp_gate_params"],
        cache.checkpoint,
        cache.k_ring,
        cache.u_ring,
        cache.g_ring,
        slots,
        base,
        hist_len,
        valid_len,
        cache.seed,
        scale=core.gdp_dk**-0.5,
        flush_min=replay.spec.flush_min,
        stochastic_rounding="shared_value" if replay.stochastic else None,
        out=normed.view(decodes, tokens, core.gdp_heads, core.gdp_dv),
        zero_inactive_out=want_nvfp4 and not use_direct_nvfp4,
        fused=sm107_fused,
        hist_bank=ring_bank,
        pdl=True,
        workspace=replay.workspace,
        gated_norm=(
            None
            if (want_nvfp4 and not use_direct_nvfp4)
            else (projection[:, :value], layer["gdp_norm"], core.gdp_eps)
        ),
        gated_norm_placement="epilogue_smem_rows" if use_direct_nvfp4 else None,
        # A PDL-launched out-projection starts its prologue early; its griddepcontrol.wait still
        # waits for the whole op. Kernels launched without PDL are unaffected.
        launch_dependents=True,
        g_clamp=(
            None
            if not _INLINE_CLAMP or core.gdp_g_clamp_value is None
            else float(core.gdp_g_clamp_value)
        ),
        nvfp4_out=nvfp4_out,
    )
    if use_direct_nvfp4:
        if copy_tail_src is not None:
            act_quant.copy_nvfp4_tail(
                copy_tail_src.data[:rows_here],
                copy_tail_src.scales,
                qbuf.data,
                qbuf.scales,
                row_offset,
                rows_here,
                row_offset + rows_here if pad_row is None else pad_row,
            )
        if attach_qbuf is not None:
            act_quant.attach(normed, attach_qbuf)
        return normed
    if want_nvfp4:
        res = gdp_op.gated_rmsnorm(
            normed,
            projection[:, :value],
            layer["gdp_norm"],
            core.gdp_eps,
            out=normed,
            enable_pdl=True,
            plan=None if qbuf is not None else eff_plan,
            qbuf=qbuf,
            row_offset=row_offset,
            pad_row=pad_row,
        )
        if qbuf is not None:
            act_quant.attach(res, qbuf)
        return res
    return normed


def _compile_row_counts(core, layer, projection, cache):
    """Compile the op for every decode row count before serving needs it.

    The op compiles per row count (about 2 s each), and eager mixed steps can run any count.
    These calls stage no live row, so they read and write no state.
    """
    replay = cache.replay
    capacity = replay.slots.numel()
    tokens = replay.spec.tokens
    # Same row pitch as the in_proj output, which the op compiles in.
    rows = projection.new_zeros((capacity * tokens, projection.stride(0)))
    rows = rows[:, : projection.shape[1]]
    idle = (replay.idle_slots,) + (replay.idle_words,) * 4
    plan_g = layer.get("plan_gdp_out")
    for count in range(1, capacity + 1):
        _replay(core, layer, rows[: count * tokens], cache, count, idle, plan=plan_g)
    replay.compiled_rows = True


def seed_conv_ring(cache, slots: torch.Tensor) -> None:
    """Copy the prefill conv window of contexts into conv-ring rows 0..2, oldest first.

    A tracker at zero makes the first decode step read its three taps there.
    """
    rows = slots.long()
    window = cache.conv.index_select(0, rows)
    cache.conv_ring[:, : window.shape[-1]].index_copy_(0, rows, window.transpose(1, 2))
