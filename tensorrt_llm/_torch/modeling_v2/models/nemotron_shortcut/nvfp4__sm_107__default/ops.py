# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin (SM107) specialized FP8 and NVFP4 projection and MoE ops."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ..moe import clamped_relu2, grouped_quantized_experts, soft_clamped_relu2
from ..ops import act_quant
from ..ops.gemm.nvfp4_low_m import activation_table as _nvfp4_activation_table
from ..ops.gemm.nvfp4_low_m import tuned_nvfp4_low_m as _tuned_nvfp4_low_m
from ..ops.gemm.nvfp4_low_m import tuned_nvfp4_preq_low_m as _tuned_nvfp4_preq_low_m
from ..ops.gemm.nvfp4_preq_relu2_quant import (
    tuned_nvfp4_preq_relu2_quant as _tuned_nvfp4_preq_relu2_quant,
)
from ..ops.moe.fused_experts import fused_experts_supported, fused_grouped_experts
from ..ops.rubin_tcgen05 import (
    cublas_scaled_mm_sm107,
    is_tcgen05_supported,
    nvfp4_gemm_fast,
    torch_scaled_mm_sm107,
    tuned_fp8_gemm_sm107,
    tuned_nvfp4_gemm_sm107,
)

__all__ = [
    "quant_plan",
    "Fp8Projection",
    "Nvfp4Projection",
    "grouped_experts",
    "grouped_quantized_experts",
    "MergedOutput",
    "low_m_dispatcher",
    "nvfp4_low_m_available",
]

_FUSED_EXPERTS = os.environ.get("TLLM_SHORTCUT_FUSED_EXPERTS", "1") == "1"
_LOW_M_DENSE = os.environ.get("TLLM_SHORTCUT_LOWM_DENSE", "1") == "1"
_SM107_FP8_WARP_MMA = os.environ.get("TLLM_SHORTCUT_SM107_FP8_MMA", "1") == "1"
_SM107_FP8_MAX_M = 24
_SM107_FP8_MAX_N = 16384
_SM107_FP8_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
_SM107_FP8_OP = "trtllm::shortcut_sm107_fp8_low_m"
_SM107_FP8_PREQ_OP = "trtllm::shortcut_sm107_fp8_preq_low_m"
_SM107_FP8_FAILED: set[tuple[int, int, int, bool]] = set()


def _sm107_fp8_bucket(rows: int) -> int:
    return next((b for b in _SM107_FP8_BUCKETS if b >= rows), -1)


def _sm107_fp8_tuning():
    from tensorrt_llm._torch.autotuner import (
        ConstraintSpec,
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    class Sm107Fp8MmaRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_mma",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x, weight = inputs[0], inputs[1]
            m, k = x.shape
            n = weight.shape[0]
            return [
                t
                for t in warp_mma.candidate_tactics(m, n, k, True)
                if warp_mma.tactic_fits(n, k, t, m=m)
            ]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs
            return warp_mma.low_m_mma_gemm(
                x16=x,
                w_fp8=weight,
                weight_scale=weight_scale,
                input_scale=input_scale,
                fp8_act="quant",
                out_dtype=x.dtype,
                tactic=None if tactic == -1 else tactic,
            )

    class Sm107Fp8CublasRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_cublas",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
            return cublas_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8TorchMmRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_torch_mm",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
            return torch_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8PreqCublasRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_preq_cublas",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale, packed = inputs
            return cublas_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8PreqTorchMmRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_preq_torch_mm",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale, packed = inputs
            return torch_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8PreqMmaRunner(Sm107Fp8MmaRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_preq_mma",)

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            return super().forward(inputs[:4], tactic=tactic, do_preparation=do_preparation, **kwargs)

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_SM107_FP8_BUCKETS,
                map_to_tuning_buckets=_sm107_fp8_bucket,
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    preq_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_SM107_FP8_BUCKETS,
                map_to_tuning_buckets=_sm107_fp8_bucket,
            ),
        ),
        constraint_specs=(ConstraintSpec(4, 0, lambda shapes: shapes[0][0]),),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return (
        Sm107Fp8MmaRunner(),
        Sm107Fp8CublasRunner(),
        Sm107Fp8TorchMmRunner(),
        config,
        Sm107Fp8PreqMmaRunner(),
        Sm107Fp8PreqCublasRunner(),
        Sm107Fp8PreqTorchMmRunner(),
        preq_config,
    )


_SM107_FP8_TUNING_CACHE = None


def _get_sm107_fp8_tuning():
    global _SM107_FP8_TUNING_CACHE
    if _SM107_FP8_TUNING_CACHE is None:
        _SM107_FP8_TUNING_CACHE = _sm107_fp8_tuning()
    return _SM107_FP8_TUNING_CACHE


def _tuned_sm107_fp8_low_m(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    packed: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not _LOW_M_DENSE or not _SM107_FP8_WARP_MMA or x.dtype != torch.bfloat16:
        return None
    rows, k = x.shape
    n = weight.shape[0]
    if n > _SM107_FP8_MAX_N or n % 8 != 0 or k % 64 != 0:
        return None
    from tensorrt_llm._torch.autotuner import AutoTuner

    tuner = AutoTuner.get()
    is_preq = packed is not None
    if (
        rows > _SM107_FP8_MAX_M
        and tuner.is_tuning_mode
        and not tuner.skip_dynamic_tuning_buckets
    ):
        try:
            mma_r, cublas_r, torch_r, cfg, pmma_r, pcublas_r, ptorch_r, pcfg = (
                _get_sm107_fp8_tuning()
            )
            if is_preq:
                tuner.choose_one(
                    _SM107_FP8_PREQ_OP,
                    [pmma_r, pcublas_r, ptorch_r],
                    pcfg,
                    [
                        x[:_SM107_FP8_MAX_M].contiguous(),
                        weight,
                        weight_scale,
                        input_scale,
                        packed[:_SM107_FP8_MAX_M].contiguous(),
                    ],
                )
            else:
                tuner.choose_one(
                    _SM107_FP8_OP,
                    [mma_r, cublas_r, torch_r],
                    cfg,
                    [x[:_SM107_FP8_MAX_M].contiguous(), weight, weight_scale, input_scale],
                )
        except Exception:  # noqa: BLE001
            pass
        return None
    if rows > _SM107_FP8_MAX_M:
        return None
    fail_key = (n, k, _sm107_fp8_bucket(rows), is_preq)
    if fail_key in _SM107_FP8_FAILED:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    try:
        mma_r, cublas_r, torch_r, cfg, pmma_r, pcublas_r, ptorch_r, pcfg = (
            _get_sm107_fp8_tuning()
        )
        if is_preq:
            inputs = [x, weight, weight_scale, input_scale, packed]
            runner, tactic = tuner.choose_one(
                _SM107_FP8_PREQ_OP, [pmma_r, pcublas_r, ptorch_r], pcfg, inputs
            )
            if runner is pcublas_r:
                return pcublas_r(inputs, tactic=tactic)
            if runner is ptorch_r:
                return ptorch_r(inputs, tactic=tactic)
            if capturing and tactic == -1:
                return None
            return pmma_r(inputs, tactic=tactic)
        inputs = [x, weight, weight_scale, input_scale]
        runner, tactic = tuner.choose_one(_SM107_FP8_OP, [mma_r, cublas_r, torch_r], cfg, inputs)
        if runner is cublas_r:
            return cublas_r(inputs, tactic=tactic)
        if runner is torch_r:
            return torch_r(inputs, tactic=tactic)
        if capturing and tactic == -1:
            return None
        return mma_r(inputs, tactic=tactic)
    except Exception:  # noqa: BLE001
        if capturing:
            raise
        _SM107_FP8_FAILED.add(fail_key)
        return None


def grouped_experts(
    x, expert_ids, scores, up, down, ep_rank, clamp, *, num_slots=None, x_fp4=None
):
    """Run Rubin SM107 dual-die fused MoE experts (with masked-GEMM fallback)."""
    if _FUSED_EXPERTS and num_slots is not None and (
        x_fp4 is not None or fused_experts_supported(x, up, down)
    ):
        return fused_grouped_experts(
            x, expert_ids, scores, up, down, ep_rank, clamp, num_slots, x_fp4=x_fp4
        )
    return grouped_quantized_experts(x, expert_ids, scores, up, down, ep_rank, clamp)


def quant_plan(consumers):
    """Rubin SM107 producer quantization plan (inline NVFP4/FP8 from row 1)."""
    parts = []
    for consumer in consumers:
        if isinstance(consumer, MergedOutput):
            parts.extend(consumer.parts)
        elif isinstance(consumer, (list, tuple)):
            parts.extend(consumer)
        elif consumer is not None:
            parts.append(consumer)
    if not parts:
        return None
    if all(isinstance(part, Fp8Projection) for part in parts):
        kind, scales = act_quant.FP8, [part.input_scale for part in parts]
        in_gemm = any(part.low_m is not None for part in parts)
        total_n = sum(part.weight.shape[0] for part in parts)
        # On SM107, inline FP8 quant in RMSNorm costs +0.0..+0.7 us vs +3.1 us standalone;
        # wide FP8 projections (N>=2048: gdp_in, qkv+idx, sh_up_DEP4, lm_head) beat warp_mma
        # via prequantized cuBLAS/torch._scaled_mm from M=1, while narrow sh_up_TP4 keeps warp_mma.
        min_rows = 1 if (not in_gemm or total_n >= 2048) else act_quant.FP8_IN_GEMM_ROWS + 1
    elif all(
        isinstance(part, Nvfp4Projection) and part.weight.dim() == 2 and part.live_scales is None
        for part in parts
    ):
        kind, scales = act_quant.NVFP4, [part.inverse_input_scale for part in parts]
        min_rows = 1
    else:
        return None
    if any(s.numel() != 1 or s.dtype != torch.float32 for s in scales):
        return None
    if not all(torch.equal(s, scales[0]) for s in scales[1:]):
        return None
    return act_quant.QuantPlan(kind, scales[0].reshape(1), tuple(parts), min_rows)


def nvfp4_low_m_available() -> bool:
    if not _LOW_M_DENSE or not torch.cuda.is_available():
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and is_tcgen05_supported()


def _nvfp4_low_m(proj, x, relu2_clamp=None):
    if x.dtype != torch.bfloat16 or x.data_ptr() % 16:
        return None
    table = None
    if relu2_clamp is not None:
        table = _nvfp4_activation_table(
            lambda v: soft_clamped_relu2(v, relu2_clamp),
            ("clamped_relu2", float(relu2_clamp)),
            x.device,
        )
    return _tuned_nvfp4_low_m(
        x, proj.weight, proj.block_scales, proj.inverse_input_scale, proj.alpha, table
    )


def _nvfp4_preq_low_m(proj, x_q, x_sf, relu2_clamp=None):
    table = None
    if relu2_clamp is not None:
        table = _nvfp4_activation_table(
            lambda v: soft_clamped_relu2(v, relu2_clamp),
            ("clamped_relu2", float(relu2_clamp)),
            x_q.device,
        )
    return _tuned_nvfp4_preq_low_m(
        x_q,
        x_sf,
        proj.weight,
        proj.block_scales,
        proj.alpha,
        table,
        allow_high_m=proj.high_m_preq,
    )


def low_m_dispatcher(per_rank_tuning: bool):
    if not _LOW_M_DENSE:
        return None
    from tensorrt_llm._torch.modules.low_m_gemm import prepare_low_m_gemm

    return prepare_low_m_gemm(torch.nn.Module(), force=True, per_rank_tuning=per_rank_tuning)


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor
    low_m: object = None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[0]))
        x = x.contiguous()
        quantized = act_quant.take(x, self)
        packed = quantized.data if quantized is not None else None
        sm107_out = _tuned_sm107_fp8_low_m(
            x, self.weight, self.weight_scale, self.input_scale, packed=packed
        )
        if sm107_out is not None:
            return sm107_out
        if packed is None and self.low_m is not None:
            out = self.low_m.apply_fp8(x, self.weight, self.weight_scale, self.input_scale, x.dtype)
            if out is not None:
                return out
        if packed is None:
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, self.input_scale)
        return tuned_fp8_gemm_sm107(
            packed, self.weight, self.input_scale, self.weight_scale, x.dtype
        )


class MergedOutput:
    """One output of a ``MergedFp8`` group of FP8 projections that read the same input."""

    def __init__(self, merged, index: int, parts):
        self.merged = merged
        self.index = index
        self.parts = parts

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if self.index == 0:
            quantized = act_quant.take(x, self.parts[0])
            result = self.merged(x, quantized=quantized)
            self.merged.pending = None if result is None else (x, result[1])
            if result is not None:
                return result[0]
        else:
            pending, self.merged.pending = self.merged.pending, None
            if pending is not None and pending[0] is x:
                return pending[1]
        return torch.cat([part.apply(x) for part in self.parts], dim=-1)


@dataclass
class Nvfp4Projection:
    weight: torch.Tensor
    block_scales: torch.Tensor
    inverse_input_scale: torch.Tensor
    alpha: torch.Tensor
    out_features: int
    live_scales: tuple[torch.Tensor, torch.Tensor] | None = None
    uniform_input_scale: bool = False
    low_m: bool = False
    high_m_preq: bool = False

    def apply(self, x: torch.Tensor, relu2_clamp=None, plan=None) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        x = x.contiguous()
        quantized = act_quant.take(x, self)
        if quantized is not None:
            packed, scales = quantized.data, quantized.scales
            if self.low_m and x.dtype == torch.bfloat16:
                if (
                    relu2_clamp is not None
                    and plan is not None
                    and plan.kind == act_quant.NVFP4
                    and plan.wants(x.shape[0])
                    and self.out_features == self.weight.shape[0]
                ):
                    out = _tuned_nvfp4_preq_relu2_quant(
                        packed,
                        scales,
                        self.weight,
                        self.block_scales,
                        self.alpha,
                        relu2_clamp,
                        plan,
                    )
                    if out is not None:
                        return out
                if relu2_clamp is not None:
                    from tensorrt_llm._torch.autotuner import AutoTuner

                    fuse_preq_act = (
                        x.shape[0] <= act_quant.NVFP4_IN_GEMM_ROWS
                        or AutoTuner.get().is_tuning_mode
                    )
                else:
                    fuse_preq_act = False
                out = _nvfp4_preq_low_m(
                    self, packed, scales, relu2_clamp if fuse_preq_act else None
                )
                if out is not None:
                    out = out[:, : self.out_features]
                    if fuse_preq_act or relu2_clamp is None:
                        return out
                    return clamped_relu2(out, relu2_clamp, plan=plan)
        else:
            out = _nvfp4_low_m(self, x, relu2_clamp) if self.low_m else None
            if out is not None:
                return out[:, : self.out_features]
            packed, scales = fp4_quantize(x, self.inverse_input_scale, 16)
        out = tuned_nvfp4_gemm_sm107(
            packed, self.weight, scales, self.block_scales, self.alpha, x.dtype
        )
        out = out[:, : self.out_features]
        return out if relu2_clamp is None else clamped_relu2(out, relu2_clamp, plan=plan)

    def apply_experts(
        self, x: torch.Tensor, counts: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        from flashinfer.gemm import grouped_gemm_nt_masked
        from flashinfer.quantization.fp4_quantization import scaled_fp4_grouped_quantize

        if self.live_scales is None:
            inverse = self.inverse_input_scale[start:end]
            alpha = self.alpha[start:end]
        else:
            input_scale, weight_scale = self.live_scales
            inverse = input_scale[start:end].reciprocal()
            alpha = input_scale[start:end] * weight_scale[start:end]
        lhs = scaled_fp4_grouped_quantize(x, counts, inverse, nvfp4_4over6=None)
        w = self.weight[start:end]
        experts, padded_n, half_k = w.shape
        scales = (
            self.block_scales[start:end]
            .view(torch.float8_e4m3fn)
            .view(experts, padded_n // 128, half_k // 32, 32, 4, 4)
        )
        rhs = w.permute(1, 2, 0), scales.permute(3, 4, 1, 5, 2, 0)
        out = x.new_empty((experts, x.shape[1], padded_n))
        grouped_gemm_nt_masked(
            lhs,
            rhs,
            out.permute(1, 2, 0),
            counts,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            alpha=alpha,
            alpha_dtype="float32",
        )
        return out[:, :, : self.out_features]
