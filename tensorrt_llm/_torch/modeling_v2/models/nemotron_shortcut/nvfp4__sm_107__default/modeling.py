# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin (SM107) specialized mixed-precision NVFP4 text-generation target."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from ..decoder import _GDP, _GDP_MOE, ShortcutDecoder, ShortcutForCausalLM
from ..ops.gemm.fp8_merged import MergedFp8
from .ops import (
    Fp8Projection,
    MergedOutput,
    Nvfp4Projection,
    grouped_experts,
    low_m_dispatcher,
    nvfp4_low_m_available,
    quant_plan,
)
from .weights import load, plan_weights, view_projection


class RubinNvfp4Decoder(ShortcutDecoder):
    """Rubin SM107 decoder using SM107-specialized NVFP4/FP8 kernels, dual-die MoE,
    1-hop self-clean collectives, and inline producer activation quantization."""

    def __init__(self, model_config: Any) -> None:
        self.uniform_expert_scales: dict[str, bool] = {}
        self.quant_config = model_config.quant_config
        self.moe_ep_size = model_config.mapping.moe_ep_size
        self.nvfp4_kv = self.quant_config.quant_mode.has_fp4_kv_cache()
        self.weight_manifest, self.logical_shapes, self.projections = plan_weights(model_config)
        super().__init__(model_config)
        ctx_only = os.getenv("TRTLLM_DISAGG_ROLE") == "context"
        self.low_m = (
            None if self.batch_invariant or ctx_only else low_m_dispatcher(self.attn_dp)
        )
        self.nvfp4_low_m = (
            not self.batch_invariant and not ctx_only and nvfp4_low_m_available()
        )

    def _declare_matrix(
        self,
        weights: dict[str, torch.nn.Parameter],
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        if shape != self.logical_shapes[name]:
            raise ValueError(f"{name}: declared shape {shape} differs from the weight plan")
        parts = self.projections.get(name)
        if not parts:
            super()._declare_matrix(weights, name, shape, P)
            return
        for part in parts:
            part.declare(weights, P)

    def _matrix_view(self, name: str) -> Any:
        if name not in self.projections:
            return super()._matrix_view(name)
        parts = [view_projection(part, self.w) for part in self.projections[name]]
        for part in parts:
            if isinstance(part, Fp8Projection):
                part.low_m = self.low_m
            elif isinstance(part, Nvfp4Projection):
                if part.weight.dim() == 2:
                    part.low_m = self.nvfp4_low_m
                    part.high_m_preq = self.nvfp4_low_m and ("shared" not in name)
                elif name in self.uniform_expert_scales:
                    part.uniform_input_scale = self.uniform_expert_scales[name]
        return parts[0] if len(parts) == 1 else parts

    def _declare_attention(
        self,
        w: dict[str, torch.nn.Parameter],
        prefix: str,
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        super()._declare_attention(w, prefix, P)
        if self.nvfp4_kv:
            w[prefix + "kv_scales"] = P(3, dtype=torch.float32)
            w[prefix + "inv_kv_scales"] = P(3, dtype=torch.float32)

    def _attention_views(self, prefix: str) -> dict[str, Any]:
        views = super()._attention_views(prefix)
        if self.nvfp4_kv:
            views["kv_scales"] = self.w[prefix + "kv_scales"]
            views["inv_kv_scales"] = self.w[prefix + "inv_kv_scales"]
        self._merge_input_projections(views)
        return views

    def _merge_input_projections(self, views: dict[str, Any]) -> None:
        qkv, idx = views.get("qkv"), views.get("idx")
        if self.low_m is None or not isinstance(qkv, list) or not isinstance(idx, list):
            return
        parts = qkv + idx
        if not all(isinstance(part, Fp8Projection) for part in parts):
            return
        scale = parts[0].input_scale
        if not all(torch.equal(part.input_scale, scale) for part in parts[1:]):
            return
        merged = MergedFp8(parts, sum(part.weight.shape[0] for part in qkv))
        views["qkv"] = MergedOutput(merged, 0, qkv)
        views["idx"] = MergedOutput(merged, 1, idx)

    def _add_quant_plans(self, p: dict[str, Any]) -> None:
        super()._add_quant_plans(p)
        if p["kind"] in (_GDP, _GDP_MOE):
            p["plan_gdp_out"] = self._quant_plan_only(p["gdp_out"])

    def _mlp_hidden(
        self,
        x: torch.Tensor,
        up: Any,
        layer: int | None = None,
        lora_params: Any = None,
        plan: Any = None,
    ) -> torch.Tensor:
        if self.nvfp4_low_m and not lora_params and isinstance(up, Nvfp4Projection):
            return up.apply(x, relu2_clamp=self.clamp, plan=plan)
        return super()._mlp_hidden(x, up, layer, lora_params, plan)

    def _quant_plan(self, *consumers: Any) -> Any:
        return None if self.batch_invariant else quant_plan(consumers)

    @staticmethod
    def _project(
        x: torch.Tensor, weight: Any, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        if isinstance(weight, torch.Tensor):
            return ShortcutDecoder._project(x, weight, out_dtype=out_dtype)
        if isinstance(weight, list):
            return torch.cat([part.apply(x) for part in weight], dim=-1)
        if callable(weight):
            return weight(x)
        return weight.apply(x)

    def _grouped_experts(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up: Any,
        down: Any,
        ep_rank: int,
        clamp: float,
        *,
        x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        slots = None if self.batch_invariant else up.weight.shape[0] * self.moe_ep_size
        return grouped_experts(
            x, expert_ids, scores, up, down, ep_rank, clamp, num_slots=slots, x_fp4=x_fp4
        )


class ShortcutNvfp4Sm107ForCausalLM(ShortcutForCausalLM):
    decoder_cls = RubinNvfp4Decoder
    weight_loader = staticmethod(load)
    supports_nvfp4_kv_cache = True
