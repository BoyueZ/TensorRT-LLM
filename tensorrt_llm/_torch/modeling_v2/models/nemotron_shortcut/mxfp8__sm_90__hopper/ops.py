# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) dedicated MXFP8 projection and routed-expert operators."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..ops.gemm.mxfp8_sm90 import mxfp8_sm90_dense128_deepgemm_prequant, mxfp8_sm90_mm
from ..ops.gemm.mxfp8_sm90_moe import mxfp8_sm90_fused_experts

__all__ = ["Mxfp8HopperProjection", "grouped_mxfp8_hopper_experts"]


@dataclass
class Mxfp8HopperProjection:
    """Hopper-native 128x128-aligned E4M3 weights + FP32 scales executed via CuTe/DeepGEMM SM90."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    out_features: int
    allow_strided_out: bool = False

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        return mxfp8_sm90_mm(
            x,
            self.weight,
            self.block_scales,
            out_features=self.out_features,
            allow_strided=self.allow_strided_out,
        )

    @property
    def supports_prequant_fp8(self) -> bool:
        return self.block_scales.dtype == torch.float32

    def apply_fp8(self, aq: torch.Tensor, sa_cm: torch.Tensor) -> torch.Tensor:
        if aq.shape[0] == 0:
            return aq.new_empty((0, self.out_features), dtype=torch.bfloat16)
        return mxfp8_sm90_dense128_deepgemm_prequant(
            aq,
            sa_cm,
            self.weight,
            self.block_scales,
            out_features=self.out_features,
            allow_strided=self.allow_strided_out,
        )


def grouped_mxfp8_hopper_experts(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Mxfp8HopperProjection,
    down: Mxfp8HopperProjection,
    ep_rank: int,
    clamp: float,
    *,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
    precount: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Run Hopper-native CuTe Pair128 / DeepGEMM zero-sync routed experts."""
    return mxfp8_sm90_fused_experts(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        down.weight,
        down.block_scales,
        ep_rank,
        clamp,
        x_fp8=x_fp8,
        out_dtype=out_dtype,
        out=out,
        precount=precount,
    )


grouped_mxfp8_hopper_experts._accepts_x_fp8 = True
grouped_mxfp8_hopper_experts._accepts_out_dtype = True
grouped_mxfp8_hopper_experts._accepts_out = True
grouped_mxfp8_hopper_experts._accepts_precount = True
