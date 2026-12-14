# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for linear MXFP8 projections and experts executed as W8A16 on Hopper (SM90)."""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from ..ops.gemm.mxfp8_sm90 import mxfp8_sm90_mm
from ..ops.gemm.mxfp8_sm90_moe import mxfp8_sm90_fused_experts
from ..ops.gemm.mxfp8_w8a16 import mxfp8_w8a16_experts, mxfp8_w8a16_mm

__all__ = ["Mxfp8W8A16Projection", "grouped_mxfp8_w8a16_experts"]

_USE_FUSED_SM90_MXFP8 = os.environ.get("TLLM_SHORTCUT_SM90_FUSED_MXFP8", "1") != "0"


@dataclass
class Mxfp8W8A16Projection:
    """Linear E4M3 weights + UE8M0 block scales executed via fused SM90 MXFP8 kernels."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    out_features: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        if _USE_FUSED_SM90_MXFP8:
            return mxfp8_sm90_mm(x, self.weight, self.block_scales, out_features=self.out_features)
        return mxfp8_w8a16_mm(x, self.weight, self.block_scales)


def grouped_mxfp8_w8a16_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Mxfp8W8A16Projection,
    down: Mxfp8W8A16Projection,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Run fused active-expert SM90 MXFP8 routed experts (with opt-out to chunked reference)."""
    if _USE_FUSED_SM90_MXFP8:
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
        )
    return mxfp8_w8a16_experts(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        down.weight,
        down.block_scales,
        ep_rank,
        clamp,
    )
