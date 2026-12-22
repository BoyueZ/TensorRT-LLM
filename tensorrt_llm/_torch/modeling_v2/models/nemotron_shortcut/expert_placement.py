# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert placement slots, layer registration, and reload guards for Shortcut."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from typing import Any
import weakref

import torch

from ..._router_index import moe_eplb_mode
from ...catalog.moe.eplb import EplbLayer, EplbLayers, EplbSlots

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _count_ids_kernel(
        ids_ptr,
        hist_ptr,
        flag_ptr,
        bound_ptr,
        mask_ptr,
        num_rows,
        row_offset,
        mask_len,
        TOP_K: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        ROWS: tl.constexpr,
        ROW_MASK: tl.constexpr,
    ):
        if tl.load(flag_ptr) == 0:
            return
        bound = tl.load(bound_ptr)
        limit = tl.where(bound >= 0, tl.minimum(bound - row_offset, num_rows), num_rows)
        row0 = tl.program_id(0) * ROWS
        if row0 >= limit:
            return
        for i in tl.static_range(ROWS):
            row = row0 + i
            if row < limit:
                live = True
                if ROW_MASK:
                    g = row + row_offset
                    live = (g < mask_len) & (
                        tl.load(mask_ptr + g, mask=g < mask_len, other=0) != 0
                    )
                if live:
                    for k in tl.static_range(TOP_K):
                        e = tl.load(ids_ptr + row * TOP_K + k)
                        if (e >= 0) & (e < NUM_EXPERTS):
                            tl.atomic_add(hist_ptr + e, 1)

except ImportError:
    triton = None


_SLOT_WEIGHT_TO_CONTROLLER = {
    "up": "w3_w1_weight",
    "up_weight_scale": "w3_w1_weight_scale",
    "up_inv_input_scale": "fc31_act_scale",
    "up_alpha": "fc31_alpha",
    "down": "w2_weight",
    "down_weight_scale": "w2_weight_scale",
    "down_inv_input_scale": "fake_input_scale",
    "down_alpha": "fc2_alpha",
}
_CONTROLLER_TO_SLOT_WEIGHT = {v: k for k, v in _SLOT_WEIGHT_TO_CONTROLLER.items()}


def _mtp_enabled(model_config: Any) -> bool:
    spec = model_config.spec_config
    return spec is not None and spec.spec_dec_mode.is_mtp_eagle_one_model()


def placement_slots(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
) -> dict[str, EplbSlots]:
    """Validate static or online slots without registering runtime layers or allocating tensors.

    Args:
        model_config: Model configuration carrying mapping, spec, and load balancer settings.
        kinds: Trunk block kinds in layer order.
        moe_kinds: Block kinds that carry routed MoE experts.
        num_experts: Total logical routed experts per layer.

    Returns:
        Mapping from parameter prefix (``l{i}_`` and ``mtp_`` when one-model MTP is enabled)
        to its validated ``EplbSlots``.
    """
    if moe_eplb_mode(model_config) is None:
        return {}
    config = model_config.moe_load_balancer
    if config.mode != "standard":
        raise ValueError(f"Shortcut supports standard EPLB mode only, got mode={config.mode!r}")
    if config.warmup_placement is not None and config.layer_updates_per_iter > 0:
        raise ValueError("warmup_placement requires layer_updates_per_iter == 0")
    slots = config.num_slots if config.num_slots is not None else num_experts
    if slots < num_experts:
        raise ValueError("The number of physical expert slots must cover every logical expert")
    if config.num_slots is None:
        config = config.model_copy(update={"num_slots": slots})
    mapping = model_config.mapping
    out = {
        f"l{i}_": EplbSlots.from_config(
            config, i, num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
        for i, kind in enumerate(kinds)
        if kind in moe_kinds
    }
    if _mtp_enabled(model_config):
        mtp_layer = len(kinds)
        if (
            config.initial_global_assignments is not None
            and mtp_layer not in config.initial_global_assignments
        ):
            raise ValueError(
                f"initial_global_assignments must include the MTP layer at index {mtp_layer}"
            )
        out["mtp_"] = EplbSlots.from_config(
            config, mtp_layer, num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
    return out


def create_placements(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    topk: int,
) -> tuple[EplbLayers, dict[str, EplbLayer]]:
    """Register routed MoE layers in execution order through the shared catalog interface.

    Args:
        model_config: Model configuration carrying mapping, spec, and load balancer settings.
        kinds: Trunk block kinds in layer order.
        moe_kinds: Block kinds that carry routed MoE experts.
        num_experts: Total logical routed experts per layer.
        topk: Number of experts routed per token.

    Returns:
        Tuple of the ordered ``EplbLayers`` scope and prefix-keyed ``EplbLayer`` mapping.
    """
    layers = EplbLayers()
    placements: dict[str, EplbLayer] = {}
    mtp_repeat = (
        max(1, int(model_config.spec_config.max_draft_len)) if _mtp_enabled(model_config) else 1
    )
    for prefix, slots in placement_slots(model_config, kinds, moe_kinds, num_experts).items():
        repeat_count = mtp_repeat if prefix == "mtp_" else 1
        placements[prefix] = layers.register(slots, topk, repeat_count=repeat_count)
    return layers, placements


def reject_online_reload(core: Any) -> None:
    """Refuse in-place reloads once online EPLB has bound slot buffers."""
    moved = [
        prefix for prefix, eplb in core.expert_placements.items() if eplb.online and eplb.bound
    ]
    if moved:
        raise NotImplementedError(
            "Reloading weights under online EPLB is not supported once slots are bound: "
            f"the load balancer may have migrated experts in layers {moved}."
        )


class _ShortcutSlotView:
    """Per-layer weights view exposing Shortcut slot tensors to WarmupPlacementController."""

    def __init__(self, core: Any, prefix: str, layer_idx: int) -> None:
        self._core = weakref.ref(core)
        self._prefix = prefix
        self.layer_idx = layer_idx

    def __getattr__(self, name: str) -> Any:
        own = _CONTROLLER_TO_SLOT_WEIGHT.get(name)
        if own is None:
            raise AttributeError(name)
        core = self._core()
        if core is None:
            return None
        return core.slot_weights(self._prefix).get(own)

    def named_parameters(self, recurse: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
        return iter(())

    def named_buffers(self, recurse: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
        core = self._core()
        if core is None:
            return
        for own, param in core.slot_weights(self._prefix).items():
            yield _SLOT_WEIGHT_TO_CONTROLLER.get(own, own), param

    def on_expert_placement_changed(self, global_assignments: list[int]) -> None:
        pass


def register_warmup_placements(core: Any) -> dict[str, tuple[Any, int, _ShortcutSlotView]]:
    """Register Shortcut MoE layers with the engine WarmupPlacementController when configured."""
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import get_moe_load_balancer
    from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import _SLOT_PARAM_NAMES

    balancer = get_moe_load_balancer()
    controller = getattr(balancer, "warmup_placement", None) if balancer is not None else None
    if controller is None:
        return {}
    missing = sorted(set(_SLOT_WEIGHT_TO_CONTROLLER.values()) - set(_SLOT_PARAM_NAMES))
    if missing:
        raise RuntimeError(
            f"WarmupPlacementController no longer moves {missing}; update slot name mapping"
        )
    out: dict[str, tuple[Any, int, _ShortcutSlotView]] = {}
    for prefix, eplb in core.expert_placements.items():
        layer_idx = len(core.kinds) if prefix == "mtp_" else int(prefix[1:-1])
        view = _ShortcutSlotView(core, prefix, layer_idx)
        index = controller.register_layer(
            view,
            eplb.balancer_layer,
            eplb.slots.num_experts,
            core.topk,
            eplb.slots.local_slots,
            list(eplb.slots.global_assignments),
        )
        if index is not None:
            out[prefix] = (controller, index, view)
    return out


def count_routing_ids(expert_ids: torch.Tensor, counters: Any) -> None:
    """Accumulate live-row routed expert ids into WarmupPlacementController counters."""
    rows, top_k = expert_ids.shape
    num_experts = counters.hist.numel()
    if rows == 0 or num_experts == 0 or triton is None:
        return
    ids = expert_ids
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    mask = counters.mask
    rows_per_prog = 1 if rows <= 2048 else 4
    _count_ids_kernel[(triton.cdiv(rows, rows_per_prog),)](
        ids,
        counters.hist,
        counters.flag,
        counters.bound,
        mask if mask is not None else ids,
        rows,
        int(counters.row_offset),
        mask.numel() if mask is not None else 0,
        TOP_K=top_k,
        NUM_EXPERTS=num_experts,
        ROWS=rows_per_prog,
        ROW_MASK=mask is not None,
    )
