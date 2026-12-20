# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The repeated prediction layer and shared vocabulary used by the one-model MTP worker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn import functional as F

from .attention_metadata import attention_step_args
from .decoder import _USE_SM90_FUSE_TP_WR, rms_norm
from .ops.clamped_relu2_triton import mtp_embed_eh_norm_sm90
from .ops.moe.dep_lamport_sm90 import tp_lamport_ar_add_rmsnorm_sm90
from .ops.wide_residual_sm90 import fused_add_rmsnorm_sm90


class DraftLayer:
    supports_pick_rows = True

    def __init__(self, core: Any, logits_processor: Any) -> None:
        self.core = core
        self.shared_head = logits_processor

    def __call__(
        self,
        *,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens: Sequence[int] | None,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        pick_rows: torch.Tensor | None = None,
        kept_rows: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        core = self.core
        rows = hidden_states.shape[0]
        if kept_rows is not None and pick_rows is None:
            pick_rows = kept_rows.ids
            counts = (
                kept_rows.all_rank_counts
                if kept_rows.all_rank_counts is not None
                else all_rank_num_tokens
            )
        else:
            counts = all_rank_num_tokens
        picked = rows if pick_rows is None else pick_rows.shape[0]
        sizes = core._dp_sizes(counts, picked) if core.attn_dp else None
        peer_active = core.attn_dp and any(counts)
        md = attn_metadata
        layer = core.num_layers
        local_layer = md.kv_cache_manager.layer_offsets[layer] if rows else None
        step = attention_step_args(md, decode=md.num_contexts == 0, n_rows=rows) if rows else None
        plan = core.index.plan(md, rows) if rows and core.index is not None else None
        out = self.forward(
            embed_tokens,
            input_ids,
            hidden_states,
            md,
            local_layer,
            step,
            plan,
            sizes,
            peer_active,
            pick_rows=pick_rows,
        )
        if kept_rows is not None and not kept_rows.compact and rows > 0:
            full = out.new_empty((rows, out.shape[-1]))
            full.index_copy_(0, pick_rows, out)
            return full
        return out

    def forward(
        self,
        embed_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        md: Any,
        local_layer: int | None,
        step: dict[str, Any] | None,
        plan: Any,
        sizes: list[int] | None,
        peer_active: bool,
        *,
        pick_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the MTP Target in checkpoint order on the core's prediction-layer weights."""
        core = self.core
        weights = core.mtp
        if hidden_states.shape[0] == 0:
            if peer_active:
                core.moe(weights, hidden_states, hidden_states, sizes, core.tp_reduce)
            return hidden_states
        fused_eh = (
            None
            if core.batch_invariant
            else mtp_embed_eh_norm_sm90(
                input_ids, embed_tokens, hidden_states, weights["enorm"], weights["hnorm"], core.eps
            )
        )
        if fused_eh is not None:
            x = core.mm(fused_eh, weights["eh"])
        else:
            embedding = F.embedding(input_ids.long(), embed_tokens)
            x = core.mm(
                torch.cat(
                    (
                        rms_norm(embedding, weights["enorm"], core.eps),
                        rms_norm(hidden_states, weights["hnorm"], core.eps),
                    ),
                    dim=-1,
                ),
                weights["eh"],
            )

        layer = core.num_layers
        n_rows = x.shape[0] if pick_rows is None else pick_rows.shape[0]
        fuse_tp = (
            _USE_SM90_FUSE_TP_WR
            and core._tp_lam is not None
            and not core.attn_dp
            and core.tp_size > 1
            and not core.batch_invariant
            and not core.deterministic_allreduce
            and 0 < n_rows <= 96
            and core._tp_lam.fits(n_rows * (core.hidden // 2))
        )
        if fuse_tp:
            attn_loc = core.attention(
                local_layer,
                weights,
                core._norm(x, weights["norm_in"]),
                step,
                md,
                core._identity_reduce,
                plan,
                layer,
                pick_rows=pick_rows,
            )
            if pick_rows is not None:
                x = x.index_select(0, pick_rows)
            fused_a = tp_lamport_ar_add_rmsnorm_sm90(
                attn_loc, x, weights["pre_moe_norm"], core.eps, core._tp_lam, store_x=True
            )
            if fused_a is not None:
                x, moe_input = fused_a
            else:
                attn_out = core.tp_reduce(attn_loc)
                fused_ar = (
                    fused_add_rmsnorm_sm90(
                        x, attn_out, weights["pre_moe_norm"], core.eps, store_x=True
                    )
                    if not core.batch_invariant
                    else None
                )
                if fused_ar is not None:
                    x, moe_input = fused_ar
                else:
                    x = x + attn_out
                    moe_input = core._norm(x, weights["pre_moe_norm"])
        else:
            attn_out = core.attention(
                local_layer,
                weights,
                core._norm(x, weights["norm_in"]),
                step,
                md,
                core.tp_reduce,
                plan,
                layer,
                pick_rows=pick_rows,
            )
            if pick_rows is not None:
                x = x.index_select(0, pick_rows)
            # Both expert paths consume the post-attention state of this ordinary residual block.
            fused_ar = (
                fused_add_rmsnorm_sm90(
                    x, attn_out, weights["pre_moe_norm"], core.eps, store_x=True
                )
                if not core.batch_invariant
                else None
            )
            if fused_ar is not None:
                x, moe_input = fused_ar
            else:
                x = x + attn_out
                moe_input = core._norm(x, weights["pre_moe_norm"])

        moe_stream = getattr(core, "_moe_stream", None)
        ev_fork = getattr(core, "_mtp_fork_ev", None)
        ev_join = getattr(core, "_mtp_join_ev", None)
        dep_ovl = (
            moe_stream is not None
            and ev_fork is not None
            and core.attn_dp
            and core._dep_lam is not None
            and (
                (sizes is None and core._dep_lam.fits_rows(n_rows, require_ipc=core.batch_invariant))
                or (
                    sizes is not None
                    and core._dep_lam.fits_ragged(sizes, require_ipc=core.batch_invariant)
                )
            )
        )
        tp_ovl = moe_stream is not None and ev_fork is not None and not core.attn_dp
        if dep_ovl:
            main_stream = torch.cuda.current_stream(x.device)
            ev_fork.record(main_stream)
            moe_stream.wait_event(ev_fork)
            with torch.cuda.stream(moe_stream):
                routed = core._moe_routed_dep_lamport(
                    weights, moe_input, sizes=sizes, overlapped=True
                )
                ev_join.record(moe_stream)
            shared = core._mlp(moe_input, weights["shared_up"], weights["shared_down"], core.tp_reduce)
            main_stream.wait_event(ev_join)
            routed.record_stream(main_stream)
            if not core.batch_invariant:
                res = fused_add_rmsnorm_sm90(
                    x, routed, weights["final_norm"], core.eps, b=shared
                )
                if res is not None:
                    return res
            x = x + (routed + shared)
            return core._norm(x, weights["final_norm"])
        if tp_ovl:
            main_stream = torch.cuda.current_stream(x.device)
            ev_fork.record(main_stream)
            moe_stream.wait_event(ev_fork)
            with torch.cuda.stream(moe_stream):
                mixed_local = core._moe_routed_tp_local(weights, moe_input)
                ev_join.record(moe_stream)
            shared_loc = core._mlp(
                moe_input,
                weights["shared_up"],
                weights["shared_down"],
                core._identity_reduce if fuse_tp else core.tp_reduce,
            )
            main_stream.wait_event(ev_join)
            mixed_local.record_stream(main_stream)
            routed = core._tp_ar_norm_mm(
                mixed_local, weights["fc2_norm"], weights["fc2_latent"], core.tp_reduce
            )
            if fuse_tp:
                fused_m = tp_lamport_ar_add_rmsnorm_sm90(
                    shared_loc,
                    x,
                    weights["final_norm"],
                    core.eps,
                    core._tp_lam,
                    add_replicated=routed,
                    store_x=False,
                )
                if fused_m is not None:
                    return fused_m[1]
                shared_loc = core.tp_reduce(shared_loc)
            if not core.batch_invariant:
                res = fused_add_rmsnorm_sm90(
                    x, routed, weights["final_norm"], core.eps, b=shared_loc
                )
                if res is not None:
                    return res
            x = x + (routed + shared_loc)
            return core._norm(x, weights["final_norm"])
        moe_out = core.moe(weights, moe_input, moe_input, sizes, core.tp_reduce)
        if not core.batch_invariant:
            res = fused_add_rmsnorm_sm90(x, moe_out, weights["final_norm"], core.eps)
            if res is not None:
                return res
        x = x + moe_out
        return core._norm(x, weights["final_norm"])


class DraftModel:
    """Expose the repeated layer and the target's embedding and head to MTPEagleWorker."""

    takes_kept_rows = True
    promotes_target_state_beside = True

    def __init__(self, core: Any, lm_head: Any, logits_processor: Any) -> None:
        self.core = core
        self.lm_head = lm_head
        self.mtp_layers = [DraftLayer(core, logits_processor)]

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w["embed"]
