# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The repeated prediction layer and shared vocabulary used by the one-model MTP worker."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .attention_metadata import attention_step_args
from .decoder import add_rms_norm, embedding_ids, fused_rms_norm, rms_norm
from .ops.moe.tp_lamport import (
    tp_lamport_ar_add_rms_norm,
    tp_lamport_ar_rmsnorm,
    tp_overlap_spare_sms,
)
from .ops.mtp_eh_norm import mtp_embed_eh_norm


class DraftLayer:
    # forward takes `pick_rows`: attention runs on every row, MoE + final norm on `pick_rows` only.
    supports_pick_rows = True

    def __init__(self, core, logits_processor):
        self.core = core
        self.shared_head = logits_processor

    def __call__(
        self,
        *,
        embed_tokens,
        all_rank_num_tokens,
        input_ids,
        hidden_states,
        attn_metadata,
        pick_rows=None,
        **kwargs,
    ):
        core = self.core
        weights = core.mtp
        if hidden_states.shape[0] == 0:
            if core.attn_dp and any(all_rank_num_tokens):
                core.moe(
                    weights,
                    hidden_states,
                    hidden_states,
                    all_rank_num_tokens,
                    core.tp_reduce,
                    release_placement=False,
                )
            return hidden_states

        # Batch-invariant mode keeps the reference norm and eager additions.
        fused = not core.batch_invariant
        joined = (
            mtp_embed_eh_norm(
                embedding_ids(input_ids),
                embed_tokens,
                hidden_states,
                weights["enorm"],
                weights["hnorm"],
                core.eps,
                plan=weights.get("plan_eh"),
            )
            if fused
            else None
        )
        if joined is None:
            embedding = F.embedding(embedding_ids(input_ids), embed_tokens)
            if fused:
                # Both norms write their half of the projection input: no concatenation.
                width = embedding.shape[1]
                joined = embedding.new_empty((embedding.shape[0], 2 * width))
                fused_rms_norm(embedding, weights["enorm"], core.eps, out=joined[:, :width])
                fused_rms_norm(hidden_states, weights["hnorm"], core.eps, out=joined[:, width:])
            else:
                joined = torch.cat(
                    (
                        core._norm(embedding, weights["enorm"]),
                        core._norm(hidden_states, weights["hnorm"]),
                    ),
                    dim=-1,
                )
        x = core.mm(joined, weights["eh"])

        md = attn_metadata
        layer = core.num_layers
        # The worker switches the active KV manager between the target and draft passes.
        local_layer = md.kv_cache_manager.layer_offsets[layer]
        step = attention_step_args(md, decode=md.num_contexts == 0, n_rows=x.shape[0])
        plan = core.index.plan(md, x.shape[0]) if core.index is not None else None
        use_tp_lam_attn = (
            fused
            and not core.attn_dp
            and not core.deterministic_allreduce
            and core._tp_lam_main is not None
            and core.hidden % 64 == 0
            and x.dtype == torch.bfloat16
        )
        mixed = core.attention(
            local_layer,
            weights,
            core._norm_rounded(x, weights["norm_in"], weights.get("plan_x")),
            step,
            md,
            core._identity_reduce if use_tp_lam_attn else core.tp_reduce,
            plan,
            layer,
        )
        if pick_rows is not None:
            x = x[pick_rows]
            mixed = mixed[pick_rows]
        # Both expert paths consume the post-attention state of this ordinary residual block.
        # Each residual addition runs in the norm that follows it.
        if use_tp_lam_attn:
            fused_res = tp_lamport_ar_add_rms_norm(
                mixed,
                x,
                weights["pre_moe_norm"],
                core.eps,
                core._tp_lam_main,
                keep_sum=True,
                plan=weights.get("plan_routed"),
            )
            if fused_res is not None:
                x, moe_input = fused_res
            else:
                mixed = core.tp_reduce(mixed)
                x, moe_input = add_rms_norm(
                    x,
                    (mixed,),
                    weights["pre_moe_norm"],
                    core.eps,
                    fused=True,
                    plan=weights.get("plan_routed"),
                )
        elif fused:
            x, moe_input = add_rms_norm(
                x,
                (mixed,),
                weights["pre_moe_norm"],
                core.eps,
                fused=True,
                plan=weights.get("plan_routed"),
            )
        else:
            x = x + mixed
            moe_input = core._norm(x, weights["pre_moe_norm"])
        shared_raw_pending = None
        if core._moe_stream is not None and moe_input.shape[0] > 0:
            main_stream = torch.cuda.current_stream(moe_input.device)
            ev_fork = core._fork_evs[0]
            ev_join = core._join_evs[0]
            if core.attn_dp:
                sizes = core._dp_sizes(all_rank_num_tokens, moe_input.shape[0])
                use_lam = (
                    core._dep_lam is not None
                    and sizes is None
                    and core._dep_lam.fits_rows(moe_input.shape[0])
                )
                use_ovl_rag = (
                    not use_lam
                    and all_rank_num_tokens is not None
                    and all(n > 0 for n in all_rank_num_tokens)
                )
                if use_lam or use_ovl_rag:
                    rag_sizes = None
                    if use_ovl_rag:
                        cand = sizes if sizes is not None else [moe_input.shape[0]] * core.dp_size
                        if core._dep_lam_rag is not None and core._dep_lam_rag.fits_sizes(cand):
                            rag_sizes = cand
                    ev_fork.record(main_stream)
                    core._moe_stream.wait_event(ev_fork)
                    core._record_quant_stream(moe_input, core._moe_stream)
                    with torch.cuda.stream(core._moe_stream):
                        if use_lam:
                            routed = core._moe_routed_dep_lamport(
                                weights, moe_input, release_placement=False
                            )
                        else:
                            routed = core._moe_routed_dep_nccl(
                                weights, moe_input, sizes, rag_sizes, release_placement=False
                            )
                        routed.record_stream(main_stream)
                        ev_join.record(core._moe_stream)
                    shared = core._mlp(
                        moe_input,
                        weights["shared_up"],
                        weights["shared_down"],
                        core.tp_reduce,
                        plan=weights.get("plan_shared_down"),
                    )
                    main_stream.wait_event(ev_join)
                else:
                    routed, shared = core.moe(
                        weights,
                        moe_input,
                        moe_input,
                        all_rank_num_tokens,
                        core.tp_reduce,
                        split_output=True,
                        release_placement=False,
                    )
            else:
                use_tp_lam = (
                    core._tp_lam_moe is not None
                    and not core.batch_invariant
                    and not core.deterministic_allreduce
                    and core.latent % 64 == 0
                    and core._tp_lam_moe.fits(moe_input.shape[0] * core.latent)
                )
                ev_fork.record(main_stream)
                core._moe_stream.wait_event(ev_fork)
                core._record_quant_stream(moe_input, core._moe_stream)
                used_moe_lam = False
                with torch.cuda.stream(core._moe_stream):
                    mixed_r = core._moe_routed_tp_local(
                        weights,
                        moe_input,
                        spare_sms=(
                            tp_overlap_spare_sms(moe_input.shape[0], core._tp_lam_main)
                            if use_tp_lam
                            else 0
                        ),
                        release_placement=False,
                    )
                    if use_tp_lam and mixed_r.dtype == torch.float32:
                        used_moe_lam = True
                        normed_r = tp_lamport_ar_rmsnorm(
                            mixed_r,
                            weights["fc2_norm"],
                            core.eps,
                            core._tp_lam_moe,
                            plan=weights.get("plan_fc2"),
                        )
                        routed = core.mm(normed_r, weights["fc2_latent"])
                    else:
                        mixed_r = core.tp_reduce(mixed_r)
                        core._ar2_evs[0].record(core._moe_stream)
                        routed = core.mm(
                            core._norm_rounded(
                                mixed_r, weights["fc2_norm"], weights.get("plan_fc2")
                            ),
                            weights["fc2_latent"],
                        )
                    routed.record_stream(main_stream)
                    ev_join.record(core._moe_stream)
                shared_raw = core._mlp(
                    moe_input,
                    weights["shared_up"],
                    weights["shared_down"],
                    core._identity_reduce,
                    plan=weights.get("plan_shared_down"),
                )
                if (
                    used_moe_lam
                    and fused
                    and core._tp_lam_main is not None
                    and core._tp_lam_main.fits(shared_raw.shape[0] * (core.hidden // 2))
                ):
                    main_stream.wait_event(ev_join)
                    shared_raw_pending = shared_raw
                else:
                    if not used_moe_lam:
                        main_stream.wait_event(core._ar2_evs[0])
                    shared = core.tp_reduce(shared_raw)
                    main_stream.wait_event(ev_join)
        else:
            routed, shared = core.moe(
                weights,
                moe_input,
                moe_input,
                all_rank_num_tokens,
                core.tp_reduce,
                split_output=True,
                release_placement=False,
            )
        if shared_raw_pending is not None:
            fused_out = tp_lamport_ar_add_rms_norm(
                shared_raw_pending,
                x,
                weights["final_norm"],
                core.eps,
                core._tp_lam_main,
                add_replicated=routed,
                keep_sum=False,
            )
            if fused_out is not None:
                return fused_out[1]
            shared = core.tp_reduce(shared_raw_pending)
        if fused:
            _, out = add_rms_norm(
                x, (routed, shared), weights["final_norm"], core.eps, keep_sum=False, fused=True
            )
            return out
        return core._norm(x + (routed + shared), weights["final_norm"])


class DraftModel:
    """Expose the repeated layer and the target's embedding and head to MTPEagleWorker."""

    def __init__(self, core, lm_head, logits_processor):
        self.core = core
        self.lm_head = lm_head
        self.mtp_layers = [DraftLayer(core, logits_processor)]

    @property
    def embed_tokens(self):
        return self.core.w["embed"]
