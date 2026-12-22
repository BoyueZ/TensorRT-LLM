# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP prefill with cuDNN's chunked gated delta product, reading and writing the state pool in place.

cuDNN's ``gdp_fwd_overwrite_state`` takes the prefill rows as the conv leaves them: q ``[T, H, K]``
and the token-major k ``[T, M, H, K]`` and v ``[T, M, H, V]`` are column views of the conv output,
the decay is the clamped log decay of each token and the write strengths are the BF16 sigmoids of
its Householder steps. It L2-normalizes q and k in kernel, reads each sequence's initial state from
its pool row and writes the final state back to that row, so a resumed prompt continues from the
row and a fresh one starts from a zeroed row. The chunked schedule sums in another order than the
ordered recurrence, with tensor-core products: outputs and states differ from it by a few tenths
of a percent per head.
"""

import functools
import os

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger


@triton.jit
def _gather_state_to_fp32_kernel(
    src_ptr,
    dst_ptr,
    slots_ptr,
    resumed_ptr,
    src_stride0,
    src_stride1,
    dst_stride0,
    dst_stride1,
    CHECK_RESUMED: tl.constexpr,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    h = tl.program_id(1)
    dst_base = dst_ptr + req.to(tl.int64) * dst_stride0 + h.to(tl.int64) * dst_stride1
    if CHECK_RESUMED and tl.load(resumed_ptr + req) == 0:
        zero = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in tl.static_range(0, ELEMS, BLOCK):
            tl.store(dst_base + off + tl.arange(0, BLOCK), zero)
        return
    slot = tl.load(slots_ptr + req).to(tl.int64)
    src_base = src_ptr + slot * src_stride0 + h.to(tl.int64) * src_stride1
    for off in tl.static_range(0, ELEMS, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(src_base + idx).to(tl.float32)
        tl.store(dst_base + idx, vals)


@triton.jit
def _scatter_fp32_to_state_kernel(
    src_ptr,
    dst_ptr,
    slots_ptr,
    src_stride0,
    src_stride1,
    dst_stride0,
    dst_stride1,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    src_base = src_ptr + req.to(tl.int64) * src_stride0 + h.to(tl.int64) * src_stride1
    dst_base = dst_ptr + slot * dst_stride0 + h.to(tl.int64) * dst_stride1
    for off in tl.static_range(0, ELEMS, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(src_base + idx).to(dst_ptr.dtype.element_ty)
        tl.store(dst_base + idx, vals)


def gather_state_to_fp32(
    src_pool: torch.Tensor,
    dst_fp32: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    any_resumed: bool,
) -> None:
    """Gather reduced-precision state rows into reusable FP32 scratch (zeroing fresh rows inline)."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = src_pool.shape[1], src_pool.shape[2], src_pool.shape[3]
    elems = v * k
    if not any_resumed:
        dst_fp32[:n].zero_()
        return
    if (
        src_pool.is_cuda
        and src_pool.stride(2) == k
        and src_pool.stride(3) == 1
        and dst_fp32.stride(2) == k
        and dst_fp32.stride(3) == 1
        and elems % 1024 == 0
    ):
        _gather_state_to_fp32_kernel[(n, h)](
            src_pool,
            dst_fp32,
            slots,
            resumed,
            src_pool.stride(0),
            src_pool.stride(1),
            dst_fp32.stride(0),
            dst_fp32.stride(1),
            CHECK_RESUMED=True,
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    rows = slots.long()
    dst_fp32[:n].copy_(src_pool[rows].float())
    _zero_fresh_states(
        dst_fp32[:n], torch.arange(n, dtype=torch.int32, device=src_pool.device), resumed, True
    )


def scatter_fp32_to_state(
    src_fp32: torch.Tensor,
    dst_pool: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Cast and scatter FP32 final states back into reduced-precision state pool in 1 launch."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = dst_pool.shape[1], dst_pool.shape[2], dst_pool.shape[3]
    elems = v * k
    if (
        dst_pool.is_cuda
        and dst_pool.stride(2) == k
        and dst_pool.stride(3) == 1
        and src_fp32.stride(2) == k
        and src_fp32.stride(3) == 1
        and elems % 1024 == 0
    ):
        _scatter_fp32_to_state_kernel[(n, h)](
            src_fp32,
            dst_pool,
            slots,
            src_fp32.stride(0),
            src_fp32.stride(1),
            dst_pool.stride(0),
            dst_pool.stride(1),
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    dst_pool[slots.long()] = src_fp32[:n].to(dst_pool.dtype)


@triton.jit
def _zero_fresh_states_kernel(
    pool_ptr,
    slots_ptr,
    resumed_ptr,
    pool_stride0,
    pool_stride1,
    CHECK_RESUMED: tl.constexpr,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    if CHECK_RESUMED:
        if tl.load(resumed_ptr + req) != 0:
            return
    h = tl.program_id(1)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    base = pool_ptr + slot * pool_stride0 + h * pool_stride1
    zero = tl.zeros((BLOCK,), dtype=pool_ptr.dtype.element_ty)
    for off in tl.static_range(0, ELEMS, BLOCK):
        tl.store(base + off + tl.arange(0, BLOCK), zero)


def _zero_fresh_states(pool: torch.Tensor, slots: torch.Tensor, resumed: torch.Tensor, any_resumed: bool):
    """Zero only non-resumed state slots in-place without reading/writing resumed states."""
    n = slots.numel()
    if n == 0:
        return
    h, v, k = pool.shape[1], pool.shape[2], pool.shape[3]
    elems = v * k
    if pool.is_cuda and pool.stride(2) == k and pool.stride(3) == 1 and elems % 1024 == 0:
        _zero_fresh_states_kernel[(n, h)](
            pool,
            slots,
            resumed,
            pool.stride(0),
            pool.stride(1),
            CHECK_RESUMED=any_resumed,
            ELEMS=elems,
            BLOCK=1024,
            num_warps=8,
        )
        return
    rows = slots.long()
    if not any_resumed:
        pool.index_fill_(0, rows, 0.0)
        return
    pool[rows] = torch.where(resumed[:, None, None, None], pool[rows], 0.0)


@triton.jit
def _unpack_qkv_for_cake_kernel(
    src_ptr,
    v_ptr,
    k_ptr,
    q_ptr,
    T,
    src_stride0,
    V_LEN: tl.constexpr,
    K_LEN: tl.constexpr,
    Q_LEN: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
    blk = tl.program_id(1)
    col = blk * BLOCK + tl.arange(0, BLOCK)
    t_lim = tl.minimum(t0 + BLOCK_T, T)
    if blk < (V_LEN // BLOCK):
        for t in range(t0, t_lim):
            vals = tl.load(src_ptr + t * src_stride0 + col)
            tl.store(v_ptr + t * V_LEN + col, vals)
    elif blk < ((V_LEN + K_LEN) // BLOCK):
        dst_col = col - V_LEN
        for t in range(t0, t_lim):
            vals = tl.load(src_ptr + t * src_stride0 + col)
            tl.store(k_ptr + t * K_LEN + dst_col, vals)
    else:
        dst_col = col - V_LEN - K_LEN
        for t in range(t0, t_lim):
            vals = tl.load(src_ptr + t * src_stride0 + col)
            tl.store(q_ptr + t * Q_LEN + dst_col, vals)


def _pack_qkv_for_cake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """Return contiguous (q [T,H,K], k_flat [T*M,H,K], v_flat [T*M,H,V]) in 1 coalesced pass."""
    T, H, K_dim = q.shape
    M_hh = k.shape[1]
    V_dim = v.shape[-1]
    v_len = M_hh * H * V_dim
    k_len = M_hh * H * K_dim
    q_len = H * K_dim
    elem = q.element_size()
    if (
        q.is_cuda
        and q.dtype == k.dtype == v.dtype
        and q.stride(0) == k.stride(0) == v.stride(0)
        and v.stride(1) == H * V_dim
        and v.stride(2) == V_dim
        and v.stride(3) == 1
        and k.stride(1) == H * K_dim
        and k.stride(2) == K_dim
        and k.stride(3) == 1
        and q.stride(1) == K_dim
        and q.stride(2) == 1
        and k.data_ptr() == v.data_ptr() + v_len * elem
        and q.data_ptr() == k.data_ptr() + k_len * elem
        and v_len % 1024 == 0
        and k_len % 1024 == 0
        and q_len % 1024 == 0
    ):
        dev = q.device
        v_flat = torch.empty((T * M_hh, H, V_dim), dtype=v.dtype, device=dev)
        k_flat = torch.empty((T * M_hh, H, K_dim), dtype=k.dtype, device=dev)
        q_out = torch.empty((T, H, K_dim), dtype=q.dtype, device=dev)
        n_blks = (v_len + k_len + q_len) // 1024
        block_t = 8
        _unpack_qkv_for_cake_kernel[(triton.cdiv(T, block_t), n_blks)](
            v,
            v_flat,
            k_flat,
            q_out,
            T,
            v.stride(0),
            V_LEN=v_len,
            K_LEN=k_len,
            Q_LEN=q_len,
            BLOCK_T=block_t,
            BLOCK=1024,
            num_warps=4,
        )
        return q_out, k_flat, v_flat
    return q.contiguous(), k.contiguous().view(T * M_hh, H, K_dim), v.contiguous().view(T * M_hh, H, V_dim)

# Set to 0 to keep the ordered recurrence for every prefill.
CHUNKED_PREFILL_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_CHUNKED_PREFILL"
# Set to 0 to disable FlashInfer Cake SM100/SM103 GDP prefill (fallback to cuDNN).
CAKE_PREFILL_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_CAKE_PREFILL"
# Set to 0 to disable native FP16 state-pool cuDNN GDP prefill on SM107.
NATIVE_FP16_ENV = "TLLM_SHORTCUT_SM107_NATIVE_FP16_GDP"
# Set to 0 to disable skewed multi-sequence cuDNN GDP state-chain split on SM107.
SKEW_SPLIT_ENV = "TLLM_SHORTCUT_SM107_GDN_SKEW_SPLIT"
# An eager prefill step exposes the cuDNN call's host time (its frontend and a few launches), while the
# ordered recurrence's GPU time grows with the longest context (about 0.75 ms per layer at 1k tokens).
# Steps whose longest context is shorter than this keep the ordered recurrence, which is faster there.
MIN_CONTEXT_TOKENS = 1536
MIN_CONTEXT_TOKENS_DEP = 256
MIN_CONTEXT_TOKENS_SM107 = 128
# Minimum longest-sequence length where FlashInfer Cake GDP prefill beats cuDNN on GB300 (1.46-1.86x).
# Lowered to 512 for DEP so multi-request and tail mixed chunks hit zero-copy native FP16 Cake
# instead of copying FP16 state to FP32 and falling back to cuDNN across all GDP layers.
CAKE_MIN_SEQ_DEP = 512
CAKE_MIN_SEQ_TP = 2048
# Prompt lengths whose first call compiles a kernel family (seconds each): compiled once per process
# before the first real prefill, so that serving does not pay it.
_WARM_UP_LENGTHS = (
    (1,),
    (2,),
    (3,),
    (17,),
    (64,),
    (129,),
    (1000,),
    (8192,),
    (16384,),
    (1, 1),
    (1, 2, 3),
    (100,) * 8,
    (2048,) * 8,
)
_state = {
    "disabled": False,
    "native_fp16_disabled": False,
    "warm": False,
    "warm_dtypes": set(),
    "cake_disabled": False,
    "cake_warm": False,
}


@functools.cache
def _gdp_fwd():
    try:
        from cudnn.linear_attention.ops.gdp import gdp_fwd_overwrite_state
    except ImportError as error:
        logger.info(f"Nemotron Shortcut chunked GDP prefill is off: cuDNN has no GDP op ({error})")
        return None
    return gdp_fwd_overwrite_state


@functools.cache
def _cake_gdp_fn():
    if os.environ.get(CAKE_PREFILL_ENV, "1") == "0":
        return None
    try:
        from flashinfer.gdp_prefill import chunk_gated_delta_product
        import inspect

        sig = inspect.signature(chunk_gated_delta_product)
        if "output_state_indices" not in sig.parameters:
            return None
        from flashinfer.cake_gdp_backend import is_cake_gdp_supported

        if not torch.cuda.is_available() or not is_cake_gdp_supported(torch.device("cuda")):
            return None
        return chunk_gated_delta_product
    except Exception:
        return None


def _tma_ready(t):
    unit = 16 // t.element_size()
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(
            size == 1 or stride % unit == 0 for size, stride in zip(t.shape[:-1], t.stride()[:-1])
        )
    )


def supports_chunked_prefill(q, k, v, log_decay, beta, pool, longest_context) -> bool:
    if _state["disabled"] or os.environ.get(CHUNKED_PREFILL_ENV, "1") == "0":
        return False
    if not (q.is_cuda and q.ndim == 3 and k.ndim == 4 and v.ndim == 4 and pool.ndim == 4):
        return False
    cap = torch.cuda.get_device_capability(q.device)
    if cap not in ((10, 0), (10, 3), (10, 7)) or _gdp_fwd() is None:
        return False
    if cap == (10, 7):
        min_ctx = MIN_CONTEXT_TOKENS_SM107
    else:
        min_ctx = MIN_CONTEXT_TOKENS_DEP if q.shape[1] >= 32 else MIN_CONTEXT_TOKENS
    if longest_context < min_ctx:
        return False
    native_fp16 = (
        cap == (10, 7)
        and not _state["native_fp16_disabled"]
        and os.environ.get(NATIVE_FP16_ENV, "1") == "1"
    )
    pool_ok = pool.dtype in (torch.float32, torch.float16) if native_fp16 else pool.dtype == torch.float32
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    return (
        q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        and log_decay.dtype == torch.float32
        and pool_ok
        and k.shape == (tokens, steps, heads, key_dim)
        and v.shape == (tokens, steps, heads, value_dim)
        and beta.shape == (tokens, steps, heads)
        and log_decay.shape == (tokens, heads)
        and all(_tma_ready(t) for t in (q, k, v))
        and beta.stride()[1:] == (heads, 1)
        and log_decay.stride(1) == 1
        and pool.shape[1:] == (heads, value_dim, key_dim)
        and pool.stride()[1:] == (value_dim * key_dim, key_dim, 1)
        and pool.stride(0) >= heads * value_dim * key_dim
        and pool.stride(0) % 4 == 0
        and pool.data_ptr() % 16 == 0
    )


def can_use_chunked_qk_l2norm(convolved, pool, longest_context) -> bool:
    """True when SM107 chunked GDP prefill can consume pre-L2-normalized Q/K from conv1d."""
    if _state["disabled"] or os.environ.get(CHUNKED_PREFILL_ENV, "1") == "0":
        return False
    if not convolved.is_cuda or convolved.dtype != torch.bfloat16:
        return False
    if torch.cuda.get_device_capability(convolved.device) != (10, 7) or _gdp_fwd() is None:
        return False
    if longest_context < MIN_CONTEXT_TOKENS_SM107:
        return False
    if convolved.data_ptr() % 16 != 0 or convolved.stride(0) % 8 != 0 or convolved.stride(1) != 1:
        return False
    return pool.dtype in (torch.float32, torch.float16) and pool.data_ptr() % 16 == 0


def _call(q, k, v, log_decay, beta, pool, slots, cu_seqlens, *, use_qk_l2norm=True):
    o, _ = _gdp_fwd()(
        q,
        k,
        v,
        log_decay,
        beta,
        cu_seqlens,
        k.shape[1],
        q.shape[-1] ** -0.5,
        pool,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        gate_domain="log",
        state_indices=slots,
    )
    return o


def _warm_up(q, k, v, log_decay, beta, pool, *, use_qk_l2norm=True):
    """Compile the kernel families on scratch inputs laid out as the call's, into scratch rows."""
    _state["warm"] = True
    _state["warm_dtypes"].add((pool.dtype, use_qk_l2norm))
    tokens = max(sum(lengths) for lengths in _WARM_UP_LENGTHS)
    sequences = max(len(lengths) for lengths in _WARM_UP_LENGTHS)
    # The same row pitch and column offsets as the conv output the call's views come from.
    width = q.stride(0)
    start = min(t.data_ptr() for t in (q, k, v))
    max_end = max((t.data_ptr() - start) // t.element_size() + t[0].numel() for t in (q, k, v))
    if max_end <= width:
        rows = q.new_zeros((tokens, width))

        def view(t):
            offset = (t.data_ptr() - start) // t.element_size()
            return rows.as_strided((tokens, *t.shape[1:]), (width, *t.stride()[1:]), offset)

        q_rows, k_rows, v_rows = view(q), view(k), view(v)
    else:
        q_rows = q.new_zeros((tokens, *q.shape[1:]))
        k_rows = k.new_zeros((tokens, *k.shape[1:]))
        v_rows = v.new_zeros((tokens, *v.shape[1:]))
    decay = log_decay.new_zeros((tokens, log_decay.shape[1]))
    gates = beta.new_zeros((tokens, *beta.shape[1:]))
    states = pool.new_zeros(pool.stride(0) * sequences)
    states = states.as_strided((sequences, *pool.shape[1:]), pool.stride())
    for lengths in _WARM_UP_LENGTHS:
        count = sum(lengths)
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        _call(
            q_rows[:count],
            k_rows[:count],
            v_rows[:count],
            decay[:count],
            gates[:count],
            states,
            torch.arange(len(lengths), dtype=torch.int32, device=q.device),
            torch.tensor(bounds, dtype=torch.int32, device=q.device),
            use_qk_l2norm=use_qk_l2norm,
        )


def _cake_warm_up(q, k, v, log_decay, beta, pool):
    """Pre-compile FlashInfer Cake SM100/SM103 GDP prefill modules before serving."""
    _state["cake_warm"] = True
    cake_fn = _cake_gdp_fn()
    if cake_fn is None or _state["cake_disabled"]:
        return
    _, H, K_dim = q.shape
    M_hh = k.shape[1]
    V_dim = v.shape[-1]
    if M_hh != 3 or K_dim != 128 or V_dim != 64 or q.dtype != torch.bfloat16:
        return
    min_seq = CAKE_MIN_SEQ_DEP if H >= 32 else CAKE_MIN_SEQ_TP
    shapes = ((4096,), (8192,), (8192, 8192), (16384,)) if min_seq <= 4096 else ((8192,), (8192, 8192), (16384,))
    max_t = max(sum(s) for s in shapes)
    max_b = max(len(s) for s in shapes)
    dev = q.device
    wq = torch.zeros((max_t, H, K_dim), dtype=torch.bfloat16, device=dev)
    wk = torch.zeros((max_t * M_hh, H, K_dim), dtype=torch.bfloat16, device=dev)
    wv = torch.zeros((max_t * M_hh, H, V_dim), dtype=torch.bfloat16, device=dev)
    wg = torch.ones((max_t, H), dtype=torch.float32, device=dev)
    wb = torch.zeros((max_t * M_hh, H), dtype=torch.bfloat16, device=dev)
    wpool = torch.zeros((max_b, H, V_dim, K_dim), dtype=pool.dtype, device=dev)
    for lens in shapes:
        tot = sum(lens)
        b = len(lens)
        cu_cpu = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(b)], dtype=torch.int32)
        cu = cu_cpu.to(dev)
        slots = torch.arange(b, dtype=torch.int32, device=dev)
        try:
            cake_fn(
                wq[:tot],
                wk[: tot * M_hh],
                wv[: tot * M_hh],
                g=wg[:tot],
                beta=wb[: tot * M_hh],
                num_householder=M_hh,
                scale=K_dim**-0.5,
                initial_state=wpool,
                output_state=wpool,
                output_final_state=True,
                cu_seqlens=cu,
                cu_seqlens_cpu=cu_cpu,
                use_qk_l2norm_in_kernel=True,
                backend="cake",
                state_indices=slots,
                output_state_indices=slots,
            )
        except Exception as error:
            _state["cake_disabled"] = True
            logger.warning(f"Nemotron Shortcut Cake GDP prefill warmup disabled: {error}")
            return
    torch.cuda.synchronize(dev)


def _try_cake_call(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    cu_seqlens,
    cu_seqlens_cpu=None,
    longest=0,
    g_lin=None,
    use_qk_l2norm=True,
):
    """Run FlashInfer 0.7.7+ Cake SM100/SM103 GDP prefill for long sequences (1.46-1.86x vs cuDNN)."""
    if _state["cake_disabled"]:
        return None
    cake_fn = _cake_gdp_fn()
    if cake_fn is None:
        return None
    if not _state["cake_warm"] and not torch.cuda.is_current_stream_capturing():
        _cake_warm_up(q, k, v, log_decay, beta, pool)
        if _state["cake_disabled"]:
            return None
    T, H, K_dim = q.shape
    M_hh = k.shape[1]
    V_dim = v.shape[-1]
    if (
        M_hh != 3
        or K_dim != 128
        or V_dim != 64
        or q.dtype != torch.bfloat16
        or pool.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return None
    min_seq = CAKE_MIN_SEQ_DEP if H >= 32 else CAKE_MIN_SEQ_TP
    if T < min_seq:
        return None
    if longest > 0 and longest < min_seq:
        return None
    cu_cpu = (
        cu_seqlens_cpu
        if cu_seqlens_cpu is not None
        else cu_seqlens.to("cpu", dtype=torch.int32)
    )
    if cu_cpu.numel() < 2:
        return None
    max_len = longest if longest > 0 else int((cu_cpu[1:] - cu_cpu[:-1]).max().item())
    if max_len < min_seq:
        return None
    try:
        q_c, k_flat, v_flat = _pack_qkv_for_cake(q, k, v)
        beta_flat = beta.contiguous().view(T * M_hh, H)
        if g_lin is None:
            g_lin = torch.exp(log_decay.float())
        out, _ = cake_fn(
            q_c,
            k_flat,
            v_flat,
            g=g_lin,
            beta=beta_flat,
            num_householder=M_hh,
            scale=K_dim**-0.5,
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_cpu,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            backend="cake",
            state_indices=slots,
            output_state_indices=slots,
        )
        return out
    except Exception as error:
        _state["cake_disabled"] = True
        logger.warning(f"Nemotron Shortcut Cake GDP prefill disabled after refusal: {error}")
        return None


def try_cake_prefill_native(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    resumed,
    cu_seqlens,
    any_resumed,
    cu_seqlens_cpu=None,
    longest=0,
    g_lin=None,
    use_qk_l2norm=True,
):
    """Run FlashInfer Cake directly on the native state pool (including FP16) with zero FP32 copy."""
    if _state["cake_disabled"] or _cake_gdp_fn() is None:
        return None
    T, H, K_dim = q.shape
    min_seq = CAKE_MIN_SEQ_DEP if H >= 32 else CAKE_MIN_SEQ_TP
    if T < min_seq or (longest > 0 and longest < min_seq):
        return None
    if (
        k.shape[1] != 3
        or K_dim != 128
        or v.shape[-1] != 64
        or q.dtype != torch.bfloat16
        or pool.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return None
    if not _state["cake_warm"] and not torch.cuda.is_current_stream_capturing():
        _cake_warm_up(q, k, v, log_decay, beta, pool)
        if _state["cake_disabled"]:
            return None
    _zero_fresh_states(pool, slots, resumed, any_resumed)
    return _try_cake_call(
        q,
        k,
        v,
        log_decay,
        beta,
        pool,
        slots,
        cu_seqlens,
        cu_seqlens_cpu,
        longest,
        g_lin=g_lin,
        use_qk_l2norm=use_qk_l2norm,
    )


def _call_maybe_skew_split(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    cu_seqlens,
    cu_seqlens_cpu,
    longest,
    *,
    use_qk_l2norm=True,
):
    if (
        os.environ.get(SKEW_SPLIT_ENV, "1") != "0"
        and cu_seqlens_cpu is not None
        and cu_seqlens_cpu.numel() >= 3
        and torch.cuda.get_device_capability(q.device) == (10, 7)
    ):
        lens = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
        max_len = int(longest) if longest > 0 else int(lens.max().item())
        total = int(q.shape[0])
        if (
            int(cu_seqlens_cpu[0].item()) == 0
            and int(cu_seqlens_cpu[-1].item()) == total
            and int(cu_seqlens.numel()) == int(cu_seqlens_cpu.numel())
            and int(slots.numel()) == int(lens.numel())
            and max_len >= 8192
            and max_len * 5 > (total - max_len) * 7
        ):
            max_idx = int(torch.argmax(lens).item())
            n_seq = int(lens.numel())
            ranges = []
            if max_idx > 0:
                ranges.append((0, max_idx))
            ranges.append((max_idx, max_idx + 1))
            if max_idx + 1 < n_seq:
                ranges.append((max_idx + 1, n_seq))
            out = q.new_empty((total, q.shape[1], v.shape[-1]))
            for s0, s1 in ranges:
                t0 = int(cu_seqlens_cpu[s0].item())
                t1 = int(cu_seqlens_cpu[s1].item())
                if t1 <= t0:
                    continue
                cu_sub = cu_seqlens[s0 : s1 + 1] - t0 if s0 > 0 else cu_seqlens[: s1 + 1]
                slots_sub = slots[s0:s1].clone() if s0 > 0 else slots[:s1]
                out[t0:t1] = _call(
                    q[t0:t1],
                    k[t0:t1],
                    v[t0:t1],
                    log_decay[t0:t1],
                    beta[t0:t1],
                    pool,
                    slots_sub,
                    cu_sub,
                    use_qk_l2norm=use_qk_l2norm,
                )
            return out
    return _call(
        q, k, v, log_decay, beta, pool, slots, cu_seqlens, use_qk_l2norm=use_qk_l2norm
    )


def chunked_prefill(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    resumed,
    cu_seqlens,
    any_resumed,
    cu_seqlens_cpu=None,
    longest=0,
    g_lin=None,
    skip_zero=False,
    use_qk_l2norm=True,
):
    """GDP outputs ``[T, H, V]`` of context rows; final states written to ``pool[slots]``.

    ``slots`` int32 ``[N]``, ``resumed`` bool ``[N]`` on the device, ``cu_seqlens`` ``[N + 1]``
    token bounds, ``any_resumed`` the host-side ``resumed.any()``. Returns None, having changed
    nothing but the fresh rows' zeros, if cuDNN refuses the call; the caller then runs the ordered
    recurrence, and later prefills keep it.
    """
    if not skip_zero:
        _zero_fresh_states(pool, slots, resumed, any_resumed)
    cake_out = _try_cake_call(
        q,
        k,
        v,
        log_decay,
        beta,
        pool,
        slots,
        cu_seqlens,
        cu_seqlens_cpu,
        longest,
        g_lin=g_lin,
        use_qk_l2norm=use_qk_l2norm,
    )
    if cake_out is not None:
        return cake_out
    try:
        if (
            (pool.dtype, use_qk_l2norm) not in _state["warm_dtypes"]
            and not torch.cuda.is_current_stream_capturing()
        ):
            _warm_up(q, k, v, log_decay, beta, pool, use_qk_l2norm=use_qk_l2norm)
        return _call_maybe_skew_split(
            q,
            k,
            v,
            log_decay,
            beta,
            pool,
            slots,
            cu_seqlens,
            cu_seqlens_cpu,
            longest,
            use_qk_l2norm=use_qk_l2norm,
        )
    except (RuntimeError, ValueError) as error:
        if pool.dtype == torch.float16:
            _state["native_fp16_disabled"] = True
            logger.warning(
                f"Nemotron Shortcut native FP16 chunked GDP prefill disabled after refusal: {error}"
            )
            return None
        _state["disabled"] = True
        logger.warning(
            f"Nemotron Shortcut chunked GDP prefill is off after a cuDNN refusal: {error}"
        )
        return None
