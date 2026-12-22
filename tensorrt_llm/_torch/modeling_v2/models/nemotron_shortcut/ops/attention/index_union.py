# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Membership words of each query row's selected keys, and the ascending union of a row tile.

The selection engine returns each row's chosen key positions in no particular order. Sparse
attention wants them in ascending order, so that its reduction order does not depend on the
selection engine's schedule, and it wants the rows of one request that read the same keys to
read them once. One program per row tile (consecutive rows of one request):

1. clears the rows' 32-bit membership words (one bit per position) and sets the selected bits
   (for tall tiles a first kernel does this with one program per row, `row_programs`);
2. ORs the rows' words into the tile's union words and takes their exclusive prefix popcount;
3. writes the union in ascending order. Two equivalent ways, chosen by the caller for speed:
   - by rank (`expand=False`): every selected entry goes to the prefix of its word plus the set
     bits below it in the word; linear in the selected entries, for long contexts;
   - by expansion (`expand=True`): every set bit of every union word, while the prefix is taken;
     linear in the positions, for contexts short against the tile's selected entries.

A one-row tile yields the row's selection sorted ascending; with `pad` the rest of the row up to
`topk` is filled with -1, which is a sorted, padded index list.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@triton.jit
def _popc(x):
    return tl.inline_asm_elementwise(
        "popc.b32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
    )


# Strides that follow the step's widest row, and the int32 step tables a pass slices at any row,
# are not specialized: each specialization is a JIT compile in the middle of serving.
@triton.jit
def _merge_pos_mask(p0, m0, p1, m1):
    same = p0 == p1
    return p1, tl.where(same, m0 | m1, m1)


@triton.jit(
    do_not_specialize=[
        "indices",
        "scratch",
        "union",
        "union_mask",
        "union_count",
        "indices_stride",
        "union_stride",
        "mask_stride",
    ]
)
def _mtp_union_smem_kernel(
    indices,
    indices_stride,
    scratch,
    union,
    union_stride,
    union_mask,
    mask_stride,
    union_count,
    W: tl.constexpr,
    TOPK: tl.constexpr,
    CAP: tl.constexpr,
):
    """O(1)-in-seqlen SMEM union of W<=4 decode verify rows per request + compact uint8 mask."""
    t = tl.program_id(0).to(tl.int64)
    row0 = t * W
    i = tl.arange(0, CAP)
    r = i // TOPK
    k = i - r * TOPK
    in_w = r < W
    idx = tl.load(
        indices + (row0 + tl.minimum(r, W - 1)) * indices_stride + k,
        mask=in_w,
        other=-1,
    )
    sentinel = 0x7FFFFFFF
    valid = in_w & (idx >= 0)
    key = tl.where(valid, (idx << 2) | r, sentinel)
    skey = tl.sort(key)
    svalid = skey != sentinel
    pos = tl.where(svalid, skey >> 2, -1)
    rbit = tl.where(svalid, 1 << (skey & 3), 0).to(tl.int32)
    _, rev_mask = tl.associative_scan((pos, rbit), axis=0, combine_fn=_merge_pos_mask, reverse=True)
    sc_base = scratch + t * CAP
    tl.store(sc_base + i, pos)
    tl.debug_barrier()
    prev_pos = tl.load(sc_base + i - 1, mask=i > 0, other=-2)
    is_first = svalid & (pos != prev_pos)
    out_idx = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
    tl.store(union + t * union_stride + out_idx, pos, mask=is_first)
    tl.store(union_mask + t * mask_stride + out_idx, rev_mask.to(tl.uint8), mask=is_first)
    tl.store(union_count + t, tl.sum(is_first.to(tl.int32), axis=0))


def mtp_union_smem(
    indices: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    w: int,
) -> torch.Tensor:
    """Compute O(1)-in-seqlen sorted union and compact uint8 row-membership masks for w<=4 rows/req."""
    n_rows, topk = indices.shape
    num_tiles = n_rows // w
    if num_tiles == 0:
        return union_count
    cap = triton.next_power_of_2(w * topk)
    _mtp_union_smem_kernel[(num_tiles,)](
        indices,
        indices.stride(0),
        scratch,
        union,
        union.stride(0),
        union_mask,
        union_mask.stride(0),
        union_count,
        W=w,
        TOPK=topk,
        CAP=cap,
        num_warps=16,
    )
    return union_count


@triton.jit(
    do_not_specialize=[
        "indices",
        "row_len",
        "union",
        "union_count",
        "indices_stride",
        "union_stride",
    ]
)
def _sort_rows_smem_kernel(
    indices,
    indices_stride,
    row_len,
    union,
    union_stride,
    union_count,
    TOPK: tl.constexpr,
):
    """O(1)-in-seqlen SMEM ascending sort for single-row decode tiles (-1 pads sorted to tail)."""
    r = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, TOPK)
    idx = tl.load(indices + r * indices_stride + k)
    sentinel = 0x7FFFFFFF
    key = tl.where(idx < 0, sentinel, idx)
    sorted_key = tl.sort(key)
    out_val = tl.where(sorted_key == sentinel, -1, sorted_key)
    tl.store(union + r * union_stride + k, out_val)
    length = tl.load(row_len + r)
    tl.store(union_count + r, tl.minimum(length, TOPK))


@triton.jit(
    do_not_specialize=[
        "indices",
        "row_len",
        "tile_row0",
        "tile_rows",
        "indices_stride",
        "bits_stride",
    ]
)
def _index_bits_kernel(
    indices,
    indices_stride,
    row_len,
    tile_row0,
    tile_rows,
    bits,
    bits_stride,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Step 1 for tall tiles, one program per row: the row's words below its tile's last row
    length cleared, then its selected bits set."""
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    nrows = tl.load(tile_rows + t)
    if j >= nrows:
        return
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    row_bits = bits + (row0 + j) * bits_stride
    e_local = tl.arange(0, BLOCK_E)
    for e0 in range(0, words, BLOCK_E):
        e = e0 + e_local
        tl.store(row_bits + e, tl.zeros([BLOCK_E], tl.int32), mask=e < words)
    tl.debug_barrier()
    for e0 in range(0, TOPK, BLOCK_E):
        e = e0 + e_local
        idx = tl.load(indices + (row0 + j) * indices_stride + e, mask=e < TOPK, other=-1)
        safe = tl.maximum(idx, 0)
        tl.atomic_or(row_bits + (safe >> 5), 1 << (safe & 31), mask=idx >= 0, sem="relaxed")


@triton.jit(
    do_not_specialize=[
        "indices",
        "row_len",
        "tile_row0",
        "tile_rows",
        "union",
        "union_count",
        "indices_stride",
        "bits_stride",
        "scratch_stride",
        "union_stride",
    ]
)
def _index_union_kernel(
    indices,
    indices_stride,
    row_len,
    tile_row0,
    tile_rows,
    bits,
    bits_stride,
    scratch,
    scratch_stride,
    union,
    union_stride,
    union_count,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_W: tl.constexpr,
    PAD: tl.constexpr,
    EXPAND: tl.constexpr,
    BITS_DONE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    # Rows of a tile are in increasing length order: the last row bounds every row's keys.
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    e_local = tl.arange(0, BLOCK_E)
    entries = nrows * TOPK
    if not BITS_DONE:
        # Clear the rows' words, (row, word) pairs flattened.
        cleared = nrows * words
        for e0 in range(0, cleared, BLOCK_E):
            e = e0 + e_local
            r = e // words
            tl.store(
                bits + (row0 + r) * bits_stride + (e - r * words),
                tl.zeros([BLOCK_E], tl.int32),
                mask=e < cleared,
            )
        tl.debug_barrier()
        # Set the selected bits, (row, entry) pairs flattened.
        for e0 in range(0, entries, BLOCK_E):
            e = e0 + e_local
            r = e // TOPK
            idx = tl.load(
                indices + (row0 + r) * indices_stride + (e - r * TOPK), mask=e < entries, other=-1
            )
            safe = tl.maximum(idx, 0)
            tl.atomic_or(
                bits + (row0 + r) * bits_stride + (safe >> 5),
                1 << (safe & 31),
                mask=idx >= 0,
                sem="relaxed",
            )
        tl.debug_barrier()
    out = union + t * union_stride
    w_local = tl.arange(0, BLOCK_W)
    carry = 0
    if EXPAND:
        bit = tl.arange(0, 32)
        below_mask = (1 << bit) - 1
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            for r in range(nrows):
                u |= tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
            count = _popc(u)
            first = tl.cumsum(count, 0) - count + carry
            chosen = ((u[:, None] >> bit[None, :]) & 1) != 0
            rank = _popc(u[:, None] & below_mask[None, :])
            tl.store(
                out + first[:, None] + rank,
                w[:, None] * 32 + bit[None, :],
                mask=chosen & w_ok[:, None],
            )
            carry += tl.sum(count, 0)
    else:
        # Union words and their exclusive prefix popcount, in the tile's scratch row.
        union_words = scratch + t * scratch_stride
        prefix = union_words + words
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            for r in range(nrows):
                u |= tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
            count = _popc(u)
            tl.store(union_words + w, u, mask=w_ok)
            tl.store(prefix + w, tl.cumsum(count, 0) - count + carry, mask=w_ok)
            carry += tl.sum(count, 0)
        tl.debug_barrier()
        for e0 in range(0, entries, BLOCK_E):
            e = e0 + e_local
            r = e // TOPK
            idx = tl.load(
                indices + (row0 + r) * indices_stride + (e - r * TOPK), mask=e < entries, other=-1
            )
            ok = idx >= 0
            safe = tl.maximum(idx, 0)
            word = tl.load(union_words + (safe >> 5), mask=ok, other=0, cache_modifier=".cg")
            before = tl.load(prefix + (safe >> 5), mask=ok, other=0, cache_modifier=".cg")
            # Rows of a tile that chose the same position write the same value to its rank.
            rank = before + _popc(word & ((1 << (safe & 31)) - 1))
            tl.store(out + rank, idx, mask=ok)
    if PAD:
        for e0 in range(0, TOPK, BLOCK_E):
            k = e0 + e_local
            tl.store(out + k, tl.full([BLOCK_E], -1, tl.int32), mask=(k >= carry) & (k < TOPK))
    tl.store(union_count + t, carry)


class IndexUnion(OpWrapper):
    """For every row tile `t` (rows `tile_row0[t] ..` + `tile_rows[t]`, consecutive rows of one
    request in increasing length order): write each row's membership words, `bits[r, w]` bit `b`
    set iff position `32 w + b` is in `indices[r]` (entries < 0 are padding), for every word `w`
    below the tile's last row length; then write the ascending union of the tile's selected
    positions to `union[t, :count]` and `count` to `union_count[t]`; with `pad`, also -1 to
    `union[t, count:topk]`. Returns `union_count`.

    `indices` int32 `[N, topk]`, each row a set of distinct positions below its `row_len`, in any
    order. `bits` int32 `[N, >= ceil(max row_len / 32)]`; `scratch` int32
    `[T, >= 2 * ceil(max row_len / 32)]` (unused with `expand`); `union` int32 `[T, cap]` with
    `cap` at least every tile's union size (and `topk` with `pad`). Words past a tile's last row
    length are not written. `expand` only changes how the union is written, not what, and
    `row_programs` (at least every tile's row count) only who writes the words: a first kernel
    with one program per row, for tiles too tall for one program to keep busy.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: verify rows of one request share a tile",
            spec=dict(rows_per_tile=(3, 3, 1), lens=(9000, 2500, 700)),
        ),
        Cell(
            why="decode rows sorted one by one, padded with -1",
            spec=dict(rows_per_tile=(1, 1, 1), lens=(131072, 9000, 700), pad=True),
        ),
        Cell(
            why="prefill tiles of consecutive rows, written by expansion",
            spec=dict(rows_per_tile=(16, 16, 5), lens=(1000, 4200, 8400), expand=True),
        ),
    )

    note = """
    Each program clears and sets its tile's words (plain stores, then relaxed atomic ORs) and
    then reads them back through L2, each phase closed by a CTA barrier. The union is exact:
    it is the set union ordered by position, so a one-row tile yields the row's selection
    sorted ascending, the order a stable sort of the positions gives.
    """

    def __call__(
        self,
        indices: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        bits: torch.Tensor,
        scratch: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
        pad: bool = False,
        expand: bool = False,
        row_programs: int = 0,
        single_row: bool = False,
    ) -> torch.Tensor:
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return union_count
        topk = indices.shape[1]
        if (
            single_row
            and pad
            and not expand
            and row_programs == 0
            and topk > 0
            and (topk & (topk - 1)) == 0
            and topk <= 4096
        ):
            _sort_rows_smem_kernel[(num_tiles,)](
                indices,
                indices.stride(0),
                row_len,
                union,
                union.stride(0),
                union_count,
                TOPK=topk,
                num_warps=4,
            )
            return union_count
        if row_programs:
            _index_bits_kernel[(num_tiles, row_programs)](
                indices,
                indices.stride(0),
                row_len,
                tile_row0,
                tile_rows,
                bits,
                bits.stride(0),
                TOPK=topk,
                BLOCK_E=1024,
                num_warps=4,
            )
        _index_union_kernel[(num_tiles,)](
            indices,
            indices.stride(0),
            row_len,
            tile_row0,
            tile_rows,
            bits,
            bits.stride(0),
            scratch,
            scratch.stride(0),
            union,
            union.stride(0),
            union_count,
            TOPK=topk,
            BLOCK_E=4096,
            BLOCK_W=128 if expand else 1024,
            PAD=pad,
            EXPAND=expand,
            BITS_DONE=row_programs > 0,
            num_warps=8,
        )
        return union_count

    def reference(
        self,
        indices,
        row_len,
        tile_row0,
        tile_rows,
        bits,
        scratch,
        union,
        union_count,
        pad=False,
        expand=False,
        row_programs=0,
    ):
        """The union lists and counts as torch tensors `(union, union_count)`; nothing mutated.

        `bits` and `scratch` are outputs and workspace of the kernel, and `expand` and
        `row_programs` only pick how the kernels write; the reference ignores them.
        """
        out = torch.full_like(union, -1)
        counts = torch.zeros_like(union_count)
        for t, (row0, n) in enumerate(zip(tile_row0.tolist(), tile_rows.tolist())):
            chosen = indices[row0 : row0 + n].flatten()
            chosen = torch.unique(chosen[chosen >= 0])
            out[t, : chosen.numel()] = chosen.to(out.dtype)
            counts[t] = chosen.numel()
        return out, counts

    def is_valid(
        self,
        indices,
        row_len,
        tile_row0,
        tile_rows,
        bits,
        scratch,
        union,
        union_count,
        pad=False,
        expand=False,
        row_programs=0,
    ) -> None:
        words = (int(row_len.max()) + 31) // 32 if row_len.numel() else 0
        assert (
            indices.dtype == torch.int32
            and indices.stride(1) == 1
            and row_len.dtype == torch.int32
            and bits.dtype == torch.int32
            and bits.stride(1) == 1
            and bits.shape[1] >= words
            and scratch.dtype == torch.int32
            and scratch.stride(1) == 1
            and (expand or scratch.shape[1] >= 2 * words)
            and union.dtype == torch.int32
            and union.stride(1) == 1
            and (not pad or union.shape[1] >= indices.shape[1])
            and union_count.dtype == torch.int32
            and tile_row0.dtype == torch.int32
            and tile_rows.dtype == torch.int32
            and (not row_programs or int(tile_rows.max()) <= row_programs)
        ), "IndexUnion received unsupported inputs"


index_union = IndexUnion()
