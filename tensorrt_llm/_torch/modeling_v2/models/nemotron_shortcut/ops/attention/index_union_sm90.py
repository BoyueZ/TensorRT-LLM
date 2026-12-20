# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) token-sparse membership bitmaps and ascending tile unions.

Provides:
- ``mtp_union_smem_sm90``: O(1)-in-seqlen SMEM ascending union and compact uint8 row-membership
  masks for MTP decode-verify tiles (W <= 4 rows per request).
- ``index_union_sm90``: Exact ascending union and 32-bit per-row membership words for multi-row
  prefill tiles (BQ consecutive rows of one request).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass._mlir.dialects import llvm

    _SmemAllocator = getattr(getattr(cutlass, "memory", None), "SmemAllocator", None) or cutlass.utils.SmemAllocator
    _HAS_CUTE_HASH = True
except Exception:
    _HAS_CUTE_HASH = False


if _HAS_CUTE_HASH:

    @dsl_user_op
    def _atom_shared_cas_i32(smem_addr: Int32, cmp_val: Int32, new_val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[
                    Int32(smem_addr).ir_value(loc=loc, ip=ip),
                    Int32(cmp_val).ir_value(loc=loc, ip=ip),
                    Int32(new_val).ir_value(loc=loc, ip=ip),
                ],
                asm_string="atom.shared.cas.b32 $0, [$1], $2, $3;",
                constraints="=r,r,r,r",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _atom_shared_add_i32(smem_addr: Int32, val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[
                    Int32(smem_addr).ir_value(loc=loc, ip=ip),
                    Int32(val).ir_value(loc=loc, ip=ip),
                ],
                asm_string="atom.shared.add.u32 $0, [$1], $2;",
                constraints="=r,r,r",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _atom_shared_or_i32(smem_addr: Int32, val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[
                    Int32(smem_addr).ir_value(loc=loc, ip=ip),
                    Int32(val).ir_value(loc=loc, ip=ip),
                ],
                asm_string="atom.shared.or.b32 $0, [$1], $2;",
                constraints="=r,r,r",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_g_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[Int64(addr).ir_value(loc=loc, ip=ip)],
                asm_string="ld.global.nc.s32 $0, [$1];",
                constraints="=r,l",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_g_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            asm_string="st.global.s32 [$0], $1;",
            constraints="l,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_g_u8(addr: Int64, val: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            asm_string="st.global.u8 [$0], $1;",
            constraints="l,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_s_i32(smem_addr: Int32, val: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            asm_string="st.shared.s32 [$0], $1;",
            constraints="r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_s_i32(smem_addr: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip)],
                asm_string="ld.shared.s32 $0, [$1];",
                constraints="=r,r",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_s_v4_i32(smem_addr: Int32, val: Int32, *, loc=None, ip=None):
        v = Int32(val).ir_value(loc=loc, ip=ip)
        llvm.inline_asm(
            res=None,
            operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip), v, v, v, v],
            asm_string="st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
            constraints="r,r,r,r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_s_vol_s16(smem_addr: Int32, val: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            asm_string="{ .reg .s16 r16; cvt.s16.s32 r16, $1; st.volatile.shared.s16 [$0], r16; }",
            constraints="r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_s_vol_s16(smem_addr: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip)],
                asm_string="{ .reg .s16 r16; ld.volatile.shared.s16 r16, [$1]; cvt.s32.s16 $0, r16; }",
                constraints="=r,r",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_s_vol_i32(smem_addr: Int32, val: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            res=None,
            operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            asm_string="st.volatile.shared.s32 [$0], $1;",
            constraints="r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_s_vol_i32(smem_addr: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[Int32(smem_addr).ir_value(loc=loc, ip=ip)],
                asm_string="ld.volatile.shared.s32 $0, [$1];",
                constraints="=r,r",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _hash_u32(val: Int32, mask: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                res=T.i32(),
                operands_=[Int32(val).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
                asm_string="{ .reg .u32 %t; mul.lo.u32 %t, $1, 2654435761; shr.u32 %t, %t, 18; and.b32 $0, %t, $2; }",
                constraints="=r,r,r",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    class MtpUnionHashSm90Kernel:
        """1-pass per-row SMEM open-addressing hash union for W<=4 MTP verify rows."""

        def __init__(self, w: int, topk: int = 2048):
            self.w = w
            self.topk = topk
            self.table_size = 1 << (max(2 * w * topk, 16) - 1).bit_length()
            self.mask_words = (w * topk + 3) // 4
            self.threads = 256

        @cute.jit
        def __call__(
            self,
            idx_ptr: Int64,
            idx_stride: Int64,
            u_ptr: Int64,
            u_stride: Int64,
            m_ptr: Int64,
            m_stride: Int64,
            cnt_ptr: Int64,
            num_tiles: Int32,
            stream,
        ):
            self.kernel(
                idx_ptr, idx_stride, u_ptr, u_stride, m_ptr, m_stride, cnt_ptr
            ).launch(grid=[num_tiles, 1, 1], block=[self.threads, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            idx_ptr: Int64,
            idx_stride: Int64,
            u_ptr: Int64,
            u_stride: Int64,
            m_ptr: Int64,
            m_stride: Int64,
            cnt_ptr: Int64,
        ):
            tid, _, _ = cute.arch.thread_idx()
            t, _, _ = cute.arch.block_idx()

            smem = _SmemAllocator()
            ht_key = smem.allocate_tensor(Int32, cute.make_layout((self.table_size,)), byte_alignment=16)
            ht_slot = smem.allocate_tensor(Int32, cute.make_layout((self.table_size,)), byte_alignment=16)
            sm_mask = smem.allocate_tensor(Int32, cute.make_layout((self.mask_words,)), byte_alignment=16)
            sm_cnt = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

            key_base = ht_key.iterator.toint()
            slot_base = ht_slot.iterator.toint()
            mask_base = sm_mask.iterator.toint()
            cnt_base = sm_cnt.iterator.toint()

            tmask = Int32(self.table_size - 1)
            empty_k = Int32(-1)

            for it in cutlass.range_constexpr(self.table_size // self.threads):
                i = it * self.threads + tid
                _st_s_i32(key_base + i * Int32(4), empty_k)
                _st_s_i32(slot_base + i * Int32(4), empty_k)
            for it in cutlass.range_constexpr((self.mask_words + self.threads - 1) // self.threads):
                i = it * self.threads + tid
                if i < self.mask_words:
                    _st_s_i32(mask_base + i * Int32(4), Int32(0))
            if tid == 0:
                _st_s_i32(cnt_base, Int32(0))
            cute.arch.sync_threads()

            t64 = Int64(t)
            u_row = u_ptr + t64 * u_stride * Int64(4)
            m_row = m_ptr + t64 * m_stride
            row0 = t64 * Int64(self.w)

            for r in cutlass.range_constexpr(self.w):
                r_bit = Int32(1 << r)
                in_row = idx_ptr + (row0 + Int64(r)) * idx_stride * Int64(4)
                for it in cutlass.range_constexpr(self.topk // self.threads):
                    k = it * self.threads + tid
                    pos = _ld_g_i32(in_row + Int64(k) * Int64(4))
                    if pos >= 0:
                        h = _hash_u32(pos, tmask)
                        done = Int32(0)
                        slot = Int32(0)
                        while done == 0:
                            old = _atom_shared_cas_i32(key_base + h * Int32(4), empty_k, pos)
                            if old == empty_k:
                                slot = _atom_shared_add_i32(cnt_base, Int32(1))
                                _st_s_vol_i32(slot_base + h * Int32(4), slot)
                                _st_g_i32(u_row + Int64(slot) * Int64(4), pos)
                                done = Int32(1)
                            elif old == pos:
                                slot = _ld_s_vol_i32(slot_base + h * Int32(4))
                                while slot < Int32(0):
                                    slot = _ld_s_vol_i32(slot_base + h * Int32(4))
                                done = Int32(1)
                            else:
                                h = (h + Int32(1)) & tmask
                        word_idx = slot >> Int32(2)
                        byte_sh = (slot & Int32(3)) << Int32(3)
                        _atom_shared_or_i32(mask_base + word_idx * Int32(4), r_bit << byte_sh)
                cute.arch.sync_threads()

            tot = _ld_s_i32(cnt_base)
            if tid == 0:
                _st_g_i32(cnt_ptr + t64 * Int64(4), tot)
            n_words = (tot + Int32(3)) >> Int32(2)
            for it in cutlass.range_constexpr((self.mask_words + self.threads - 1) // self.threads):
                wi = it * self.threads + tid
                if wi < n_words:
                    wval = _ld_s_i32(mask_base + wi * Int32(4))
                    s0 = wi * Int32(4)
                    if s0 + Int32(3) < tot:
                        _st_g_i32(m_row + Int64(s0), wval)
                    else:
                        for b in cutlass.range_constexpr(4):
                            if s0 + Int32(b) < tot:
                                _st_g_u8(m_row + Int64(s0 + Int32(b)), (wval >> Int32(b * 8)) & Int32(0xFF))

    @functools.lru_cache(maxsize=16)
    def _compile_mtp_union_hash(w: int, topk: int):
        from ..moe.tp_nvls_sm90 import _FastCuteLauncher

        k = MtpUnionHashSm90Kernel(w=w, topk=topk)
        k.kernel.set_name_prefix(
            MtpUnionHashSm90Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
        )
        s = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)
        fn = cute.compile(
            k, Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), s
        )
        return _FastCuteLauncher(fn, ("i64",) * 7 + ("i32",))

    class PrefillUnionHashSm90Kernel:
        """O(1)-in-seqlen SMEM open-addressing hash union for ragged prefill tiles (bq <= 4)."""

        def __init__(self, bq: int, topk: int = 2048):
            self.bq = bq
            self.topk = topk
            self.table_size = 1 << (max(2 * bq * topk, 16) - 1).bit_length()
            self.slot_words = (self.table_size + 1) // 2
            self.mask_words = (bq * topk + 3) // 4
            self.mask_words_v4 = ((self.mask_words + 3) // 4) * 4
            self.threads = 512 if (topk % 512 == 0 and self.table_size >= 4096) else 256

        @cute.jit
        def __call__(
            self,
            idx_ptr: Int64,
            idx_stride: Int64,
            len_ptr: Int64,
            tstart_ptr: Int64,
            tsize_ptr: Int64,
            u_ptr: Int64,
            u_stride: Int64,
            m_ptr: Int64,
            m_stride: Int64,
            cnt_ptr: Int64,
            num_tiles: Int32,
            stream,
        ):
            self.kernel(
                idx_ptr,
                idx_stride,
                len_ptr,
                tstart_ptr,
                tsize_ptr,
                u_ptr,
                u_stride,
                m_ptr,
                m_stride,
                cnt_ptr,
            ).launch(grid=[num_tiles, 1, 1], block=[self.threads, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            idx_ptr: Int64,
            idx_stride: Int64,
            len_ptr: Int64,
            tstart_ptr: Int64,
            tsize_ptr: Int64,
            u_ptr: Int64,
            u_stride: Int64,
            m_ptr: Int64,
            m_stride: Int64,
            cnt_ptr: Int64,
        ):
            tid, _, _ = cute.arch.thread_idx()
            t, _, _ = cute.arch.block_idx()

            smem = _SmemAllocator()
            ht_key = smem.allocate_tensor(Int32, cute.make_layout((self.table_size,)), byte_alignment=16)
            ht_slot = smem.allocate_tensor(Int32, cute.make_layout((self.slot_words,)), byte_alignment=16)
            sm_mask = smem.allocate_tensor(Int32, cute.make_layout((self.mask_words_v4,)), byte_alignment=16)
            sm_cnt = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

            key_base = ht_key.iterator.toint()
            slot_base = ht_slot.iterator.toint()
            mask_base = sm_mask.iterator.toint()
            cnt_base = sm_cnt.iterator.toint()

            tmask = Int32(self.table_size - 1)
            empty_k = Int32(-1)

            for it in cutlass.range_constexpr((self.table_size + self.threads * 4 - 1) // (self.threads * 4)):
                wi = (it * self.threads + tid) * Int32(4)
                if wi < Int32(self.table_size):
                    _st_s_v4_i32(key_base + wi * Int32(4), empty_k)
            for it in cutlass.range_constexpr((self.slot_words + self.threads * 4 - 1) // (self.threads * 4)):
                wi = (it * self.threads + tid) * Int32(4)
                if wi < Int32(self.slot_words):
                    _st_s_v4_i32(slot_base + wi * Int32(4), empty_k)
            for it in cutlass.range_constexpr((self.mask_words_v4 + self.threads * 4 - 1) // (self.threads * 4)):
                wi = (it * self.threads + tid) * Int32(4)
                if wi < Int32(self.mask_words_v4):
                    _st_s_v4_i32(mask_base + wi * Int32(4), Int32(0))
            if tid == 0:
                _st_s_i32(cnt_base, Int32(0))
            cute.arch.sync_threads()

            t64 = Int64(t)
            row0 = Int64(_ld_g_i32(tstart_ptr + t64 * Int64(4)))
            nrows = _ld_g_i32(tsize_ptr + t64 * Int64(4))
            u_row = u_ptr + t64 * u_stride * Int64(4)
            m_row = m_ptr + t64 * m_stride

            for r in cutlass.range_constexpr(self.bq):
                if Int32(r) < nrows:
                    r_bit = Int32(1 << r)
                    row_idx = row0 + Int64(r)
                    row_len = _ld_g_i32(len_ptr + row_idx * Int64(4))
                    in_row = idx_ptr + row_idx * idx_stride * Int64(4)
                    for it in cutlass.range_constexpr(self.topk // self.threads):
                        k = it * self.threads + tid
                        pos = _ld_g_i32(in_row + Int64(k) * Int64(4))
                        if pos >= Int32(0):
                            if pos < row_len:
                                h = _hash_u32(pos, tmask)
                                done = Int32(0)
                                slot = Int32(0)
                                while done == 0:
                                    old = _atom_shared_cas_i32(key_base + h * Int32(4), empty_k, pos)
                                    if old == empty_k:
                                        slot = _atom_shared_add_i32(cnt_base, Int32(1))
                                        _st_s_vol_s16(slot_base + h * Int32(2), slot)
                                        _st_g_i32(u_row + Int64(slot) * Int64(4), pos)
                                        done = Int32(1)
                                    elif old == pos:
                                        slot = _ld_s_vol_s16(slot_base + h * Int32(2))
                                        while slot < Int32(0):
                                            slot = _ld_s_vol_s16(slot_base + h * Int32(2))
                                        done = Int32(1)
                                    else:
                                        h = (h + Int32(1)) & tmask
                                word_idx = slot >> Int32(2)
                                byte_sh = (slot & Int32(3)) << Int32(3)
                                _atom_shared_or_i32(mask_base + word_idx * Int32(4), r_bit << byte_sh)
                cute.arch.sync_threads()

            tot = _ld_s_i32(cnt_base)
            if tid == 0:
                _st_g_i32(cnt_ptr + t64 * Int64(4), tot)
            n_words = (tot + Int32(3)) >> Int32(2)
            for it in cutlass.range_constexpr((self.mask_words + self.threads - 1) // self.threads):
                wi = it * self.threads + tid
                if wi < n_words:
                    wval = _ld_s_i32(mask_base + wi * Int32(4))
                    s0 = wi * Int32(4)
                    if s0 + Int32(3) < tot:
                        _st_g_i32(m_row + Int64(s0), wval)
                    else:
                        for b in cutlass.range_constexpr(4):
                            if s0 + Int32(b) < tot:
                                _st_g_u8(m_row + Int64(s0 + Int32(b)), (wval >> Int32(b * 8)) & Int32(0xFF))

    @functools.lru_cache(maxsize=16)
    def _compile_prefill_union_hash(bq: int, topk: int):
        from ..moe.tp_nvls_sm90 import _FastCuteLauncher

        k = PrefillUnionHashSm90Kernel(bq=bq, topk=topk)
        k.kernel.set_name_prefix(
            PrefillUnionHashSm90Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
        )
        s = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)
        fn = cute.compile(
            k,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            s,
        )
        return _FastCuteLauncher(fn, ("i64",) * 10 + ("i32",))


def can_prefill_union_hash_sm90(bq: int, topk: int) -> bool:
    return bool(_HAS_CUTE_HASH and 2 <= bq <= 4 and (topk % 256) == 0 and (bq * topk) <= 8192)


def prefill_union_hash_sm90(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    tile_starts: torch.Tensor,
    tile_sizes: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    bq: int,
) -> torch.Tensor:
    """O(1)-in-seqlen SMEM hash union for ragged prefill tiles with bq <= 4 (uint8 union_mask)."""
    num_tiles = tile_starts.numel()
    if num_tiles == 0:
        return union_count

    topk = indices.shape[1]
    launcher = _compile_prefill_union_hash(bq, topk)
    launcher.launch(
        (
            indices.data_ptr(),
            indices.stride(0),
            lengths.data_ptr(),
            tile_starts.data_ptr(),
            tile_sizes.data_ptr(),
            union.data_ptr(),
            union.stride(0),
            union_mask.data_ptr(),
            union_mask.stride(0),
            union_count.data_ptr(),
            num_tiles,
        ),
        torch.cuda.current_stream(indices.device).cuda_stream,
    )
    return union_count


def mtp_union_hash_sm90(
    indices: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    w: int,
) -> torch.Tensor:
    """SMEM hash union for w <= 4 MTP verify rows (falls back to Triton sort if unsupported)."""
    n_rows, topk = indices.shape
    num_tiles = n_rows // w
    if num_tiles == 0:
        return union_count
    if _HAS_CUTE_HASH and 2 <= w <= 4 and (topk % 256) == 0 and (w * topk) <= 8192:
        launcher = _compile_mtp_union_hash(w, topk)
        launcher.launch(
            (
                indices.data_ptr(),
                indices.stride(0),
                union.data_ptr(),
                union.stride(0),
                union_mask.data_ptr(),
                union_mask.stride(0),
                union_count.data_ptr(),
                num_tiles,
            ),
            torch.cuda.current_stream(indices.device).cuda_stream,
        )
        return union_count
    return mtp_union_smem_sm90(indices, scratch, union, union_mask, union_count, w)


@triton.jit
def _popc(x):
    return tl.inline_asm_elementwise(
        "popc.b32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _merge_pos_mask(p0, m0, p1, m1):
    same = p0 == p1
    return p1, tl.where(same, m0 | m1, m1)


@triton.jit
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
    """O(1)-in-seqlen SMEM ascending union + uint8 row mask for W <= 4 decode verify rows."""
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


def mtp_union_smem_sm90(
    indices: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    w: int,
) -> torch.Tensor:
    """Compute O(1)-in-seqlen sorted union and uint8 membership masks for w <= 4 rows/request."""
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


@triton.jit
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
    """Per-row bitmap builder for multi-row prefill tiles."""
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


@triton.jit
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
    union_mask,
    mask_stride,
    union_count,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EXPAND: tl.constexpr,
    BITS_DONE: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    row0 = tl.load(tile_row0 + t).to(tl.int64)
    nrows = tl.load(tile_rows + t)
    words = tl.cdiv(tl.load(row_len + row0 + nrows - 1), 32)
    e_local = tl.arange(0, BLOCK_E)
    entries = nrows * TOPK
    if not BITS_DONE:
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
    um_out = union_mask + t * mask_stride
    w_local = tl.arange(0, BLOCK_W)
    carry = 0
    if EXPAND:
        bit = tl.arange(0, 32)
        below_mask = (1 << bit) - 1
        for w0 in range(0, words, BLOCK_W):
            w = w0 + w_local
            w_ok = w < words
            u = tl.zeros([BLOCK_W], tl.int32)
            mask_bits = tl.zeros([BLOCK_W, 32], dtype=tl.int32)
            for r in range(nrows):
                br = tl.load(
                    bits + (row0 + r) * bits_stride + w, mask=w_ok, other=0, cache_modifier=".cg"
                )
                u |= br
                if HAS_MASK:
                    mask_bits |= ((br[:, None] >> bit[None, :]) & 1) << r
            count = _popc(u)
            first = tl.cumsum(count, 0) - count + carry
            chosen = ((u[:, None] >> bit[None, :]) & 1) != 0
            rank = _popc(u[:, None] & below_mask[None, :])
            dst = first[:, None] + rank
            tl.store(
                out + dst,
                w[:, None] * 32 + bit[None, :],
                mask=chosen & w_ok[:, None],
            )
            if HAS_MASK:
                tl.store(
                    um_out + dst,
                    mask_bits.to(um_out.dtype.element_ty),
                    mask=chosen & w_ok[:, None],
                )
            carry += tl.sum(count, 0)
    else:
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
        if HAS_MASK:
            for e0 in range(0, carry, BLOCK_E):
                e = e0 + e_local
                tl.store(um_out + e, tl.zeros([BLOCK_E], tl.int32), mask=e < carry)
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
            rank = before + _popc(word & ((1 << (safe & 31)) - 1))
            tl.store(out + rank, idx, mask=ok)
            if HAS_MASK:
                tl.atomic_or(um_out + rank, 1 << r, mask=ok, sem="relaxed")
    tl.store(union_count + t, carry)


def index_union_sm90(
    indices: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    bits: torch.Tensor,
    scratch: torch.Tensor,
    union: torch.Tensor,
    union_count: torch.Tensor,
    *,
    union_mask: torch.Tensor | None = None,
    expand: bool = False,
    row_programs: int = 0,
) -> torch.Tensor:
    """Build per-row membership words, ascending tile unions, and optional compact masks on SM90."""
    num_tiles = tile_row0.numel()
    if num_tiles == 0:
        return union_count
    topk = indices.shape[1]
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
            BLOCK_E=256,
            num_warps=4,
        )
    has_mask = union_mask is not None
    um_ptr = union if union_mask is None else union_mask
    um_stride = 0 if union_mask is None else union_mask.stride(0)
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
        um_ptr,
        um_stride,
        union_count,
        TOPK=topk,
        BLOCK_E=256,
        BLOCK_W=64 if expand else 256,
        EXPAND=expand,
        BITS_DONE=bool(row_programs),
        HAS_MASK=has_mask,
        num_warps=4,
    )
    return union_count
