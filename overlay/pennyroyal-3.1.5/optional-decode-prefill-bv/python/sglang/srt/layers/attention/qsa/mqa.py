"""Weight-free TileLang MQA operators for the simple QSA indexer.

The CUDA kernels are reduced versions of the previously validated Qwen MQA
kernels: the per-head weight input and all unrelated feature branches are
removed. Torch implementations are kept as the only fallback and reference.
"""

import logging
import math
import os
from typing import Optional

import torch

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        split: int = 1,
    ):
        # Local (split-K): `split` CTAs per row block each score a disjoint range of
        # the block's key tiles. Every logit is still produced by exactly one CTA with
        # the same tile arithmetic, so results are bit-identical to split=1; only the
        # grid grows (deep long-context chunks otherwise launch ~8 CTAs on 188 SMs).
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), split, threads=threads) as (
                bx,
                by,
            ):
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                tiles = T.alloc_var(T.int32)
                tile_lo = T.alloc_var(T.int32)
                tile_hi = T.alloc_var(T.int32)
                tiles = T.ceildiv(end_max - start_min, block_n)
                tile_lo = tiles * by // split
                tile_hi = tiles * (by + 1) // split
                if tile_lo < tile_hi:
                    T.copy(Q[row_base * heads, 0], q_shared)
                    for ni in T.Pipelined(tile_hi - tile_lo, num_stages=num_stages):
                        T.copy(K[start_min + (tile_lo + ni) * block_n, 0], k_shared)
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for n, qi, head in T.Parallel(block_n, block_q, heads):
                            scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                        T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                        for qi, n in T.Parallel(block_q, block_n):
                            Logits[
                                row_base + qi, start_min + (tile_lo + ni) * block_n + n
                            ] = reduced[n, qi]

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_fused_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        split: int = 1,
    ):
        # Local (split-K + fused scale): same arithmetic as _tilelang_qsa_mqa_prefill_kernel,
        # dividing by Scale on store (same as _tilelang_qsa_mqa_decode_kernel) and guarding
        # col < keys so logits.div_() is eliminated.
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(T.ceildiv(rows, block_q), split, threads=threads) as (
                bx,
                by,
            ):
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                tiles = T.alloc_var(T.int32)
                tile_lo = T.alloc_var(T.int32)
                tile_hi = T.alloc_var(T.int32)
                tiles = T.ceildiv(end_max - start_min, block_n)
                tile_lo = tiles * by // split
                tile_hi = tiles * (by + 1) // split
                if tile_lo < tile_hi:
                    T.copy(Q[row_base * heads, 0], q_shared)
                    for ni in T.Pipelined(tile_hi - tile_lo, num_stages=num_stages):
                        T.copy(K[start_min + (tile_lo + ni) * block_n, 0], k_shared)
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for n, qi, head in T.Parallel(block_n, block_q, heads):
                            scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                        T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                        for qi, n in T.Parallel(block_q, block_n):
                            col = start_min + (tile_lo + ni) * block_n + n
                            if col < keys:
                                Logits[row_base + qi, col] = reduced[n, qi] / Scale

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # The validated MMA layout wants 64 GEMM rows; pages narrower than
        # that (full_page // ratio compressed views) are packed in sub-page
        # quadrants of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                batch,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                T.copy(Q[bx, 0, :, :], q_shared)
                context_len = ContextLens[bx]

                for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                    group = group_block * groups_per_cta + gi
                    if group * GROUP < context_len:
                        # Python-level unroll: sub_pages is a compile-time
                        # constant and TileLang's pipeliner rejects dynamic
                        # inner loops around shared-memory copies.
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < context_len:
                                T.copy(
                                    KCache[
                                        PageTable[bx, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[sp * page_size : (sp + 1) * page_size, :],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, head in T.Parallel(GROUP, heads):
                            scores[token, head] = T.max(scores[token, head], 0.0)
                        T.reduce_sum(scores, reduced, dim=1, clear=True)
                        for token in T.Parallel(GROUP):
                            position = group * GROUP + token
                            if position < context_len:
                                Logits[bx, position] = reduced[token] / Scale

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        }
    )
    def _tilelang_qsa_mqa_decode_grouped_zc_kernel(
        heads_in: int = 8,
        score_heads: int = 4,
        group_rows: int = 4,
        head_dim: int = 128,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # Local patch (2026-11-30, A0 / SGLang #46631 adapted for SM120 page_size=64):
        # Share compressed-K HBM reads across `group_rows` (4) NEXTN verify rows of the
        # same request. Zero-copy: reads Q[batch, heads_in, head_dim] and PageTable directly.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        assert (group_rows * score_heads) % 8 == 0
        sub_pages = GROUP // page_size
        total_q_cols = group_rows * score_heads

        num_groups = T.dynamic("num_groups")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([num_groups * group_rows, heads_in, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([num_groups * group_rows, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([num_groups * group_rows], T.int32),  # type: ignore
            Logits: T.Tensor([num_groups * group_rows, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                num_groups,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([total_q_cols, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, total_q_cols], T.float32)
                scores_3d = T.reshape(scores, (GROUP, group_rows, score_heads))
                reduced = T.alloc_fragment([GROUP, group_rows], T.float32)

                row_base = bx * group_rows
                for r in T.serial(group_rows):
                    T.copy(
                        Q[row_base + r, 0:score_heads, :],
                        q_shared[r * score_heads : (r + 1) * score_heads, :],
                    )

                max_ctx = T.alloc_var(T.int32)
                max_ctx = 0
                for r in T.serial(group_rows):
                    max_ctx = T.max(max_ctx, ContextLens[row_base + r])

                pt_row = row_base + group_rows - 1
                for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                    group = group_block * groups_per_cta + gi
                    if group * GROUP < max_ctx:
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < max_ctx:
                                T.copy(
                                    KCache[
                                        PageTable[pt_row, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[sp * page_size : (sp + 1) * page_size, :],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, r, h in T.Parallel(GROUP, group_rows, score_heads):
                            scores_3d[token, r, h] = T.max(scores_3d[token, r, h], 0.0)
                        T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                        for token, r in T.Parallel(GROUP, group_rows):
                            position = group * GROUP + token
                            if position < ContextLens[row_base + r]:
                                Logits[row_base + r, position] = (
                                    reduced[token, r] / Scale
                                )

        return kernel


_MQA_DEC_GRP_LOGGED = False


def _mqa_decode_grouped_enabled() -> bool:
    return os.environ.get("QWEN_A_MQA_DEC_GRP", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# Local (split-K): aim for a few waves of CTAs, but keep >= _SPLITK_MIN_TILES key
# tiles per CTA so short windows do not drown in per-CTA Q loads. Powers of two
# bound the number of compiled kernel variants. SGLANG_QSA_MQA_SPLITK=1 disables
# it; any other integer forces that split.
_SPLITK_TARGET_CTAS = 4 * 188
_SPLITK_MIN_TILES = 4
_SPLITK_MAX = 64
_SPLITK_BLOCK_N = 64


def _qsa_mqa_prefill_split(padded_rows: int, keys: int, block_q: int) -> int:
    forced = os.environ.get("SGLANG_QSA_MQA_SPLITK", "auto")
    if forced != "auto":
        return max(1, int(forced))
    row_blocks = max(1, padded_rows // block_q)
    max_by_tiles = max(1, -(-keys // _SPLITK_BLOCK_N) // _SPLITK_MIN_TILES)
    want = min(_SPLITK_MAX, max_by_tiles, -(-_SPLITK_TARGET_CTAS // row_blocks))
    split = 1
    while split * 2 <= want:
        split *= 2
    return split


_MQA_FUSED_LOGGED = False


def _mqa_prefill_fused_enabled() -> bool:
    return os.environ.get("QWEN_P_MQA_FUSED", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
    mask_outside: bool = True,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    fused = _mqa_prefill_fused_enabled()
    # Allocate the padded output once. Appending even a few padding rows with
    # torch.cat would allocate and copy the entire [rows, keys] FP32 matrix,
    # temporarily doubling the dominant prefill buffer for long contexts.
    if fused and not mask_outside:
        logits = torch.empty((padded_rows, keys), dtype=torch.float32, device=q.device)
    else:
        logits = torch.zeros((padded_rows, keys), dtype=torch.float32, device=q.device)
    q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    split = _qsa_mqa_prefill_split(padded_rows, keys, block_q)
    if fused:
        global _MQA_FUSED_LOGGED
        if not _MQA_FUSED_LOGGED:
            _MQA_FUSED_LOGGED = True
            logging.getLogger(__name__).info(
                "hillclimb P2 MQA prefill fused: rows=%d keys=%d mask_outside=%s",
                rows,
                keys,
                mask_outside,
            )
        _tilelang_qsa_mqa_prefill_fused_kernel(
            heads=heads, head_dim=head_dim, block_q=block_q, split=split
        )(
            q_padded.reshape(-1, head_dim),
            k[:, 0].to(torch.bfloat16).contiguous(),
            logits,
            starts,
            ends,
            float(score_scale or math.sqrt(head_dim)),
        )
        logits = logits[:rows]
        if mask_outside:
            _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
        return logits

    _tilelang_qsa_mqa_prefill_kernel(
        heads=heads, head_dim=head_dim, block_q=block_q, split=split
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(torch.bfloat16).contiguous(),
        logits,
        starts,
        ends,
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    group_rows: int = 1,
    score_heads: Optional[int] = None,
    fill_inf: bool = True,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    real_heads = int(score_heads) if score_heads is not None else int(q.shape[1])
    use_grouped = (
        _mqa_decode_grouped_enabled()
        and group_rows == 4
        and q.shape[0] > 0
        and q.shape[0] % group_rows == 0
        and real_heads == 4
        and q.shape[1] >= real_heads
    )
    if use_grouped and not fill_inf:
        logits = torch.empty(
            (q.shape[0], max_model_len),
            dtype=torch.float32,
            device=q.device,
        )
    else:
        logits = torch.full(
            (q.shape[0], max_model_len),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if not q.shape[0] or not max_model_len:
        return logits
    if use_grouped:
        global _MQA_DEC_GRP_LOGGED
        if not _MQA_DEC_GRP_LOGGED:
            _MQA_DEC_GRP_LOGGED = True
            logging.getLogger(__name__).info(
                "A0 grouped QSA decode MQA active: rows=%d heads_in=%d score_heads=%d page_size=%d fill_inf=%s",
                q.shape[0],
                q.shape[1],
                real_heads,
                page_size,
                fill_inf,
            )
        head_dim = int(q.shape[2])
        _tilelang_qsa_mqa_decode_grouped_zc_kernel(
            heads_in=int(q.shape[1]),
            score_heads=real_heads,
            group_rows=group_rows,
            head_dim=head_dim,
            page_size=page_size,
            groups_per_cta=1,
        )(
            q.to(torch.bfloat16).contiguous(),
            k_cache.to(torch.bfloat16).contiguous(),
            page_table.to(device=q.device, dtype=torch.int32).contiguous(),
            context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
            logits,
            float(score_scale or math.sqrt(head_dim)),
        )
        return logits
    # The validated MMA layout requires N (the Q-head dimension) to be a
    # multiple of eight. Zero-padding preserves the weight-free head sum.
    query_heads, head_dim = q.shape[1:]
    kernel_heads = max(8, ((query_heads + 7) // 8) * 8)
    q_kernel = q.to(torch.bfloat16)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    _tilelang_qsa_mqa_decode_kernel(
        heads=kernel_heads, head_dim=head_dim, page_size=page_size
    )(
        q_kernel.unsqueeze(1).contiguous(),
        k_cache.to(torch.bfloat16).contiguous(),
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        logits,
        float(score_scale or math.sqrt(head_dim)),
    )
    return logits


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
    mask_outside: bool = True,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(
            q, k, row_starts, row_ends, score_scale, mask_outside=mask_outside
        )
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    group_rows: int = 1,
    score_heads: Optional[int] = None,
    fill_inf: bool = True,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_decode(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            group_rows=group_rows,
            score_heads=score_heads,
            fill_inf=fill_inf,
        )
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
]
