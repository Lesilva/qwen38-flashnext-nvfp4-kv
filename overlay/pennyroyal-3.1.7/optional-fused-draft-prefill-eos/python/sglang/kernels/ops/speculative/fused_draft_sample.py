"""Track D3 (2026-12-01): 2-kernel Split-V CUDA-Graph-safe fused draft proposal sampler.

Replaces the 14-kernel PyTorch `sample_draft_proposal` sequence on [B, V] (V=98,304) with
2 Triton kernels (Pass 1: online max/sum_exp + Gumbel-max + greedy argmax in registers using
Philox PRNG; Pass 2: normalize probs + write exact 1-hot for greedy rows + emit topk_p/topk_index).

Zero host syncs, zero temporary [B, V] exponential buffers, CUDA-Graph safe via a persistent
1-element GPU RNG counter incremented on every replay.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_NUM_SPLITS = 16
_SCRATCH: dict = {}


def _get_scratch(device: torch.device, max_bs: int = 32):
    key = (device, max_bs)
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((max_bs, _NUM_SPLITS), dtype=torch.float32, device=device),  # part_max
            torch.empty((max_bs, _NUM_SPLITS), dtype=torch.float32, device=device),  # part_sum
            torch.empty((max_bs, _NUM_SPLITS), dtype=torch.float32, device=device),  # part_gumbel_max
            torch.empty((max_bs, _NUM_SPLITS), dtype=torch.int32, device=device),    # part_gumbel_idx
            torch.empty((max_bs, _NUM_SPLITS), dtype=torch.float32, device=device),  # part_raw_max
            torch.empty((max_bs, _NUM_SPLITS), dtype=torch.int32, device=device),    # part_raw_idx
            torch.zeros((1,), dtype=torch.int64, device=device),                     # rng_counter
        )
        _SCRATCH[key] = buf
    return buf


@triton.jit
def _fused_draft_sample_pass1(
    logits_ptr,
    temps_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_gmax_ptr,
    part_gidx_ptr,
    part_rmax_ptr,
    part_ridx_ptr,
    rng_ctr_ptr,
    stride_lb,
    V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)

    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
    seed_base = tl.load(rng_ctr_ptr).to(tl.uint32)
    seed = seed_base * 1000003 + b.to(tl.uint32) * 97 + 17

    m_scaled = -float("inf")
    d_sum = 0.0
    best_g = -float("inf")
    best_gi = 0
    best_r = -float("inf")
    best_ri = 0

    for off in range(v_start, v_end, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < v_end
        raw = tl.load(logits_ptr + b * stride_lb + cols, mask=mask, other=-float("inf")).to(tl.float32)
        scaled = tl.where(mask, raw * inv_t, -float("inf"))

        # Online softmax stats
        blk_m = tl.max(scaled, axis=0)
        new_m = tl.maximum(m_scaled, blk_m)
        d_sum = d_sum * tl.exp(m_scaled - new_m) + tl.sum(tl.where(mask, tl.exp(scaled - new_m), 0.0), axis=0)
        m_scaled = new_m

        # Exact greedy argmax on raw logits
        blk_rm = tl.max(raw, axis=0)
        if blk_rm > best_r:
            best_r = blk_rm
            # Lowest index achieving blk_rm
            is_best = mask & (raw == blk_rm)
            best_ri = tl.min(tl.where(is_best, cols, V), axis=0)

        # Gumbel-max trick in log-space: scaled - log(-log(u)) is identical to argmax(probs / Exp(1))
        # Clamp u strictly inside (1e-7, 1 - 1e-7) so -log(-log(u)) is finite.
        u = tl.rand(seed, cols.to(tl.uint32))
        u = tl.maximum(tl.minimum(u, 1.0 - 1e-7), 1e-7)
        g_score = tl.where(mask, scaled - tl.log(-tl.log(u)), -float("inf"))
        blk_gm = tl.max(g_score, axis=0)
        if blk_gm > best_g:
            best_g = blk_gm
            is_gb = mask & (g_score == blk_gm)
            best_gi = tl.min(tl.where(is_gb, cols, V), axis=0)

    out_off = b * NUM_SPLITS + s
    tl.store(part_max_ptr + out_off, m_scaled)
    tl.store(part_sum_ptr + out_off, d_sum)
    tl.store(part_gmax_ptr + out_off, best_g)
    tl.store(part_gidx_ptr + out_off, best_gi)
    tl.store(part_rmax_ptr + out_off, best_r)
    tl.store(part_ridx_ptr + out_off, best_ri)


@triton.jit
def _fused_draft_sample_pass2(
    logits_ptr,
    temps_ptr,
    top_ks_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_gmax_ptr,
    part_gidx_ptr,
    part_rmax_ptr,
    part_ridx_ptr,
    rng_ctr_ptr,
    probs_ptr,
    topk_p_ptr,
    topk_idx_ptr,
    stride_lb,
    stride_pb,
    HAS_TOP_KS: tl.constexpr,
    V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)

    sp = tl.arange(0, NUM_SPLITS)
    base = b * NUM_SPLITS + sp

    p_max = tl.load(part_max_ptr + base)
    p_sum = tl.load(part_sum_ptr + base)
    g_max = tl.max(p_max, axis=0)
    g_sum = tl.sum(p_sum * tl.exp(p_max - g_max), axis=0)
    inv_z = tl.where(g_sum > 0.0, 1.0 / g_sum, 0.0)

    is_greedy = False
    if HAS_TOP_KS:
        tk = tl.load(top_ks_ptr + b)
        is_greedy = tk == 1

    # Reduce global greedy idx and global sampled idx
    p_rmax = tl.load(part_rmax_ptr + base)
    p_ridx = tl.load(part_ridx_ptr + base)
    r_best = tl.max(p_rmax, axis=0)
    greedy_idx = tl.min(tl.where(p_rmax == r_best, p_ridx, V), axis=0)

    p_gmax = tl.load(part_gmax_ptr + base)
    p_gidx = tl.load(part_gidx_ptr + base)
    g_best = tl.max(p_gmax, axis=0)
    samp_idx = tl.min(tl.where(p_gmax == g_best, p_gidx, V), axis=0)

    chosen_idx = tl.where(is_greedy, greedy_idx, samp_idx)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)

    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    if is_greedy:
        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            val = tl.where(cols == greedy_idx, 1.0, 0.0)
            tl.store(probs_ptr + b * stride_pb + cols, val, mask=mask)
    else:
        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            raw = tl.load(logits_ptr + b * stride_lb + cols, mask=mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(raw * inv_t - g_max) * inv_z
            tl.store(probs_ptr + b * stride_pb + cols, p, mask=mask)

    if s == 0:
        if is_greedy:
            chosen_p = 1.0
        else:
            raw_c = tl.load(logits_ptr + b * stride_lb + chosen_idx).to(tl.float32)
            chosen_p = tl.exp(raw_c * inv_t - g_max) * inv_z
        tl.store(topk_p_ptr + b, chosen_p)
        tl.store(topk_idx_ptr + b, chosen_idx.to(tl.int64))
        if b == 0:
            tl.atomic_add(rng_ctr_ptr, 1)


def fused_sample_draft_proposal(
    next_token_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, V = next_token_logits.shape
    max_bs = max(32, B)
    p_max, p_sum, p_gmax, p_gidx, p_rmax, p_ridx, rng_ctr = _get_scratch(next_token_logits.device, max_bs)
    probs = torch.empty((B, V), dtype=next_token_logits.dtype, device=next_token_logits.device)
    topk_p = torch.empty((B, 1), dtype=next_token_logits.dtype, device=next_token_logits.device)
    topk_index = torch.empty((B, 1), dtype=torch.int64, device=next_token_logits.device)
    temps_1d = temperatures.reshape(-1)
    top_ks_1d = top_ks.reshape(-1) if top_ks is not None else temps_1d

    grid = (B, _NUM_SPLITS)
    _fused_draft_sample_pass1[grid](
        next_token_logits,
        temps_1d,
        p_max,
        p_sum,
        p_gmax,
        p_gidx,
        p_rmax,
        p_ridx,
        rng_ctr,
        next_token_logits.stride(0),
        V=V,
        NUM_SPLITS=_NUM_SPLITS,
        BLOCK_V=1024,
        num_warps=4,
    )
    _fused_draft_sample_pass2[grid](
        next_token_logits,
        temps_1d,
        top_ks_1d,
        p_max,
        p_sum,
        p_gmax,
        p_gidx,
        p_rmax,
        p_ridx,
        rng_ctr,
        probs,
        topk_p,
        topk_index,
        next_token_logits.stride(0),
        probs.stride(0),
        HAS_TOP_KS=(top_ks is not None),
        V=V,
        NUM_SPLITS=_NUM_SPLITS,
        BLOCK_V=1024,
        num_warps=4,
    )
    return probs, topk_p, topk_index
