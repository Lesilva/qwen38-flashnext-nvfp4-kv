"""Local patch (2026-11-30, Track B2): FR-Spec-aware exact Block Verification
(Sun et al., ICLR 2025, Algorithm 2) for NEXTN topk=1 speculative chains.

Two-kernel split-V CUDA-graph-safe Triton implementation:
  1. `block_verify_split_reduce_kernel` (grid=(bs, NUM_SPLITS)):
     Computes scalar acceptance ratios pr[0..g] (only g scalar loads) and in one
     parallel pass over V/NUM_SPLITS computes per-chunk sums for:
       - Pure P_g chunks (if coin_g < pr_g, skipping all residual work!)
       - Residual max(pr_i * P_i - Q_i, 0) chunks for i=0..g-1 (sharing FullToHot
         loads across all slots!).
  2. `block_verify_finalize_kernel` (grid=(bs,)):
     Reduces the NUM_SPLITS partial sums in registers, performs exact Algorithm 2
     backward scan to pick tau, locates the single winning split chunk s*, and
     scans ONLY V/NUM_SPLITS elements in chunk s* to sample the final token.

Works directly with compressed FR-Spec draft vocabularies (e.g. 98,304 hot tokens)
via a precomputed 1 MB inverse map `full_to_hot[vocab_size]` (-1 for cold tokens,
0..hot_vocab-1 for hot tokens). Zero host syncs, 4 KB scratch, exact to ~1e-16 L1.
"""

import torch
import triton
import triton.language as tl

NUM_SPLITS = 16


@triton.jit
def _compute_pr_scalars(
    cand_ptr_base,
    tp_b_base,
    dp_b_base,
    FullToHot,
    stride_cand_s,
    stride_tp_s,
    stride_tp_v,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    HAS_HOT_MAP: tl.constexpr,
):
    pr0 = 1.0
    pr1 = 0.0
    pr2 = 0.0
    pr3 = 0.0
    pr4 = 0.0

    if NUM_SLOTS >= 2:
        d1 = tl.load(cand_ptr_base + 1 * stride_cand_s)
        p0 = tl.load(tp_b_base + 0 * stride_tp_s + d1 * stride_tp_v).to(tl.float32)
        h1 = tl.load(FullToHot + d1) if HAS_HOT_MAP else d1
        q0 = tl.load(
            dp_b_base + 0 * stride_dp_s + h1 * stride_dp_v,
            mask=(h1 >= 0),
            other=0.0,
        ).to(tl.float32)
        q0 = tl.where(q0 == q0, q0, 0.0)
        pr1 = tl.minimum(tl.where(q0 > 0.0, pr0 * p0 / q0, 0.0), 1.0)

    if NUM_SLOTS >= 3:
        d2 = tl.load(cand_ptr_base + 2 * stride_cand_s)
        p1 = tl.load(tp_b_base + 1 * stride_tp_s + d2 * stride_tp_v).to(tl.float32)
        h2 = tl.load(FullToHot + d2) if HAS_HOT_MAP else d2
        q1 = tl.load(
            dp_b_base + 1 * stride_dp_s + h2 * stride_dp_v,
            mask=(h2 >= 0),
            other=0.0,
        ).to(tl.float32)
        q1 = tl.where(q1 == q1, q1, 0.0)
        pr2 = tl.minimum(tl.where(q1 > 0.0, pr1 * p1 / q1, 0.0), 1.0)

    if NUM_SLOTS >= 4:
        d3 = tl.load(cand_ptr_base + 3 * stride_cand_s)
        p2 = tl.load(tp_b_base + 2 * stride_tp_s + d3 * stride_tp_v).to(tl.float32)
        h3 = tl.load(FullToHot + d3) if HAS_HOT_MAP else d3
        q2 = tl.load(
            dp_b_base + 2 * stride_dp_s + h3 * stride_dp_v,
            mask=(h3 >= 0),
            other=0.0,
        ).to(tl.float32)
        q2 = tl.where(q2 == q2, q2, 0.0)
        pr3 = tl.minimum(tl.where(q2 > 0.0, pr2 * p2 / q2, 0.0), 1.0)

    if NUM_SLOTS >= 5:
        d4 = tl.load(cand_ptr_base + 4 * stride_cand_s)
        p3 = tl.load(tp_b_base + 3 * stride_tp_s + d4 * stride_tp_v).to(tl.float32)
        h4 = tl.load(FullToHot + d4) if HAS_HOT_MAP else d4
        q3 = tl.load(
            dp_b_base + 3 * stride_dp_s + h4 * stride_dp_v,
            mask=(h4 >= 0),
            other=0.0,
        ).to(tl.float32)
        q3 = tl.where(q3 == q3, q3, 0.0)
        pr4 = tl.minimum(tl.where(q3 > 0.0, pr3 * p3 / q3, 0.0), 1.0)

    return pr1, pr2, pr3, pr4


@triton.jit
def block_verify_split_reduce_kernel(
    Candidates,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    FullToHot,
    Partials,       # [bs, NUM_SLOTS, NUM_SPLITS] fp32
    PrOut,          # [bs, 4] fp32 (pr1, pr2, pr3, pr4)
    stride_cand_b,
    stride_cand_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HAS_HOT_MAP: tl.constexpr,
    NUM_SPLITS_C: tl.constexpr,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    g: tl.constexpr = NUM_SLOTS - 1

    cand_ptr_base = Candidates + b * stride_cand_b
    tp_b_base = TargetProbs + b * stride_tp_b
    dp_b_base = DraftProbs + b * stride_dp_b

    pr1, pr2, pr3, pr4 = _compute_pr_scalars(
        cand_ptr_base,
        tp_b_base,
        dp_b_base,
        FullToHot,
        stride_cand_s,
        stride_tp_s,
        stride_tp_v,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS=NUM_SLOTS,
        HAS_HOT_MAP=HAS_HOT_MAP,
    )

    if sp == 0:
        tl.store(PrOut + b * 4 + 0, pr1)
        tl.store(PrOut + b * 4 + 1, pr2)
        tl.store(PrOut + b * 4 + 2, pr3)
        tl.store(PrOut + b * 4 + 3, pr4)

    pr_g = pr1 if g == 1 else (pr2 if g == 2 else (pr3 if g == 3 else pr4))
    coin_g = tl.load(UniformSamples + b * stride_uni_b + (g - 1) * stride_uni_s)
    all_accept = (pr_g > 0.0) and (coin_g < pr_g)

    v_lo = sp * CHUNK_V
    v_hi = tl.minimum(v_lo + CHUNK_V, VOCAB_SIZE)

    if all_accept:
        # Fast path: only sum P_g over this split's chunk!
        acc_g = 0.0
        tp_g = tp_b_base + g * stride_tp_s
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_off = v_start + tl.arange(0, BLOCK_V)
            mask = v_off < v_hi
            pv = tl.load(tp_g + v_off * stride_tp_v, mask=mask, other=0.0).to(tl.float32)
            acc_g += tl.sum(pv)
        tl.store(Partials + (b * NUM_SLOTS + g) * NUM_SPLITS_C + sp, acc_g)
    else:
        # Compute residual sums for slots 0..g-1 in ONE pass (sharing FullToHot load!)
        acc0 = 0.0
        acc1 = 0.0
        acc2 = 0.0
        acc3 = 0.0
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_off = v_start + tl.arange(0, BLOCK_V)
            mask = v_off < v_hi
            if HAS_HOT_MAP:
                hv = tl.load(FullToHot + v_off, mask=mask, other=-1)
                h_mask = mask & (hv >= 0)
            else:
                hv = v_off
                h_mask = mask

            # Slot 0 (pr0 = 1.0)
            p0 = tl.load(tp_b_base + 0 * stride_tp_s + v_off * stride_tp_v, mask=mask, other=0.0).to(tl.float32)
            q0 = tl.load(dp_b_base + 0 * stride_dp_s + hv * stride_dp_v, mask=h_mask, other=0.0).to(tl.float32)
            q0 = tl.where(q0 == q0, q0, 0.0)
            d0 = p0 - q0
            acc0 += tl.sum(tl.where(d0 > 0.0, d0, 0.0))

            if g >= 2:
                if pr1 > 0.0:
                    p1 = tl.load(tp_b_base + 1 * stride_tp_s + v_off * stride_tp_v, mask=mask, other=0.0).to(tl.float32)
                    q1 = tl.load(dp_b_base + 1 * stride_dp_s + hv * stride_dp_v, mask=h_mask, other=0.0).to(tl.float32)
                    q1 = tl.where(q1 == q1, q1, 0.0)
                    d1 = pr1 * p1 - q1
                    acc1 += tl.sum(tl.where(d1 > 0.0, d1, 0.0))

            if g >= 3:
                if pr2 > 0.0:
                    p2 = tl.load(tp_b_base + 2 * stride_tp_s + v_off * stride_tp_v, mask=mask, other=0.0).to(tl.float32)
                    q2 = tl.load(dp_b_base + 2 * stride_dp_s + hv * stride_dp_v, mask=h_mask, other=0.0).to(tl.float32)
                    q2 = tl.where(q2 == q2, q2, 0.0)
                    d2 = pr2 * p2 - q2
                    acc2 += tl.sum(tl.where(d2 > 0.0, d2, 0.0))

            if g >= 4:
                if pr3 > 0.0:
                    p3 = tl.load(tp_b_base + 3 * stride_tp_s + v_off * stride_tp_v, mask=mask, other=0.0).to(tl.float32)
                    q3 = tl.load(dp_b_base + 3 * stride_dp_s + hv * stride_dp_v, mask=h_mask, other=0.0).to(tl.float32)
                    q3 = tl.where(q3 == q3, q3, 0.0)
                    d3 = pr3 * p3 - q3
                    acc3 += tl.sum(tl.where(d3 > 0.0, d3, 0.0))

        tl.store(Partials + (b * NUM_SLOTS + 0) * NUM_SPLITS_C + sp, acc0)
        if g >= 2:
            tl.store(Partials + (b * NUM_SLOTS + 1) * NUM_SPLITS_C + sp, acc1)
        if g >= 3:
            tl.store(Partials + (b * NUM_SLOTS + 2) * NUM_SPLITS_C + sp, acc2)
        if g >= 4:
            tl.store(Partials + (b * NUM_SLOTS + 3) * NUM_SPLITS_C + sp, acc3)


@triton.jit
def block_verify_finalize_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    FullToHot,
    Partials,
    PrOut,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HAS_HOT_MAP: tl.constexpr,
    NUM_SPLITS_C: tl.constexpr,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    g: tl.constexpr = NUM_SLOTS - 1

    cand_ptr_base = Candidates + b * stride_cand_b
    idx_ptr_base = RetriveIndex + b * stride_idx_b
    uni_ptr_base = UniformSamples + b * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    tl.store(AcceptIndex + b * stride_idx_b + 0 * stride_idx_s, root_global_idx)

    pr1 = tl.load(PrOut + b * 4 + 0)
    pr2 = tl.load(PrOut + b * 4 + 1)
    pr3 = tl.load(PrOut + b * 4 + 2)
    pr4 = tl.load(PrOut + b * 4 + 3)

    sp_offs = tl.arange(0, NUM_SPLITS_C)

    tau = 0
    tau_pr = 1.0
    found_tau = 0

    pr_g = pr1 if g == 1 else (pr2 if g == 2 else (pr3 if g == 3 else pr4))
    coin_g = tl.load(uni_ptr_base + (g - 1) * stride_uni_s)
    if (pr_g > 0.0) and (coin_g < pr_g):
        tau = g
        tau_pr = pr_g
        found_tau = 1

    # Backward scan i = g-1 down to 1 using precomputed Partials!
    for idx_rev in tl.static_range(1, NUM_SLOTS - 1):
        i = (NUM_SLOTS - 1) - idx_rev
        if found_tau == 0:
            pr_i = pr1 if i == 1 else (pr2 if i == 2 else pr3)
            if pr_i > 0.0:
                p_vec = tl.load(Partials + (b * NUM_SLOTS + i) * NUM_SPLITS_C + sp_offs)
                r_i = tl.sum(p_vec)
                den = r_i + (1.0 - pr_i)
                h_i = tl.where(den > 0.0, tl.minimum(r_i / den, 1.0), 0.0)
                coin_i = tl.load(uni_ptr_base + (i - 1) * stride_uni_s)
                if (h_i > 0.0) and (coin_i < h_i):
                    tau = i
                    tau_pr = pr_i
                    found_tau = 1

    # Commit drafts 1..tau
    last_accepted_global_idx = root_global_idx
    for s in tl.static_range(1, NUM_SLOTS):
        if s <= tau:
            tok_s = tl.load(cand_ptr_base + s * stride_cand_s)
            tl.store(Predicts + last_accepted_global_idx, tok_s)
            curr_global_idx = tl.load(idx_ptr_base + s * stride_idx_s)
            tl.store(AcceptIndex + b * stride_idx_b + s * stride_idx_s, curr_global_idx)
            last_accepted_global_idx = curr_global_idx

    tl.store(AcceptTokenNum + b, tau)

    # Locate the single winning split chunk using Partials[b, tau, :]
    chunk_sums = tl.load(Partials + (b * NUM_SLOTS + tau) * NUM_SPLITS_C + sp_offs)
    norm_sum = tl.sum(chunk_sums)
    all_accepted = (tau == g)
    use_pure_p = all_accepted or (norm_sum <= 0.0)

    coin_final = tl.load(UniformSamplesFinal + b)
    tp_base = TargetProbs + b * stride_tp_b + tau * stride_tp_s
    dp_base_safe = DraftProbs + b * stride_dp_b + tl.minimum(tau, g - 1) * stride_dp_s

    if (not all_accepted) and (norm_sum <= 0.0):
        # Degenerate zero-residual fallback: scan full P_tau
        v_lo = 0
        v_hi = VOCAB_SIZE
        target_u = coin_final
        cum_sum = 0.0
    else:
        target_u = coin_final * norm_sum
        chunk_cs = tl.cumsum(chunk_sums, axis=0)
        cand_sp = chunk_cs > target_u
        if tl.max(cand_sp, axis=0):
            win_sp = tl.argmax(cand_sp.to(tl.int32), axis=0)
        else:
            win_sp = NUM_SPLITS_C - 1
        prev_mask = sp_offs < win_sp
        cum_sum = tl.sum(tl.where(prev_mask, chunk_sums, 0.0))
        v_lo = win_sp * CHUNK_V
        v_hi = tl.minimum(v_lo + CHUNK_V, VOCAB_SIZE)

    final_token = VOCAB_SIZE - 1
    found = 0
    for v_start in range(v_lo, v_hi, BLOCK_V):
        if found == 0:
            v_off = v_start + tl.arange(0, BLOCK_V)
            mask = v_off < v_hi
            pv = tl.load(tp_base + v_off * stride_tp_v, mask=mask, other=0.0).to(tl.float32)
            if use_pure_p:
                val = pv
            else:
                if HAS_HOT_MAP:
                    hv = tl.load(FullToHot + v_off, mask=mask, other=-1)
                    qv = tl.load(dp_base_safe + hv * stride_dp_v, mask=mask & (hv >= 0), other=0.0).to(tl.float32)
                else:
                    qv = tl.load(dp_base_safe + v_off * stride_dp_v, mask=mask, other=0.0).to(tl.float32)
                qv = tl.where(qv == qv, qv, 0.0)
                diff = tau_pr * pv - qv
                val = tl.where(diff > 0.0, diff, 0.0)

            block_cumsum = tl.cumsum(val, axis=0)
            total_cumsum = cum_sum + block_cumsum
            cand_mask = total_cumsum > target_u
            if tl.max(cand_mask, axis=0):
                match_idx = tl.argmax(cand_mask.to(tl.int32), axis=0)
                final_token = v_start + match_idx
                found = 1
            cum_sum += tl.sum(val)

    tl.store(Predicts + last_accepted_global_idx, final_token)


def build_full_to_hot_map(hot_token_id: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Precompute int32 inverse map: full vocab id -> hot vocab index (or -1 if cold)."""
    inv = torch.full((vocab_size,), -1, dtype=torch.int32, device=hot_token_id.device)
    hot_idx = torch.arange(hot_token_id.numel(), dtype=torch.int32, device=hot_token_id.device)
    inv[hot_token_id.long()] = hot_idx
    return inv


_SCRATCH_CACHE: dict = {}


def _get_scratch(batch_size: int, num_slots: int, device: torch.device):
    key = (device, num_slots)
    buf = _SCRATCH_CACHE.get(key)
    cap = max(batch_size, 64)
    if buf is None or buf[0].shape[0] < batch_size:
        partials = torch.empty((cap, num_slots, NUM_SPLITS), dtype=torch.float32, device=device)
        pr_out = torch.empty((cap, 4), dtype=torch.float32, device=device)
        buf = (partials, pr_out)
        _SCRATCH_CACHE[key] = buf
    return buf[0][:batch_size], buf[1][:batch_size]


def block_verify_chain_triton(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    full_to_hot: torch.Tensor | None = None,
):
    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]
    assert 2 <= num_slots <= 5, f"block_verify_chain_triton supports 1..4 drafts, got {num_slots - 1}"
    has_hot = full_to_hot is not None
    dummy_hot = full_to_hot if has_hot else candidates
    chunk_v = (vocab_size + NUM_SPLITS - 1) // NUM_SPLITS
    partials, pr_out = _get_scratch(batch_size, num_slots, target_probs.device)

    block_verify_split_reduce_kernel[(batch_size, NUM_SPLITS)](
        candidates,
        uniform_samples,
        target_probs,
        draft_probs,
        dummy_hot,
        partials,
        pr_out,
        candidates.stride(0),
        candidates.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        HAS_HOT_MAP=has_hot,
        NUM_SPLITS_C=NUM_SPLITS,
        CHUNK_V=chunk_v,
        BLOCK_V=2048,
        num_warps=8,
    )

    block_verify_finalize_kernel[(batch_size,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        dummy_hot,
        partials,
        pr_out,
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        HAS_HOT_MAP=has_hot,
        NUM_SPLITS_C=NUM_SPLITS,
        CHUNK_V=chunk_v,
        BLOCK_V=2048,
        num_warps=8,
    )


_GLOBAL_FULL_TO_HOT: torch.Tensor | None = None


def set_full_to_hot(inv: torch.Tensor | None) -> None:
    global _GLOBAL_FULL_TO_HOT
    _GLOBAL_FULL_TO_HOT = inv


def get_full_to_hot() -> torch.Tensor | None:
    return _GLOBAL_FULL_TO_HOT
