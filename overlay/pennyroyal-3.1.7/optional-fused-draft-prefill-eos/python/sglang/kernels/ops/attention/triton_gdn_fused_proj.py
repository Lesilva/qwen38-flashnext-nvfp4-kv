from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import get_bool_env_var, is_hip

_is_hip = is_hip()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip

# =============================================================================
# Fused kernel — reads INTERLEAVED input format
# Used by Qwen3-Next whose checkpoint stores fused in_proj_qkvz weights
# in per-head-group interleaved layout:
#   [g0_q, g0_k, g0_v, g0_z, g1_q, g1_k, g1_v, g1_z, ...]
# =============================================================================


@triton.jit
def fused_qkvzba_split_reshape_cat_kernel(
    mixed_qkv,
    z,
    b,
    a,
    mixed_qkvz,
    mixed_ba,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
):
    i_bs, i_qk = tl.program_id(0), tl.program_id(1)
    QKVZ_DIM_T: tl.constexpr = HEAD_QK * 2 + NUM_HEADS_V // NUM_HEADS_QK * HEAD_V * 2
    BA_DIM_T: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK * 2
    QKV_DIM_T: tl.constexpr = HEAD_QK * 2 + NUM_HEADS_V // NUM_HEADS_QK * HEAD_V
    q_end: tl.constexpr = HEAD_QK
    blk_q_ptr = (
        mixed_qkvz
        + i_bs * NUM_HEADS_QK * QKVZ_DIM_T
        + i_qk * QKVZ_DIM_T
        + tl.arange(0, q_end)
    )
    k_end: tl.constexpr = q_end + HEAD_QK
    blk_k_ptr = (
        mixed_qkvz
        + i_bs * NUM_HEADS_QK * QKVZ_DIM_T
        + i_qk * QKVZ_DIM_T
        + tl.arange(q_end, k_end)
    )
    v_end: tl.constexpr = k_end + NUM_HEADS_V // NUM_HEADS_QK * HEAD_V
    blk_v_ptr = (
        mixed_qkvz
        + i_bs * NUM_HEADS_QK * QKVZ_DIM_T
        + i_qk * QKVZ_DIM_T
        + tl.arange(k_end, v_end)
    )
    z_end: tl.constexpr = v_end + NUM_HEADS_V // NUM_HEADS_QK * HEAD_V
    blk_z_ptr = (
        mixed_qkvz
        + i_bs * NUM_HEADS_QK * QKVZ_DIM_T
        + i_qk * QKVZ_DIM_T
        + tl.arange(v_end, z_end)
    )
    blk_q_st_ptr = (
        mixed_qkv
        + i_bs * NUM_HEADS_QK * QKV_DIM_T
        + i_qk * HEAD_QK
        + tl.arange(0, HEAD_QK)
    )
    blk_k_st_ptr = (
        mixed_qkv
        + i_bs * NUM_HEADS_QK * QKV_DIM_T
        + NUM_HEADS_QK * HEAD_QK
        + i_qk * HEAD_QK
        + tl.arange(0, HEAD_QK)
    )
    blk_v_st_ptr = (
        mixed_qkv
        + i_bs * NUM_HEADS_QK * QKV_DIM_T
        + NUM_HEADS_QK * HEAD_QK * 2
        + i_qk * HEAD_V * NUM_HEADS_V // NUM_HEADS_QK
        + tl.arange(0, HEAD_V * NUM_HEADS_V // NUM_HEADS_QK)
    )
    blk_z_st_ptr = (
        z
        + i_bs * NUM_HEADS_V * HEAD_V
        + i_qk * HEAD_V * NUM_HEADS_V // NUM_HEADS_QK
        + tl.arange(0, HEAD_V * NUM_HEADS_V // NUM_HEADS_QK)
    )
    tl.store(blk_q_st_ptr, tl.load(blk_q_ptr))
    tl.store(blk_k_st_ptr, tl.load(blk_k_ptr))
    tl.store(blk_v_st_ptr, tl.load(blk_v_ptr))
    tl.store(blk_z_st_ptr, tl.load(blk_z_ptr))
    b_end: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK
    a_end: tl.constexpr = b_end + NUM_HEADS_V // NUM_HEADS_QK
    for i in tl.static_range(b_end):
        blk_b_ptr = mixed_ba + i_bs * NUM_HEADS_QK * BA_DIM_T + i_qk * BA_DIM_T + i
        blk_b_st_ptr = b + i_bs * NUM_HEADS_V + i_qk * NUM_HEADS_V // NUM_HEADS_QK + i
        tl.store(blk_b_st_ptr, tl.load(blk_b_ptr))
    for i in tl.static_range(b_end, a_end):
        blk_a_ptr = mixed_ba + i_bs * NUM_HEADS_QK * BA_DIM_T + i_qk * BA_DIM_T + i
        blk_a_st_ptr = (
            a + i_bs * NUM_HEADS_V + i_qk * NUM_HEADS_V // NUM_HEADS_QK + (i - b_end)
        )
        tl.store(blk_a_st_ptr, tl.load(blk_a_ptr))


def fused_qkvzba_split_reshape_cat(
    mixed_qkvz,
    mixed_ba,
    num_heads_qk,
    num_heads_v,
    head_qk,
    head_v,
):
    batch, seq_len = mixed_qkvz.shape[0], 1
    qkv_dim_t = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    mixed_qkv = torch.empty(
        [batch * seq_len, qkv_dim_t],
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    z = torch.empty(
        [batch * seq_len, num_heads_v, head_v],
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        [batch * seq_len, num_heads_v],
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty_like(b)
    if _is_hip and batch * seq_len == 0:
        return mixed_qkv, z, b, a
    grid = (batch * seq_len, num_heads_qk)
    fused_qkvzba_split_reshape_cat_kernel[grid](
        mixed_qkv,
        z,
        b,
        a,
        mixed_qkvz,
        mixed_ba,
        num_heads_qk,
        num_heads_v,
        head_qk,
        head_v,
        num_warps=1,
        num_stages=3,
    )
    return mixed_qkv, z, b, a


# =============================================================================
# Fused kernel — reads CONTIGUOUS input format
# Used by Qwen3.5 whose checkpoint stores in_proj_qkv and in_proj_z separately.
# After MergedColumnParallelLinear loads them, the matmul output is contiguous:
#   mixed_qkvz: [all_q | all_k | all_v | all_z]
#   mixed_ba:   [all_b | all_a]
#
# Output format is identical to the interleaved kernel (same downstream consumer).
# =============================================================================


@triton.jit
def fused_qkvzba_split_reshape_cat_contiguous_kernel(
    mixed_qkv,
    z,
    b,
    a,
    mixed_qkvz,
    mixed_ba,
    qkvz_row_stride,
    ba_row_stride,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
    V_POW2: tl.constexpr,
):
    i_bs, i_qk = tl.program_id(0), tl.program_id(1)

    V_PER_GROUP: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK

    # ── Input dimensions (contiguous layout) ──
    TOTAL_Q: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_K: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_V: tl.constexpr = NUM_HEADS_V * HEAD_V

    # ── Output dimensions ──
    QKV_DIM_T: tl.constexpr = TOTAL_Q + TOTAL_K + TOTAL_V

    # ── Read from contiguous input ──
    # q for head group i_qk: in the all_q region, offset i_qk * HEAD_QK
    blk_q_ptr = (
        mixed_qkvz + i_bs * qkvz_row_stride + i_qk * HEAD_QK + tl.arange(0, HEAD_QK)
    )
    # k for head group i_qk: in the all_k region
    blk_k_ptr = (
        mixed_qkvz
        + i_bs * qkvz_row_stride
        + TOTAL_Q
        + i_qk * HEAD_QK
        + tl.arange(0, HEAD_QK)
    )
    # Base offsets of the v/z regions for head group i_qk. tl.arange only
    # accepts power-of-two extents, so non-power-of-two group sizes (e.g. the
    # v/k head ratio 3 of the dense 27B hybrids) walk the group one
    # HEAD_V-sized head at a time; power-of-two groups keep the single wide
    # vector access. V_POW2 arrives as a wrapper-computed constexpr so the
    # dead branch is pruned before tl.arange validation.
    v_ld_base = (
        mixed_qkvz
        + i_bs * qkvz_row_stride
        + TOTAL_Q
        + TOTAL_K
        + i_qk * V_PER_GROUP * HEAD_V
    )
    z_ld_base = v_ld_base + TOTAL_V

    # ── Write to output (identical layout to the interleaved kernel) ──
    blk_q_st_ptr = mixed_qkv + i_bs * QKV_DIM_T + i_qk * HEAD_QK + tl.arange(0, HEAD_QK)
    blk_k_st_ptr = (
        mixed_qkv
        + i_bs * QKV_DIM_T
        + NUM_HEADS_QK * HEAD_QK
        + i_qk * HEAD_QK
        + tl.arange(0, HEAD_QK)
    )
    v_st_base = (
        mixed_qkv
        + i_bs * QKV_DIM_T
        + NUM_HEADS_QK * HEAD_QK * 2
        + i_qk * V_PER_GROUP * HEAD_V
    )
    z_st_base = z + i_bs * NUM_HEADS_V * HEAD_V + i_qk * V_PER_GROUP * HEAD_V

    tl.store(blk_q_st_ptr, tl.load(blk_q_ptr))
    tl.store(blk_k_st_ptr, tl.load(blk_k_ptr))
    if V_POW2:
        offs_group = tl.arange(0, V_PER_GROUP * HEAD_V)
        tl.store(v_st_base + offs_group, tl.load(v_ld_base + offs_group))
        tl.store(z_st_base + offs_group, tl.load(z_ld_base + offs_group))
    else:
        offs_head = tl.arange(0, HEAD_V)
        for i in tl.static_range(V_PER_GROUP):
            tl.store(
                v_st_base + i * HEAD_V + offs_head,
                tl.load(v_ld_base + i * HEAD_V + offs_head),
            )
            tl.store(
                z_st_base + i * HEAD_V + offs_head,
                tl.load(z_ld_base + i * HEAD_V + offs_head),
            )

    # ── b and a from contiguous [all_b | all_a] ──
    for i in tl.static_range(V_PER_GROUP):
        blk_b_ptr = mixed_ba + i_bs * ba_row_stride + i_qk * V_PER_GROUP + i
        blk_b_st_ptr = b + i_bs * NUM_HEADS_V + i_qk * V_PER_GROUP + i
        tl.store(blk_b_st_ptr, tl.load(blk_b_ptr))

    for i in tl.static_range(V_PER_GROUP):
        blk_a_ptr = (
            mixed_ba + i_bs * ba_row_stride + NUM_HEADS_V + i_qk * V_PER_GROUP + i
        )
        blk_a_st_ptr = a + i_bs * NUM_HEADS_V + i_qk * V_PER_GROUP + i
        tl.store(blk_a_st_ptr, tl.load(blk_a_ptr))


def fused_qkvzba_split_reshape_cat_contiguous(
    mixed_qkvz,
    mixed_ba,
    num_heads_qk,
    num_heads_v,
    head_qk,
    head_v,
):
    """Fused split/reshape/cat for CONTIGUOUS input format (Qwen3.5).

    Input layout:
        mixed_qkvz: [all_q | all_k | all_v | all_z]
        mixed_ba:   [all_b | all_a]

    Output layout (same as fused_qkvzba_split_reshape_cat):
        mixed_qkv: [all_q | all_k | all_v]  (z stripped)
        z: [num_v_heads, head_v]
        b: [num_v_heads]
        a: [num_v_heads]
    """
    batch, seq_len = mixed_qkvz.shape[0], 1
    qkv_dim_t = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    mixed_qkv = torch.empty(
        [batch * seq_len, qkv_dim_t],
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    z = torch.empty(
        [batch * seq_len, num_heads_v, head_v],
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        [batch * seq_len, num_heads_v],
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty_like(b)
    if _is_hip and batch * seq_len == 0:
        return mixed_qkv, z, b, a
    v_per_group = num_heads_v // num_heads_qk
    grid = (batch * seq_len, num_heads_qk)
    # Each program moves `v_per_group * head_v` elements for both v and z. For
    # the small head-group ratios (<= 512 elements) a single warp is the best
    # fit; wider ratios (e.g. 8 v-heads per k-head) need more lanes so the
    # per-program vector load/store does not serialize. The threshold was tuned
    # on MI355X, so it is confined to the HIP/aiter path; every other backend
    # keeps the original `num_warps=1`.
    num_warps = 1
    if _use_aiter:
        v_elems_per_program = (num_heads_v // num_heads_qk) * head_v
        num_warps = 1 if v_elems_per_program <= 512 else 4
    fused_qkvzba_split_reshape_cat_contiguous_kernel[grid](
        mixed_qkv,
        z,
        b,
        a,
        mixed_qkvz,
        mixed_ba,
        mixed_qkvz.stride(0),
        mixed_ba.stride(0),
        num_heads_qk,
        num_heads_v,
        head_qk,
        head_v,
        V_POW2=(v_per_group & (v_per_group - 1)) == 0,
        num_warps=num_warps,
        num_stages=3,
    )
    return mixed_qkv, z, b, a


@triton.jit
def fused_qkv_split_gdn_prefill_kernel(
    q,
    k,
    v,
    mixed_qkv,
    MIXED_QKV_STRIDE_T: tl.constexpr,
    MIXED_QKV_STRIDE_D: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_Q: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    i_t = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)

    q_dim: tl.constexpr = NUM_Q_HEADS * HEAD_Q
    k_dim: tl.constexpr = NUM_K_HEADS * HEAD_K
    v_dim: tl.constexpr = NUM_V_HEADS * HEAD_V
    qk_dim: tl.constexpr = q_dim + k_dim
    qkv_dim: tl.constexpr = qk_dim + v_dim

    mask = offsets < qkv_dim
    values = tl.load(
        mixed_qkv + i_t * MIXED_QKV_STRIDE_T + offsets * MIXED_QKV_STRIDE_D,
        mask=mask,
    )

    q_mask = offsets < q_dim
    tl.store(q + i_t * q_dim + offsets, values, mask=q_mask)

    k_offsets = offsets - q_dim
    k_mask = (offsets >= q_dim) & (offsets < qk_dim)
    tl.store(k + i_t * k_dim + k_offsets, values, mask=k_mask)

    v_offsets = offsets - qk_dim
    v_mask = (offsets >= qk_dim) & (offsets < qkv_dim)
    tl.store(v + i_t * v_dim + v_offsets, values, mask=v_mask)


def fused_qkv_split_gdn_prefill(
    mixed_qkv: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q: int,
    head_k: int,
    head_v: int,
):
    """Split packed post-conv GDN QKV into contiguous FLA prefill tensors.

    `mixed_qkv` is laid out per token as `[all_q | all_k | all_v]`. The FLA
    chunk kernels consume separate contiguous `[1, T, H, D]` tensors, so this
    fused split replaces three independent `aten::copy_` kernels from the
    generic FLA input guard. `mixed_qkv` may be a strided `[T, qkv_dim]` view.
    """
    seq_len = mixed_qkv.shape[0]
    q = torch.empty(
        (1, seq_len, num_q_heads, head_q),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    k = torch.empty(
        (1, seq_len, num_k_heads, head_k),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    v = torch.empty(
        (1, seq_len, num_v_heads, head_v),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )

    qkv_dim = num_q_heads * head_q + num_k_heads * head_k + num_v_heads * head_v
    if _is_hip and seq_len == 0:
        return q, k, v
    fused_qkv_split_gdn_prefill_kernel[(seq_len,)](
        q,
        k,
        v,
        mixed_qkv,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q,
        head_k,
        head_v,
        BLOCK_SIZE=triton.next_power_of_2(qkv_dim),
        num_warps=8,
        num_stages=3,
    )
    return q, k, v


# =============================================================================
# Local patch (2026-11-30, A4b / SGLang #53103): 4-in-1 GDN prefill prep kernel
# Fuses QKV split + GDN gating (+ optional exp(g) & fp32 beta for FlashInfer).
# =============================================================================


@triton.jit
def _fused_gdn_prefill_prep_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    MIXED_STRIDE_T: tl.constexpr,
    MIXED_STRIDE_D: tl.constexpr,
    A_STRIDE_T: tl.constexpr,
    B_STRIDE_T: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_Q: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    EXP_G: tl.constexpr,
):
    i_t = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)

    q_dim: tl.constexpr = NUM_Q_HEADS * HEAD_Q
    k_dim: tl.constexpr = NUM_K_HEADS * HEAD_K
    v_dim: tl.constexpr = NUM_V_HEADS * HEAD_V
    qk_dim: tl.constexpr = q_dim + k_dim
    qkv_dim: tl.constexpr = qk_dim + v_dim

    mask = offsets < qkv_dim
    values = tl.load(
        mixed_qkv_ptr + i_t * MIXED_STRIDE_T + offsets * MIXED_STRIDE_D,
        mask=mask,
    )
    tl.store(q_ptr + i_t * q_dim + offsets, values, mask=offsets < q_dim)
    tl.store(
        k_ptr + i_t * k_dim + (offsets - q_dim),
        values,
        mask=(offsets >= q_dim) & (offsets < qk_dim),
    )
    tl.store(
        v_ptr + i_t * v_dim + (offsets - qk_dim),
        values,
        mask=(offsets >= qk_dim) & (offsets < qkv_dim),
    )

    hv_offs = tl.arange(0, BLOCK_HV)
    hv_mask = hv_offs < NUM_V_HEADS
    a_val = tl.load(a_ptr + i_t * A_STRIDE_T + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + i_t * B_STRIDE_T + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)
    A_log = tl.load(A_log_ptr + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)

    x = a_val + dt_bias
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g = -tl.exp(A_log) * sp
    if EXP_G:
        g = tl.exp(g)
    beta = tl.sigmoid(b_val)

    tl.store(g_ptr + i_t * NUM_V_HEADS + hv_offs, g, mask=hv_mask)
    tl.store(beta_ptr + i_t * NUM_V_HEADS + hv_offs, beta, mask=hv_mask)




# =============================================================================
# Local patch (2026-12-01, P2): 6-in-1 GDN prefill prep kernel
# Fuses QKV split + per-head l2norm(q/k) + GDN gating (+ exp(g) & fp32 beta).
# =============================================================================


@triton.jit
def _fused_gdn_prefill_prep_6in1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    MIXED_STRIDE_T: tl.constexpr,
    MIXED_STRIDE_D: tl.constexpr,
    A_STRIDE_T: tl.constexpr,
    B_STRIDE_T: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_Q: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    EXP_G: tl.constexpr,
    L2_EPS: tl.constexpr,
):
    i_t = tl.program_id(0)

    q_dim: tl.constexpr = NUM_Q_HEADS * HEAD_Q
    k_dim: tl.constexpr = NUM_K_HEADS * HEAD_K
    v_dim: tl.constexpr = NUM_V_HEADS * HEAD_V
    qk_dim: tl.constexpr = q_dim + k_dim

    row_base = mixed_qkv_ptr + i_t * MIXED_STRIDE_T

    hq_offs = tl.arange(0, NUM_Q_HEADS)[:, None]
    dq_offs = tl.arange(0, HEAD_Q)[None, :]
    q_idx = hq_offs * HEAD_Q + dq_offs
    qf = tl.load(row_base + q_idx * MIXED_STRIDE_D).to(tl.float32)
    q_var = tl.sum(qf * qf, axis=1)
    q_val = (qf / tl.sqrt(q_var + L2_EPS)[:, None]).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + i_t * q_dim + q_idx, q_val)

    hk_offs = tl.arange(0, NUM_K_HEADS)[:, None]
    dk_offs = tl.arange(0, HEAD_K)[None, :]
    k_idx = hk_offs * HEAD_K + dk_offs
    kf = tl.load(row_base + (q_dim + k_idx) * MIXED_STRIDE_D).to(tl.float32)
    k_var = tl.sum(kf * kf, axis=1)
    k_val = (kf / tl.sqrt(k_var + L2_EPS)[:, None]).to(k_ptr.dtype.element_ty)
    tl.store(k_ptr + i_t * k_dim + k_idx, k_val)

    v_offs = tl.arange(0, v_dim)
    v_val = tl.load(row_base + (qk_dim + v_offs) * MIXED_STRIDE_D)
    tl.store(v_ptr + i_t * v_dim + v_offs, v_val)

    hv_offs = tl.arange(0, BLOCK_HV)
    hv_mask = hv_offs < NUM_V_HEADS
    a_val = tl.load(a_ptr + i_t * A_STRIDE_T + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + i_t * B_STRIDE_T + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)
    A_log = tl.load(A_log_ptr + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + hv_offs, mask=hv_mask, other=0.0).to(tl.float32)

    x = a_val + dt_bias
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g = -tl.exp(A_log) * sp
    if EXP_G:
        g = tl.exp(g)
    beta = tl.sigmoid(b_val)

    tl.store(g_ptr + i_t * NUM_V_HEADS + hv_offs, g, mask=hv_mask)
    tl.store(beta_ptr + i_t * NUM_V_HEADS + hv_offs, beta, mask=hv_mask)


def fused_gdn_prefill_prep(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q: int,
    head_k: int,
    head_v: int,
    exp_g: bool = False,
    l2norm_qk: bool = False,
    l2_eps: float = 1e-6,
):
    seq_len = mixed_qkv.shape[0]
    q = torch.empty((1, seq_len, num_q_heads, head_q), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    k = torch.empty((1, seq_len, num_k_heads, head_k), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    v = torch.empty((1, seq_len, num_v_heads, head_v), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    g = torch.empty((1, seq_len, num_v_heads), dtype=torch.float32, device=mixed_qkv.device)
    beta_dtype = torch.float32 if exp_g else b.dtype
    beta = torch.empty((1, seq_len, num_v_heads), dtype=beta_dtype, device=mixed_qkv.device)
    qkv_dim = num_q_heads * head_q + num_k_heads * head_k + num_v_heads * head_v
    if _is_hip and seq_len == 0:
        return q, k, v, g, beta
    if (
        l2norm_qk
        and (num_q_heads & (num_q_heads - 1)) == 0
        and (num_k_heads & (num_k_heads - 1)) == 0
        and (head_q & (head_q - 1)) == 0
        and (head_k & (head_k - 1)) == 0
        and ((num_v_heads * head_v) & (num_v_heads * head_v - 1)) == 0
    ):
        _fused_gdn_prefill_prep_6in1_kernel[(seq_len,)](
            q, k, v, g, beta, mixed_qkv, a, b, A_log, dt_bias,
            mixed_qkv.stride(0), mixed_qkv.stride(1), a.stride(0), b.stride(0),
            num_q_heads, num_k_heads, num_v_heads, head_q, head_k, head_v,
            BLOCK_HV=triton.next_power_of_2(num_v_heads),
            EXP_G=exp_g,
            L2_EPS=l2_eps,
            num_warps=8,
            num_stages=3,
        )
        return q, k, v, g, beta
    _fused_gdn_prefill_prep_kernel[(seq_len,)](
        q,
        k,
        v,
        g,
        beta,
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        a.stride(0),
        b.stride(0),
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q,
        head_k,
        head_v,
        BLOCK_SIZE=triton.next_power_of_2(qkv_dim),
        BLOCK_HV=triton.next_power_of_2(num_v_heads),
        EXP_G=exp_g,
        num_warps=8,
        num_stages=3,
    )
    return q, k, v, g, beta
