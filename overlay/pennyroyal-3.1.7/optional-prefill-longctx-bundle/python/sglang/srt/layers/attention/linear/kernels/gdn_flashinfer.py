"""FlashInfer-based kernels for GDN (Gated Delta Network) linear attention.

Both SM90 and SM100 use the same pool layout: [pool, HV, V, K] (K-last).

SM90 (Hopper): full support — decode, prefill, MTP.  State dtype: fp32.
SM100 (Blackwell): full support — decode, prefill, MTP.

Requires flashinfer >= 0.6.14.
"""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.runtime_context import get_exec, mamba_cache_chunk_size
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy import for FlashInfer GDN kernels
# ---------------------------------------------------------------------------
_flashinfer_gdn_available: Optional[bool] = None
_flashinfer_chunk_gated_delta_rule = None
_flashinfer_gated_delta_rule_mtp = None
_flashinfer_gated_delta_rule_decode = None
_flashinfer_gated_delta_rule_mtp_bf16 = None


def is_flashinfer_gdn_wy_output_only_available() -> bool:
    """Return whether FlashInfer exposes the BF16-state WY verify kernel.

    This is intentionally separate from ordinary MTP verify support. SM120 uses
    the WY kernel only for ``gdn_mtp_cache_mode=none``; its existing full-mode
    state-writing verification remains on Triton.
    """
    if not is_cuda():
        return False
    try:
        from flashinfer.gdn_kernels import gated_delta_rule_mtp_wy_output_only

        return callable(gated_delta_rule_mtp_wy_output_only)
    except (ImportError, RuntimeError):
        return False


def maybe_build_flashinfer_checkpoint_plan(
    forward_batch: ForwardBatch,
    forward_metadata: ForwardMetadata,
    device: str,
) -> None:
    """Populate packed FlashInfer checkpoint metadata when tracking requires it."""
    if (
        forward_metadata.track_ssm_h_src is None
        or forward_metadata.track_ssm_h_src.numel() == 0
    ):
        return

    checkpoint_every_n_tokens = mamba_cache_chunk_size()
    # Local patch (2026-12-03, SGLang #50306): build checkpoint plan from CPU lists
    # when available, eliminating 4 GPU->CPU hard syncs per prefill chunk.
    if (
        forward_batch.extend_seq_lens_cpu is not None
        and forward_batch.extend_prefix_lens_cpu is not None
        and getattr(forward_batch, "mamba_track_mask_cpu", None) is not None
        and getattr(forward_batch, "mamba_track_seqlens_cpu", None) is not None
        and len(forward_batch.extend_seq_lens_cpu) == len(forward_batch.mamba_track_mask_cpu)
        and len(forward_batch.extend_seq_lens_cpu) == len(forward_batch.mamba_track_seqlens_cpu)
        and len(forward_batch.extend_seq_lens_cpu) == len(forward_batch.extend_prefix_lens_cpu)
    ):
        extend_seq_lens = torch.tensor(forward_batch.extend_seq_lens_cpu, dtype=torch.int64)
        track_mask = torch.tensor(forward_batch.mamba_track_mask_cpu, dtype=torch.bool)
        relative_track_lens = torch.tensor(
            forward_batch.mamba_track_seqlens_cpu, dtype=torch.int64
        ) - torch.tensor(forward_batch.extend_prefix_lens_cpu, dtype=torch.int64)
    else:
        extend_seq_lens = forward_batch.extend_seq_lens.to(device="cpu", dtype=torch.int64)
        track_mask = forward_batch.mamba_track_mask.to(device="cpu", dtype=torch.bool)
        relative_track_lens = forward_batch.mamba_track_seqlens.to(
            device="cpu", dtype=torch.int64
        ) - forward_batch.extend_prefix_lens.to(device="cpu", dtype=torch.int64)

    # Local patch (2026-11-30, A4c / SGLang #53103): coarsen checkpoint interval via GCD
    # when all tracked relative positions are exact multiples of the base interval,
    # avoiding allocating & writing dozens of unused FP32 SSM state checkpoints.
    base_interval = checkpoint_every_n_tokens
    use_checkpoint = track_mask & (relative_track_lens % base_interval != 0)
    if (
        os.environ.get("QWEN_A_GDN_PREFILL", "0").lower() in ("1", "true", "yes", "on")
        and use_checkpoint.any()
    ):
        # Note: tracked relative positions in FlashInfer checkpoint mode are aligned down to
        # base_interval; coarsen only when every needed checkpoint position is a multiple of g.
        needed_pos = (relative_track_lens[use_checkpoint] // base_interval) * base_interval
        vals = [int(v) for v in needed_pos.tolist() if int(v) > 0]
        if vals:
            g = math.gcd(*vals)
            if g > base_interval and g % base_interval == 0:
                checkpoint_every_n_tokens = g

    checkpoint_counts = extend_seq_lens // checkpoint_every_n_tokens
    checkpoint_cu_starts = torch.zeros(checkpoint_counts.numel() + 1, dtype=torch.int64)
    checkpoint_cu_starts[1:] = torch.cumsum(checkpoint_counts, dim=0)

    track_checkpoint_src = checkpoint_cu_starts[:-1][use_checkpoint] + (
        relative_track_lens[use_checkpoint] // checkpoint_every_n_tokens - 1
    )
    if track_checkpoint_src.numel() and track_checkpoint_src.min() < 0:
        raise ValueError("Tracked GDN state precedes the first FlashInfer checkpoint.")
    assert track_checkpoint_src.numel() == forward_metadata.track_ssm_h_dst.numel()

    forward_metadata.track_ssm_h_src = track_checkpoint_src.to(
        device, non_blocking=True
    )
    forward_metadata.state_checkpoint_cu_starts = checkpoint_cu_starts.to(
        device, non_blocking=True
    )
    forward_metadata.num_state_checkpoints = int(checkpoint_cu_starts[-1])
    forward_metadata.state_checkpoint_every_n_tokens = checkpoint_every_n_tokens


def _get_flashinfer_gdn_kernels():
    """Lazy import for FlashInfer GDN prefill, decode and verify (MTP) kernels.

    Returns (available, prefill_fn, mtp_fn, decode_fn, mtp_bf16_fn).
    """
    global _flashinfer_gdn_available, _flashinfer_chunk_gated_delta_rule, _flashinfer_gated_delta_rule_mtp, _flashinfer_gated_delta_rule_decode, _flashinfer_gated_delta_rule_mtp_bf16
    if _flashinfer_gdn_available is None:
        try:
            os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

            from flashinfer.gdn_decode import (
                gated_delta_rule_decode_pretranspose,
                gated_delta_rule_mtp,
            )
            from flashinfer.gdn_kernels.gdn_decode_bf16_state import (
                gated_delta_rule_mtp as gated_delta_rule_mtp_bf16,
            )
            from flashinfer.gdn_prefill import chunk_gated_delta_rule

            _flashinfer_chunk_gated_delta_rule = chunk_gated_delta_rule
            _flashinfer_gated_delta_rule_mtp = gated_delta_rule_mtp
            _flashinfer_gated_delta_rule_mtp_bf16 = gated_delta_rule_mtp_bf16
            _flashinfer_gated_delta_rule_decode = gated_delta_rule_decode_pretranspose
            _flashinfer_gdn_available = (
                is_cuda() and torch.cuda.get_device_capability()[0] >= 9
            )
            if _flashinfer_gdn_available:
                logger.info("FlashInfer GDN kernels loaded successfully")
        except (ImportError, RuntimeError) as e:
            logger.warning(f"FlashInfer GDN kernels not available: {e}")
            _flashinfer_gdn_available = False
            _flashinfer_gated_delta_rule_decode = None
    return (
        _flashinfer_gdn_available,
        _flashinfer_chunk_gated_delta_rule,
        _flashinfer_gated_delta_rule_mtp,
        _flashinfer_gated_delta_rule_decode,
        _flashinfer_gated_delta_rule_mtp_bf16,
    )


def is_flashinfer_gdn_prefill_available() -> bool:
    """Return whether the kernel loader can construct the prefill path."""
    available, prefill_fn, *_ = _get_flashinfer_gdn_kernels()
    return bool(available and prefill_fn is not None)


# ---------------------------------------------------------------------------
# Kernel implementation
# ---------------------------------------------------------------------------


class FlashInferGDNKernel(LinearAttnKernelBase):
    """FlashInfer kernel for GDN with K-last SSM state layout.

    SM90 (Hopper): decode uses gather/scatter; prefill and MTP verify supported.
    SM100 (Blackwell): decode uses gather/scatter; prefill and MTP verify supported.

    Requires flashinfer >= 0.6.14.
    """

    uses_state_checkpoints = True

    def __init__(self):
        (
            available,
            self._prefill_fn,
            self._mtp_fn,
            self._decode_fn,
            mtp_bf16_fn,
        ) = _get_flashinfer_gdn_kernels()

        if not available:
            raise RuntimeError(
                "FlashInfer GDN kernels are not available. "
                "Requires SM90+ and FlashInfer with GDN kernel support."
            )
        if self._decode_fn is None:
            raise RuntimeError("FlashInfer GDN decode kernel is unavailable.")

        sm_major = torch.cuda.get_device_capability()[0]
        self.use_state_pool = sm_major >= 10
        # The SM120 chunked-prefill kernel only accepts float32 initial
        # states; SM100 accepts the state-pool dtype directly.
        self._prefill_needs_fp32_state = sm_major >= 12
        self.supports_target_verify = sm_major in (9, 10)
        self.supports_none_mode_target_verify = (
            sm_major == 12
            and self.use_state_pool
            and is_flashinfer_gdn_wy_output_only_available()
        )

        if sm_major == 9 and self._prefill_fn is None:
            raise RuntimeError("FlashInfer GDN prefill kernel is unavailable.")
        if self._mtp_fn is None:
            raise RuntimeError("FlashInfer GDN MTP (verify) kernel is unavailable.")

        if self.use_state_pool and mtp_bf16_fn is not None:
            # Adapt bf16 kernel to fp32 kernel interface so target_verify needs no branching.
            def _mtp_bf16_adapted(
                q,
                k,
                v,
                initial_state,
                initial_state_indices,
                A_log,
                a,
                dt_bias,
                b,
                use_qk_l2norm=True,
                **kw,
            ):
                out = mtp_bf16_fn(
                    A_log=A_log.float(),
                    a=a,
                    dt_bias=dt_bias,
                    softplus_beta=1.0,
                    softplus_threshold=20.0,
                    q=q,
                    k=k,
                    v=v,
                    b=b,
                    initial_state_source=initial_state,
                    initial_state_indices=initial_state_indices,
                    use_qk_l2norm_in_kernel=use_qk_l2norm,
                    **kw,
                )
                return out, None

            self._mtp_fn = _mtp_bf16_adapted

        logger.info("Using FlashInfer GDN kernels")

    def can_target_verify(self, cache_mode: str) -> bool:
        """Whether this instance may drive target verification in ``cache_mode``.

        SM120 is intentionally admitted only for the output-only WY path used by
        RecoverSSM. Full mode therefore keeps its established Triton verifier.
        """
        return self.supports_target_verify or (
            cache_mode == "none" and self.supports_none_mode_target_verify
        )

    # ---- decode ----

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        batch_size = cache_indices.shape[0]
        num_heads = q.shape[2]
        head_k_dim = q.shape[3]
        num_v_heads = v.shape[2]
        head_v_dim = v.shape[3]

        query_fi = q.view(batch_size, 1, num_heads, head_k_dim)
        key_fi = k.view(batch_size, 1, num_heads, head_k_dim)
        value_fi = v.view(batch_size, 1, num_v_heads, head_v_dim)
        a_fi = a.view(batch_size, 1, num_v_heads)
        b_fi = b.view(batch_size, 1, num_v_heads)

        if self.use_state_pool:
            output_fi, _ = self._decode_fn(
                q=query_fi,
                k=key_fi,
                v=value_fi,
                state=None,
                A_log=A_log.detach().float(),
                a=a_fi,
                dt_bias=dt_bias.detach(),
                b=b_fi,
                use_qk_l2norm=True,
                initial_state=ssm_states,
                initial_state_indices=cache_indices,
            )
        else:
            # TODO: Once FlashInfer PR#2521 is merged for SM90, gather/scatter
            # will no longer be needed here.
            state_batch = ssm_states[cache_indices]
            output_fi, new_state = self._decode_fn(
                q=query_fi,
                k=key_fi,
                v=value_fi,
                state=state_batch,
                A_log=A_log.detach(),
                a=a_fi,
                dt_bias=dt_bias.detach(),
                b=b_fi,
                scale=None,
                output=None,
                use_qk_l2norm=True,
            )
            ssm_states[cache_indices] = new_state

        return output_fi.view(1, batch_size, num_v_heads, head_v_dim)

    # ---- extend (prefill) ----

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_checkpoint_cu_starts: Optional[torch.Tensor] = None,
        num_state_checkpoints: int = 0,
        state_checkpoint_every_n_tokens: int = 0,
        **kwargs,
    ) -> tuple:
        from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

        total_seq_len = q.shape[1]
        num_v_heads = v.shape[2]
        head_v_dim = v.shape[3]

        if kwargs.get("qk_l2normed", False):
            q_fi = q[0].contiguous()
            k_fi = k[0].contiguous()
        else:
            q_fi = l2norm_fwd(q[0].contiguous())
            k_fi = l2norm_fwd(k[0].contiguous())
        v_fi = v[0].contiguous()

        # g (alpha) and beta: [1, seq, HV] -> [seq, HV], float32 for FlashInfer
        if kwargs.get("g_is_exp", False):
            alpha_fi = g[0] if g.dtype == torch.float32 else g[0].to(torch.float32)
            beta_fi = beta[0] if beta.dtype == torch.float32 else beta[0].to(torch.float32)
        else:
            alpha_fi = torch.exp(g[0].to(torch.float32))
            beta_fi = beta[0].to(torch.float32)

        if self.use_state_pool:
            # Negative indices (e.g. -1) are padding markers for slots not yet
            # assigned to a real sequence; clamp them to 0 (the reserved dummy
            # slot) so the FlashInfer kernel never reads out-of-bounds state.
            ssm_cache_indices = cache_indices.clamp(min=0).to(torch.int64)
            initial_state_fi = (
                ssm_states[ssm_cache_indices].to(torch.float32)
                if self._prefill_needs_fp32_state
                else ssm_states[ssm_cache_indices].contiguous()
            )
            cu_seqlens = query_start_loc.to(torch.int64)  # kernel requires int64
        else:
            # SM90: preserve original negative-index handling (remap to last slot).
            ssm_cache_indices = torch.where(
                cache_indices >= 0,
                cache_indices,
                ssm_states.shape[0] - 1,
            ).to(torch.int64)
            # State must be float32; kernel requires int64 cu_seqlens.
            initial_state_fi = ssm_states[ssm_cache_indices].to(torch.float32)
            cu_seqlens = query_start_loc.to(torch.int64)

        # Keep final state and checkpoints in the same kernel state dtype.
        output_state_fi = torch.empty_like(initial_state_fi)
        state_checkpoints = (
            initial_state_fi.new_empty(
                (num_state_checkpoints, *initial_state_fi.shape[1:])
            )
            if num_state_checkpoints > 0
            else None
        )
        output_fi, output_state_fi = self._prefill_fn(
            q=q_fi,
            k=k_fi,
            v=v_fi,
            g=alpha_fi,
            beta=beta_fi,
            scale=None,
            initial_state=initial_state_fi,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            output_state=output_state_fi,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=state_checkpoint_cu_starts,
            checkpoint_every_n_tokens=state_checkpoint_every_n_tokens,
        )

        # Write back state to pool
        ssm_states.index_copy_(
            0,
            ssm_cache_indices,
            output_state_fi.to(ssm_states.dtype),
        )

        # Output: [seq, HV, V] -> [1, seq, HV, V]
        core_attn_out = output_fi.view(1, total_seq_len, num_v_heads, head_v_dim)

        # Match Triton's [1, checkpoints, H, V, K] intermediate-state layout.
        h = state_checkpoints.unsqueeze(0) if state_checkpoints is not None else None
        return core_attn_out, None, h

    def prewarm_extend(
        self,
        *,
        num_qk_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        io_dtype: torch.dtype,
        pool_state_dtype: torch.dtype,
        checkpoint_every_n_tokens: int,
        device: torch.device,
    ) -> int:
        """Local patch (2026-12-03, SGLang #50306): pre-compile all 4 SM120 FlashInfer
        GDN prefill CuTe variants (CP/Native x no_ckpt/ckpt) before serving so the first
        concurrent or long prefill never incurs a 3-5s JIT freeze."""
        if self._prefill_fn is None or torch.cuda.is_current_stream_capturing():
            return 0
        seq_len = max(checkpoint_every_n_tokens, 64)
        state_dtype = (
            torch.float32
            if (not self.use_state_pool or self._prefill_needs_fp32_state)
            else pool_state_dtype
        )
        ckpts_to_warm = [0] + ([checkpoint_every_n_tokens] if checkpoint_every_n_tokens > 0 else [])
        num_runs = 0
        for num_seqs in (1, 2):
            total = num_seqs * seq_len
            q = torch.zeros((total, num_qk_heads, head_k_dim), dtype=io_dtype, device=device)
            k = torch.zeros_like(q)
            v = torch.zeros((total, num_v_heads, head_v_dim), dtype=io_dtype, device=device)
            alpha = torch.ones((total, num_v_heads), dtype=torch.float32, device=device)
            beta = torch.zeros_like(alpha)
            init_s = torch.zeros(
                (num_seqs, num_v_heads, head_v_dim, head_k_dim),
                dtype=state_dtype, device=device,
            )
            cu = torch.arange(0, total + 1, seq_len, dtype=torch.int64, device=device)
            for ckpt_n in ckpts_to_warm:
                if ckpt_n > 0:
                    per_seq = seq_len // ckpt_n
                    ckpts = init_s.new_empty((num_seqs * per_seq, *init_s.shape[1:]))
                    ckpt_cu = torch.arange(
                        0, num_seqs * per_seq + 1, per_seq, dtype=torch.int64, device=device
                    )
                else:
                    ckpts = None
                    ckpt_cu = None
                try:
                    self._prefill_fn(
                        q=q, k=k, v=v, g=alpha, beta=beta, scale=None,
                        initial_state=init_s, output_final_state=True, cu_seqlens=cu,
                        use_qk_l2norm_in_kernel=False, output_state=torch.empty_like(init_s),
                        state_checkpoints=ckpts, checkpoint_cu_starts=ckpt_cu,
                        checkpoint_every_n_tokens=ckpt_n,
                    )
                    num_runs += 1
                except Exception as e:
                    logger.warning("GDN prewarm skipped (seq=%d, ckpt=%d): %s", num_seqs, ckpt_n, e)
        torch.cuda.current_stream(device).synchronize()
        return num_runs

    # ---- target_verify (MTP) ----

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # MTP verify using FlashInfer gated_delta_rule_mtp kernel (SM90 + SM100+).
        if retrieve_parent_token is not None:
            raise RuntimeError(
                "FlashInfer GDN verify kernel only supports topk=1 "
                "(retrieve_parent_token must be None)."
            )

        seq_len = q.shape[1]
        batch_size = query_start_loc.shape[0] - 1
        draft_token_num = seq_len // batch_size

        num_heads = q.shape[2]
        head_k_dim = q.shape[3]
        num_v_heads = v.shape[2]
        head_v_dim = v.shape[3]

        query_mtp = q.view(batch_size, draft_token_num, num_heads, head_k_dim)
        key_mtp = k.view(batch_size, draft_token_num, num_heads, head_k_dim)
        value_mtp = v.view(batch_size, draft_token_num, num_v_heads, head_v_dim)

        if a is None or b is None or A_log is None or dt_bias is None:
            raise RuntimeError(
                "FlashInfer GDN MTP kernel requires a, b, A_log, dt_bias."
            )

        a_mtp = a.view(batch_size, draft_token_num, num_v_heads)
        b_mtp = b.view(batch_size, draft_token_num, num_v_heads)

        intermediate_states_buffer_mtp = intermediate_states_buffer
        if self.use_state_pool and intermediate_states_buffer is not None:
            # The SM100 bf16 MTP kernel indexes this scratch buffer by the
            # per-call batch id, while SGLang's speculative state cache is
            # pool-scoped and may include an extra dummy slot.
            intermediate_states_buffer_mtp = intermediate_states_buffer[:batch_size]

        # gdn_mtp_cache_mode=none verify is output-only (state is recovered
        # separately). On the SM100/SM120 bf16 state pool, route the verify
        # to the FlashInfer WY output-only kernel (flashinfer PR#3720) — a single
        # launch over all T draft tokens (T x T GEMM + Neumann inverse on tensor
        # cores), faster than the per-token state kernel. Recovery is unaffected
        # (FI cuda-graph path reading the persistent conv-out views on the bf16 state
        # pool, or Triton with a flat k/v stash otherwise).
        if self.use_state_pool:
            if get_exec().mamba.gdn_mtp_cache_mode == "none":
                from flashinfer.gdn_kernels import (
                    gated_delta_rule_mtp_wy_output_only,
                )

                output_wy = gated_delta_rule_mtp_wy_output_only(
                    A_log=A_log.detach().float(),
                    a=a_mtp,
                    dt_bias=dt_bias.detach(),
                    q=query_mtp,
                    k=key_mtp,
                    v=value_mtp,
                    b=b_mtp,
                    initial_state_source=ssm_states,
                    initial_state_indices=cache_indices[:batch_size],
                    output_state_indices=None,
                    intermediate_states_buffer=None,
                    disable_state_update=True,
                    use_qk_l2norm_in_kernel=True,
                    scale=None,
                    output=None,
                )
                # The WY output-only kernel returns a non-contiguous layout that
                # .view() rejects; reshape is a safe superset.
                return output_wy.reshape(1, seq_len, num_v_heads, head_v_dim)

        output_fi, _ = self._mtp_fn(
            q=query_mtp,
            k=key_mtp,
            v=value_mtp,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            A_log=A_log.detach(),
            a=a_mtp,
            dt_bias=dt_bias.detach(),
            b=b_mtp,
            scale=None,
            output=None,
            intermediate_states_buffer=intermediate_states_buffer_mtp,
            disable_state_update=True,
            use_qk_l2norm=True,
        )

        return output_fi.view(1, seq_len, num_v_heads, head_v_dim)


def fi_recovery_kernel(linear_backend):
    """Return the FlashInfer GDN decode kernel iff it drives none-mode
    accepted-state recovery (state-pool recovery), else None.

    Single source of truth for the ``use_fi_recovery`` decision, checked at verify
    (gdn_backend.forward_extend), accepted-state recovery
    (HybridLinearAttnBackend._no_cache_mtp_recompute), and recovery-graph capture
    (HybridLinearAttnBackend.capture_recovery_graphs). Callers that only need the
    boolean use ``fi_recovery_kernel(...) is not None``.
    """
    dispatcher = getattr(linear_backend, "kernel_dispatcher", None)
    decode_kernel = getattr(dispatcher, "decode_kernel", None)
    if isinstance(decode_kernel, FlashInferGDNKernel) and decode_kernel.use_state_pool:
        return decode_kernel
    return None
