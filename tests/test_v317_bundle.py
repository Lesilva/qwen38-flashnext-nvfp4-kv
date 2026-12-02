"""Verification suite for the Pennyroyal 3.1.7 overlay bundle (2026-12-01).

Run inside a Pennyroyal 3.1.7 container with the 3.1.7 overlays mounted (and optionally
QFUSE_DIR=/opt/qfuse pointing to a built extras/qfuse checkout):

  python3 /path/to/tests/test_v317_bundle.py

Covers:
  1. Track S  (#168): Mid-reasoning EOS guard (schedule_batch.py) — 7 unit cases
  2. Track U/A0:     3.1.7 relative MQA fused /Scale + A0 4-row grouped decode (bit-exact)
  3. Track D2:       qfuse MAXT=16 accuracy vs FlashInfer CUTLASS + v3.1.7 contract check (optional if QFUSE_DIR built)
  4. Track D3:       Fused 2-kernel Split-V draft sampler (spec_utils.sample_draft_proposal)
  5. Track P1:       Coalesced sparse_gqa + fused vectorized K+V nvfp4_gather_dequant_kv
  6. Track P2:       6-in-1 GDN prefill prep with fused in-register l2norm(q/k) (bit-exact)
  7. Smoke:          Clean import of all 20 patched modules
"""
import importlib
import os
import sys
import types
import torch

device = "cuda"


def test_1_s168_eos_guard():
    print("\n=== [1/7] Track S: #168 Mid-Reasoning EOS Guard (schedule_batch.py) ===")
    from sglang.srt.managers.schedule_batch import Req

    def make_req(
        require_reasoning=True,
        has_matcher=True,
        is_over=False,
        ignore_eos=False,
        eos_ids=None,
        tok_eos=151645,
        add_stops=None,
        user_stops=None,
        output_ids=None,
    ):
        r = object.__new__(Req)
        r.require_reasoning = require_reasoning
        r._think_end_matcher = object() if has_matcher else None
        r._is_reasoning_over = is_over
        r.sampling_params = types.SimpleNamespace(
            ignore_eos=ignore_eos,
            stop_token_ids=set(user_stops) if user_stops else set(),
        )
        r.eos_token_ids = set(eos_ids) if eos_ids is not None else {151645, 151643}
        r.tokenizer = types.SimpleNamespace(
            eos_token_id=tok_eos,
            additional_stop_token_ids=set(add_stops) if add_stops else set(),
        )
        r.output_ids = list(output_ids) if output_ids is not None else [10, 20, 151645]
        r.finished_reason = None
        r.finished_len = None
        return r

    os.environ["QWEN_S_REASONING_EOS_GUARD"] = "1"
    r1 = make_req(require_reasoning=True, has_matcher=True, is_over=False, output_ids=[10, 20, 151645])
    assert r1._check_token_based_finish([151645]) is False, "Case 1: mid-reasoning EOS must be suppressed"

    r2 = make_req(require_reasoning=True, has_matcher=True, is_over=True, output_ids=[10, 20, 151668, 151645])
    assert r2._check_token_based_finish([151668, 151645]) is True and r2.finished_len == 4, "Case 2 failed"

    r3 = make_req(require_reasoning=True, has_matcher=True, is_over=False, user_stops={999}, output_ids=[10, 151645, 999])
    assert r3._check_token_based_finish([151645, 999]) is True and r3.finished_len == 3, "Case 3 failed"

    r4 = make_req(require_reasoning=False, has_matcher=True, is_over=False, output_ids=[10, 151645])
    assert r4._check_token_based_finish([151645]) is True, "Case 4 failed"

    r5 = make_req(require_reasoning=True, has_matcher=False, is_over=False, output_ids=[10, 151645])
    assert r5._check_token_based_finish([151645]) is True, "Case 5 failed"

    r6 = make_req(require_reasoning=True, has_matcher=True, is_over=True, ignore_eos=True, output_ids=[10, 151645])
    assert r6._check_token_based_finish([151645]) is False, "Case 6 failed"

    os.environ["QWEN_S_REASONING_EOS_GUARD"] = "0"
    r7 = make_req(require_reasoning=True, has_matcher=True, is_over=False, output_ids=[10, 151645])
    assert r7._check_token_based_finish([151645]) is True, "Case 7 failed"
    os.environ["QWEN_S_REASONING_EOS_GUARD"] = "1"
    print("PASS: All 7/7 #168 mid-reasoning EOS guard tests passed!")


def test_2_u317_mqa_relative_and_a0():
    print("\n=== [2/7] Track U + P2 + A0: 3.1.7 Relative MQA (fused /Scale) + A0 Decode Grouped ===")
    from sglang.srt.layers.attention.qsa.mqa import (
        qsa_mqa_decode,
        qsa_mqa_prefill_relative,
        torch_qsa_mqa_prefill_relative,
    )

    rows, heads, dim = 64, 4, 128
    keys, width = 1280, 768
    q = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    k = torch.randn((keys, 1, dim), dtype=torch.bfloat16, device=device)
    starts = torch.cat([torch.zeros(32, dtype=torch.int32), torch.full((32,), 512, dtype=torch.int32)]).to(device)
    ends = torch.cat([torch.full((32,), 512, dtype=torch.int32), torch.full((32,), 1280, dtype=torch.int32)]).to(device)

    os.environ["QWEN_P_MQA_FUSED"] = "0"
    ref_tl = qsa_mqa_prefill_relative(q, k, starts, ends, width)
    os.environ["QWEN_P_MQA_FUSED"] = "1"
    opt_tl = qsa_mqa_prefill_relative(q, k, starts, ends, width)
    ref_th = torch_qsa_mqa_prefill_relative(q, k, starts, ends, width)

    max_diff_tl = 0.0
    max_diff_th = 0.0
    for r in range(rows):
        L = int((ends[r] - starts[r]).item())
        max_diff_tl = max(max_diff_tl, (opt_tl[r, :L] - ref_tl[r, :L]).abs().max().item())
        max_diff_th = max(max_diff_th, (opt_tl[r, :L] - ref_th[r, :L]).abs().max().item())
    print(f"3.1.7 Relative MQA fused /Scale: max_diff vs stock TileLang = {max_diff_tl:.2e}, vs PyTorch ref = {max_diff_th:.2e}")
    assert max_diff_tl < 1e-5 and max_diff_th < 5e-2, f"Relative MQA diff fail: {max_diff_tl} / {max_diff_th}"

    B, page_size, max_pages, max_len = 16, 64, 16, 1024
    qd = torch.randn((B, 4, dim), dtype=torch.bfloat16, device=device)
    k_cache = torch.randn((32, page_size, 1, dim), dtype=torch.bfloat16, device=device)
    pt = torch.randint(0, 32, (4, max_pages), dtype=torch.int32, device=device).repeat_interleave(4, dim=0)
    clens = torch.tensor([500, 501, 502, 503] * 4, dtype=torch.int32, device=device)

    os.environ["QWEN_A_MQA_DEC_GRP"] = "0"
    ref_d = qsa_mqa_decode(qd, k_cache, pt, clens, max_len, group_rows=1, fill_inf=True)
    os.environ["QWEN_A_MQA_DEC_GRP"] = "1"
    opt_d = qsa_mqa_decode(qd, k_cache, pt, clens, max_len, group_rows=4, score_heads=4, fill_inf=False)
    for r in range(B):
        L = int(clens[r].item())
        assert torch.equal(ref_d[r, :L], opt_d[r, :L]), f"A0 decode mismatch on row {r}"
    print("PASS: 3.1.7 Relative MQA fused /Scale + A0 4-row grouped decode (bit-exact) passed!")


def test_3_d2_qfuse_v317():
    print("\n=== [3/7] Track D2: qfuse MAXT=16 + Pennyroyal v3.1.7 Contract Check ===")
    qf_dir = os.environ.get("QFUSE_DIR", "/opt/qfuse")
    if not os.path.isdir(os.path.join(qf_dir, "build")):
        print(f"SKIP: {qf_dir}/build not found (set QFUSE_DIR to a built extras/qfuse checkout to test D2)")
        return
    sys.path.insert(0, qf_dir)
    sys.path.insert(0, os.path.join(qf_dir, "build"))
    import qfuse
    import qfuse_ext
    import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass as fc_mod

    ok = qfuse.check_contract("moe", fc_mod, ["_run_flashinfer_cutlass", "_prepare_input", "FlashInferCutlassMoeQuantInfo"])
    print(f"qfuse contract check on Pennyroyal v3.1.7 flashinfer_cutlass: {ok}")
    assert ok, "qfuse contract mismatch on v3.1.7!"

    from flashinfer import cutlass_fused_moe

    E, H, I, TOPK = 64, 2560, 640, 10
    w13 = torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w13_sf = torch.randint(32, 96, (E, 2 * I, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    w2 = torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(32, 96, (E, H, I // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    ones = torch.full((E,), 0.01, dtype=torch.float32, device=device)
    gs = torch.ones((E,), dtype=torch.float32, device=device)
    qfuse_ext.nvfp4_moe_prealloc(torch.empty((1,), dtype=torch.bfloat16, device=device), 16)

    for T in [4, 8, 12, 16]:
        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        ids = torch.stack([torch.randperm(E, device=device)[:TOPK] for _ in range(T)]).to(torch.int32).contiguous()
        tw = torch.softmax(torch.randn((T, TOPK), device=device), dim=-1).float().contiguous()
        ref = cutlass_fused_moe(
            input=x,
            token_selected_experts=ids,
            token_final_scales=tw,
            fc1_expert_weights=w13.view(torch.int64),
            fc2_expert_weights=w2.view(torch.int64),
            output_dtype=torch.bfloat16,
            quant_scales=[gs, w13_sf.view(torch.int32), ones, gs, w2_sf.view(torch.int32), ones],
        )
        if isinstance(ref, (list, tuple)):
            ref = ref[0]
        y = qfuse_ext.nvfp4_moe_decode(
            x, ids, tw, w13, w13_sf.view(torch.uint8), ones, gs, w2, w2_sf.view(torch.uint8), ones, gs, True
        )
        rel = (y.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-8)
        assert rel < 0.01, f"T={T} rel_err too high: {rel}"
        print(f"  T={T:2d}: rel_err vs CUTLASS = {rel:.4f} PASS")
    del w13, w13_sf, w2, w2_sf
    torch.cuda.empty_cache()


def test_4_d3_spec_utils():
    print("\n=== [4/7] Track D3: spec_utils.sample_draft_proposal (QWEN_D3_FUSED_DRAFT_SAMPLE=1) ===")
    from sglang.srt.speculative.spec_utils import sample_draft_proposal

    V = 98304
    logits = torch.randn((4, V), dtype=torch.bfloat16, device=device) * 1.8
    temps = torch.tensor([[1.0], [0.7], [1.0], [1.0]], dtype=torch.float32, device=device)
    top_ks = torch.tensor([1, -1, 1, -1], dtype=torch.int32, device=device)

    os.environ["QWEN_D3_FUSED_DRAFT_SAMPLE"] = "0"
    rp, rtp, rti = sample_draft_proposal(logits, temps, top_ks=top_ks)
    os.environ["QWEN_D3_FUSED_DRAFT_SAMPLE"] = "1"
    op, otp, oti = sample_draft_proposal(logits, temps, top_ks=top_ks)

    assert torch.equal(rp[[0, 2]], op[[0, 2]]) and torch.equal(rti[[0, 2]], oti[[0, 2]]), "D3 greedy mismatch!"
    sdiff = (rp[[1, 3]].float() - op[[1, 3]].float()).abs().max().item()
    assert sdiff < 2e-3, f"D3 sampled prob diff {sdiff}"
    print(f"PASS: D3 wired in spec_utils (greedy bit-exact, sampled max_diff={sdiff:.2e})")


def test_5_p1_sparse_gqa_and_kv():
    print("\n=== [5/7] Track P1: sparse_attn + nvfp4_gather_dequant_kv (QWEN_P1_SPARSE_GQA_OPT=1) ===")
    from sglang.srt.layers.attention.qsa.nvfp4_kv import nvfp4_gather_dequant, nvfp4_gather_dequant_kv
    from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton_ck

    M, KV_LEN, TOPK, QH, KVH, D = 512, 8192, 512, 16, 2, 256
    k_fp4 = torch.randint(0, 255, (KV_LEN, KVH, D // 2), dtype=torch.uint8, device=device)
    v_fp4 = torch.randint(0, 255, (KV_LEN, KVH, D // 2), dtype=torch.uint8, device=device)
    k_sf = torch.randint(32, 96, (KV_LEN, KVH, D // 16), dtype=torch.uint8, device=device)
    v_sf = torch.randint(32, 96, (KV_LEN, KVH, D // 16), dtype=torch.uint8, device=device)
    k_g = torch.tensor([0.125], dtype=torch.float32, device=device)
    v_g = torch.tensor([0.125], dtype=torch.float32, device=device)
    gi = torch.randperm(KV_LEN, dtype=torch.long, device=device)

    rk = nvfp4_gather_dequant(k_fp4, k_sf, k_g, gi, torch.float8_e4m3fn)
    rv = nvfp4_gather_dequant(v_fp4, v_sf, v_g, gi, torch.float8_e4m3fn)
    ok, ov = nvfp4_gather_dequant_kv(k_fp4, v_fp4, k_sf, v_sf, k_g, v_g, gi, torch.float8_e4m3fn)
    assert torch.equal(rk.view(torch.uint8), ok.view(torch.uint8)), "P1c K mismatch!"
    assert torch.equal(rv.view(torch.uint8), ov.view(torch.uint8)), "P1c V mismatch!"

    q = torch.randn((M, QH, D), dtype=torch.bfloat16, device=device) * 0.2
    indices = torch.randint(0, KV_LEN, (M, TOPK), dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, M], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, KV_LEN], dtype=torch.int32, device=device)
    kv_lens = torch.tensor([KV_LEN], dtype=torch.int32, device=device)

    os.environ["QWEN_P1_SPARSE_GQA_OPT"] = "0"
    ref_o = sparse_gqa_fwd_interface_triton_ck(q, rk, rv, indices, cu_q, cu_k, kv_lens, D ** -0.5)
    os.environ["QWEN_P1_SPARSE_GQA_OPT"] = "1"
    opt_o = sparse_gqa_fwd_interface_triton_ck(q, ok, ov, indices, cu_q, cu_k, kv_lens, D ** -0.5, max_q=M)
    diff = (ref_o.float() - opt_o.float()).abs().max().item()
    assert diff < 5e-3, f"P1a sparse_gqa diff {diff}"
    print(f"PASS: P1c nvfp4_gather_dequant_kv bit-exact, P1a sparse_gqa max_diff={diff:.2e}")


def test_6_p2_gdn_6in1():
    print("\n=== [6/7] Track P2: 6-in-1 GDN Prefill Prep (triton_gdn_fused_proj.py) ===")
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_gdn_prefill_prep
    from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

    M, HQ, HK, HV, D = 2048, 16, 16, 32, 128
    mixed = torch.randn((M, (HQ + HK + HV) * D), dtype=torch.bfloat16, device=device)
    a = torch.randn((M, HV), dtype=torch.bfloat16, device=device)
    b = torch.randn((M, HV), dtype=torch.bfloat16, device=device)
    A_log = torch.randn((HV,), dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn((HV,), dtype=torch.float32, device=device) * 0.5

    q4, k4, v4, g4, b4 = fused_gdn_prefill_prep(mixed, a, b, A_log, dt_bias, HQ, HK, HV, D, D, D, exp_g=True, l2norm_qk=False)
    q4_n = l2norm_fwd(q4[0])
    k4_n = l2norm_fwd(k4[0])
    q6, k6, v6, g6, b6 = fused_gdn_prefill_prep(mixed, a, b, A_log, dt_bias, HQ, HK, HV, D, D, D, exp_g=True, l2norm_qk=True)

    assert torch.equal(q4_n, q6[0]) and torch.equal(k4_n, k6[0]) and torch.equal(v4, v6), "P2 6-in-1 q/k/v mismatch!"
    assert torch.equal(g4, g6) and torch.equal(b4, b6), "P2 6-in-1 g/beta mismatch!"
    print("PASS: P2 6-in-1 GDN prefill prep is BIT-FOR-BIT IDENTICAL to 4-in-1 + l2norm_fwd!")


def test_7_imports():
    print("\n=== [7/7] Import Smoke Check of All Patched Modules in Pennyroyal v3.1.7 ===")
    mods = [
        "sglang.srt.server_args",
        "sglang.srt.mem_cache.unified_radix_cache",
        "sglang.srt.managers.schedule_batch",
        "sglang.srt.layers.attention.qsa.mqa",
        "sglang.srt.layers.attention.qsa.qsa_indexer",
        "sglang.srt.layers.attention.qsa.sparse_attn",
        "sglang.srt.layers.attention.qsa.nvfp4_kv",
        "sglang.srt.layers.attention.qwen_sparse_attn_backend",
        "sglang.srt.layers.attention.linear.gdn_backend",
        "sglang.srt.layers.attention.linear.kernels.gdn_flashinfer",
        "sglang.kernels.ops.attention.triton_gdn_fused_proj",
        "sglang.kernels.ops.attention.fla.layernorm_gated",
        "sglang.kernels.ops.speculative.block_verify",
        "sglang.kernels.ops.speculative.fused_draft_sample",
        "sglang.srt.speculative.spec_utils",
        "sglang.srt.speculative.eagle_draft_cuda_graph_runner",
        "sglang.srt.speculative.eagle_worker_v2",
        "sglang.srt.speculative.eagle_utils",
        "sglang.srt.entrypoints.openai.serving_chat",
        "sglang.srt.entrypoints.openai.serving_responses",
    ]
    for m in mods:
        importlib.import_module(m)
    print(f"PASS: All {len(mods)}/{len(mods)} patched modules imported cleanly in Pennyroyal v3.1.7!")


if __name__ == "__main__":
    test_1_s168_eos_guard()
    test_2_u317_mqa_relative_and_a0()
    test_3_d2_qfuse_v317()
    test_4_d3_spec_utils()
    test_5_p1_sparse_gqa_and_kv()
    test_6_p2_gdn_6in1()
    test_7_imports()
    print(f"\nALL 7/7 PENNYROYAL 3.1.7 VERIFICATION SUITES PASSED! Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
