"""Stage 1 Verification Suite for Track R1 on Pennyroyal v3.1.7 (2026-12-02):
  1. SGLang #50622: _extend_token_to_batch_idx (zero stream sync via torch.cuda.set_sync_debug_mode("error"))
  2. SGLang #50622: capture_mtp_sparse_indices (zero stream sync via scatter_reduce_("amax"))
  3. SGLang #53163: _get_fa2_scratch keeps CUDA-graph-captured scratch alive after a larger eager batch
  4. Penny #176 / SGLang #50449: Qwen3CoderDetector keeps tool arguments strict JSON (set, NaN, Inf, 1e999)
"""
import json
from types import SimpleNamespace
import torch

torch.cuda.set_per_process_memory_fraction(0.015)


def test_1_pr50622_extend_no_sync():
    print("\n=== [1/4] SGLang #50622: _extend_token_to_batch_idx zero-sync ===")
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _extend_token_to_batch_idx

    lens = [4, 0, 7, 1, 16]
    dev_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    want = _extend_token_to_batch_idx(dev_lens, None, len(lens), "cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = _extend_token_to_batch_idx(dev_lens, lens, len(lens), "cuda")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(got, want)
    assert got.tolist() == [0] * 4 + [2] * 7 + [3] + [4] * 16
    # Mismatched host lens safely falls back
    short = _extend_token_to_batch_idx(dev_lens, lens[:2], len(lens), "cuda")
    assert torch.equal(short, want)
    print("PASS: _extend_token_to_batch_idx executes with ZERO GPU->CPU stream sync!")


def test_2_pr50622_capture_mtp_no_sync():
    print("\n=== [2/4] SGLang #50622: capture_mtp_sparse_indices zero-sync ===")
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QSAMTPSharedSparseIndices,
        QwenSparseAttnBackend,
        _extend_token_to_batch_idx,
    )

    lens, pool_ids, layer_id = [4, 0, 7, 1], [5, 2, 9, 3], 3
    rows = sum(lens)
    topk = torch.arange(rows * 6, dtype=torch.int32, device="cuda").view(rows, 6)
    seqlens = torch.arange(100, 100 + rows, dtype=torch.int32, device="cuda")
    row_map = _extend_token_to_batch_idx(torch.tensor(lens, device="cuda"), lens, len(lens), "cuda")
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        req_pool_indices=torch.tensor(pool_ids, device="cuda"),
        get_token_to_batch_idx=lambda: row_map,
        get_seqlens_expanded=lambda: seqlens,
    )
    forward_batch = SimpleNamespace(forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: False))
    state = QSAMTPSharedSparseIndices(layer_ids=[layer_id], num_requests=16, token_topk=6, tail_width=2, device="cuda")
    backend = SimpleNamespace(_mtp_shared_sparse_indices=state)

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        QwenSparseAttnBackend.capture_mtp_sparse_indices(backend, topk, forward_batch, layer_id, metadata=metadata)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    for pool_id, last in ((5, 3), (9, 10), (3, 11)):
        assert torch.equal(state.indices[0, pool_id, :6], topk[last])
        assert state.captured_len[0, pool_id].item() == 100 + last
    assert state.indices[0, 2].eq(0).all() and state.captured_len[0, 2].item() == 1
    print("PASS: capture_mtp_sparse_indices executes with ZERO stream sync and exact seeds!")


def test_3_pr53163_fa2_graph_scratch():
    print("\n=== [3/4] SGLang #53163: _get_fa2_scratch survives larger eager batch ===")
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend._fa2_scratch = {}
    backend._fa2_graph_scratch = {}
    args = (2, 256, torch.bfloat16, torch.device("cuda"))
    backend._get_fa2_scratch(4096, *args, in_graph=True)  # warmup
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pk, pv = backend._get_fa2_scratch(4096, *args, in_graph=True)
        pk.fill_(1)
        pv.fill_(1)
    shape = pk.shape
    del pk, pv
    backend._get_fa2_scratch(8192, *args, in_graph=False)
    others = [torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    g.replay()
    torch.cuda.synchronize()
    assert all(t.count_nonzero().item() == 0 for t in others), "Graph replay corrupted newly allocated tensors!"
    print("PASS: CUDA-graph FA2 scratch stays pinned after larger eager batch!")


def test_4_penny176_qwen3_coder_json_safe():
    print("\n=== [4/4] Penny #176 / SGLang #50449: qwen3_coder strict JSON guard ===")
    from sglang.srt.entrypoints.openai.protocol import Function, Tool
    from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector

    def strict_loads(s):
        def reject(c):
            raise AssertionError(f"Invalid JSON constant: {c}")
        return json.loads(s, parse_constant=reject)

    tools = [
        Tool(
            type="function",
            function=Function(
                name="run_cmd",
                parameters={
                    "type": "object",
                    "properties": {
                        "args": {"type": "array", "items": {"type": "string"}},
                        "nums": {"type": "array", "items": {"type": "number"}},
                        "limit": {"type": "number"},
                        "cfg": {"type": "object"},
                    },
                },
            ),
        )
    ]

    # Case A: Brace-written array (the exact #176 crash reproducer) in BOTH one-shot & streaming!
    bad_cases = [
        ("args", '{"-X", "utf8", "-B"}'),
        ("args", "{1, 2, 3}"),
        ("limit", "inf"),
        ("limit", "nan"),
        ("limit", "1e999"),
        ("nums", "[1.5, NaN, 3.0]"),
        ("cfg", '{"max": Infinity}'),
    ]
    for param, raw in bad_cases:
        text = f"<tool_call><function=run_cmd><parameter={param}>{raw}</parameter></function></tool_call>"
        det = Qwen3CoderDetector()
        res = det.detect_and_parse(text, tools)
        assert len(res.calls) == 1, f"Missing call for {param}={raw}"
        parsed = strict_loads(res.calls[0].parameters)
        assert parsed == {param: raw}, f"Expected raw string fallback for {param}={raw}, got {parsed}"

        # Streaming test (chunk-by-chunk, including single-char chunks!)
        sdet = Qwen3CoderDetector()
        chunks_out = []
        for ch in [text[i:i+7] for i in range(0, len(text), 7)]:
            sr = sdet.parse_streaming_increment(ch, tools)
            for c in sr.calls:
                chunks_out.append(c.parameters)
        joined = "".join(chunks_out)
        assert strict_loads(joined) == {param: raw}, f"Streaming mismatch for {param}={raw}: {joined}"

    # Case B: Valid JSON values still convert to native types cleanly
    ok_cases = [
        ("args", '["-X", "utf8"]', ["-X", "utf8"]),
        ("limit", "5", 5),
        ("limit", "5.5", 5.5),
        ("cfg", '{"max": 3}', {"max": 3}),
    ]
    for param, raw, exp in ok_cases:
        text = f"<tool_call><function=run_cmd><parameter={param}>{raw}</parameter></function></tool_call>"
        res = Qwen3CoderDetector().detect_and_parse(text, tools)
        assert strict_loads(res.calls[0].parameters) == {param: exp}

    print(f"PASS: All {len(bad_cases)} crash/invalid-JSON cases (one-shot + streaming) & {len(ok_cases)} valid cases passed!")


if __name__ == "__main__":
    test_1_pr50622_extend_no_sync()
    test_2_pr50622_capture_mtp_no_sync()
    test_3_pr53163_fa2_graph_scratch()
    test_4_penny176_qwen3_coder_json_safe()
    print("\nALL 4/4 TRACK R1 VERIFICATION SUITES PASSED!")
