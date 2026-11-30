"""GPU tests for the QSA indexer prefill-MQA fused-scale / unmasked-topk patch
(run inside the Pennyroyal image with optional-qsa-mqa-fused mounted). Writes JSON;
exits non-zero on failure.

P1 logits & top-512 exactness: QWEN_P_MQA_FUSED=1 + mask_outside=False must match stock
   (QWEN_P_MQA_FUSED=0, mask_outside=True) bit-for-bit on every valid [row_starts, row_ends)
   range and select identical top-512 index sets across edge shapes, packed segments,
   non-zero starts, and empty ranges.
P2 compatibility: S1 split-K bit-exactness across depths still holds with QWEN_P_MQA_FUSED=1.
P3 timing: end-to-end prefill MQA + fast_topk speedup at long-context chunk shapes.
"""

import json
import os
import pathlib
import statistics
import sys
import time
import torch

mem_frac = float(os.environ.get("TEST_MEM_FRACTION", "0"))
if mem_frac > 0:
    torch.cuda.set_per_process_memory_fraction(mem_frac)

from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill, tilelang_qsa_mqa_prefill

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/qsa-mqa-fused.json")
dev = "cuda"
torch.manual_seed(123)
res = {"set_exact": [], "bench_us": {}}
ok = True


def check(name, cond, **info):
    global ok
    res[name] = {"pass": bool(cond), **info}
    ok &= bool(cond)
    print(name, "PASS" if cond else "FAIL", json.dumps(info)[:300], flush=True)


def bench_us(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(times)


def run_topk_set_compare(rows, keys, packed_segments=1, bias=0.0):
    heads, head_dim = 4, 128
    q = torch.randn(rows, heads, head_dim, device=dev, dtype=torch.bfloat16) + bias
    k = torch.randn(keys, 1, head_dim, device=dev, dtype=torch.bfloat16) + bias
    starts = torch.empty(rows, device=dev, dtype=torch.int32)
    ends = torch.empty(rows, device=dev, dtype=torch.int32)
    seg_len = max(1, keys // packed_segments)
    for r in range(rows):
        seg = min(packed_segments - 1, (r * packed_segments) // rows)
        s0 = seg * seg_len
        lo = min(s0 + (r % 17), keys - 1)
        hi = min(s0 + seg_len, lo + max(1, (r * 37) % max(2, seg_len)))
        if r == 0:
            hi = lo  # empty range edge case
        starts[r] = lo
        ends[r] = max(lo, hi)

    os.environ["QWEN_P_MQA_FUSED"] = "0"
    l_ref = qsa_mqa_prefill(q, k, starts, ends, mask_outside=True)
    idx_ref = qsa_fast_topk(l_ref, starts, ends, topk=512)

    os.environ["QWEN_P_MQA_FUSED"] = "1"
    l_new_masked = qsa_mqa_prefill(q, k, starts, ends, mask_outside=True)
    idx_new_masked = qsa_fast_topk(l_new_masked, starts, ends, topk=512)
    del l_new_masked
    l_new_unmasked = qsa_mqa_prefill(q, k, starts, ends, mask_outside=False)
    idx_new_unmasked = qsa_fast_topk(l_new_unmasked, starts, ends, topk=512)

    max_logit_diff = 0.0
    for r in range(rows):
        s, e = int(starts[r]), int(ends[r])
        if e > s:
            d = (l_ref[r, s:e] - l_new_unmasked[r, s:e]).abs().max().item()
            if d > max_logit_diff:
                max_logit_diff = d
            assert d <= 1e-5, f"logit diff too large: {d} at row={r} ({rows},{keys})"
            if bias > 0.0:
                assert torch.equal(
                    torch.sort(idx_ref[r]).values,
                    torch.sort(idx_new_unmasked[r]).values,
                ), f"set mismatch row={r} ({rows},{keys})"
                assert torch.equal(
                    torch.sort(idx_ref[r]).values,
                    torch.sort(idx_new_masked[r]).values,
                ), f"masked set mismatch row={r} ({rows},{keys})"
            else:
                v_ref = torch.sort(l_ref[r, s:e][idx_ref[r][idx_ref[r] >= 0].long()]).values
                v_new = torch.sort(l_ref[r, s:e][idx_new_unmasked[r][idx_new_unmasked[r] >= 0].long()]).values
                assert torch.allclose(v_ref, v_new, atol=1e-5, rtol=1e-5), f"value mismatch row={r}"
        else:
            assert (idx_new_unmasked[r] == -1).all()
    del l_ref, l_new_unmasked
    return max_logit_diff


cases = [
    (1, 64, 1),
    (17, 512, 1),
    (32, 4096, 2),
    (256, 58448, 3),
    (544, 58448, 2),
    (256, 58451, 1),
    (128, 120000, 2),
]
for rows, keys, segs in cases:
    d0 = run_topk_set_compare(rows, keys, segs, bias=0.0)
    d1 = run_topk_set_compare(rows, keys, segs, bias=0.3)
    res["set_exact"].append(
        {
            "rows": rows,
            "keys": keys,
            "segs": segs,
            "max_logit_diff_0": round(d0, 7),
            "max_logit_diff_pos": round(d1, 7),
        }
    )
    check(f"P1_exact_{rows}x{keys}_seg{segs}", max(d0, d1) == 0.0, d0=d0, d1=d1)

# Split=1 vs auto under QWEN_P_MQA_FUSED=1
os.environ["QWEN_P_MQA_FUSED"] = "1"
q = torch.randn(544, 4, 128, device=dev, dtype=torch.bfloat16)
k = torch.randn(58448, 1, 128, device=dev, dtype=torch.bfloat16)
starts = torch.zeros(544, device=dev, dtype=torch.int32)
ends = torch.clamp(torch.arange(1000, 1544, device=dev, dtype=torch.int32) * 32, max=58448)
os.environ["SGLANG_QSA_MQA_SPLITK"] = "1"
l1 = tilelang_qsa_mqa_prefill(q, k, starts, ends, mask_outside=True)
os.environ["SGLANG_QSA_MQA_SPLITK"] = "auto"
l2 = tilelang_qsa_mqa_prefill(q, k, starts, ends, mask_outside=True)
check("P2_splitk_compat", torch.equal(l1, l2))
del l1, l2

for rows, keys in [(544, 58448), (256, 120000)]:
    q = torch.randn(rows, 4, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(keys, 1, 128, device=dev, dtype=torch.bfloat16)
    starts = torch.zeros(rows, device=dev, dtype=torch.int32)
    ends = torch.full((rows,), keys, device=dev, dtype=torch.int32)

    def run_ref():
        os.environ["QWEN_P_MQA_FUSED"] = "0"
        l = qsa_mqa_prefill(q, k, starts, ends, mask_outside=True)
        return qsa_fast_topk(l, starts, ends, topk=512)

    def run_new():
        os.environ["QWEN_P_MQA_FUSED"] = "1"
        l = qsa_mqa_prefill(q, k, starts, ends, mask_outside=False)
        return qsa_fast_topk(l, starts, ends, topk=512)

    t_ref = bench_us(run_ref)
    t_new = bench_us(run_new)
    res["bench_us"][f"{rows}x{keys}"] = {
        "ref_us": round(t_ref, 2),
        "p2_us": round(t_new, 2),
        "saved_us": round(t_ref - t_new, 2),
        "speedup": round(t_ref / t_new, 3),
    }
    check(f"P3_timing_{rows}x{keys}", t_new < t_ref, **res["bench_us"][f"{rows}x{keys}"])

res["all_pass"] = ok
out.write_text(json.dumps(res, indent=2))
print("ALL_PASS" if ok else "SOME_FAIL", flush=True)
sys.exit(0 if ok else 1)
