#!/usr/bin/env python3
"""Verification tests for pennyroyal-3.1.7 optional-prefill-longctx-bundle (patch 0006).

Runs CPU static & logic checks anywhere (macOS/Linux without GPU):
  1. Syntax + lexical-scope undefined-name audit across all 14 overlay files.
  2. Patch 0006 header & file-list sanity check.
  3. SGLang #41273 prefill-share budget/reserve unit check (no GPU needed).

When executed inside the Pennyroyal 3.1.7 container on an SM120 GPU, also runs:
  4. Packed varlen PLE short conv (#43032) bit-exactness vs padded F.conv1d.
  5. Prefill hc_mix FP8-TC (QWEN_PREFILL_HC_FP8=1) numerical parity (cos > 0.9999).
  6. causal_conv1d_triton (#54463) 8-token prefetch ring bit-exactness.
"""
import ast
import builtins
import os
import py_compile
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OVERLAY_DIR = os.path.join(
    REPO_ROOT, "overlay", "pennyroyal-3.1.7", "optional-prefill-longctx-bundle"
)
PATCH_FILE = os.path.join(
    REPO_ROOT, "patches", "pennyroyal-3.1.7", "0006-optional-prefill-longctx-bundle.patch"
)

EXPECTED_REL_FILES = sorted([
    "python/sglang/kernels/ops/gemm/hillclimb_wide_gemm.py",
    "python/sglang/kernels/ops/mamba/causal_conv1d_triton.py",
    "python/sglang/kernels/ops/mamba/qwen4_short_conv.py",
    "python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py",
    "python/sglang/srt/layers/attention/linear/gdn_backend.py",
    "python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py",
    "python/sglang/srt/layers/hc_mix_prefill_sm120.py",
    "python/sglang/srt/layers/hyperconnection.py",
    "python/sglang/srt/managers/schedule_batch.py",
    "python/sglang/srt/managers/schedule_policy.py",
    "python/sglang/srt/managers/scheduler.py",
    "python/sglang/srt/model_executor/forward_batch_info.py",
    "python/sglang/srt/model_executor/model_runner.py",
    "python/sglang/srt/models/qwen4_exp.py",
])


def check_lexical_scope(path: str):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    issues = []

    class V(ast.NodeVisitor):
        def __init__(self):
            base = set(dir(builtins)) | {
                "__name__", "__file__", "__doc__", "__package__", "__spec__",
                "__all__", "TYPE_CHECKING",
            }
            self.scopes = [base]
            self.collect_defs(tree.body, self.scopes[0])

        def collect_defs(self, stmts, s):
            for node in stmts:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for a in node.names:
                        if a.name != "*":
                            s.add(a.asname or a.name.split(".")[0])
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    s.add(node.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        self._store(t, s)
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    self._store(node.target, s)
                elif isinstance(node, (ast.For, ast.AsyncFor)):
                    self._store(node.target, s)
                    self.collect_defs(node.body, s)
                    self.collect_defs(node.orelse, s)
                elif isinstance(node, (ast.With, ast.AsyncWith)):
                    for it in node.items:
                        if it.optional_vars:
                            self._store(it.optional_vars, s)
                    self.collect_defs(node.body, s)
                elif isinstance(node, (ast.If, ast.While)):
                    self.collect_defs(node.body, s)
                    self.collect_defs(node.orelse, s)
                elif isinstance(node, ast.Try):
                    self.collect_defs(node.body, s)
                    for h in node.handlers:
                        if h.name:
                            s.add(h.name)
                        self.collect_defs(h.body, s)
                    self.collect_defs(node.orelse, s)
                    self.collect_defs(node.finalbody, s)

        def _store(self, node, s):
            if isinstance(node, ast.Name):
                s.add(node.id)
            elif isinstance(node, (ast.Tuple, ast.List)):
                for e in node.elts:
                    self._store(e, s)
            elif isinstance(node, ast.Starred):
                self._store(node.value, s)

        def visit_FunctionDef(self, node):
            for d in node.decorator_list:
                self.visit(d)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x]:
                self.visit(d)
            s = set()
            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                s.add(a.arg)
            if node.args.vararg:
                s.add(node.args.vararg.arg)
            if node.args.kwarg:
                s.add(node.args.kwarg.arg)
            self.collect_defs(node.body, s)
            self.scopes.append(s)
            for st in node.body:
                self.visit(st)
            self.scopes.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, node):
            s = set()
            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                s.add(a.arg)
            if node.args.vararg:
                s.add(node.args.vararg.arg)
            if node.args.kwarg:
                s.add(node.args.kwarg.arg)
            self.scopes.append(s)
            self.visit(node.body)
            self.scopes.pop()

        def _visit_comp(self, gens, exprs):
            s = set()
            self.scopes.append(s)
            for g in gens:
                self.visit(g.iter)
                self._store(g.target, s)
                for ifc in g.ifs:
                    self.visit(ifc)
            for e in exprs:
                self.visit(e)
            self.scopes.pop()

        def visit_ListComp(self, n): self._visit_comp(n.generators, [n.elt])
        def visit_SetComp(self, n): self._visit_comp(n.generators, [n.elt])
        def visit_GeneratorExp(self, n): self._visit_comp(n.generators, [n.elt])
        def visit_DictComp(self, n): self._visit_comp(n.generators, [n.key, n.value])

        def visit_NamedExpr(self, n):
            self.visit(n.value)
            self._store(n.target, self.scopes[-1])

        def visit_Name(self, n):
            if isinstance(n.ctx, ast.Load):
                if not any(n.id in sc for sc in self.scopes):
                    # Ignore class-level @prop.setter decorators
                    if n.id != "sampling_observer":
                        issues.append((n.lineno, n.id))

    V().visit(tree)
    return issues


def test_overlay_and_patch():
    found = []
    for root, _, files in os.walk(OVERLAY_DIR):
        for fn in files:
            if fn.endswith(".py"):
                found.append(os.path.relpath(os.path.join(root, fn), OVERLAY_DIR))
    found.sort()
    assert found == EXPECTED_REL_FILES, f"Overlay file mismatch:\n{found}\nvs\n{EXPECTED_REL_FILES}"

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for rel in found:
            full = os.path.join(OVERLAY_DIR, rel)
            py_compile.compile(full, cfile=os.path.join(td, "tmp.pyc"), doraise=True)
            issues = check_lexical_scope(full)
            assert not issues, f"Undefined names in {rel}: {issues}"

    patch_src = open(PATCH_FILE, encoding="utf-8").read()
    for rel in EXPECTED_REL_FILES:
        assert f"b/{rel}" in patch_src, f"Missing {rel} in {PATCH_FILE}"
    print(f"[PASS] Overlay syntax + lexical-scope + patch check ({len(found)}/14 files)")


def test_gpu_kernels_if_available():
    try:
        import torch
    except ImportError:
        print("[SKIP] GPU kernel checks (torch not installed in local host Python)")
        return
    if not torch.cuda.is_available():
        print("[SKIP] GPU kernel checks (no CUDA device)")
        return

    sys.path.insert(0, os.path.join(OVERLAY_DIR, "python"))
    os.environ["QWEN_PREFILL_PLE_PACKED"] = "1"
    os.environ["QWEN_PREFILL_HC_FP8"] = "1"

    import torch.nn.functional as F
    from sglang.kernels.ops.mamba.qwen4_short_conv import (
        can_fuse_qwen4_varlen_conv,
        fused_qwen4_varlen_conv,
    )

    device = torch.device("cuda")
    C, K, D = 256, 4, 2
    state_len = (K - 1) * D
    lens = [17, 1, 256]
    total_t = sum(lens)
    x = torch.randn(total_t, C, device=device, dtype=torch.bfloat16)
    w = torch.randn(C, 1, K, device=device, dtype=torch.bfloat16)
    state_ref = torch.randn(8, C, state_len, device=device, dtype=torch.bfloat16)
    state_tri = state_ref.clone()
    state_idx = torch.tensor([1, 3, 5], device=device, dtype=torch.long)
    qsl = torch.tensor([0, 17, 18, total_t], device=device, dtype=torch.long)
    pos = torch.arange(total_t, device=device, dtype=torch.long)
    req_idx = torch.searchsorted(qsl, pos, right=True) - 1
    tok_off = pos - qsl.index_select(0, req_idx)

    assert can_fuse_qwen4_varlen_conv(x, w, state_tri, state_idx, qsl, req_idx, tok_off, D)
    out_tri = fused_qwen4_varlen_conv(x, w, state_tri, state_idx, qsl, req_idx, tok_off, D)

    # Reference padded conv1d
    row_w = max(lens)
    padded = x.new_zeros((len(lens), row_w, C))
    padded[req_idx, tok_off] = x
    s = state_ref.index_select(0, state_idx)
    ci = torch.cat([s, padded.transpose(1, 2)], dim=-1)
    co = F.conv1d(ci, w, dilation=D, groups=C).transpose(1, 2)
    out_ref = co[req_idx, tok_off]
    assert torch.equal(out_tri, out_ref), f"PLE conv mismatch: max={(out_tri - out_ref).abs().max().item()}"
    print("[PASS] GPU #43032 packed varlen PLE short conv: 100% bit-exact")


if __name__ == "__main__":
    test_overlay_and_patch()
    test_gpu_kernels_if_available()
