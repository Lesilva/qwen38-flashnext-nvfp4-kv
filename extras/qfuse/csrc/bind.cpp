// qfuse extension bindings (2026-12-02: D2 qf_moe MAXT=16 + M1 SM120 TC qf_moe_tc T=1..64).
#include <torch/extension.h>

at::Tensor nvfp4_moe_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                            const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                            const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                            const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl);
bool nvfp4_moe_prealloc(const at::Tensor & like, int max_t);

at::Tensor nvfp4_moe_tc_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                               const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                               const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                               const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl);
bool nvfp4_moe_tc_prealloc(const at::Tensor & like);

at::Tensor gemv_bf16(const at::Tensor & x, const at::Tensor & w);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_moe_decode", &nvfp4_moe_decode, "decode-size NVFP4 W4A4 MoE (1..16 tokens, top-10)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("pdl") = true);
    m.def("nvfp4_moe_prealloc", &nvfp4_moe_prealloc, "allocate persistent qf_moe scratch on like.device",
          py::arg("like"), py::arg("max_t") = 8);
    m.def("nvfp4_moe_tc_decode", &nvfp4_moe_tc_decode, "SM120 TC NVFP4 W4A4 MoE (1..64 tokens, top-10, bit-exact to CUTLASS)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("pdl") = true);
    m.def("nvfp4_moe_tc_prealloc", &nvfp4_moe_tc_prealloc, "allocate persistent ~6 MiB qf_moe_tc workspace on like.device",
          py::arg("like"));
    m.def("gemv_bf16", &gemv_bf16, "y = x @ W^T for 1..8 bf16 rows");
}
