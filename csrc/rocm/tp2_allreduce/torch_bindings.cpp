#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#ifdef USE_ROCM
// Defined in tp2_allreduce.cu.
int64_t tp2_ar_init(int64_t rank);
void tp2_ar_destroy(int64_t fa);
torch::stable::Tensor tp2_ar_get_handle(int64_t fa);
void tp2_ar_open_handle(int64_t fa, const torch::stable::Tensor& handle);
void tp2_ar_all_reduce(int64_t fa, const torch::stable::Tensor& inp,
                       torch::stable::Tensor& out, int64_t blocks,
                       int64_t threads);
void tp2_ar_add_rms_norm(torch::stable::Tensor& norm_out,
                         torch::stable::Tensor& residual_out,
                         const torch::stable::Tensor& input,
                         const torch::stable::Tensor& residual,
                         const torch::stable::Tensor& weight, double eps);

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, custom_ar) {
  // Large-message BF16 all-reduce for two gfx950 GPUs (ROCm-only).
  custom_ar.def("tp2_ar_init(int rank) -> int");
  custom_ar.def("tp2_ar_destroy(int fa) -> ()");
  custom_ar.def("tp2_ar_get_handle(int fa) -> Tensor");
  custom_ar.def("tp2_ar_open_handle(int fa, Tensor handle) -> ()");
  custom_ar.def(
      "tp2_ar_all_reduce(int fa, Tensor inp, Tensor! out, int blocks, "
      "int threads) -> ()");
  custom_ar.def(
      "tp2_ar_add_rms_norm(Tensor! norm_out, Tensor! residual_out, "
      "Tensor input, Tensor residual, Tensor weight, float eps) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, custom_ar) {
  custom_ar.impl("tp2_ar_all_reduce", TORCH_BOX(&tp2_ar_all_reduce));
  custom_ar.impl("tp2_ar_add_rms_norm", TORCH_BOX(&tp2_ar_add_rms_norm));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CPU, custom_ar) {
  custom_ar.impl("tp2_ar_open_handle", TORCH_BOX(&tp2_ar_open_handle));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, custom_ar) {
  custom_ar.impl("tp2_ar_init", TORCH_BOX(&tp2_ar_init));
  custom_ar.impl("tp2_ar_destroy", TORCH_BOX(&tp2_ar_destroy));
  custom_ar.impl("tp2_ar_get_handle", TORCH_BOX(&tp2_ar_get_handle));
}
#endif
