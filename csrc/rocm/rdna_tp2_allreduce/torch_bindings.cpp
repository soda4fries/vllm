#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <optional>

#ifdef USE_ROCM
// Defined in rdna_tp2_allreduce.cu.
int64_t rdna_tp2_ar_inbox_bytes();
void rdna_tp2_ar_all_reduce(torch::stable::Tensor& out,
                            const torch::stable::Tensor& inp,
                            const std::optional<torch::stable::Tensor>& rest,
                            int64_t inbox, int64_t dest,
                            torch::stable::Tensor& state, int64_t rank);
void rdna_tp2_ar_all_gather(torch::stable::Tensor& out,
                            const torch::stable::Tensor& inp, int64_t width,
                            int64_t inbox, int64_t dest,
                            torch::stable::Tensor& state, int64_t rank);

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, custom_ar) {
  // BF16 all-reduce and all-gather for two gfx1201 GPUs (ROCm-only).
  custom_ar.def("rdna_tp2_ar_inbox_bytes() -> int");
  custom_ar.def(
      "rdna_tp2_ar_all_reduce(Tensor! out, Tensor inp, Tensor? rest, "
      "int inbox, int dest, Tensor! state, int rank) -> ()");
  custom_ar.def(
      "rdna_tp2_ar_all_gather(Tensor! out, Tensor inp, int width, "
      "int inbox, int dest, Tensor! state, int rank) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, custom_ar) {
  custom_ar.impl("rdna_tp2_ar_all_reduce", TORCH_BOX(&rdna_tp2_ar_all_reduce));
  custom_ar.impl("rdna_tp2_ar_all_gather", TORCH_BOX(&rdna_tp2_ar_all_gather));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, custom_ar) {
  custom_ar.impl("rdna_tp2_ar_inbox_bytes",
                 TORCH_BOX(&rdna_tp2_ar_inbox_bytes));
}
#endif
