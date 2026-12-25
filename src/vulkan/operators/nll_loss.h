#pragma once

#include <ATen/ATen.h>

namespace pytorch_vulkan {
std::tuple<at::Tensor, at::Tensor> nll_loss_forward(const at::Tensor &,
                                                    const at::Tensor &,
                                                    const c10::optional<at::Tensor> &,
                                                    int64_t, c10::SymInt);
std::tuple<at::Tensor &, at::Tensor &> nll_loss_forward_out(
    const at::Tensor &, const at::Tensor &, const c10::optional<at::Tensor> &,
    int64_t, c10::SymInt, at::Tensor &, at::Tensor &);
at::Tensor nll_loss_backward(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                             const c10::optional<at::Tensor> &, int64_t, c10::SymInt,
                             const at::Tensor &);
at::Tensor &nll_loss_backward_out(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                                 const c10::optional<at::Tensor> &, int64_t, c10::SymInt,
                                 const at::Tensor &, at::Tensor &);
// Internal (not user-visible) synchronizing read of a 4-word validation status.
void read_status_words(const at::Tensor &status, uint32_t (&words)[4]);

} // namespace pytorch_vulkan
