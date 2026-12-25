#pragma once

#include <ATen/ATen.h>

namespace pytorch_vulkan {
std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_batch_norm(const at::Tensor &, const c10::optional<at::Tensor> &,
                  const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &,
                  const c10::optional<at::Tensor> &, bool, double, double);
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_backward(
    const at::Tensor &, const at::Tensor &, const c10::optional<at::Tensor> &,
    const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &,
    const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &, bool, double,
    std::array<bool, 3>);
std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_layer_norm(const at::Tensor &, at::IntArrayRef, const c10::optional<at::Tensor> &,
                  const c10::optional<at::Tensor> &, double);
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_backward(
    const at::Tensor &, const at::Tensor &, at::IntArrayRef, const at::Tensor &,
    const at::Tensor &, const c10::optional<at::Tensor> &,
    const c10::optional<at::Tensor> &, std::array<bool, 3>);
// In-place add of an integer to a single-element int64 tensor.
at::Tensor &add_to_int64_counter(at::Tensor &self, int64_t value);
} // namespace pytorch_vulkan
