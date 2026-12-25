#pragma once

#include <ATen/ATen.h>

namespace pytorch_vulkan {
// Leaves of transformer.comp that other operator files dispatch to.
at::Tensor gelu_exact(const at::Tensor &input);
at::Tensor gelu_exact_backward(const at::Tensor &grad_output, const at::Tensor &input);
at::Tensor &fill_bool(at::Tensor &self, bool value);
} // namespace pytorch_vulkan
