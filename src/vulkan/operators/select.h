#pragma once

#include <ATen/ATen.h>

namespace pytorch_vulkan {

// float32 comparisons for the functional overloads formatter_double.cpp owns.
at::Tensor gt_float(const at::Tensor &self, const at::Scalar &other);
at::Tensor lt_float(const at::Tensor &self, const at::Scalar &other);
at::Tensor ne_float(const at::Tensor &self, const at::Tensor &other);

} // namespace pytorch_vulkan
