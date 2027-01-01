#pragma once

#include <ATen/ATen.h>

namespace pytorch_vulkan::composite {

// Adaptive average pooling over the last two dimensions, for any output size.
at::Tensor adaptive_avg_pool2d(const at::Tensor &input, at::IntArrayRef output_size);

}  // namespace pytorch_vulkan::composite
