#pragma once
#include <ATen/ATen.h>

namespace pytorch_vulkan {
at::Tensor cumprod_tensor(const at::Tensor &, int64_t,
                          c10::optional<at::ScalarType>);
at::Tensor flip_tensor(const at::Tensor &, at::IntArrayRef);
}
