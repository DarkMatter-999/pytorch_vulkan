#pragma once
#include <ATen/ATen.h>

namespace pytorch_vulkan {
at::Tensor reduction_bool_sum(const at::Tensor &self, c10::optional<at::ScalarType> dtype);
at::Tensor reduction_div_long_scalar(const at::Tensor &self, const at::Tensor &other);
at::Tensor reduction_isnan(const at::Tensor &self);
at::Tensor &reduction_masked_fill_tensor_(at::Tensor &self, const at::Tensor &mask,
                                        const at::Tensor &value);
}
