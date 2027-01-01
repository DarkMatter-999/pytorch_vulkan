#pragma once

#include "vulkan_tensor_layout.h"
#include <ATen/core/TensorBody.h>

namespace pytorch_vulkan {

VulkanTensorLayout inspect_vulkan_tensor_layout(const at::Tensor &tensor,
                                                const char *label,
                                                bool moves_bytes_only = false);
VulkanTensorLayout inspect_vulkan_view_layout(const at::Tensor &storage_owner,
                                              at::IntArrayRef sizes,
                                              at::IntArrayRef strides,
                                              int64_t storage_offset,
                                              const char *label);
bool is_non_overlapping_except_broadcast_dims(const VulkanTensorLayout &layout);

int64_t vulkan_storage_offset(const VulkanTensorLayout &layout,
                              at::IntArrayRef coordinate);
int64_t vulkan_storage_offset(const VulkanTensorLayout &layout, int64_t linear_index);

} // namespace pytorch_vulkan
