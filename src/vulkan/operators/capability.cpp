#include "capability.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include "vulkan_allocator.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"

#include <limits>

namespace pytorch_vulkan {

bool formatter_double_supported() { return platform()->supports_formatter_double(); }

void validate_vulkan_dtype(c10::ScalarType dtype, const char *operation) {
    if (dtype == at::kHalf) {
        TORCH_CHECK(
            false, "Vulkan float16 support is deferred; ", operation,
            " cannot use float16 until its storage, transfer, shader, promotion, "
            "and autograd contracts are implemented");
    }
    if (dtype == at::kDouble) {
        TORCH_CHECK(formatter_double_supported(),
                    "Vulkan formatter Double support requires the shaderFloat64 device "
                    "feature");
        return;
    }
    if (dtype == at::kLong || dtype == at::kInt)
        return;
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kBool, "Vulkan ", operation,
                " supports only float32 and bool tensors, got ", dtype);
}

namespace {

bool bool_binary(PointwiseOperation operation) {
    return operation == PointwiseOperation::Add || operation == PointwiseOperation::Mul;
}

void validate_float_or_approved_bool(c10::ScalarType dtype,
                                     PointwiseOperation operation,
                                     const char *operation_name) {
    TORCH_CHECK(dtype == at::kFloat || (dtype == at::kBool && bool_binary(operation)),
                "Vulkan ", operation_name, " does not support dtype ", dtype);
}

} // namespace

void validate_unary_dtype(c10::ScalarType dtype, PointwiseOperation operation,
                          const char *operation_name) {
    validate_vulkan_dtype(dtype, operation_name);
    TORCH_CHECK(dtype != at::kDouble, "Vulkan ", operation_name,
                " does not support Double dtype outside formatter operations");
    TORCH_CHECK(dtype == at::kFloat, "Vulkan ", operation_name,
                " supports only float32 tensors");
    (void)operation;
}

void validate_binary_dtypes(c10::ScalarType lhs, c10::ScalarType rhs,
                            PointwiseOperation operation, const char *operation_name) {
    validate_vulkan_dtype(lhs, operation_name);
    validate_vulkan_dtype(rhs, operation_name);
    TORCH_CHECK(lhs == rhs, "Vulkan ", operation_name, " requires matching dtypes");
    validate_float_or_approved_bool(lhs, operation, operation_name);
}

void validate_scalar_dtype(c10::ScalarType dtype, PointwiseOperation operation,
                           const char *operation_name) {
    validate_vulkan_dtype(dtype, operation_name);
    TORCH_CHECK(dtype == at::kFloat, "Vulkan ", operation_name,
                " scalar forms support only float32 tensors");
    (void)operation;
}

void validate_output_dtype(c10::ScalarType dtype, PointwiseOperation operation,
                           const char *operation_name) {
    validate_vulkan_dtype(dtype, operation_name);
    validate_float_or_approved_bool(dtype, operation, operation_name);
}

void validate_reduction_dtype(c10::ScalarType dtype, bool mean,
                              const char *operation_name) {
    validate_vulkan_dtype(dtype, operation_name);
    TORCH_CHECK(dtype == at::kFloat, "Vulkan ", operation_name,
                " supports only float32 tensors", mean ? " for mean" : "");
}

void validate_index_input_dtype(c10::ScalarType dtype, const char *operation_name) {
    validate_vulkan_dtype(dtype, operation_name);
    TORCH_CHECK(dtype == at::kFloat, "Vulkan ", operation_name,
                " supports only float32 input tensors");
}

void validate_index_output_dtype(c10::ScalarType dtype, const char *operation_name) {
    TORCH_CHECK(dtype == at::kLong, "Vulkan ", operation_name,
                " requires int64 output indices");
}

void validate_operator_rank(int64_t rank, const char *operation_name) {
    TORCH_CHECK(rank >= 0 && rank <= 8, "Vulkan ", operation_name,
                " supports ranks up to 8, got ", rank);
}

bool pointwise_uses_bool(c10::ScalarType dtype, PointwiseOperation operation) {
    return dtype == at::kBool && bool_binary(operation);
}

void validate_pointwise_device_capability(bool uses_bool, bool bool_supported,
                                          const char *operation_name) {
    TORCH_CHECK(!uses_bool || bool_supported, "Vulkan ", operation_name,
                " bool pointwise support requires Vulkan 1.2 8-bit storage and int8 "
                "shader features");
}

VulkanTensorLayout validate_gemm_2d(const at::Tensor &tensor, at::IntArrayRef shape,
                                    const char *name) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.device().index() == 0,
                "Vulkan ", name, " requires Vulkan device index 0");
    TORCH_CHECK(tensor.layout() == at::kStrided && tensor.scalar_type() == at::kFloat,
                "Vulkan ", name, " requires a strided float32 tensor");
    TORCH_CHECK(tensor.dim() == 2 && shape.size() == 2 && tensor.sizes().equals(shape),
                "Vulkan ", name, " requires the expected 2-D shape");
    TORCH_CHECK(tensor.is_contiguous(), "Vulkan ", name,
                " requires a contiguous row-major tensor");
    return validate_gemm_2d(tensor, inspect_vulkan_tensor_layout(tensor, name), shape,
                            name);
}

VulkanTensorLayout validate_gemm_2d(const at::Tensor &tensor,
                                    const VulkanTensorLayout &layout,
                                    at::IntArrayRef shape, const char *name) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.device().index() == 0,
                "Vulkan ", name, " requires Vulkan device index 0");
    TORCH_CHECK(tensor.layout() == at::kStrided && tensor.scalar_type() == at::kFloat,
                "Vulkan ", name, " requires a strided float32 tensor");
    TORCH_CHECK(tensor.dim() == 2 && shape.size() == 2 && tensor.sizes().equals(shape) &&
                    layout.rank == 2 && layout.sizes.size() == 2 &&
                    layout.sizes[0] == shape[0] && layout.sizes[1] == shape[1],
                "Vulkan ", name, " requires the expected 2-D shape");
    TORCH_CHECK(tensor.is_contiguous() && layout.strides.size() == 2 &&
                    at::IntArrayRef(layout.strides).equals(tensor.strides()),
                "Vulkan ", name, " requires a contiguous row-major tensor");
    TORCH_CHECK(layout.internal_overlap == VulkanOverlap::No, "Vulkan ", name,
                " has unsupported internal overlap");
    const auto &data = tensor.storage().data_ptr();
    validate_allocation(data, layout.byte_range, name);
    TORCH_CHECK(layout.byte_offset <= layout.allocation_bytes &&
                    layout.byte_range <= layout.allocation_bytes - layout.byte_offset,
                "Vulkan ", name, " byte range exceeds its allocation");
    TORCH_CHECK(tensor.size(0) <= std::numeric_limits<uint32_t>::max() &&
                    tensor.size(1) <= std::numeric_limits<uint32_t>::max(),
                "Vulkan ", name, " dimensions exceed dispatch limits");
    return layout;
}

} // namespace pytorch_vulkan
