#include "integer.h"
#include "transformer.h"
#include <ATen/native/Resize.h>
#include "unary.h"
#include "half.h"

#include "autograd.h"
#include "binary.h"
#include "capability.h"
#include "fake_tensor.h"
#include "formatter_double.h"
#include "out.h"
#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"

#include <ATen/ops/abs.h>
#include <ATen/ops/clamp_min.h>
#include <ATen/ops/neg.h>
#include <ATen/ops/relu.h>
#include <c10/core/DeviceType.h>
#include <c10/core/GradMode.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <limits>

namespace {

bool is_vulkan_device(const c10::Device &device) {
    return device.type() == c10::DeviceType::PrivateUse1;
}

pytorch_vulkan::VulkanTensorLayout
validate_input(const at::Tensor &input, pytorch_vulkan::PointwiseOperation operation,
               const char *operation_name) {
    TORCH_CHECK(is_vulkan_device(input.device()), "Vulkan ", operation_name,
                " requires a Vulkan tensor");
    TORCH_CHECK(input.device().index() == 0, "Vulkan ", operation_name,
                " supports only Vulkan device index 0");
    TORCH_CHECK(input.layout() == at::kStrided, "Vulkan ", operation_name,
                " requires a strided tensor");
    pytorch_vulkan::validate_unary_dtype(input.scalar_type(), operation,
                                         operation_name);
    auto layout = pytorch_vulkan::inspect_vulkan_tensor_layout(input, operation_name);
    TORCH_CHECK(layout.rank <= 8, "Vulkan ", operation_name, " supports ranks up to 8");
    TORCH_CHECK(layout.numel <= std::numeric_limits<uint32_t>::max(), "Vulkan ",
                operation_name, " element count exceeds the supported range");
    return layout;
}

std::size_t checked_bytes(const at::Tensor &input, const char *operation_name) {
    const int64_t elements = input.numel();
    TORCH_CHECK(elements >= 0, "Vulkan ", operation_name,
                " has a negative element count");
    const auto count = static_cast<uint64_t>(elements);
    const std::size_t element_bytes =
        pytorch_vulkan::vulkan_storage_bytes(input.scalar_type());
    TORCH_CHECK(count <= std::numeric_limits<std::size_t>::max() / element_bytes,
                "Vulkan ", operation_name, " byte count does not fit size_t");
    const auto bytes = count * element_bytes;
    TORCH_CHECK(bytes <= std::numeric_limits<VkDeviceSize>::max(), "Vulkan ",
                operation_name, " byte count does not fit VkDeviceSize");
    return static_cast<std::size_t>(bytes);
}

at::Tensor dispatch_unary(const at::Tensor &input,
                          pytorch_vulkan::PointwiseOperation operation,
                          const char *operation_name) {
    if (pytorch_vulkan::is_fake_tensor(input)) {
        const auto dispatch = c10::DispatchKeySet(c10::DispatchKey::Meta);
        switch (operation) {
        case pytorch_vulkan::PointwiseOperation::Neg:
            return at::_ops::neg::redispatch(dispatch, input);
        case pytorch_vulkan::PointwiseOperation::Abs:
            return at::_ops::abs::redispatch(dispatch, input);
        case pytorch_vulkan::PointwiseOperation::Relu:
            return at::_ops::relu::redispatch(dispatch, input);
        default:
            TORCH_CHECK(false, "Vulkan compiler does not support fake unary operation");
        }
    }
    const auto input_layout = validate_input(input, operation, operation_name);
    return pytorch_vulkan::with_vulkan_operation(pytorch_vulkan::allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
    at::Tensor output =
        at::empty(input.sizes(), input.options().device(input.device()));
    const auto output_layout = validate_input(output, operation, operation_name);
    if (input_layout.numel == 0) {
        return output;
    }

    const at::DataPtr &input_data = input.storage().data_ptr();
    const at::DataPtr &output_data = output.storage().data_ptr();
    pytorch_vulkan::validate_allocation(input_data, input_layout.allocation_bytes,
                                        "input");
    pytorch_vulkan::validate_allocation(output_data, output_layout.allocation_bytes,
                                        "output");
    const VulkanPlatform &input_platform =
        pytorch_vulkan::allocation_platform(input_data);
    const VulkanPlatform &output_platform =
        pytorch_vulkan::allocation_platform(output_data);
    TORCH_CHECK(&input_platform == &output_platform &&
                    input_platform.device() == output_platform.device(),
                "Vulkan ", operation_name,
                " requires input and output to use the same Vulkan platform/device");

    VulkanBuffer &input_buffer = pytorch_vulkan::allocation_buffer(input_data);
    VulkanBuffer &output_buffer = pytorch_vulkan::allocation_buffer(output_data);
    input_platform.compute().unary(input_buffer.buffer(), input_layout,
                                   output_buffer.buffer(), output_layout,
                                   static_cast<uint32_t>(operation));
    return output;
    });
}

} // namespace

namespace pytorch_vulkan {

at::Tensor neg_tensor(const at::Tensor &input) {
    if (integer::is_integer(input.scalar_type()))
        return integer::unary(integer::Op::Neg, input);
    return dispatch_unary(input, PointwiseOperation::Neg, "neg");
}

at::Tensor abs_tensor(const at::Tensor &input) {
    if (integer::is_integer(input.scalar_type()))
        return integer::unary(integer::Op::Abs, input);
    return dispatch_unary(input, PointwiseOperation::Abs, "abs");
}

at::Tensor relu_tensor(const at::Tensor &input) {
    return dispatch_unary(input, PointwiseOperation::Relu, "relu");
}

at::Tensor sigmoid_tensor(const at::Tensor &input) {
    return dispatch_unary(input, PointwiseOperation::Sigmoid, "sigmoid");
}

at::Tensor tanh_tensor(const at::Tensor &input) {
    return dispatch_unary(input, PointwiseOperation::Tanh, "tanh");
}

namespace {
void check_gelu(std::string_view approximate) {
    TORCH_CHECK(approximate == "tanh" || approximate == "none",
                "approximate argument must be either none or tanh");
}
} // namespace

at::Tensor gelu_tensor(const at::Tensor &input, std::string_view approximate) {
    check_gelu(approximate);
    if (approximate == "none")
        return gelu_exact(input);
    return dispatch_unary(input, PointwiseOperation::GeluTanh, "gelu");
}

at::Tensor ceil_tensor(const at::Tensor &input) {
    if (input.scalar_type() == at::kDouble)
        return formatter_double_ceil(input);
    return dispatch_unary(input, PointwiseOperation::Ceil, "ceil");
}

at::Tensor abs_backward_tensor(const at::Tensor &input, const at::Tensor &grad) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
    return at::mul(
        dispatch_unary(input, PointwiseOperation::AbsBackward, "abs backward"), grad);
    });
}

at::Tensor relu_backward_tensor(const at::Tensor &output, const at::Tensor &grad) {
    return with_vulkan_operation(allocation_runtime(output.storage().data_ptr()), [&]() -> at::Tensor {
    return at::mul(
        dispatch_unary(output, PointwiseOperation::ReluBackward, "relu backward"),
        grad);
    });
}

at::Tensor sigmoid_backward_tensor(const at::Tensor &output, const at::Tensor &grad) {
    TORCH_CHECK(!c10::GradMode::is_enabled(),
                "Vulkan sigmoid does not support higher-order gradients");
    return with_vulkan_operation(allocation_runtime(output.storage().data_ptr()), [&]() -> at::Tensor {
    return at::mul(
        dispatch_unary(output, PointwiseOperation::SigmoidBackward, "sigmoid backward"),
        grad);
    });
}

at::Tensor tanh_backward_tensor(const at::Tensor &output, const at::Tensor &grad) {
    TORCH_CHECK(!c10::GradMode::is_enabled(),
                "Vulkan tanh does not support higher-order gradients");
    return with_vulkan_operation(allocation_runtime(output.storage().data_ptr()), [&]() -> at::Tensor {
    return at::mul(
        dispatch_unary(output, PointwiseOperation::TanhBackward, "tanh backward"),
        grad);
    });
}

at::Tensor gelu_backward_tensor(const at::Tensor &input, const at::Tensor &grad,
                                std::string_view approximate) {
    TORCH_CHECK(!c10::GradMode::is_enabled(),
                "Vulkan gelu does not support higher-order gradients");
    check_gelu(approximate);
    if (approximate == "none")
        return gelu_exact_backward(grad, input);
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return at::mul(
            dispatch_unary(input, PointwiseOperation::GeluTanhBackward, "gelu backward"), grad);
    });
}

at::Tensor &sigmoid_backward_out(const at::Tensor &grad_output,
                                 const at::Tensor &output, at::Tensor &grad_input) {
    return with_vulkan_operation(allocation_runtime(output.storage().data_ptr()), [&]() -> at::Tensor& {
    return grad_input.copy_(at::mul(
        dispatch_unary(output, PointwiseOperation::SigmoidBackward, "sigmoid backward"),
        grad_output));
    });
}

at::Tensor &tanh_backward_out(const at::Tensor &grad_output, const at::Tensor &output,
                              at::Tensor &grad_input) {
    return with_vulkan_operation(allocation_runtime(output.storage().data_ptr()), [&]() -> at::Tensor& {
    return grad_input.copy_(at::mul(
        dispatch_unary(output, PointwiseOperation::TanhBackward, "tanh backward"),
        grad_output));
    });
}

at::Tensor &gelu_backward_out(const at::Tensor &grad_output, const at::Tensor &input,
                              std::string_view approximate, at::Tensor &grad_input) {
    check_gelu(approximate);
    if (approximate == "none")
        return grad_input.copy_(gelu_exact_backward(grad_output, input));
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor& {
        return grad_input.copy_(at::mul(
            dispatch_unary(input, PointwiseOperation::GeluTanhBackward, "gelu backward"), grad_output));
    });
}

at::Tensor &neg_out(const at::Tensor &input, at::Tensor &out) {
    if (integer::is_integer(input.scalar_type()))
        return integer::write_out(integer::unary(integer::Op::Neg, input), out);
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Neg,
                                              "neg");
}

at::Tensor &abs_out(const at::Tensor &input, at::Tensor &out) {
    if (integer::is_integer(input.scalar_type()))
        return integer::write_out(integer::unary(integer::Op::Abs, input), out);
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Abs,
                                              "abs");
}

at::Tensor &relu_out(const at::Tensor &input, at::Tensor &out) {
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Relu,
                                              "relu");
}

at::Tensor &sqrt_out(const at::Tensor &input, at::Tensor &out) {
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Sqrt,
                                              "sqrt");
}

at::Tensor &ceil_out(const at::Tensor &input, at::Tensor &out) {
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Ceil,
                                              "ceil");
}

at::Tensor &sigmoid_out(const at::Tensor &input, at::Tensor &out) {
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Sigmoid,
                                              "sigmoid");
}

at::Tensor &tanh_out(const at::Tensor &input, at::Tensor &out) {
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::Tanh,
                                              "tanh");
}

at::Tensor &gelu_out(const at::Tensor &input, std::string_view approximate,
                     at::Tensor &out) {
    check_gelu(approximate);
    if (approximate == "none") {
        const at::Tensor result = gelu_exact(input);
        at::native::resize_output(out, result.sizes());
        return out.copy_(result);
    }
    return pytorch_vulkan::dispatch_unary_out(input, out, PointwiseOperation::GeluTanh,
                                              "gelu");
}

at::Tensor &reject_neg_inplace(at::Tensor &self) {
    TORCH_CHECK(false, "Vulkan neg in-place variants are unsupported");
    return self;
}

at::Tensor &reject_abs_inplace(at::Tensor &self) {
    TORCH_CHECK(false, "Vulkan abs in-place variants are unsupported");
    return self;
}

at::Tensor &relu_inplace(at::Tensor &self) {
    return at::clamp_min_(self, 0);
}

at::Tensor &reject_ceil_inplace(at::Tensor &self) {
    TORCH_CHECK(false, "Vulkan ceil in-place variants are unsupported");
    return self;
}

at::Tensor &reject_sigmoid_inplace(at::Tensor &self) {
    TORCH_CHECK(false, "Vulkan sigmoid in-place variants are unsupported");
    return self;
}

at::Tensor &reject_tanh_inplace(at::Tensor &self) {
    TORCH_CHECK(false, "Vulkan tanh in-place variants are unsupported");
    return self;
}

at::Tensor &reject_gelu_inplace(at::Tensor &self, std::string_view approximate) {
    (void)approximate;
    TORCH_CHECK(false, "Vulkan gelu in-place variants are unsupported");
    return self;
}

} // namespace pytorch_vulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("neg", pytorch_vulkan::half::promoting<&pytorch_vulkan::neg_tensor>);
    m.impl("abs", pytorch_vulkan::half::promoting<&pytorch_vulkan::abs_tensor>);
    m.impl("relu", pytorch_vulkan::half::promoting<&pytorch_vulkan::relu_tensor>);
    m.impl("sigmoid", pytorch_vulkan::half::promoting<&pytorch_vulkan::sigmoid_tensor>);
    m.impl("tanh", pytorch_vulkan::half::promoting<&pytorch_vulkan::tanh_tensor>);
    m.impl("gelu", pytorch_vulkan::half::promoting<&pytorch_vulkan::gelu_tensor>);
    m.impl("sigmoid_backward.grad_input", pytorch_vulkan::half::promoting<&pytorch_vulkan::sigmoid_backward_out>);
    m.impl("tanh_backward.grad_input", pytorch_vulkan::half::promoting<&pytorch_vulkan::tanh_backward_out>);
    m.impl("gelu_backward.grad_input", pytorch_vulkan::half::promoting<&pytorch_vulkan::gelu_backward_out>);
    m.impl("ceil", pytorch_vulkan::half::promoting<&pytorch_vulkan::ceil_tensor>);
    m.impl("neg.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::neg_out>);
    m.impl("abs.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::abs_out>);
    m.impl("relu.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::relu_out>);
    m.impl("sqrt.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::sqrt_out>);
    m.impl("ceil.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::ceil_out>);
    m.impl("sigmoid.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::sigmoid_out>);
    m.impl("tanh.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::tanh_out>);
    m.impl("gelu.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::gelu_out>);
    m.impl("neg_", &pytorch_vulkan::reject_neg_inplace);
    m.impl("abs_", &pytorch_vulkan::reject_abs_inplace);
    m.impl("relu_", pytorch_vulkan::half::promoting<&pytorch_vulkan::relu_inplace>);
    m.impl("ceil_", &pytorch_vulkan::reject_ceil_inplace);
    m.impl("sigmoid_", &pytorch_vulkan::reject_sigmoid_inplace);
    m.impl("tanh_", &pytorch_vulkan::reject_tanh_inplace);
    m.impl("gelu_", &pytorch_vulkan::reject_gelu_inplace);
}

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
    m.impl("neg", pytorch_vulkan::half::promoting<&pytorch_vulkan::autograd_neg>);
    m.impl("abs", pytorch_vulkan::half::promoting<&pytorch_vulkan::autograd_abs>);
    m.impl("relu", pytorch_vulkan::half::promoting<&pytorch_vulkan::autograd_relu>);
    m.impl("sigmoid", pytorch_vulkan::half::promoting<&pytorch_vulkan::autograd_sigmoid>);
    m.impl("tanh", pytorch_vulkan::half::promoting<&pytorch_vulkan::autograd_tanh>);
    m.impl("gelu", pytorch_vulkan::half::promoting<&pytorch_vulkan::autograd_gelu>);
}
