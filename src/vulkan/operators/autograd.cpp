#include <ATen/ops/mul.h>
#include <ATen/ops/sub.h>
#include <ATen/ops/cat.h>
#include "autograd.h"
#include "composite.h"
#include "formatter_double.h"

#include "../../vulkan_transfer.h"
#include "binary.h"
#include "convolution.h"
#include "linear.h"
#include "pooling.h"
#include "unary.h"
#include "vulkan_allocator.h"

#include <torch/library.h>
#include <c10/core/GradMode.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace pytorch_vulkan {

namespace {
class LinearReluAutogradFunction final
    : public torch::autograd::Function<LinearReluAutogradFunction> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &input, const at::Tensor &weight,
                              const at::Tensor &bias) {
        return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        at::AutoDispatchBelowAutograd guard;
        auto output = pytorch_vulkan::linear_relu(input, weight, bias);
        ctx->save_for_backward({input, weight, output.detach()});
        return output;
        });
    }
    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grads) {
        pytorch_vulkan::reject_higher_order("linear with relu");
        if (!incoming_grads[0].defined())
            return {at::Tensor(), at::Tensor(), at::Tensor()};
        const auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowAutograd guard;
        return with_vulkan_operation(allocation_runtime(incoming_grads[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grads = std::move(incoming_grads);
        const at::Tensor masked = relu_backward_tensor(saved[2], grads[0]);
        // Pending GPU work keeps a reference to each result. Hand autograd an
        // alias it owns alone, so AccumulateGrad takes it instead of copying it.
        return {at::mm(masked, saved[1]).detach(),
                at::mm(masked.t(), saved[0]).detach(),
                at::sum(masked, {0}).detach()};
        });
    }
};
class AdaptiveAvgPoolAutogradFunction final
    : public torch::autograd::Function<AdaptiveAvgPoolAutogradFunction> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &input, at::IntArrayRef output_size) {
        return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        at::AutoDispatchBelowAutograd guard;
        ctx->save_for_backward({input});
        return pytorch_vulkan::adaptive_avg_pool2d(input, output_size);
        });
    }
    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grads) {
        pytorch_vulkan::reject_higher_order("adaptive average pooling");
        if (!incoming_grads[0].defined())
            return {at::Tensor(), at::Tensor()};
        const auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowAutograd guard;
        return with_vulkan_operation(allocation_runtime(incoming_grads[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grads = std::move(incoming_grads);
        return {pytorch_vulkan::adaptive_avg_pool2d_backward(
                    grads[0], saved[0]),
                at::Tensor()};
        });
    }
};
} // namespace

namespace {
at::Tensor stack_raw(at::TensorList tensors, int64_t dim) {
    TORCH_CHECK(!tensors.empty(), "Vulkan stack requires at least one tensor");
    TORCH_CHECK(dim == 0 || dim == 1, "Vulkan stack supports only dim=0 or dim=1");
    const auto &first = tensors[0];
    TORCH_CHECK(first.device().type() == c10::DeviceType::PrivateUse1 &&
                    first.device().index() == 0 && first.scalar_type() == at::kFloat &&
                    first.dim() == 2 && first.is_contiguous(),
                "Vulkan stack requires contiguous float32 Vulkan matrices");
    for (const auto &tensor : tensors) {
        TORCH_CHECK(tensor.device() == first.device() &&
                        tensor.scalar_type() == at::kFloat && tensor.dim() == 2 &&
                        tensor.sizes().equals(first.sizes()) && tensor.is_contiguous(),
                    "Vulkan stack requires matching contiguous matrices");
    }
    return pytorch_vulkan::vulkan_stack_copy(tensors, dim);
}

// Stacks of other ranks compose from cat, which carries its own gradient.
bool is_matrix_stack(at::TensorList tensors, int64_t dim) {
    if (tensors.empty() || (dim != 0 && dim != 1))
        return true; // stack_raw reports these
    for (const auto &tensor : tensors)
        if (tensor.scalar_type() != at::kFloat || tensor.dim() != 2 || !tensor.is_contiguous())
            return false;
    return true;
}

at::Tensor stack_by_cat(at::TensorList tensors, int64_t dim) {
    std::vector<at::Tensor> parts;
    parts.reserve(tensors.size());
    for (const auto &tensor : tensors) {
        TORCH_CHECK(tensor.sizes().equals(tensors[0].sizes()),
                    "stack expects each tensor to be equal size");
        parts.push_back(tensor.unsqueeze(dim));
    }
    return at::cat(parts, dim);
}

class StackAutogradFunction final
    : public torch::autograd::Function<StackAutogradFunction> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              at::TensorList tensors, int64_t dim) {
        return with_vulkan_operation(tensors.empty() ? nullptr : allocation_runtime(tensors[0].storage().data_ptr()), [&]() -> at::Tensor {
        at::AutoDispatchBelowAutograd guard;
        std::vector<at::Tensor> saved(tensors.begin(), tensors.end());
        ctx->save_for_backward(saved);
        ctx->saved_data["dim"] = dim;
        return stack_raw(tensors, dim);
        });
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list grads) {
        pytorch_vulkan::reject_higher_order("stack");
        if (!grads[0].defined())
            return {at::Tensor(), at::Tensor()};
        const auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowAutograd guard;
        const int64_t dim = ctx->saved_data["dim"].toInt();
        torch::autograd::variable_list result;
        result.reserve(saved.size() + 1);
        for (int64_t index = 0; index < static_cast<int64_t>(saved.size()); ++index)
            result.push_back(grads[0].select(dim, index));
        result.push_back(at::Tensor());
        return result;
    }
};
} // namespace

at::Tensor autograd_stack(at::TensorList tensors, int64_t dim) {
    if (!is_matrix_stack(tensors, dim)) return stack_by_cat(tensors, dim);
    if (tensors.empty()) return StackAutogradFunction::apply(tensors, dim);
    return with_vulkan_operation(allocation_runtime(tensors[0].storage().data_ptr()), [&]() -> at::Tensor {
        return StackAutogradFunction::apply(tensors, dim);
    });
}

at::Tensor stack(at::TensorList tensors, int64_t dim) {
    if (!is_matrix_stack(tensors, dim)) return stack_by_cat(tensors, dim);
    return stack_raw(tensors, dim);
}

at::Tensor autograd_linear_relu(const at::Tensor &input, const at::Tensor &weight,
                                const at::Tensor &bias) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return LinearReluAutogradFunction::apply(input, weight, bias);
    });
}

at::Tensor autograd_adaptive_avg_pool2d(const at::Tensor &input,
                                        at::IntArrayRef output_size) {
    // Tracked through its parts, so it must stay outside the leaf function.
    if (output_size.size() == 2 && (output_size[0] != 1 || output_size[1] != 1))
        return composite::adaptive_avg_pool2d(input, output_size);
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return AdaptiveAvgPoolAutogradFunction::apply(input, output_size);
    });
}

at::Tensor autograd_neg(const at::Tensor &input) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return autograd_unary_no_save<&neg_tensor, &neg_backward>(input);
    });
}

at::Tensor neg_backward(const at::Tensor &grad) { return neg_tensor(grad); }

namespace {

at::Tensor add_tensor_raw(const at::Tensor &lhs, const at::Tensor &rhs,
                          const at::Scalar &alpha) {
    return add_tensor(lhs, rhs, alpha);
}

at::Tensor sub_tensor_raw(const at::Tensor &lhs, const at::Tensor &rhs,
                          const at::Scalar &alpha) {
    return pointwise_tensor_operands(lhs, rhs, alpha, PointwiseOperation::Sub, "sub");
}

at::Tensor mul_tensor_raw(const at::Tensor &lhs, const at::Tensor &rhs,
                          const at::Scalar &alpha) {
    return pointwise_tensor_operands(lhs, rhs, alpha, PointwiseOperation::Mul, "mul");
}

at::Tensor add_backward_raw(const at::Tensor &, const at::Tensor &,
                            const at::Tensor &grad) {
    return add_scalar(grad, at::Scalar(0), at::Scalar(1));
}

at::Tensor sub_backward_raw(const at::Tensor &, const at::Tensor &,
                            const at::Tensor &grad) {
    return add_scalar(grad, at::Scalar(0), at::Scalar(1));
}

at::Tensor neg_sub_backward_raw(const at::Tensor &, const at::Tensor &,
                                const at::Tensor &grad) {
    return neg_tensor(grad);
}

at::Tensor mul_backward_raw(const at::Tensor &, const at::Tensor &other,
                            const at::Tensor &grad) {
    return pointwise_tensor_operands(grad, other, at::Scalar(1),
                                     PointwiseOperation::Mul, "mul");
}

at::Tensor add_scalar_raw(const at::Tensor &tensor, const at::Scalar &scalar,
                          const at::Scalar &alpha) {
    return add_scalar(tensor, scalar, alpha);
}

at::Tensor sub_scalar_raw(const at::Tensor &tensor, const at::Scalar &scalar,
                          const at::Scalar &alpha) {
    TORCH_CHECK(alpha.toDouble() == 1.0, "Vulkan sub supports only alpha == 1");
    return pointwise_tensor_scalar(tensor, scalar, PointwiseOperation::Sub, false,
                                   "sub");
}

at::Tensor rsub_scalar_raw(const at::Tensor &tensor, const at::Scalar &scalar,
                           const at::Scalar &alpha) {
    TORCH_CHECK(alpha.toDouble() == 1.0, "Vulkan rsub supports only alpha == 1");
    return pointwise_tensor_scalar(tensor, scalar, PointwiseOperation::Sub, true,
                                   "rsub");
}

at::Tensor mul_scalar_raw(const at::Tensor &tensor, const at::Scalar &scalar,
                          const at::Scalar &) {
    return pointwise_tensor_scalar(tensor, scalar, PointwiseOperation::Mul, false,
                                   "mul");
}

at::Tensor scalar_add_backward(const at::Tensor &, const at::Scalar &scalar,
                               const at::Tensor &grad) {
    (void)scalar;
    return add_scalar(grad, at::Scalar(0), at::Scalar(1));
}

at::Tensor scalar_sub_backward(const at::Tensor &, const at::Scalar &scalar,
                               const at::Tensor &grad) {
    (void)scalar;
    return add_scalar(grad, at::Scalar(0), at::Scalar(1));
}

at::Tensor scalar_rsub_backward(const at::Tensor &, const at::Scalar &scalar,
                                const at::Tensor &grad) {
    (void)scalar;
    return neg_tensor(grad);
}

at::Tensor scalar_mul_backward(const at::Tensor &, const at::Scalar &scalar,
                               const at::Tensor &grad) {
    return pointwise_tensor_scalar(grad, scalar, PointwiseOperation::Mul, false,
                                   "mul backward");
}

} // namespace

at::Tensor autograd_add_tensor(const at::Tensor &lhs, const at::Tensor &rhs,
                               const at::Scalar &alpha) {
    return autograd_binary_tensor<&add_tensor_raw, &add_backward_raw,
                                  &add_backward_raw>(lhs, rhs, alpha);
}

at::Tensor autograd_sub_tensor(const at::Tensor &lhs, const at::Tensor &rhs,
                               const at::Scalar &alpha) {
    // The leaf backward below has no alpha; compose so that it is differentiated.
    if (alpha.toDouble() != 1.0 && !lhs.unsafeGetTensorImpl()->is_wrapped_number() &&
        !rhs.unsafeGetTensorImpl()->is_wrapped_number())
        return at::sub(lhs, at::mul(rhs, alpha));
    return with_vulkan_operation(allocation_runtime((lhs.device().is_cpu() ? rhs : lhs).storage().data_ptr()), [&]() -> at::Tensor {
    return autograd_binary_tensor<&sub_tensor_raw, &sub_backward_raw,
                                  &neg_sub_backward_raw>(lhs, rhs, alpha);
    });
}

at::Tensor autograd_mul_tensor(const at::Tensor &lhs, const at::Tensor &rhs) {
    return autograd_binary_tensor<&mul_tensor_raw, &mul_backward_raw, &mul_backward_raw,
                                  true>(lhs, rhs, at::Scalar(1));
}

at::Tensor autograd_add_scalar(const at::Tensor &tensor, const at::Scalar &scalar,
                               const at::Scalar &alpha) {
    return autograd_binary_scalar<&add_scalar_raw, &scalar_add_backward, false>(
        tensor, scalar, alpha);
}

at::Tensor autograd_sub_scalar(const at::Tensor &tensor, const at::Scalar &scalar,
                               const at::Scalar &alpha) {
    return with_vulkan_operation(allocation_runtime(tensor.storage().data_ptr()), [&]() -> at::Tensor {
    return autograd_binary_scalar<&sub_scalar_raw, &scalar_sub_backward, false>(
        tensor, scalar, alpha);
    });
}

at::Tensor autograd_rsub_scalar(const at::Tensor &tensor, const at::Scalar &scalar,
                                const at::Scalar &alpha) {
    return with_vulkan_operation(allocation_runtime(tensor.storage().data_ptr()), [&]() -> at::Tensor {
    return autograd_binary_scalar<&rsub_scalar_raw, &scalar_rsub_backward, true>(
        tensor, scalar, alpha);
    });
}

at::Tensor autograd_mul_scalar(const at::Tensor &tensor, const at::Scalar &scalar) {
    return autograd_binary_scalar<&mul_scalar_raw, &scalar_mul_backward, false>(
        tensor, scalar, at::Scalar(1));
}

at::Tensor autograd_abs(const at::Tensor &input) {
    if (input.scalar_type() == at::kDouble)
        return pytorch_vulkan::formatter_double_abs(input);
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return autograd_unary_saved_input<&abs_tensor, &abs_backward_tensor>(input);
    });
}

at::Tensor autograd_relu(const at::Tensor &input) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return autograd_unary_saved_output<&relu_tensor, &relu_backward_tensor>(input);
    });
}

at::Tensor autograd_sigmoid(const at::Tensor &input) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
    return autograd_unary_saved_output<&sigmoid_tensor, &sigmoid_backward_tensor>(
        input);
    });
}

at::Tensor autograd_tanh(const at::Tensor &input) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return autograd_unary_saved_output<&tanh_tensor, &tanh_backward_tensor>(input);
    });
}

namespace {
class GeluAutogradFunction final
    : public torch::autograd::Function<GeluAutogradFunction> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &input, std::string_view approximate) {
        at::AutoDispatchBelowAutograd guard;
        ctx->saved_data["exact"] = approximate == "none";
        return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        ctx->save_for_backward({input});
        return gelu_tensor(input, approximate);
        });
    }
    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grads) {
        TORCH_CHECK(!c10::GradMode::is_enabled(),
                    "Vulkan gelu does not support higher-order gradients");
        if (!incoming_grads[0].defined())
            return {at::Tensor(), at::Tensor()};
        const auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowAutograd guard;
        return with_vulkan_operation(allocation_runtime(incoming_grads[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grads = std::move(incoming_grads);
        return {gelu_backward_tensor(saved[0], grads[0],
                                     ctx->saved_data["exact"].toBool() ? "none" : "tanh"),
                 at::Tensor()};
        });
    }
};
} // namespace

at::Tensor autograd_gelu(const at::Tensor &input, std::string_view approximate) {
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        return GeluAutogradFunction::apply(input, approximate);
    });
}

} // namespace pytorch_vulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) { m.impl("stack", &pytorch_vulkan::stack); }

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
    m.impl("stack", &pytorch_vulkan::autograd_stack);
}
