#pragma once

#include <ATen/ATen.h>
#include <string_view>
#include <torch/autograd.h>
#include <c10/core/GradMode.h>
#include "vulkan_allocator.h"

namespace pytorch_vulkan {

// For backward functions whose gradients autograd cannot differentiate again:
// under create_graph they would give wrong second derivatives without a word.
inline void reject_higher_order(const char *name) {
    TORCH_CHECK(!c10::GradMode::is_enabled(), "Vulkan ", name,
                " does not support higher-order gradients");
}

// Backward functions read saved tensors before turning autograd off: under
// non-reentrant checkpointing that read re-runs the forward pass.
//
// Forward functions save an output as output.detach(). PyTorch sets grad_fn
// before packing saved tensors, so a pack that throws (checkpoint's early stop)
// would otherwise leak the cycle output -> grad_fn -> saved output.

using RawUnaryForward = at::Tensor (*)(const at::Tensor &);
using RawUnaryBackward = at::Tensor (*)(const at::Tensor &, const at::Tensor &);
using RawUnaryNoSaveBackward = at::Tensor (*)(const at::Tensor &);
using RawBinaryTensorForward = at::Tensor (*)(const at::Tensor &, const at::Tensor &,
                                              const at::Scalar &);
using RawBinaryTensorBackward = at::Tensor (*)(const at::Tensor &, const at::Tensor &,
                                               const at::Tensor &);
using RawBinaryScalarForward = at::Tensor (*)(const at::Tensor &, const at::Scalar &,
                                              const at::Scalar &);
using RawBinaryScalarBackward = at::Tensor (*)(const at::Tensor &, const at::Scalar &,
                                               const at::Tensor &);

template <RawUnaryForward Forward, RawUnaryBackward Backward>
class UnaryAutogradFunctionSaved
    : public torch::autograd::Function<UnaryAutogradFunctionSaved<Forward, Backward>> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &input) {
        return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        at::AutoDispatchBelowAutograd guard;
        at::Tensor output = Forward(input);
        ctx->save_for_backward({input});
        return output;
        });
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grad_outputs) {
        reject_higher_order("this operator");
        if (!incoming_grad_outputs[0].defined()) {
            return {at::Tensor()};
        }
        const auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowAutograd guard;
        return with_vulkan_operation(allocation_runtime(incoming_grad_outputs[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grad_outputs = std::move(incoming_grad_outputs);
        return {Backward(saved[0], grad_outputs[0])};
        });
    }
};

template <RawUnaryForward Forward, RawUnaryBackward Backward>
at::Tensor autograd_unary_saved_input(const at::Tensor &input) {
    return UnaryAutogradFunctionSaved<Forward, Backward>::apply(input);
}

template <RawUnaryForward Forward, RawUnaryBackward Backward>
class UnaryAutogradFunctionSavedOutput
    : public torch::autograd::Function<
          UnaryAutogradFunctionSavedOutput<Forward, Backward>> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &input) {
        return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        at::AutoDispatchBelowAutograd guard;
        at::Tensor output = Forward(input);
        ctx->save_for_backward({output.detach()});
        return output;
        });
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grad_outputs) {
        reject_higher_order("this operator");
        if (!incoming_grad_outputs[0].defined()) {
            return {at::Tensor()};
        }
        const auto saved = ctx->get_saved_variables();
        at::AutoDispatchBelowAutograd guard;
        return with_vulkan_operation(allocation_runtime(incoming_grad_outputs[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grad_outputs = std::move(incoming_grad_outputs);
        return {Backward(saved[0], grad_outputs[0])};
        });
    }
};

template <RawUnaryForward Forward, RawUnaryBackward Backward>
at::Tensor autograd_unary_saved_output(const at::Tensor &input) {
    return UnaryAutogradFunctionSavedOutput<Forward, Backward>::apply(input);
}

template <RawUnaryForward Forward, RawUnaryNoSaveBackward Backward>
class UnaryAutogradFunctionNoSave
    : public torch::autograd::Function<UnaryAutogradFunctionNoSave<Forward, Backward>> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &input) {
        return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
        (void)ctx;
        at::AutoDispatchBelowAutograd guard;
        return Forward(input);
        });
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grad_outputs) {
        reject_higher_order("neg");
        (void)ctx;
        at::AutoDispatchBelowAutograd guard;
        if (!incoming_grad_outputs[0].defined()) {
            return {at::Tensor()};
        }
        return with_vulkan_operation(allocation_runtime(incoming_grad_outputs[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grad_outputs = std::move(incoming_grad_outputs);
        return {Backward(grad_outputs[0])};
        });
    }
};

template <RawUnaryForward Forward, RawUnaryNoSaveBackward Backward>
at::Tensor autograd_unary_no_save(const at::Tensor &input) {
    return UnaryAutogradFunctionNoSave<Forward, Backward>::apply(input);
}

at::Tensor autograd_neg(const at::Tensor &input);
at::Tensor autograd_abs(const at::Tensor &input);
at::Tensor autograd_relu(const at::Tensor &input);
at::Tensor autograd_sigmoid(const at::Tensor &input);
at::Tensor autograd_tanh(const at::Tensor &input);
at::Tensor autograd_gelu(const at::Tensor &input, std::string_view approximate);
at::Tensor neg_backward(const at::Tensor &grad);

template <RawBinaryTensorForward Forward, RawBinaryTensorBackward BackwardLhs,
          RawBinaryTensorBackward BackwardRhs, bool SaveOperands>
class BinaryTensorAutogradFunction
    : public torch::autograd::Function<BinaryTensorAutogradFunction<
          Forward, BackwardLhs, BackwardRhs, SaveOperands>> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &lhs, const at::Tensor &rhs,
                              const at::Scalar &alpha) {
        return with_vulkan_operation(allocation_runtime((lhs.device().is_cpu() ? rhs : lhs).storage().data_ptr()), [&]() -> at::Tensor {
        at::AutoDispatchBelowAutograd guard;
        at::Tensor output = Forward(lhs, rhs, alpha);
        if constexpr (SaveOperands) {
            ctx->save_for_backward({lhs, rhs});
        }
        return output;
        });
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grad_outputs) {
        reject_higher_order("elementwise arithmetic");
        if (!incoming_grad_outputs[0].defined()) {
            return {at::Tensor(), at::Tensor(), at::Tensor()};
        }
        torch::autograd::variable_list saved;
        if constexpr (SaveOperands) {
            saved = ctx->get_saved_variables();
        }
        at::AutoDispatchBelowAutograd guard;
        return with_vulkan_operation(allocation_runtime(incoming_grad_outputs[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grad_outputs = std::move(incoming_grad_outputs);
        at::Tensor lhs;
        at::Tensor rhs;
        if constexpr (SaveOperands) {
            lhs = saved[0];
            rhs = saved[1];
        }
        return {BackwardLhs(lhs, rhs, grad_outputs[0]),
                BackwardRhs(rhs, lhs, grad_outputs[0]), at::Tensor()};
        });
    }
};

template <RawBinaryTensorForward Forward, RawBinaryTensorBackward BackwardLhs,
          RawBinaryTensorBackward BackwardRhs, bool SaveOperands = false>
at::Tensor autograd_binary_tensor(const at::Tensor &lhs, const at::Tensor &rhs,
                                  const at::Scalar &alpha) {
    return BinaryTensorAutogradFunction<Forward, BackwardLhs, BackwardRhs,
                                        SaveOperands>::apply(lhs, rhs, alpha);
}

template <RawBinaryScalarForward Forward, RawBinaryScalarBackward Backward,
          bool ScalarLeft>
class BinaryScalarAutogradFunction
    : public torch::autograd::Function<
          BinaryScalarAutogradFunction<Forward, Backward, ScalarLeft>> {
  public:
    static at::Tensor forward(torch::autograd::AutogradContext *ctx,
                              const at::Tensor &tensor, const at::Scalar &scalar,
                              const at::Scalar &alpha) {
        return with_vulkan_operation(allocation_runtime(tensor.storage().data_ptr()), [&]() -> at::Tensor {
        (void)ctx;
        at::AutoDispatchBelowAutograd guard;
        ctx->saved_data["scalar"] = scalar;
        return Forward(tensor, scalar, alpha);
        });
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming_grad_outputs) {
        reject_higher_order("scalar arithmetic");
        (void)ctx;
        at::AutoDispatchBelowAutograd guard;
        if (!incoming_grad_outputs[0].defined()) {
            return {at::Tensor(), at::Tensor(), at::Tensor()};
        }
        return with_vulkan_operation(allocation_runtime(incoming_grad_outputs[0].storage().data_ptr()), [&]() -> torch::autograd::variable_list {
        auto grad_outputs = std::move(incoming_grad_outputs);
        const at::Scalar scalar = ctx->saved_data["scalar"].toScalar();
        return {Backward(at::Tensor(), scalar, grad_outputs[0]), at::Tensor(),
                at::Tensor()};
        });
    }
};

template <RawBinaryScalarForward Forward, RawBinaryScalarBackward Backward,
          bool ScalarLeft>
at::Tensor autograd_binary_scalar(const at::Tensor &tensor, const at::Scalar &scalar,
                                  const at::Scalar &alpha) {
    return BinaryScalarAutogradFunction<Forward, Backward, ScalarLeft>::apply(
        tensor, scalar, alpha);
}

at::Tensor autograd_add_tensor(const at::Tensor &, const at::Tensor &,
                               const at::Scalar &);
at::Tensor autograd_sub_tensor(const at::Tensor &, const at::Tensor &,
                               const at::Scalar &);
at::Tensor autograd_mul_tensor(const at::Tensor &, const at::Tensor &);
at::Tensor autograd_add_scalar(const at::Tensor &, const at::Scalar &,
                               const at::Scalar &);
at::Tensor autograd_sub_scalar(const at::Tensor &, const at::Scalar &,
                               const at::Scalar &);
at::Tensor autograd_rsub_scalar(const at::Tensor &, const at::Scalar &,
                                const at::Scalar &);
at::Tensor autograd_mul_scalar(const at::Tensor &, const at::Scalar &);
at::Tensor autograd_linear_relu(const at::Tensor &, const at::Tensor &,
                                const at::Tensor &);
at::Tensor autograd_adaptive_avg_pool2d(const at::Tensor &, at::IntArrayRef);
at::Tensor autograd_stack(at::TensorList, int64_t);
at::Tensor stack(at::TensorList, int64_t);

} // namespace pytorch_vulkan
