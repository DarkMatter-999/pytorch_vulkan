// Unary math, activations and the few composites built from them. Gradients of
// the plain math functions come from PyTorch's generated formulas.
#include "binary.h"
#include "integer.h"
#include "random.h"
#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"
#include "half.h"
#include "formatter_double.h"

#include <ATen/ATen.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <c10/core/GradMode.h>
#include <torch/library.h>

#include <limits>
#include <optional>
#include <tuple>

namespace {

// Keep in step with elementwise.comp.
enum class Op : uint32_t {
    Exp, Log, Sin, Cos, Erf, Rsqrt, Floor, Round, Pow,
    Silu, SiluGrad, LeakyRelu, LeakyReluGrad, Elu, EluGrad, Mish, MishGrad,
    Softplus, SoftplusGrad, Hardswish, HardswishGrad, Clamp, HardtanhGrad,
    LogSigmoid, LogSigmoidGrad, Hardsigmoid, HardsigmoidGrad, Reciprocal, Cumsum
};

// One dispatch over contiguous operands of one shape; `second` is the input
// again for unary operations.
at::Tensor run(const at::Tensor &input, const at::Tensor &second, uint32_t op,
               double a = 0.0, double b = 0.0, double c = 0.0,
               const pytorch_vulkan::random::Stream *stream = nullptr) {
    TORCH_CHECK(input.numel() <= std::numeric_limits<uint32_t>::max(),
                "Vulkan elementwise element count exceeds the supported range");
    return pytorch_vulkan::with_vulkan_operation(
        pytorch_vulkan::allocation_runtime(input.storage().data_ptr()), [&]() -> at::Tensor {
            const at::Tensor source = input.contiguous();
            const at::Tensor other = second.contiguous();
            at::Tensor output = at::empty(source.sizes(), source.options());
            if (source.numel() == 0)
                return output;
            const at::DataPtr &source_data = source.storage().data_ptr();
            const at::DataPtr &other_data = other.storage().data_ptr();
            ElementwiseParams params{};
            params.count = static_cast<uint32_t>(source.numel());
            params.offset = static_cast<uint32_t>(source.storage_offset());
            params.second_offset = static_cast<uint32_t>(other.storage_offset());
            params.operation = op;
            params.a = static_cast<float>(a);
            params.b = static_cast<float>(b);
            params.c = static_cast<float>(c);
            if (stream) {
                params.seed_low = static_cast<uint32_t>(stream->seed);
                params.seed_high = static_cast<uint32_t>(stream->seed >> 32);
                params.call_low = static_cast<uint32_t>(stream->call);
                params.call_high = static_cast<uint32_t>(stream->call >> 32);
            }
            const auto source_layout =
                pytorch_vulkan::inspect_vulkan_tensor_layout(source, "elementwise");
            const auto other_layout =
                pytorch_vulkan::inspect_vulkan_tensor_layout(other, "elementwise");
            const auto output_layout =
                pytorch_vulkan::inspect_vulkan_tensor_layout(output, "elementwise output");
            const VulkanBuffer *inputs[] = {
                &pytorch_vulkan::allocation_buffer(source_data),
                &pytorch_vulkan::allocation_buffer(other_data)};
            const pytorch_vulkan::VulkanTensorLayout *layouts[] = {&source_layout,
                                                                   &other_layout};
            pytorch_vulkan::allocation_platform(source_data).compute().elementwise(
                inputs, layouts,
                pytorch_vulkan::allocation_buffer(output.storage().data_ptr()),
                output_layout, params);
            return output;
        });
}

void require_float(const at::Tensor &input) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                    input.device().index() == 0,
                "Vulkan elementwise operation requires a tensor on vk:0");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "Vulkan elementwise operation supports only float32 tensors");
}

at::Tensor apply(const at::Tensor &input, Op op, double a = 0.0, double b = 0.0,
                 double c = 0.0) {
    require_float(input);
    return run(input, input, static_cast<uint32_t>(op), a, b, c);
}

at::Tensor &write_out(const at::Tensor &result, at::Tensor &out) {
    TORCH_CHECK(out.scalar_type() == result.scalar_type(),
                "Vulkan elementwise out tensor must be float32");
    at::native::resize_output(out, result.sizes());
    return out.copy_(result);
}

at::Tensor times_grad(const at::Tensor &derivative, const at::Tensor &grad) {
    TORCH_CHECK(!c10::GradMode::is_enabled(),
                "Vulkan activations do not support higher-order gradients");
    return at::mul(derivative, grad);
}

#define VK_UNARY(name, op)                                                             \
    at::Tensor &name##_out(const at::Tensor &self, at::Tensor &out) {                  \
        return write_out(apply(self, Op::op), out);                                    \
    }
VK_UNARY(exp, Exp)
VK_UNARY(log, Log)
VK_UNARY(sin, Sin)
VK_UNARY(cos, Cos)
VK_UNARY(erf, Erf)
VK_UNARY(rsqrt, Rsqrt)
VK_UNARY(floor, Floor)
VK_UNARY(round, Round)
at::Tensor &reciprocal_out(const at::Tensor &self, at::Tensor &out) {
    // GradScaler inverts its scale in float64.
    if (self.scalar_type() == at::kDouble)
        return pytorch_vulkan::formatter_double_reciprocal(self, out);
    return write_out(apply(self, Op::Reciprocal), out);
}
VK_UNARY(silu, Silu)
VK_UNARY(mish, Mish)
VK_UNARY(hardswish, Hardswish)
VK_UNARY(hardsigmoid, Hardsigmoid)
#undef VK_UNARY

at::Tensor hardswish(const at::Tensor &self) { return apply(self, Op::Hardswish); }
at::Tensor &silu_(at::Tensor &self) { return self.copy_(apply(self, Op::Silu)); }
at::Tensor &hardswish_(at::Tensor &self) { return self.copy_(apply(self, Op::Hardswish)); }

at::Tensor &pow_out(const at::Tensor &self, const at::Scalar &exponent, at::Tensor &out) {
    return write_out(apply(self, Op::Pow, exponent.toDouble()), out);
}

at::Tensor &pow_(at::Tensor &self, const at::Scalar &exponent) {
    return self.copy_(apply(self, Op::Pow, exponent.toDouble()));
}

at::Tensor &leaky_relu_out(const at::Tensor &self, const at::Scalar &slope, at::Tensor &out) {
    return write_out(apply(self, Op::LeakyRelu, slope.toDouble()), out);
}
at::Tensor &leaky_relu_(at::Tensor &self, const at::Scalar &slope) {
    return self.copy_(apply(self, Op::LeakyRelu, slope.toDouble()));
}

at::Tensor &elu_out(const at::Tensor &self, const at::Scalar &alpha, const at::Scalar &scale,
                    const at::Scalar &input_scale, at::Tensor &out) {
    return write_out(apply(self, Op::Elu, alpha.toDouble(), scale.toDouble(),
                           input_scale.toDouble()), out);
}
at::Tensor &elu_(at::Tensor &self, const at::Scalar &alpha, const at::Scalar &scale,
                 const at::Scalar &input_scale) {
    return self.copy_(apply(self, Op::Elu, alpha.toDouble(), scale.toDouble(),
                            input_scale.toDouble()));
}

at::Tensor &softplus_out(const at::Tensor &self, const at::Scalar &beta,
                         const at::Scalar &threshold, at::Tensor &out) {
    return write_out(apply(self, Op::Softplus, beta.toDouble(), threshold.toDouble()), out);
}

at::Tensor clamp_values(const at::Tensor &self, const std::optional<at::Scalar> &min,
                        const std::optional<at::Scalar> &max) {
    namespace ints = pytorch_vulkan::integer;
    if (ints::is_integer(self.scalar_type())) {
        TORCH_CHECK(min || max, "torch.clamp: At least one of 'min' or 'max' must not be None");
        at::Tensor result = min ? ints::binary(ints::Op::Max, self, *min) : self;
        return max ? ints::binary(ints::Op::Min, result, *max) : result;
    }
    TORCH_CHECK(min || max, "torch.clamp: At least one of 'min' or 'max' must not be None");
    constexpr double inf = std::numeric_limits<double>::infinity();
    return apply(self, Op::Clamp, min ? min->toDouble() : -inf, max ? max->toDouble() : inf);
}
at::Tensor &clamp_out(const at::Tensor &self, const std::optional<at::Scalar> &min,
                      const std::optional<at::Scalar> &max, at::Tensor &out) {
    return write_out(clamp_values(self, min, max), out);
}
at::Tensor &clamp_min_out(const at::Tensor &self, const at::Scalar &min, at::Tensor &out) {
    return write_out(clamp_values(self, min, std::nullopt), out);
}
at::Tensor &clamp_max_out(const at::Tensor &self, const at::Scalar &max, at::Tensor &out) {
    return write_out(clamp_values(self, std::nullopt, max), out);
}
at::Tensor &clamp_(at::Tensor &self, const std::optional<at::Scalar> &min,
                   const std::optional<at::Scalar> &max) {
    return self.copy_(clamp_values(self, min, max));
}
at::Tensor &clamp_min_(at::Tensor &self, const at::Scalar &min) {
    return self.copy_(clamp_values(self, min, std::nullopt));
}
at::Tensor &clamp_max_(at::Tensor &self, const at::Scalar &max) {
    return self.copy_(clamp_values(self, std::nullopt, max));
}

at::Tensor hardtanh(const at::Tensor &self, const at::Scalar &min, const at::Scalar &max) {
    return clamp_values(self, min, max);
}
at::Tensor &hardtanh_out(const at::Tensor &self, const at::Scalar &min, const at::Scalar &max,
                         at::Tensor &out) {
    return write_out(clamp_values(self, min, max), out);
}
at::Tensor &hardtanh_(at::Tensor &self, const at::Scalar &min, const at::Scalar &max) {
    return self.copy_(clamp_values(self, min, max));
}

std::tuple<at::Tensor, at::Tensor> log_sigmoid_forward(const at::Tensor &self) {
    // The buffer is a CPU implementation detail; this backward needs none.
    return {apply(self, Op::LogSigmoid), at::empty({0}, self.options())};
}

// Backward kernels.
at::Tensor silu_backward(const at::Tensor &grad, const at::Tensor &self) {
    return times_grad(apply(self, Op::SiluGrad), grad);
}
at::Tensor &silu_backward_out(const at::Tensor &grad, const at::Tensor &self, at::Tensor &out) {
    return write_out(::silu_backward(grad, self), out);
}
// The gradient of threshold and of in-place relu.
at::Tensor threshold_backward(const at::Tensor &grad, const at::Tensor &self,
                              const at::Scalar &threshold) {
    return at::where(at::gt(self, threshold), grad, at::zeros_like(grad));
}
at::Tensor &threshold_backward_out(const at::Tensor &grad, const at::Tensor &self,
                                   const at::Scalar &threshold, at::Tensor &out) {
    return write_out(::threshold_backward(grad, self, threshold), out);
}
at::Tensor mish_backward(const at::Tensor &grad, const at::Tensor &self) {
    return times_grad(apply(self, Op::MishGrad), grad);
}
at::Tensor hardswish_backward(const at::Tensor &grad, const at::Tensor &self) {
    return times_grad(apply(self, Op::HardswishGrad), grad);
}
at::Tensor &hardsigmoid_backward_out(const at::Tensor &grad, const at::Tensor &self,
                                     at::Tensor &out) {
    return write_out(times_grad(apply(self, Op::HardsigmoidGrad), grad), out);
}
at::Tensor &leaky_relu_backward_out(const at::Tensor &grad, const at::Tensor &self,
                                    const at::Scalar &slope, bool self_is_result,
                                    at::Tensor &out) {
    // In place with a positive slope the sign, and so the branch, is unchanged.
    TORCH_CHECK(!self_is_result || slope.toDouble() > 0,
                "In-place leakyReLu backward calculation is triggered with a non positive slope");
    return write_out(times_grad(apply(self, Op::LeakyReluGrad, slope.toDouble()), grad), out);
}
at::Tensor &elu_backward_out(const at::Tensor &grad, const at::Scalar &alpha,
                             const at::Scalar &scale, const at::Scalar &input_scale,
                             bool is_result, const at::Tensor &self, at::Tensor &out) {
    TORCH_CHECK(!is_result, "Vulkan in-place ELU does not support gradients");
    return write_out(times_grad(apply(self, Op::EluGrad, alpha.toDouble(), scale.toDouble(),
                                      input_scale.toDouble()), grad), out);
}
at::Tensor &softplus_backward_out(const at::Tensor &grad, const at::Tensor &self,
                                  const at::Scalar &beta, const at::Scalar &threshold,
                                  at::Tensor &out) {
    return write_out(times_grad(apply(self, Op::SoftplusGrad, beta.toDouble(),
                                      threshold.toDouble()), grad), out);
}
at::Tensor hardtanh_backward(const at::Tensor &grad, const at::Tensor &self,
                             const at::Scalar &min, const at::Scalar &max) {
    return times_grad(apply(self, Op::HardtanhGrad, min.toDouble(), max.toDouble()), grad);
}
at::Tensor log_sigmoid_backward(const at::Tensor &grad, const at::Tensor &self,
                                const at::Tensor &) {
    return times_grad(apply(self, Op::LogSigmoidGrad), grad);
}
at::Tensor &hardtanh_backward_out(const at::Tensor &grad, const at::Tensor &self,
                                  const at::Scalar &min, const at::Scalar &max,
                                  at::Tensor &out) {
    return write_out(::hardtanh_backward(grad, self, min, max), out);
}
at::Tensor &log_sigmoid_backward_out(const at::Tensor &grad, const at::Tensor &self,
                                     const at::Tensor &buffer, at::Tensor &out) {
    return write_out(::log_sigmoid_backward(grad, self, buffer), out);
}

at::Tensor &glu_out(const at::Tensor &self, int64_t dim, at::Tensor &out) {
    TORCH_CHECK(self.dim() > 0, "glu does not support scalars");
    TORCH_CHECK(self.size(dim) % 2 == 0, "Halving dimension must be even");
    const auto halves = self.chunk(2, dim);
    return write_out(at::mul(halves[0], at::sigmoid(halves[1])), out);
}
at::Tensor glu_backward(const at::Tensor &grad, const at::Tensor &self, int64_t dim) {
    const auto halves = self.chunk(2, dim);
    const at::Tensor gate = at::sigmoid(halves[1]);
    const at::Tensor value = times_grad(gate, grad);
    const at::Tensor slope = at::mul(at::mul(value, at::sigmoid(at::neg(halves[1]))), halves[0]);
    return at::cat({value, slope}, dim);
}
at::Tensor &glu_backward_out(const at::Tensor &grad, const at::Tensor &self, int64_t dim,
                             at::Tensor &out) {
    return write_out(::glu_backward(grad, self, dim), out);
}

at::Tensor &cumsum_out(const at::Tensor &self, int64_t dim,
                       std::optional<at::ScalarType> dtype, at::Tensor &out) {
    namespace ints = pytorch_vulkan::integer;
    if (self.scalar_type() != at::kFloat) {
        TORCH_CHECK(!dtype || *dtype == at::kLong, "Vulkan integer cumsum produces int64");
        return ints::write_out(ints::cumsum(self, dim), out);
    }
    TORCH_CHECK(!dtype || *dtype == at::kFloat, "Vulkan cumsum supports only float32");
    if (self.dim() == 0 || self.numel() == 0)
        return write_out(self, out);
    dim = at::maybe_wrap_dim(dim, self.dim());
    int64_t stride = 1;
    for (int64_t i = dim + 1; i < self.dim(); ++i)
        stride *= self.size(i);
    // The line length and stride reach the shader as floats.
    TORCH_CHECK(self.size(dim) <= (1 << 24) && stride <= (1 << 24),
                "Vulkan cumsum dimension exceeds the supported range");
    return write_out(apply(self, Op::Cumsum, static_cast<double>(self.size(dim)),
                           static_cast<double>(stride)), out);
}

at::Tensor &linalg_vector_norm_out(const at::Tensor &self, const at::Scalar &ord,
                                   at::OptionalIntArrayRef dim, bool keepdim,
                                   std::optional<at::ScalarType> dtype, at::Tensor &out) {
    TORCH_CHECK(!dtype || *dtype == at::kFloat, "Vulkan vector_norm supports only float32");
    const double p = ord.toDouble();
    TORCH_CHECK(p > 0 && p < std::numeric_limits<double>::infinity(),
                "Vulkan vector_norm supports only finite positive orders");
    const at::Tensor powers = p == 2.0 ? at::mul(self, self)
                              : p == 1.0 ? at::abs(self)
                                         : at::pow(at::abs(self), p);
    at::Tensor total = dim && !dim->empty() ? at::sum(powers, *dim, keepdim) : at::sum(powers);
    if (keepdim && (!dim || dim->empty()))
        total = total.view(std::vector<int64_t>(self.dim(), 1));
    if (p == 1.0)
        return write_out(total, out);
    return write_out(p == 2.0 ? at::sqrt(total) : at::pow(total, 1.0 / p), out);
}

} // namespace

namespace pytorch_vulkan {

at::Tensor float_binary(FloatBinary operation, const at::Tensor &self,
                        const at::Tensor &other) {
    const at::Tensor &anchor = self.device().is_cpu() ? other : self;
    TORCH_CHECK(self.scalar_type() == at::kFloat || other.scalar_type() == at::kFloat,
                "Vulkan two-input math requires a float32 operand");
    const auto shape = at::infer_size(self.sizes(), other.sizes());
    const auto prepare = [&](at::Tensor value) {
        if (value.device().is_cpu()) {
            TORCH_CHECK(value.dim() == 0, "Vulkan operands must be on one device");
            value = value.to(at::kFloat).to(anchor.device());
        }
        if (value.scalar_type() != at::kFloat)
            value = integer::convert(value, at::kFloat);
        require_float(value);
        return value.sizes().equals(shape) ? value : value.expand(shape).contiguous();
    };
    const at::Tensor left = prepare(self), right = prepare(other);
    return run(left, right, static_cast<uint32_t>(operation));
}

namespace random {

at::Tensor generate(Fill fill, const at::Tensor &like, double a, double b,
                    const Stream &stream) {
    // Only BernoulliFrom reads the input; the others take its shape.
    const at::Tensor source =
        fill == Fill::BernoulliFrom ? like
                                    : at::empty(like.sizes(), like.options().dtype(at::kFloat));
    require_float(source);
    return run(source, source, static_cast<uint32_t>(fill), a, b, 0.0, &stream);
}

}  // namespace random

}  // namespace pytorch_vulkan

namespace {

using pytorch_vulkan::FloatBinary;

// write_out() for results that may have broadcast, or alias the output.
#define VK_BINARY(name, op)                                                            \
    at::Tensor &name##_tensor_out(const at::Tensor &self, const at::Tensor &other,     \
                                  at::Tensor &out) {                                   \
        return write_out(pytorch_vulkan::float_binary(FloatBinary::op, self, other),   \
                         out);                                                         \
    }
VK_BINARY(pow, Pow)
VK_BINARY(atan2, Atan2)
VK_BINARY(hypot, Hypot)
VK_BINARY(logaddexp, LogAddExp)
VK_BINARY(copysign, Copysign)
#undef VK_BINARY

at::Tensor &pow_scalar_base_out(const at::Scalar &self, const at::Tensor &exponent,
                                at::Tensor &out) {
    return write_out(pytorch_vulkan::float_binary(
                         FloatBinary::Pow,
                         at::full_like(exponent, self.toDouble(), exponent.options()
                                           .dtype(at::kFloat)),
                         exponent),
                     out);
}

at::Tensor &pow_tensor_(at::Tensor &self, const at::Tensor &exponent) {
    return self.copy_(pytorch_vulkan::float_binary(FloatBinary::Pow, self, exponent));
}

at::Tensor div_mode(const at::Tensor &self, const at::Tensor &other,
                    c10::optional<std::string_view> mode) {
    if (!mode)
        return at::div(self, other);
    TORCH_CHECK(*mode == "trunc" || *mode == "floor",
                "div expected rounding_mode to be one of None, 'trunc', or 'floor' but found '",
                *mode, "'");
    const bool floor = *mode == "floor";
    if (self.scalar_type() == at::kFloat || other.scalar_type() == at::kFloat)
        return pytorch_vulkan::float_binary(
            floor ? FloatBinary::FloorDivide : FloatBinary::TruncDivide, self, other);
    namespace ints = pytorch_vulkan::integer;
    return ints::binary(floor ? ints::Op::FloorDiv : ints::Op::TruncDiv, self, other);
}
at::Tensor &div_out_mode(const at::Tensor &self, const at::Tensor &other,
                         c10::optional<std::string_view> mode, at::Tensor &out) {
    return write_out(div_mode(self, other, mode), out);
}

at::Tensor rsub_tensor(const at::Tensor &self, const at::Tensor &other,
                       const at::Scalar &alpha) {
    return at::sub(other, self, alpha);
}

at::Tensor &lerp_tensor_out(const at::Tensor &self, const at::Tensor &end,
                            const at::Tensor &weight, at::Tensor &out) {
    return write_out(at::add(self, at::mul(weight, at::sub(end, self))), out);
}

at::Tensor &addcmul_out(const at::Tensor &self, const at::Tensor &first,
                        const at::Tensor &second, const at::Scalar &value,
                        at::Tensor &out) {
    return write_out(at::add(self, at::mul(first, second), value), out);
}

at::Tensor &addcdiv_out(const at::Tensor &self, const at::Tensor &first,
                        const at::Tensor &second, const at::Scalar &value,
                        at::Tensor &out) {
    return write_out(at::add(self, at::div(first, second), value), out);
}

using Bound = std::optional<at::Tensor>;
at::Tensor clamp_to(const at::Tensor &self, const Bound &min, const Bound &max) {
    TORCH_CHECK((min && min->defined()) || (max && max->defined()),
                "torch.clamp: At least one of 'min' or 'max' must not be None");
    at::Tensor result = self;
    if (min && min->defined())
        result = at::maximum(result, *min);
    if (max && max->defined())
        result = at::minimum(result, *max);
    return result;
}
at::Tensor &clamp_tensor_out(const at::Tensor &self, const Bound &min, const Bound &max,
                             at::Tensor &out) {
    return write_out(clamp_to(self, min, max), out);
}
at::Tensor &clamp_min_tensor_out(const at::Tensor &self, const at::Tensor &min,
                                 at::Tensor &out) {
    return write_out(at::maximum(self, min), out);
}
at::Tensor &clamp_max_tensor_out(const at::Tensor &self, const at::Tensor &max,
                                 at::Tensor &out) {
    return write_out(at::minimum(self, max), out);
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("exp.out", pytorch_vulkan::half::promoting<&exp_out>);
    m.impl("log.out", pytorch_vulkan::half::promoting<&log_out>);
    m.impl("sin.out", pytorch_vulkan::half::promoting<&sin_out>);
    m.impl("cos.out", pytorch_vulkan::half::promoting<&cos_out>);
    m.impl("erf.out", pytorch_vulkan::half::promoting<&erf_out>);
    m.impl("rsqrt.out", pytorch_vulkan::half::promoting<&rsqrt_out>);
    m.impl("floor.out", pytorch_vulkan::half::promoting<&floor_out>);
    m.impl("round.out", pytorch_vulkan::half::promoting<&round_out>);
    m.impl("reciprocal.out", pytorch_vulkan::half::promoting<&reciprocal_out>);
    m.impl("pow.Tensor_Scalar_out", pytorch_vulkan::half::promoting<&pow_out>);

    m.impl("pow_.Scalar", pytorch_vulkan::half::promoting<&pow_>);

    m.impl("silu.out", pytorch_vulkan::half::promoting<&silu_out>);
    m.impl("silu_", pytorch_vulkan::half::promoting<&silu_>);
    m.impl("mish.out", pytorch_vulkan::half::promoting<&mish_out>);
    m.impl("hardswish", pytorch_vulkan::half::promoting<&hardswish>);
    m.impl("hardswish.out", pytorch_vulkan::half::promoting<&hardswish_out>);
    m.impl("hardswish_", pytorch_vulkan::half::promoting<&hardswish_>);
    m.impl("hardsigmoid.out", pytorch_vulkan::half::promoting<&hardsigmoid_out>);
    m.impl("leaky_relu.out", pytorch_vulkan::half::promoting<&leaky_relu_out>);
    m.impl("leaky_relu_", pytorch_vulkan::half::promoting<&leaky_relu_>);
    m.impl("elu.out", pytorch_vulkan::half::promoting<&elu_out>);
    m.impl("elu_", pytorch_vulkan::half::promoting<&elu_>);
    m.impl("softplus.out", pytorch_vulkan::half::promoting<&softplus_out>);
    m.impl("hardtanh", pytorch_vulkan::half::promoting<&hardtanh>);
    m.impl("hardtanh.out", pytorch_vulkan::half::promoting<&hardtanh_out>);
    m.impl("hardtanh_", pytorch_vulkan::half::promoting<&hardtanh_>);
    m.impl("log_sigmoid_forward", &log_sigmoid_forward);
    m.impl("glu.out", &glu_out);

    m.impl("clamp.out", pytorch_vulkan::half::promoting<&clamp_out>);
    m.impl("clamp_min.out", pytorch_vulkan::half::promoting<&clamp_min_out>);
    m.impl("clamp_max.out", pytorch_vulkan::half::promoting<&clamp_max_out>);
    m.impl("clamp_", pytorch_vulkan::half::promoting<&clamp_>);
    m.impl("clamp_min_", pytorch_vulkan::half::promoting<&clamp_min_>);
    m.impl("clamp_max_", pytorch_vulkan::half::promoting<&clamp_max_>);
    m.impl("cumsum.out", pytorch_vulkan::half::promoting<&cumsum_out>);
    m.impl("linalg_vector_norm.out", pytorch_vulkan::half::promoting<&linalg_vector_norm_out>);

    m.impl("silu_backward.grad_input", pytorch_vulkan::half::promoting<&silu_backward_out>);
    m.impl("threshold_backward", pytorch_vulkan::half::promoting<&::threshold_backward>);
    m.impl("threshold_backward.grad_input", pytorch_vulkan::half::promoting<&threshold_backward_out>);
    m.impl("mish_backward", pytorch_vulkan::half::promoting<&mish_backward>);
    m.impl("hardswish_backward", pytorch_vulkan::half::promoting<&hardswish_backward>);
    m.impl("hardsigmoid_backward.grad_input", pytorch_vulkan::half::promoting<&hardsigmoid_backward_out>);
    m.impl("leaky_relu_backward.grad_input", pytorch_vulkan::half::promoting<&leaky_relu_backward_out>);
    m.impl("elu_backward.grad_input", pytorch_vulkan::half::promoting<&elu_backward_out>);
    m.impl("softplus_backward.grad_input", pytorch_vulkan::half::promoting<&softplus_backward_out>);
    m.impl("hardtanh_backward", pytorch_vulkan::half::promoting<&::hardtanh_backward>);
    m.impl("hardtanh_backward.grad_input", pytorch_vulkan::half::promoting<&hardtanh_backward_out>);
    m.impl("log_sigmoid_backward", pytorch_vulkan::half::promoting<&::log_sigmoid_backward>);
    m.impl("log_sigmoid_backward.grad_input", pytorch_vulkan::half::promoting<&log_sigmoid_backward_out>);
    m.impl("glu_backward", pytorch_vulkan::half::promoting<&::glu_backward>);
    m.impl("glu_backward.grad_input", pytorch_vulkan::half::promoting<&glu_backward_out>);
    m.impl("pow.Tensor_Tensor_out", pytorch_vulkan::half::promoting<&pow_tensor_out>);
    m.impl("pow.Scalar_out", pytorch_vulkan::half::promoting<&pow_scalar_base_out>);
    m.impl("pow_.Tensor", pytorch_vulkan::half::promoting<&pow_tensor_>);
    m.impl("atan2.out", &atan2_tensor_out);
    m.impl("hypot.out", &hypot_tensor_out);
    m.impl("logaddexp.out", &logaddexp_tensor_out);
    m.impl("copysign.out", &copysign_tensor_out);
    m.impl("rsub.Tensor", pytorch_vulkan::half::promoting<&rsub_tensor>);
    m.impl("div.Tensor_mode", pytorch_vulkan::half::promoting<&div_mode>);
    m.impl("div.out_mode", pytorch_vulkan::half::promoting<&div_out_mode>);
    m.impl("lerp.Tensor_out", pytorch_vulkan::half::promoting<&lerp_tensor_out>);
    m.impl("addcmul.out", pytorch_vulkan::half::promoting<&addcmul_out>);
    m.impl("addcdiv.out", pytorch_vulkan::half::promoting<&addcdiv_out>);
    m.impl("clamp.Tensor_out", pytorch_vulkan::half::promoting<&clamp_tensor_out>);
    m.impl("clamp_min.Tensor_out", pytorch_vulkan::half::promoting<&clamp_min_tensor_out>);
    m.impl("clamp_max.Tensor_out", pytorch_vulkan::half::promoting<&clamp_max_tensor_out>);
}
