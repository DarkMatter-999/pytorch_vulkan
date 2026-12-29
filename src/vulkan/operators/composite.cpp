// Operations composed from other Vulkan operations. Where PyTorch has no
// backend-independent backward for one, it is registered at the autograd key
// too, so that the gradient comes from the parts.
#include "composite.h"
#include "half.h"
#include "integer.h"

#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorShape.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/max_pool2d_with_indices.h>
#include <ATen/ops/mean.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <ATen/ops/where.h>
#include <ATen/ops/full_like.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <tuple>
#include <vector>

namespace pytorch_vulkan::composite {

at::Tensor adaptive_avg_pool2d(const at::Tensor &input, at::IntArrayRef output_size) {
    TORCH_CHECK(output_size.size() == 2, "adaptive_avg_pool2d expects a 2-D output size");
    TORCH_CHECK(input.dim() == 3 || input.dim() == 4,
                "adaptive_avg_pool2d expects a 3-D or 4-D input");
    // The windows are rectangles, so averaging rows and then columns is exact.
    at::Tensor result = input;
    for (int axis = 0; axis < 2; ++axis) {
        const int64_t dim = input.dim() - 2 + axis;
        const int64_t length = input.size(dim), count = output_size[axis];
        TORCH_CHECK(length > 0 && count > 0,
                    "adaptive_avg_pool2d requires non-empty spatial dimensions");
        if (length == count)
            continue;
        std::vector<at::Tensor> windows;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t start = i * length / count;
            const int64_t stop = ((i + 1) * length + count - 1) / count;
            windows.push_back(at::mean(result.narrow(dim, start, stop - start),
                                       {dim}, true));
        }
        result = at::cat(windows, dim);
    }
    return result;
}

namespace {

at::Tensor roll_sections(const at::Tensor &self, at::IntArrayRef shifts, at::IntArrayRef dims) {
    if (dims.empty()) {
        TORCH_CHECK(shifts.size() == 1, "`dims` must be specified for multiple shifts");
        return roll_sections(self.reshape({-1}), shifts, {0}).view(self.sizes());
    }
    TORCH_CHECK(shifts.size() == dims.size(), "`shifts` and `dims` must have the same size");
    at::Tensor result = self;
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t dim = at::maybe_wrap_dim(dims[i], self.dim());
        const int64_t length = self.size(dim);
        const int64_t shift = length ? ((shifts[i] % length) + length) % length : 0;
        if (shift)
            result = at::cat({result.narrow(dim, length - shift, shift),
                              result.narrow(dim, 0, length - shift)}, dim);
    }
    // Always a new tensor, never the input itself.
    return result.is_same(self) ? self.clone() : result;
}

at::Tensor &linspace_out(const at::Scalar &start, const at::Scalar &end, int64_t steps,
                         at::Tensor &out) {
    TORCH_CHECK(steps >= 0, "number of steps must be non-negative");
    at::native::resize_output(out, {steps});
    if (steps == 0)
        return out;
    const double first = start.toDouble(), last = end.toDouble();
    if (steps == 1)
        return out.fill_(start);
    const double step = (last - first) / static_cast<double>(steps - 1);
    const at::Tensor index =
        at::arange(steps, out.options().dtype(at::kLong)).to(at::kFloat);
    // Counted from the nearer end, as the CPU does, so both ends are exact.
    const int64_t half = steps / 2;
    const at::Tensor values = at::cat(
        {index.narrow(0, 0, half).mul(step).add(first),
         index.narrow(0, half, steps - half).sub(static_cast<double>(steps - 1))
             .mul(step).add(last)}, 0);
    return out.copy_(values);
}

at::Tensor &logspace_out(const at::Scalar &start, const at::Scalar &end, int64_t steps,
                         double base, at::Tensor &out) {
    at::Tensor exponents = at::empty({0}, out.options().dtype(at::kFloat));
    linspace_out(start, end, steps, exponents);
    at::native::resize_output(out, {steps});
    if (steps)
        out.copy_(at::pow(base, exponents));
    return out;
}

at::Tensor var_correction(const at::Tensor &self, at::OptionalIntArrayRef dim,
                          const c10::optional<at::Scalar> &correction, bool keepdim) {
    TORCH_CHECK(self.is_floating_point(), "var and std require a floating point input");
    std::vector<int64_t> dims;
    if (dim && !dim->empty())
        dims = dim->vec();
    else
        for (int64_t i = 0; i < self.dim(); ++i)
            dims.push_back(i);
    int64_t count = 1;
    for (int64_t &d : dims) {
        d = at::maybe_wrap_dim(d, self.dim());
        count *= self.size(d);
    }
    const double freedom = std::max(
        0.0, static_cast<double>(count) - (correction ? correction->toDouble() : 1.0));
    if (self.dim() == 0)
        return (self - self).div(freedom);
    const at::Tensor centred = self - self.mean(dims, true);
    return (centred * centred).sum(dims, keepdim).div(freedom);
}

at::Tensor std_correction(const at::Tensor &self, at::OptionalIntArrayRef dim,
                          const c10::optional<at::Scalar> &correction, bool keepdim) {
    return var_correction(self, dim, correction, keepdim).sqrt();
}

std::tuple<at::Tensor, at::Tensor> var_mean_correction(
    const at::Tensor &self, at::OptionalIntArrayRef dim,
    const c10::optional<at::Scalar> &correction, bool keepdim) {
    const std::vector<int64_t> dims = dim ? dim->vec() : std::vector<int64_t>{};
    return {var_correction(self, dim, correction, keepdim),
            self.mean(dims, keepdim)};
}

std::tuple<at::Tensor, at::Tensor> std_mean_correction(
    const at::Tensor &self, at::OptionalIntArrayRef dim,
    const c10::optional<at::Scalar> &correction, bool keepdim) {
    auto [variance, mean] = var_mean_correction(self, dim, correction, keepdim);
    return {variance.sqrt(), mean};
}

// The adjoint of unfold: each window adds back into the positions it came from.
at::Tensor unfold_backward(const at::Tensor &grad_in, at::IntArrayRef input_sizes,
                           int64_t dim, int64_t size, int64_t step) {
    at::Tensor result = at::zeros(input_sizes, grad_in.options());
    if (grad_in.numel() == 0)
        return result;
    dim = at::maybe_wrap_dim(dim, static_cast<int64_t>(input_sizes.size()));
    const int64_t length = input_sizes[dim];
    // All windows at one offset at a time; they never overlap each other.
    for (int64_t offset = 0; offset < size; ++offset) {
        at::Tensor piece = grad_in.select(grad_in.dim() - 1, offset).contiguous();
        std::vector<int64_t> shape = piece.sizes().vec();
        const int64_t windows = shape.empty() ? 1 : shape[dim];
        if (step > 1) {
            std::vector<int64_t> gap = shape;
            gap.insert(gap.begin() + dim + 1, step - 1);
            auto flat = shape;
            flat[dim] = windows * step;
            piece = at::cat({piece.unsqueeze(dim + 1), at::zeros(gap, piece.options())},
                            dim + 1)
                        .reshape(flat);
            shape = flat;
        }
        const int64_t take = std::min(piece.size(dim), length - offset);
        std::vector<at::Tensor> parts;
        const auto blank = [&](int64_t count) {
            auto sizes = shape;
            sizes[dim] = count;
            return at::zeros(sizes, piece.options());
        };
        if (offset)
            parts.push_back(blank(offset));
        parts.push_back(piece.narrow(dim, 0, take));
        if (length - offset - take > 0)
            parts.push_back(blank(length - offset - take));
        result = result + (parts.size() == 1 ? parts[0] : at::cat(parts, dim));
    }
    return result;
}

enum class Pad { Reflect, Replicate };

// `padding` is (before, after) pairs, starting from the last dimension.
at::Tensor pad(const at::Tensor &self, at::IntArrayRef padding, Pad mode, size_t spatial) {
    const int64_t rank = static_cast<int64_t>(spatial);
    TORCH_CHECK(padding.size() == 2 * spatial, "padding size is expected to be ", 2 * spatial);
    TORCH_CHECK(self.dim() == rank + 1 || self.dim() == rank + 2,
                "Expected a ", rank + 1, "D or ", rank + 2, "D input, but got ", self.dim(), "D");
    at::Tensor result = self;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t dim = self.dim() - 1 - i;
        const int64_t length = self.size(dim);
        const int64_t before = padding[2 * i], after = padding[2 * i + 1];
        const int64_t left = std::max<int64_t>(before, 0), right = std::max<int64_t>(after, 0);
        TORCH_CHECK(length + before + after > 0, "padded output size must be positive");
        TORCH_CHECK(mode != Pad::Reflect || (left < length && right < length),
                    "Padding size should be less than the corresponding input dimension");
        TORCH_CHECK(length > 0 || (left == 0 && right == 0), "cannot pad an empty dimension");
        const auto edge = [&](int64_t size, bool start) {
            if (mode == Pad::Reflect)
                return result.narrow(dim, start ? 1 : length - 1 - size, size).flip({dim});
            auto sizes = result.sizes().vec();
            sizes[dim] = size;
            return result.narrow(dim, start ? 0 : length - 1, 1).expand(sizes).contiguous();
        };
        std::vector<at::Tensor> parts;
        if (left)
            parts.push_back(edge(left, true));
        parts.push_back(result);
        if (right)
            parts.push_back(edge(right, false));
        if (parts.size() > 1)
            result = at::cat(parts, dim);
        // Negative padding crops.
        const int64_t crop_left = std::max<int64_t>(-before, 0);
        const int64_t crop_right = std::max<int64_t>(-after, 0);
        if (crop_left || crop_right)
            result = result.narrow(dim, crop_left,
                                   result.size(dim) - crop_left - crop_right);
    }
    return result.is_same(self) ? self.clone() : result.contiguous();
}

#define VK_PAD(name, mode, rank)                                                       \
    at::Tensor name(const at::Tensor &self, at::IntArrayRef padding) {                 \
        return pad(self, padding, Pad::mode, rank);                                    \
    }
VK_PAD(reflection_pad1d, Reflect, 1)
VK_PAD(reflection_pad2d, Reflect, 2)
VK_PAD(reflection_pad3d, Reflect, 3)
VK_PAD(replication_pad1d, Replicate, 1)
VK_PAD(replication_pad2d, Replicate, 2)
VK_PAD(replication_pad3d, Replicate, 3)
#undef VK_PAD

// ---- losses -----------------------------------------------------------------

// at::Reduction: 0 none, 1 mean, 2 sum.
at::Tensor reduce_loss(const at::Tensor &loss, int64_t reduction) {
    TORCH_CHECK(reduction >= 0 && reduction <= 2, "invalid reduction");
    if (reduction == 0)
        return loss;
    return reduction == 1 ? loss.mean() : loss.sum();
}

// A backward's gradient of the unreduced loss, from that of the reduced one.
at::Tensor loss_gradient(const at::Tensor &derivative, const at::Tensor &grad_output,
                         int64_t reduction) {
    const at::Tensor grad = derivative * grad_output;
    return reduction == 1 ? grad.div(static_cast<double>(derivative.numel())) : grad;
}

at::Tensor &assign(at::Tensor &out, const at::Tensor &result) {
    at::native::resize_output(out, result.sizes());
    return out.copy_(result);
}

// Quadratic for |x - t| below `bend`, then linear with slope `bend` / `scale`.
at::Tensor bent_loss(const at::Tensor &self, const at::Tensor &target, double bend,
                     double scale) {
    const at::Tensor distance = (self - target).abs();
    if (bend == 0)
        return distance;
    return at::where(distance.lt(bend), distance * distance * (0.5 / scale),
                     (distance - 0.5 * bend) * (bend / scale));
}

at::Tensor bent_gradient(const at::Tensor &self, const at::Tensor &target, double bend,
                         double scale) {
    const at::Tensor difference = self - target;
    if (bend == 0) {
        const at::Tensor zero = at::zeros_like(difference);
        return at::where(difference.gt(0), zero + 1,
                         at::where(difference.lt(0), zero - 1, zero));
    }
    return difference.clamp(-bend, bend) / scale;
}

at::Tensor vk_smooth_l1_loss(const at::Tensor &self, const at::Tensor &target,
                          int64_t reduction, double beta) {
    TORCH_CHECK(beta >= 0, "smooth_l1_loss does not support negative values for beta.");
    return reduce_loss(bent_loss(self, target, beta, beta), reduction);
}
at::Tensor &vk_smooth_l1_loss_out(const at::Tensor &self, const at::Tensor &target,
                               int64_t reduction, double beta, at::Tensor &out) {
    return assign(out, vk_smooth_l1_loss(self, target, reduction, beta));
}
at::Tensor vk_smooth_l1_loss_backward(const at::Tensor &grad_output, const at::Tensor &self,
                                   const at::Tensor &target, int64_t reduction, double beta) {
    return loss_gradient(bent_gradient(self, target, beta, beta), grad_output, reduction);
}
at::Tensor &vk_smooth_l1_loss_backward_out(const at::Tensor &grad_output, const at::Tensor &self,
                                        const at::Tensor &target, int64_t reduction,
                                        double beta, at::Tensor &out) {
    return assign(out, vk_smooth_l1_loss_backward(grad_output, self, target, reduction, beta));
}

at::Tensor vk_huber_loss(const at::Tensor &self, const at::Tensor &target, int64_t reduction,
                      double delta) {
    TORCH_CHECK(delta > 0, "huber_loss does not support non-positive values for delta.");
    return reduce_loss(bent_loss(self, target, delta, 1.0), reduction);
}
at::Tensor &vk_huber_loss_out(const at::Tensor &self, const at::Tensor &target,
                           int64_t reduction, double delta, at::Tensor &out) {
    return assign(out, vk_huber_loss(self, target, reduction, delta));
}
at::Tensor vk_huber_loss_backward(const at::Tensor &grad_output, const at::Tensor &self,
                               const at::Tensor &target, int64_t reduction, double delta) {
    return loss_gradient(bent_gradient(self, target, delta, 1.0), grad_output, reduction);
}
at::Tensor &vk_huber_loss_backward_out(const at::Tensor &grad_output, const at::Tensor &self,
                                    const at::Tensor &target, int64_t reduction,
                                    double delta, at::Tensor &out) {
    return assign(out, vk_huber_loss_backward(grad_output, self, target, reduction, delta));
}

using Weight = c10::optional<at::Tensor>;

// The logarithms are clamped at -100, as on the CPU. Unlike the CPU, inputs
// outside [0, 1] are not rejected: that would read the tensor back every call.
at::Tensor vk_binary_cross_entropy(const at::Tensor &self, const at::Tensor &target,
                                const Weight &weight, int64_t reduction) {
    TORCH_CHECK(self.sizes().equals(target.sizes()),
                "Using a target size that is different to the input size is not supported");
    at::Tensor loss = -(target * self.log().clamp_min(-100) +
                        (1 - target) * (1 - self).log().clamp_min(-100));
    if (weight && weight->defined())
        loss = loss * *weight;
    return reduce_loss(loss, reduction);
}
at::Tensor &vk_binary_cross_entropy_out(const at::Tensor &self, const at::Tensor &target,
                                     const Weight &weight, int64_t reduction,
                                     at::Tensor &out) {
    return assign(out, vk_binary_cross_entropy(self, target, weight, reduction));
}
at::Tensor vk_binary_cross_entropy_backward(const at::Tensor &grad_output,
                                         const at::Tensor &self, const at::Tensor &target,
                                         const Weight &weight, int64_t reduction) {
    at::Tensor derivative = (self - target) / ((1 - self) * self).clamp_min(1e-12);
    if (weight && weight->defined())
        derivative = derivative * *weight;
    return loss_gradient(derivative, grad_output, reduction);
}
at::Tensor &vk_binary_cross_entropy_backward_out(const at::Tensor &grad_output,
                                              const at::Tensor &self,
                                              const at::Tensor &target, const Weight &weight,
                                              int64_t reduction, at::Tensor &out) {
    return assign(out, vk_binary_cross_entropy_backward(grad_output, self, target, weight,
                                                     reduction));
}

// ---- xlogy and PReLU --------------------------------------------------------

at::Tensor vk_xlogy(const at::Tensor &self, const at::Tensor &other) {
    // A Python number arrives as a CPU scalar tensor.
    const at::Tensor x =
        self.device().is_cpu() ? at::full_like(other, self.item()) : self;
    const at::Tensor y =
        other.device().is_cpu() ? at::full_like(self, other.item()) : other;
    const at::Tensor product = x * y.log();
    // x == 0 gives 0 unless y is NaN.
    return at::where(x.eq(0).logical_and(y.eq(y)), at::zeros_like(product), product);
}
at::Tensor &vk_xlogy_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    return assign(out, vk_xlogy(self, other));
}
at::Tensor &vk_xlogy_scalar_other_out(const at::Tensor &self, const at::Scalar &other,
                                   at::Tensor &out) {
    return assign(out, vk_xlogy(self, at::full_like(self, other)));
}
at::Tensor &vk_xlogy_scalar_self_out(const at::Scalar &self, const at::Tensor &other,
                                  at::Tensor &out) {
    return assign(out, vk_xlogy(at::full_like(other, self), other));
}

// The weight arrives shaped to broadcast against the input.
at::Tensor vk_prelu_kernel(const at::Tensor &self, const at::Tensor &weight) {
    return at::where(self.gt(0), self, weight * self);
}
std::tuple<at::Tensor, at::Tensor> vk_prelu_kernel_backward(const at::Tensor &grad_output,
                                                         const at::Tensor &self,
                                                         const at::Tensor &weight) {
    const at::Tensor positive = self.gt(0);
    const at::Tensor scaled = grad_output * weight;
    const at::Tensor along_weight = self * grad_output;
    return {at::where(positive, grad_output, scaled.expand_as(grad_output)),
            at::where(positive, at::zeros_like(along_weight), along_weight)};
}

// ---- group norm -------------------------------------------------------------

// The forward is PyTorch's own composite; only the backward is backend specific.
std::tuple<at::Tensor, at::Tensor, at::Tensor> vk_group_norm_backward(
    const at::Tensor &grad_out, const at::Tensor &input, const at::Tensor &mean,
    const at::Tensor &rstd, const c10::optional<at::Tensor> &weight, c10::SymInt n,
    c10::SymInt c, c10::SymInt hxw, int64_t groups, std::array<bool, 3> mask) {
    const int64_t batch = n.expect_int(), channels = c.expect_int();
    const int64_t spatial = hxw.expect_int();
    const std::vector<int64_t> by_group{batch, groups, channels / groups * spatial};
    const std::vector<int64_t> by_channel{batch, channels, spatial};
    const at::Tensor r = rstd.reshape({batch, groups, 1});
    const at::Tensor normalized =
        (input.reshape(by_group) - mean.reshape({batch, groups, 1})) * r;
    const at::Tensor dy = grad_out.reshape(by_channel);
    at::Tensor dx, dw, db;
    if (mask[0]) {
        at::Tensor scaled = dy;
        if (weight && weight->defined())
            scaled = dy * weight->reshape({1, channels, 1});
        const at::Tensor grouped = scaled.reshape(by_group);
        dx = (r * (grouped - grouped.mean({2}, true) -
                   normalized * (grouped * normalized).mean({2}, true)))
                 .reshape(input.sizes());
    }
    if (mask[1])
        dw = (dy * normalized.reshape(by_channel)).sum(std::vector<int64_t>{0, 2});
    if (mask[2])
        db = dy.sum(std::vector<int64_t>{0, 2});
    return {dx, dw, db};
}

// ---- logarithms, rounding and other elementwise --------------------------

// log(1 + x) and exp(x) - 1 lose every digit of a small x, so near zero both use
// a series: log1p(x) = 2 atanh(x / (2 + x)).
at::Tensor &log1p_out(const at::Tensor &self, at::Tensor &out) {
    const at::Tensor s = self / (self + 2);
    const at::Tensor z = s * s;
    at::Tensor series = z * (2.0 / 11) + 2.0 / 9;
    for (const double divisor : {7.0, 5.0, 3.0, 1.0})
        series = series * z + 2.0 / divisor;
    return assign(out, at::where(self.abs() < 0.5, s * series, (self + 1).log()));
}

at::Tensor &expm1_out(const at::Tensor &self, at::Tensor &out) {
    // x (1 + x/2 (1 + x/3 (1 + ...)))
    at::Tensor series = self / 9 + 1;
    for (int divisor = 8; divisor > 1; --divisor)
        series = series * self / divisor + 1;
    return assign(out, at::where(self.abs() < 0.5, self * series, self.exp() - 1));
}

at::Tensor &log2_out(const at::Tensor &self, at::Tensor &out) {
    return assign(out, self.log() * (1.0 / std::log(2.0)));
}

at::Tensor &log10_out(const at::Tensor &self, at::Tensor &out) {
    return assign(out, self.log() * (1.0 / std::log(10.0)));
}

at::Tensor truncated(const at::Tensor &self) {
    return at::where(self < 0, self.ceil(), self.floor());
}

at::Tensor &trunc_out(const at::Tensor &self, at::Tensor &out) {
    return assign(out, truncated(self));
}

at::Tensor &frac_out(const at::Tensor &self, at::Tensor &out) {
    return assign(out, self - truncated(self));
}

at::Tensor &nan_to_num_out(const at::Tensor &self, c10::optional<double> nan,
                           c10::optional<double> posinf, c10::optional<double> neginf,
                           at::Tensor &out) {
    const double limit = std::numeric_limits<float>::max();
    const double infinity = std::numeric_limits<double>::infinity();
    at::Tensor result = at::where(self.isnan(), at::full_like(self, nan.value_or(0.0)), self);
    result = at::where(self == infinity, at::full_like(self, posinf.value_or(limit)), result);
    result = at::where(self == -infinity, at::full_like(self, neginf.value_or(-limit)), result);
    return assign(out, result);
}

at::Tensor &logit_out(const at::Tensor &self, c10::optional<double> eps, at::Tensor &out) {
    const at::Tensor x = eps ? self.clamp(*eps, 1 - *eps) : self;
    return assign(out, (x / (1 - x)).log());
}

at::Tensor logit(const at::Tensor &self, c10::optional<double> eps) {
    at::Tensor out = at::empty_like(self);
    logit_out(self, eps, out);
    return out;
}

at::Tensor &logit_backward_out(const at::Tensor &grad_output, const at::Tensor &self,
                               c10::optional<double> eps, at::Tensor &out) {
    at::Tensor gradient = grad_output / (self * (1 - self));
    if (eps) {
        const at::Tensor zero = at::zeros_like(gradient);
        gradient = at::where(self < *eps, zero, gradient);
        gradient = at::where(self > 1 - *eps, zero, gradient);
    }
    return assign(out, gradient);
}

at::Tensor logit_backward(const at::Tensor &grad_output, const at::Tensor &self,
                          c10::optional<double> eps) {
    at::Tensor out = at::empty_like(self);
    logit_backward_out(grad_output, self, eps, out);
    return out;
}

// Stock PyTorch builds this with index_fill_, which has no Vulkan kernel.
at::Tensor trace_backward(const at::Tensor &grad, c10::SymIntArrayRef sizes) {
    at::Tensor result = at::zeros_symint(sizes, grad.options());
    result.diagonal().add_(grad);
    return result;
}

at::Tensor trace(const at::Tensor &self) {
    TORCH_CHECK(self.dim() == 2, "trace: expected a matrix, but got tensor with dim ",
                self.dim());
    return self.diagonal().sum();
}

// ---- argmin, randperm and adaptive max pooling ------------------------------

at::Tensor &argmin_out(const at::Tensor &self, c10::optional<int64_t> dim, bool keepdim,
                       at::Tensor &out) {
    return pytorch_vulkan::integer::write_out(
        pytorch_vulkan::integer::arg_extreme(self, dim, keepdim, false), out);
}

// The order that sorts random keys. As for the other random operators, the
// values differ from the CPU's for the same seed.
at::Tensor &randperm_out(c10::SymInt n, c10::optional<at::Generator> generator,
                         at::Tensor &out) {
    TORCH_CHECK(!generator, "Vulkan random operations support only the default generator; "
                            "seed it with torch.manual_seed");
    const int64_t count = n.expect_int();
    TORCH_CHECK(count >= 0, "n must be non-negative, got ", count);
    at::native::resize_output(out, {count});
    if (count) {
        at::Tensor keys = at::empty({count}, out.options().dtype(at::kFloat));
        keys.uniform_();
        out.copy_(keys.argsort(/*stable=*/true, /*dim=*/0, /*descending=*/false));
    }
    return out;
}

std::tuple<at::Tensor &, at::Tensor &> adaptive_max_pool2d_out(
    const at::Tensor &self, at::IntArrayRef output_size, at::Tensor &out,
    at::Tensor &indices) {
    TORCH_CHECK(output_size.size() == 2, "adaptive_max_pool2d expects a 2-D output size");
    TORCH_CHECK(self.dim() == 3 || self.dim() == 4,
                "adaptive_max_pool2d expects a 3-D or 4-D input");
    const int64_t height = self.size(-2), width = self.size(-1);
    TORCH_CHECK(height > 0 && width > 0 && output_size[0] > 0 && output_size[1] > 0,
                "adaptive_max_pool2d requires non-empty spatial dimensions");
    // One whole-window max pool per output cell, which keeps ATen's tie and NaN rule.
    std::vector<at::Tensor> value_rows, index_rows;
    for (int64_t i = 0; i < output_size[0]; ++i) {
        const int64_t top = i * height / output_size[0];
        const int64_t bottom = ((i + 1) * height + output_size[0] - 1) / output_size[0];
        std::vector<at::Tensor> values, positions;
        for (int64_t j = 0; j < output_size[1]; ++j) {
            const int64_t left = j * width / output_size[1];
            const int64_t right = ((j + 1) * width + output_size[1] - 1) / output_size[1];
            const auto [value, local] = at::max_pool2d_with_indices(
                self.narrow(-2, top, bottom - top).narrow(-1, left, right - left),
                {bottom - top, right - left});
            values.push_back(value);
            // From a position in the window to one in the whole plane.
            const at::Tensor row = local.div(right - left, "floor");
            positions.push_back((row + top) * width + (local - row * (right - left) + left));
        }
        value_rows.push_back(at::cat(values, -1));
        index_rows.push_back(at::cat(positions, -1));
    }
    assign(out, at::cat(value_rows, -2));
    assign(indices, at::cat(index_rows, -2));
    return {out, indices};
}

at::Tensor &adaptive_max_pool2d_backward_out(const at::Tensor &grad_output,
                                             const at::Tensor &self,
                                             const at::Tensor &indices, at::Tensor &out) {
    const at::Tensor zero = at::zeros(self.sizes(), self.options()).flatten(-2);
    return assign(out, zero.scatter_add(-1, indices.flatten(-2), grad_output.flatten(-2))
                           .reshape(self.sizes()));
}

}  // namespace
}  // namespace pytorch_vulkan::composite

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    using namespace pytorch_vulkan::composite;
    using pytorch_vulkan::half::promoting;
    m.impl("log1p.out", promoting<&log1p_out>);
    m.impl("expm1.out", promoting<&expm1_out>);
    m.impl("log2.out", promoting<&log2_out>);
    m.impl("log10.out", promoting<&log10_out>);
    m.impl("trunc.out", promoting<&trunc_out>);
    m.impl("frac.out", promoting<&frac_out>);
    m.impl("nan_to_num.out", promoting<&nan_to_num_out>);
    m.impl("logit.out", promoting<&logit_out>);
    m.impl("logit_backward.grad_input", promoting<&logit_backward_out>);
    m.impl("logit", promoting<&logit>);
    m.impl("logit_backward", promoting<&logit_backward>);
    m.impl("trace", promoting<&trace>);
    m.impl("trace_backward", promoting<&trace_backward>);
    m.impl("argmin.out", promoting<&argmin_out>);
    m.impl("randperm.generator_out", &randperm_out);
    m.impl("adaptive_max_pool2d.out", &adaptive_max_pool2d_out);
    m.impl("adaptive_max_pool2d_backward.grad_input",
           promoting<&adaptive_max_pool2d_backward_out>);
    // A view: the stock implementation only rearranges sizes and strides.
    m.impl("smooth_l1_loss", &vk_smooth_l1_loss);
    m.impl("smooth_l1_loss.out", &vk_smooth_l1_loss_out);
    m.impl("smooth_l1_loss_backward", &vk_smooth_l1_loss_backward);
    m.impl("smooth_l1_loss_backward.grad_input", &vk_smooth_l1_loss_backward_out);
    m.impl("huber_loss", &vk_huber_loss);
    m.impl("huber_loss.out", &vk_huber_loss_out);
    m.impl("huber_loss_backward", &vk_huber_loss_backward);
    m.impl("huber_loss_backward.out", &vk_huber_loss_backward_out);
    m.impl("binary_cross_entropy", &vk_binary_cross_entropy);
    m.impl("binary_cross_entropy.out", &vk_binary_cross_entropy_out);
    m.impl("binary_cross_entropy_backward", &vk_binary_cross_entropy_backward);
    m.impl("binary_cross_entropy_backward.grad_input", &vk_binary_cross_entropy_backward_out);
    m.impl("xlogy.OutTensor", &vk_xlogy_out);
    m.impl("xlogy.OutScalar_Other", &vk_xlogy_scalar_other_out);
    m.impl("xlogy.OutScalar_Self", &vk_xlogy_scalar_self_out);
    m.impl("_prelu_kernel", &vk_prelu_kernel);
    m.impl("_prelu_kernel_backward", &vk_prelu_kernel_backward);
    m.impl("native_group_norm_backward", &vk_group_norm_backward);
    m.impl("unfold", TORCH_FN(at::native::unfold));
    m.impl("unfold_backward", &unfold_backward);
    m.impl("var_mean.correction", &var_mean_correction);
    m.impl("std_mean.correction", &std_mean_correction);
    m.impl("roll", &roll_sections);
    m.impl("linspace.out", &linspace_out);
    m.impl("logspace.out", &logspace_out);
    m.impl("var.correction", &var_correction);
    m.impl("std.correction", &std_correction);
    m.impl("reflection_pad1d", &reflection_pad1d);
    m.impl("reflection_pad2d", &reflection_pad2d);
    m.impl("reflection_pad3d", &reflection_pad3d);
    m.impl("replication_pad1d", &replication_pad1d);
    m.impl("replication_pad2d", &replication_pad2d);
    m.impl("replication_pad3d", &replication_pad3d);
}

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
    using namespace pytorch_vulkan::composite;
    m.impl("reflection_pad1d", &reflection_pad1d);
    m.impl("reflection_pad2d", &reflection_pad2d);
    m.impl("reflection_pad3d", &reflection_pad3d);
    m.impl("replication_pad1d", &replication_pad1d);
    m.impl("replication_pad2d", &replication_pad2d);
    m.impl("replication_pad3d", &replication_pad3d);
}
