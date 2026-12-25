// Operations composed from other Vulkan operations. Where PyTorch has no
// backend-independent backward for one, it is registered at the autograd key
// too, so that the gradient comes from the parts.
#include "composite.h"

#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorShape.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/mean.h>
#include <ATen/ops/zeros.h>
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

}  // namespace
}  // namespace pytorch_vulkan::composite

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    using namespace pytorch_vulkan::composite;
    // A view: the stock implementation only rearranges sizes and strides.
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
