#include "integer.h"
#include "half.h"

#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"

#include <ATen/ExpandUtils.h>
#include <ATen/TensorUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <c10/core/ScalarType.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <ATen/ops/nonzero.h>
#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace pytorch_vulkan::integer {
namespace {

bool on_cpu_scalar(const at::Tensor &tensor) {
    return tensor.device().is_cpu() && tensor.dim() == 0;
}

uint32_t type_code(at::ScalarType type) {
    switch (type) {
    case at::kFloat: return 0;
    case at::kInt: return 1;
    case at::kLong: return 2;
    case at::kBool: return 3;
    case at::kHalf: return 4; // Convert only
    default:
        TORCH_CHECK(false, "Vulkan integer operations do not support ", type);
    }
}

struct Operand {
    Operand() = default;
    Operand(const at::Tensor &value) : tensor(value) {}
    static Operand number(int64_t value) {
        Operand operand;
        operand.scalar = value;
        return operand;
    }
    std::optional<at::Tensor> tensor;
    std::optional<int64_t> scalar;
};

// One dispatch. Tensor operands must be contiguous; `output` must not alias them.
void dispatch(Op op, const Operand &a, const Operand &b, const std::optional<at::Tensor> &c,
              at::Tensor &output, int64_t count, int64_t invocations, uint32_t flags = 0,
              int64_t length = 0, int64_t inner = 0, int64_t width = 0) {
    TORCH_CHECK(count >= 0 && count <= std::numeric_limits<uint32_t>::max(),
                "Vulkan integer element count exceeds the supported range");
    if (count == 0 || invocations == 0)
        return;
    for (const at::Tensor *tensor : {a.tensor ? &*a.tensor : nullptr, b.tensor ? &*b.tensor : nullptr,
                                     c ? &*c : nullptr, static_cast<const at::Tensor *>(&output)})
        TORCH_CHECK(op == Op::Convert || !tensor || tensor->scalar_type() != at::kHalf,
                    "Vulkan indexing and integer kernels do not support float16 yet");
    // Unused bindings repeat some live tensor; the shader never reads them.
    const at::Tensor filler = a.tensor   ? *a.tensor
                              : b.tensor ? *b.tensor
                              : c        ? *c
                                         : at::empty({1}, output.options().dtype(at::kFloat));
    const at::Tensor values[] = {a.tensor ? *a.tensor : filler, b.tensor ? *b.tensor : filler,
                                 c ? *c : filler};
    IntegerParams params{};
    params.count = static_cast<uint32_t>(count);
    params.operation = static_cast<uint32_t>(op);
    params.a_type = a.tensor ? type_code(a.tensor->scalar_type()) : 2U;
    params.b_type = b.tensor ? type_code(b.tensor->scalar_type()) : 2U;
    params.out_type = type_code(output.scalar_type());
    params.flags = flags | (a.scalar ? 1U : 0U) | (b.scalar ? 2U : 0U);
    params.a_offset = static_cast<uint32_t>(values[0].storage_offset());
    params.b_offset = static_cast<uint32_t>(values[1].storage_offset());
    params.c_offset = static_cast<uint32_t>(values[2].storage_offset());
    params.line_length = static_cast<uint32_t>(length);
    params.inner = static_cast<uint32_t>(inner);
    const auto words = [](int64_t value, uint32_t &low, uint32_t &high) {
        low = static_cast<uint32_t>(static_cast<uint64_t>(value));
        high = static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32);
    };
    words(a.scalar.value_or(0), params.a_low, params.a_high);
    words(b.scalar.value_or(0), params.b_low, params.b_high);
    if (width != 0)
        params.a_low = static_cast<uint32_t>(width); // merge passes have no scalar

    std::vector<VulkanTensorLayout> layouts;
    const VulkanBuffer *buffers[3];
    for (int i = 0; i < 3; ++i) {
        TORCH_CHECK(values[i].is_contiguous(), "Vulkan integer operand must be contiguous");
        layouts.push_back(inspect_vulkan_tensor_layout(values[i], "integer operand", true));
        buffers[i] = &allocation_buffer(values[i].storage().data_ptr());
    }
    const VulkanTensorLayout *pointers[] = {&layouts[0], &layouts[1], &layouts[2]};
    const auto &data = output.storage().data_ptr();
    allocation_platform(data).compute().integer(
        buffers, pointers, allocation_buffer(data),
        inspect_vulkan_tensor_layout(output, "integer output", true), params,
        static_cast<uint32_t>(invocations));
}

template <typename Body> at::Tensor in_operation(const at::Tensor &tensor, Body &&body) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.device().index() == 0,
                "Vulkan integer operation requires a tensor on vk:0");
    return with_vulkan_operation(allocation_runtime(tensor.storage().data_ptr()),
                                 std::forward<Body>(body));
}

at::Tensor allocate(at::IntArrayRef shape, const at::Tensor &like, at::ScalarType type) {
    return at::empty(shape, like.options().dtype(type));
}

// The dtype PyTorch computes in; a CPU scalar tensor stands for a Python number.
at::ScalarType promoted(const at::Tensor &self, const at::Tensor &other) {
    const bool first = on_cpu_scalar(self), second = on_cpu_scalar(other);
    if (first == second)
        return c10::promoteTypes(self.scalar_type(), other.scalar_type());
    const auto &number = first ? self : other;
    const auto &tensor = first ? other : self;
    if (number.is_floating_point())
        return tensor.is_floating_point() ? tensor.scalar_type() : at::kFloat;
    if (number.scalar_type() != at::kBool && tensor.scalar_type() == at::kBool)
        return at::kLong;
    return tensor.scalar_type();
}

// Broadcasts both operands and runs an element-wise operation.
at::Tensor elementwise(Op op, const at::Tensor &self, const at::Tensor &other,
                       at::ScalarType result, const std::optional<at::Tensor> &condition = {}) {
    std::vector<int64_t> shape;
    const at::Tensor *first = nullptr;
    for (const at::Tensor *operand :
         {condition ? &*condition : nullptr, &self, &other}) {
        if (!operand || on_cpu_scalar(*operand))
            continue;
        shape = at::infer_size(shape, operand->sizes());
        if (!first)
            first = operand;
    }
    TORCH_CHECK(first, "Vulkan integer operation requires a tensor operand");
    return in_operation(*first, [&]() -> at::Tensor {
        at::Tensor output = allocate(shape, *first, result);
        const auto operand = [&](const at::Tensor &value) {
            return on_cpu_scalar(value) ? Operand::number(value.item<int64_t>())
                                        : Operand(value.expand(shape).contiguous());
        };
        std::optional<at::Tensor> mask;
        if (condition)
            mask = condition->expand(shape).contiguous();
        if (output.numel() != 0)
            dispatch(op, operand(self), operand(other), mask, output, output.numel(),
                     output.numel());
        return output;
    });
}

at::Tensor to_float(const at::Tensor &value) {
    return on_cpu_scalar(value) || value.scalar_type() == at::kFloat
               ? value
               : convert(value, at::kFloat);
}

bool comparison(Op op) { return op >= Op::Eq && op <= Op::Le; }

at::Tensor float_fallback(Op op, const at::Tensor &self, const at::Tensor &other) {
    const at::Tensor a = to_float(self), b = to_float(other);
    switch (op) {
    case Op::Add: return at::add(a, b);
    case Op::Sub: return at::sub(a, b);
    case Op::Mul: return at::mul(a, b);
    case Op::Eq: return at::eq(a, b);
    case Op::Ne: return at::ne(a, b);
    case Op::Gt: return at::gt(a, b);
    case Op::Ge: return at::ge(a, b);
    case Op::Lt: return at::lt(a, b);
    case Op::Le: return at::le(a, b);
    case Op::Max: return at::maximum(a, b);
    case Op::Min: return at::minimum(a, b);
    case Op::FloorDiv:
        return pytorch_vulkan::float_binary(pytorch_vulkan::FloatBinary::FloorDivide, a, b);
    case Op::Remainder:
        return pytorch_vulkan::float_binary(pytorch_vulkan::FloatBinary::Remainder, a, b);
    case Op::Fmod:
        return pytorch_vulkan::float_binary(pytorch_vulkan::FloatBinary::Fmod, a, b);
    default:
        TORCH_CHECK(false, "Vulkan does not support this operation on float32 operands");
    }
}

// (outer, length, inner) view of a shape around one dimension.
struct Lines {
    int64_t outer = 1, length = 1, inner = 1;
};
Lines lines(const at::Tensor &self, int64_t dim) {
    Lines result;
    for (int64_t i = 0; i < self.dim(); ++i)
        (i < dim ? result.outer : i == dim ? result.length : result.inner) *= self.size(i);
    return result;
}

std::vector<int64_t> without(at::IntArrayRef sizes, int64_t dim, bool keepdim) {
    std::vector<int64_t> shape = sizes.vec();
    if (shape.empty())
        return shape;
    if (keepdim)
        shape[dim] = 1;
    else
        shape.erase(shape.begin() + dim);
    return shape;
}

// sum / argmax / argmin over one dimension.
at::Tensor reduce_line(Op op, const at::Tensor &self, int64_t dim, bool keepdim) {
    return in_operation(self, [&]() -> at::Tensor {
        const at::Tensor source = self.contiguous();
        const Lines shape = lines(source, dim);
        TORCH_CHECK(op == Op::SumLine || shape.length > 0,
                    "Vulkan reduction over an empty dimension has no identity");
        at::Tensor output = allocate(without(self.sizes(), dim, keepdim), self, at::kLong);
        const int64_t count = shape.outer * shape.inner;
        if (count != 0 && shape.length == 0)
            return full(output, 0);
        dispatch(op, source, {}, {}, output, count, count, 0, shape.length, shape.inner);
        return output;
    });
}

// The positions that stably sort each line, one merge pass per dispatch.
at::Tensor sort_positions(const at::Tensor &self, int64_t dim, uint32_t flags) {
    return in_operation(self, [&]() -> at::Tensor {
        const at::Tensor source = self.contiguous();
        const Lines shape = lines(source, dim);
        at::Tensor output = allocate(self.sizes(), self, at::kLong);
        at::Tensor scratch = allocate(self.sizes(), self, at::kLong);
        const int64_t count = source.numel();
        std::optional<at::Tensor> runs; // the first pass merges single elements
        for (int64_t width = 1;; width *= 2) {
            dispatch(Op::Sort, source, runs ? Operand(*runs) : Operand(), {}, output, count,
                     count, flags, shape.length, shape.inner, width);
            if (width * 2 >= shape.length)
                return output;
            runs = output;
            std::swap(output, scratch);
        }
    });
}

// Whole-line operations that write every element: cumsum.
at::Tensor whole_lines(Op op, const at::Tensor &self, int64_t dim, uint32_t flags) {
    return in_operation(self, [&]() -> at::Tensor {
        const at::Tensor source = self.contiguous();
        const Lines shape = lines(source, dim);
        at::Tensor output = allocate(self.sizes(), self, at::kLong);
        dispatch(op, source, {}, {}, output, source.numel(), source.numel(), flags,
                 shape.length, shape.inner);
        return output;
    });
}

// out[i] = source[positions[i]], where positions index source's flat elements.
at::Tensor take_flat(const at::Tensor &source, const at::Tensor &positions) {
    at::Tensor output = allocate(positions.sizes(), source, source.scalar_type());
    if (output.numel() != 0) {
        const at::Tensor flat = source.contiguous(), index = positions.contiguous();
        dispatch(Op::Take, flat, {}, index, output, output.numel(), output.numel());
    }
    return output;
}

// Writes (or adds) values into a dense destination at flat positions, in order.
void put(at::Tensor &destination, const at::Tensor &positions, const at::Tensor &values,
         bool accumulate) {
    if (positions.numel() == 0)
        return;
    const at::Tensor index = positions.contiguous(), source = values.contiguous().clone();
    dispatch(accumulate ? Op::PutAdd : Op::Put, {}, source, index, destination,
             index.numel(), 1);
}

// Reads the device back to reject out-of-range indices, as the CPU kernels do.
at::Tensor checked_index(const at::Tensor &index, int64_t size, bool allow_negative) {
    TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
                "Vulkan index tensor must be int32 or int64");
    const at::Tensor values =
        index.scalar_type() == at::kLong ? index : convert(index, at::kLong);
    if (values.numel() == 0)
        return values;
    const at::Tensor low = elementwise(Op::Lt, values,
                                       at::scalar_tensor(allow_negative ? -size : 0,
                                                         at::TensorOptions(at::kLong)),
                                       at::kBool);
    const at::Tensor high = elementwise(Op::Ge, values,
                                        at::scalar_tensor(size, at::TensorOptions(at::kLong)),
                                        at::kBool);
    const at::Tensor bad = elementwise(Op::Add, low, high, at::kLong);
    TORCH_CHECK_INDEX(integer::sum(bad, c10::nullopt, false).item<int64_t>() == 0,
                      "index out of range for dimension of size ", size);
    if (!allow_negative)
        return values;
    return elementwise(Op::Remainder, values,
                       at::scalar_tensor(size, at::TensorOptions(at::kLong)), at::kLong);
}

std::vector<int64_t> dense_strides(at::IntArrayRef sizes) {
    std::vector<int64_t> strides(sizes.size(), 1);
    for (int64_t i = static_cast<int64_t>(sizes.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * sizes[i + 1];
    return strides;
}

at::Tensor number(int64_t value) {
    return at::scalar_tensor(value, at::TensorOptions(at::kLong));
}

// Adds coordinate[axis] * stride to positions, for a coordinate running 0..size-1.
at::Tensor add_axis(const at::Tensor &positions, int64_t axis, int64_t stride) {
    const int64_t size = positions.size(axis);
    std::vector<int64_t> shape(positions.dim(), 1);
    shape[axis] = size;
    at::Tensor coordinate =
        at::arange(size, positions.options().dtype(at::kLong)).view(shape);
    coordinate = elementwise(Op::Mul, coordinate, number(stride), at::kLong);
    return elementwise(Op::Add, positions, coordinate, at::kLong);
}

// Flat positions in `self` that gather/scatter address through `index` along dim.
at::Tensor along_dim(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                     bool validate) {
    const at::Tensor values = validate ? checked_index(index, self.size(dim), false) : index;
    const auto strides = dense_strides(self.sizes());
    at::Tensor positions = elementwise(Op::Mul, values, number(strides[dim]), at::kLong);
    for (int64_t axis = 0; axis < self.dim(); ++axis)
        if (axis != dim)
            positions = add_axis(positions, axis, strides[axis]);
    return positions;
}

at::Tensor gather_values(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                         bool validate) {
    return take_flat(self, along_dim(self, dim, index, validate));
}

// scalar self or index arrive as 0-dim, and behave as one-element vectors.
at::Tensor ranked(const at::Tensor &tensor) {
    return tensor.dim() == 0 ? tensor.view({1}) : tensor;
}

void check_gather_shapes(const at::Tensor &self, int64_t dim, const at::Tensor &index) {
    TORCH_CHECK(index.dim() == self.dim(), "Index tensor must have the same number of dimensions as input tensor");
    for (int64_t axis = 0; axis < self.dim(); ++axis)
        TORCH_CHECK(axis == dim || index.size(axis) <= self.size(axis),
                    "Size does not match at dimension ", axis);
}

// scatter and scatter_add into a copy of self. `values` covers index's shape.
at::Tensor scatter_into(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                        const at::Tensor &values, bool accumulate) {
    return in_operation(self, [&]() -> at::Tensor {
        at::Tensor result = self.clone(at::MemoryFormat::Contiguous);
        if (index.numel() == 0)
            return result;
        at::Tensor target = ranked(result);
        const at::Tensor where_to = ranked(index);
        dim = at::maybe_wrap_dim(dim, target.dim());
        check_gather_shapes(target, dim, where_to);
        TORCH_CHECK(values.scalar_type() == self.scalar_type(),
                    "scatter: self and src must have the same dtype");
        at::Tensor source = ranked(values);
        for (int64_t axis = 0; axis < source.dim(); ++axis) {
            TORCH_CHECK(where_to.size(axis) <= source.size(axis),
                        "Index tensor is larger than the src tensor at dimension ", axis);
            source = source.narrow(axis, 0, where_to.size(axis));
        }
        put(result, along_dim(target, dim, where_to, true), source, accumulate);
        return result;
    });
}

// Flat positions for advanced indexing, shaped like the indexing result.
at::Tensor advanced_positions(const at::Tensor &self,
                              const c10::List<c10::optional<at::Tensor>> &indices) {
    // Each entry indexes one dimension; a Bool mask indexes as many as its rank.
    std::vector<std::pair<int64_t, at::Tensor>> picked;
    int64_t axis = 0;
    for (size_t entry = 0; entry < indices.size(); ++entry) {
        const c10::optional<at::Tensor> index = indices.get(entry);
        if (!index || !index->defined()) {
            ++axis;
            continue;
        }
        at::Tensor value = index->device().is_cpu() ? index->to(self.device()) : *index;
        if (value.scalar_type() == at::kBool) {
            for (int64_t i = 0; i < value.dim(); ++i)
                TORCH_CHECK_INDEX(value.size(i) == self.size(axis + i),
                                  "The shape of the mask does not match the indexed tensor");
            const at::Tensor where_true = at::nonzero(value.contiguous());
            for (int64_t i = 0; i < value.dim(); ++i)
                picked.emplace_back(axis++, where_true.select(1, i).contiguous());
        } else {
            picked.emplace_back(axis, checked_index(value, self.size(axis), true));
            ++axis;
        }
    }
    TORCH_CHECK(!picked.empty(), "Vulkan advanced indexing requires at least one index");
    std::vector<int64_t> block;
    for (const auto &entry : picked)
        block = at::infer_size(block, entry.second.sizes());
    // Adjacent indexed dimensions stay in place; separated ones move to the front.
    bool adjacent = true;
    for (size_t i = 1; i < picked.size(); ++i)
        adjacent = adjacent && picked[i].first == picked[i - 1].first + 1;
    const int64_t front = adjacent ? picked.front().first : 0;
    std::vector<int64_t> kept;
    std::vector<bool> used(self.dim(), false);
    for (const auto &entry : picked)
        used[entry.first] = true;
    for (int64_t i = 0; i < self.dim(); ++i)
        if (!used[i])
            kept.push_back(i);
    std::vector<int64_t> shape;
    for (int64_t i = 0; i < front; ++i)
        shape.push_back(self.size(kept[i]));
    shape.insert(shape.end(), block.begin(), block.end());
    for (size_t i = front; i < kept.size(); ++i)
        shape.push_back(self.size(kept[i]));

    const auto strides = dense_strides(self.sizes());
    at::Tensor positions = full(allocate(shape, self, at::kLong), 0);
    std::vector<int64_t> block_shape(shape.size(), 1);
    std::copy(block.begin(), block.end(), block_shape.begin() + front);
    for (const auto &entry : picked) {
        const at::Tensor value = entry.second.expand(block).contiguous().view(block_shape);
        positions = elementwise(
            Op::Add, positions,
            elementwise(Op::Mul, value, number(strides[entry.first]), at::kLong), at::kLong);
    }
    for (size_t i = 0; i < kept.size(); ++i) {
        const int64_t where_in_result =
            static_cast<int64_t>(i) < front ? i : i + block.size();
        positions = add_axis(positions, where_in_result, strides[kept[i]]);
    }
    return positions;
}

at::Tensor &index_out(const at::Tensor &self,
                      const c10::List<c10::optional<at::Tensor>> &indices, at::Tensor &out) {
    const at::Tensor result = in_operation(self, [&]() -> at::Tensor {
        return take_flat(self, advanced_positions(self, indices));
    });
    return write_out(result, out);
}

at::Tensor &index_put_(at::Tensor &self, const c10::List<c10::optional<at::Tensor>> &indices,
                       const at::Tensor &values, bool accumulate, bool) {
    in_operation(self, [&]() -> at::Tensor {
        const at::Tensor positions = advanced_positions(self, indices);
        at::Tensor result = self.clone(at::MemoryFormat::Contiguous);
        const at::Tensor on_device =
            values.device().is_cpu() ? values.to(self.device()) : values;
        TORCH_CHECK(on_device.scalar_type() == self.scalar_type(),
                    "Vulkan index_put requires matching dtypes");
        put(result, positions, on_device.expand(positions.sizes()), accumulate);
        self.copy_(result);
        return self;
    });
    return self;
}

// The value of scatter's scalar form, shaped like its index.
at::Tensor filled(const at::Tensor &self, const at::Tensor &index, const at::Scalar &value) {
    const at::Tensor values = allocate(index.sizes(), self, self.scalar_type());
    if (self.scalar_type() == at::kFloat)
        return at::full_like(values, value);
    return full(values, value);
}

at::Tensor &gather_out(const at::Tensor &self, int64_t dim, const at::Tensor &index, bool,
                       at::Tensor &out) {
    const at::Tensor result = in_operation(self, [&]() -> at::Tensor {
        if (index.numel() == 0)
            return allocate(index.sizes(), self, self.scalar_type());
        const at::Tensor source = ranked(self).contiguous(), where_from = ranked(index);
        const int64_t axis = at::maybe_wrap_dim(dim, source.dim());
        check_gather_shapes(source, axis, where_from);
        return gather_values(source, axis, where_from, true).view(index.sizes());
    });
    return write_out(result, out);
}

at::Tensor &scatter_src_out(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                            const at::Tensor &src, at::Tensor &out) {
    return write_out(scatter_into(self, dim, index, src, false), out);
}
at::Tensor &scatter_value_out(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                              const at::Scalar &value, at::Tensor &out) {
    return write_out(scatter_into(self, dim, index, filled(self, index, value), false), out);
}
at::Tensor &scatter_add_out(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                            const at::Tensor &src, at::Tensor &out) {
    return write_out(scatter_into(self, dim, index, src, true), out);
}
at::Tensor &scatter_src_(at::Tensor &self, int64_t dim, const at::Tensor &index,
                         const at::Tensor &src) {
    return self.copy_(scatter_into(self, dim, index, src, false));
}
at::Tensor &scatter_value_(at::Tensor &self, int64_t dim, const at::Tensor &index,
                           const at::Scalar &value) {
    return self.copy_(scatter_into(self, dim, index, filled(self, index, value), false));
}
at::Tensor &scatter_add_(at::Tensor &self, int64_t dim, const at::Tensor &index,
                         const at::Tensor &src) {
    return self.copy_(scatter_into(self, dim, index, src, true));
}

at::Tensor index_add_values(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                            const at::Tensor &source, const at::Scalar &alpha) {
    return in_operation(self, [&]() -> at::Tensor {
        at::Tensor result = self.clone(at::MemoryFormat::Contiguous);
        at::Tensor target = ranked(result);
        dim = at::maybe_wrap_dim(dim, target.dim());
        TORCH_CHECK(index.dim() <= 1 && source.scalar_type() == self.scalar_type(),
                    "Vulkan index_add requires a vector index and a matching source dtype");
        std::vector<int64_t> shape = target.sizes().vec();
        shape[dim] = index.numel();
        TORCH_CHECK(ranked(source).sizes() == at::IntArrayRef(shape),
                    "index_add: source shape does not match self and index");
        if (ranked(source).numel() == 0)
            return result;
        const at::Tensor checked = checked_index(ranked(index), target.size(dim), false);
        std::vector<int64_t> along(target.dim(), 1);
        along[dim] = index.numel();
        const at::Tensor expanded = checked.contiguous().view(along).expand(shape);
        at::Tensor values = ranked(source);
        if (alpha.toDouble() != 1.0)
            values = at::mul(values, alpha);
        put(result, along_dim(target, dim, expanded, false), values, true);
        return result;
    });
}
at::Tensor &index_add_out(const at::Tensor &self, int64_t dim, const at::Tensor &index,
                          const at::Tensor &source, const at::Scalar &alpha, at::Tensor &out) {
    return write_out(index_add_values(self, dim, index, source, alpha), out);
}
at::Tensor &index_add_(at::Tensor &self, int64_t dim, const at::Tensor &index,
                       const at::Tensor &source, const at::Scalar &alpha) {
    return self.copy_(index_add_values(self, dim, index, source, alpha));
}

std::tuple<at::Tensor, at::Tensor> extreme_along(const at::Tensor &self, int64_t dim,
                                                 bool keepdim, bool largest) {
    const at::Tensor source = ranked(self).contiguous();
    dim = at::maybe_wrap_dim(dim, source.dim());
    at::Tensor indices = reduce_line(largest ? Op::ArgMax : Op::ArgMin, source, dim, true);
    at::Tensor values = gather_values(source, dim, indices, false);
    if (self.dim() == 0 || !keepdim) {
        values = values.squeeze(dim);
        indices = indices.squeeze(dim);
    }
    return {values, indices};
}
std::tuple<at::Tensor, at::Tensor> max_dim(const at::Tensor &self, int64_t dim, bool keepdim) {
    return extreme_along(self, dim, keepdim, true);
}
std::tuple<at::Tensor, at::Tensor> min_dim(const at::Tensor &self, int64_t dim, bool keepdim) {
    return extreme_along(self, dim, keepdim, false);
}

std::tuple<at::Tensor, at::Tensor> sorted(const at::Tensor &self, int64_t dim,
                                          bool descending) {
    const at::Tensor source = ranked(self).contiguous();
    dim = at::maybe_wrap_dim(dim, source.dim());
    at::Tensor indices = sort_positions(source, dim, descending ? 4U : 0U);
    at::Tensor values = source.numel() ? gather_values(source, dim, indices, false)
                                       : source.clone();
    if (self.dim() == 0) {
        values = values.view(at::IntArrayRef{});
        indices = indices.view(at::IntArrayRef{});
    }
    return {values, indices};
}
std::tuple<at::Tensor, at::Tensor> sort(const at::Tensor &self, int64_t dim, bool descending) {
    return sorted(self, dim, descending);
}
std::tuple<at::Tensor, at::Tensor> sort_stable(const at::Tensor &self,
                                               std::optional<bool>, int64_t dim,
                                               bool descending) {
    return sorted(self, dim, descending);
}
std::tuple<at::Tensor, at::Tensor> topk(const at::Tensor &self, int64_t k, int64_t dim,
                                        bool largest, bool) {
    auto [values, indices] = sorted(self, dim, largest);
    const int64_t axis = at::maybe_wrap_dim(dim, ranked(values).dim());
    TORCH_CHECK(k >= 0 && k <= ranked(values).size(axis), "selected index k out of range");
    if (self.dim() == 0)
        return {values, indices};
    return {values.narrow(axis, 0, k).contiguous(), indices.narrow(axis, 0, k).contiguous()};
}

at::Tensor bincount(const at::Tensor &self, const c10::optional<at::Tensor> &weights,
                    int64_t minlength) {
    TORCH_CHECK(self.dim() == 1 && is_integer(self.scalar_type()),
                "Vulkan bincount requires a 1-D int32 or int64 tensor");
    TORCH_CHECK(!weights || !weights->defined(), "Vulkan bincount does not support weights");
    TORCH_CHECK(minlength >= 0, "minlength should be >= 0");
    return in_operation(self, [&]() -> at::Tensor {
        int64_t size = minlength;
        if (self.numel()) {
            TORCH_CHECK(extreme(self, false).item<int64_t>() >= 0,
                        "bincount only supports non-negative integers");
            size = std::max(size, extreme(self, true).item<int64_t>() + 1);
        }
        at::Tensor result = full(allocate({size}, self, at::kLong), 0);
        if (self.numel()) {
            const at::Tensor source = self.contiguous();
            dispatch(Op::Bincount, source, {}, {}, result, source.numel(), 1);
        }
        return result;
    });
}

#define VK_DIVISION(name, op)                                                          \
    at::Tensor &name##_tensor_out(const at::Tensor &self, const at::Tensor &other,     \
                                  at::Tensor &out) {                                   \
        return write_out(binary(Op::op, self, other), out);                            \
    }                                                                                  \
    at::Tensor &name##_scalar_out(const at::Tensor &self, const at::Scalar &other,     \
                                  at::Tensor &out) {                                   \
        return write_out(binary(Op::op, self, other), out);                            \
    }
VK_DIVISION(remainder, Remainder)
VK_DIVISION(fmod, Fmod)
#undef VK_DIVISION
at::Tensor &remainder_scalar_tensor_out(const at::Scalar &self, const at::Tensor &other,
                                        at::Tensor &out) {
    return write_out(binary(Op::Remainder, other, self, true), out);
}
at::Tensor remainder_scalar_tensor(const at::Scalar &self, const at::Tensor &other) {
    return binary(Op::Remainder, other, self, true);
}
at::Tensor floor_divide(const at::Tensor &self, const at::Tensor &other) {
    return binary(Op::FloorDiv, self, other);
}
at::Tensor &floor_divide_out(const at::Tensor &self, const at::Tensor &other,
                             at::Tensor &out) {
    return write_out(binary(Op::FloorDiv, self, other), out);
}

} // namespace

bool is_integer(at::ScalarType type) { return type == at::kInt || type == at::kLong; }

bool handles(const at::Tensor &self, const at::Tensor &other) {
    return (!on_cpu_scalar(self) && is_integer(self.scalar_type())) ||
           (!on_cpu_scalar(other) && is_integer(other.scalar_type()));
}

at::Tensor binary(Op op, const at::Tensor &self, const at::Tensor &other) {
    const auto type = promoted(self, other);
    if (at::isFloatingType(type))
        return float_fallback(op, self, other);
    // Like CPU for divisors known on the host. A tensor divisor is not read back.
    const bool divides = op == Op::FloorDiv || op == Op::Remainder || op == Op::Fmod ||
                         op == Op::TruncDiv;
    TORCH_CHECK(!divides || !on_cpu_scalar(other) || other.item<int64_t>() != 0,
                "ZeroDivisionError");
    return elementwise(op, self, other, comparison(op) ? at::kBool : type);
}

at::Tensor binary(Op op, const at::Tensor &self, const at::Scalar &other, bool scalar_left) {
    const at::Tensor number = other.isFloatingPoint()
        ? at::scalar_tensor(other.toDouble(), at::TensorOptions(at::kFloat))
        : other.isBoolean()
            ? at::scalar_tensor(other.toBool(), at::TensorOptions(at::kBool))
            : at::scalar_tensor(other.toLong(), at::TensorOptions(at::kLong));
    return scalar_left ? binary(op, number, self) : binary(op, self, number);
}

namespace {
at::Tensor apply_pointwise(PointwiseOperation op, const at::Tensor &self,
                           const at::Tensor &other) {
    switch (op) {
    case PointwiseOperation::Add: return binary(Op::Add, self, other);
    case PointwiseOperation::Sub: return binary(Op::Sub, self, other);
    case PointwiseOperation::Mul: return binary(Op::Mul, self, other);
    case PointwiseOperation::Div: return at::div(to_float(self), to_float(other));
    default:
        TORCH_CHECK(false, "Vulkan operation does not support integer tensors");
    }
}
at::Tensor wrapped(const at::Scalar &value) {
    at::Tensor tensor = at::scalar_tensor(
        value.toDouble(), at::TensorOptions(value.isFloatingPoint() ? at::kFloat : at::kLong));
    if (!value.isFloatingPoint())
        tensor = at::scalar_tensor(value.toLong(), at::TensorOptions(at::kLong));
    return tensor;
}
} // namespace

at::Tensor pointwise(PointwiseOperation op, const at::Tensor &self, const at::Tensor &other,
                     const at::Scalar &alpha) {
    if (alpha.toDouble() == 1.0)
        return apply_pointwise(op, self, other);
    TORCH_CHECK(!alpha.isFloatingPoint(), "Vulkan integer add/sub requires an integer alpha");
    return apply_pointwise(op, self, binary(Op::Mul, other, alpha));
}

at::Tensor pointwise(PointwiseOperation op, const at::Tensor &self, const at::Scalar &other,
                     const at::Scalar &alpha, bool scalar_left) {
    const at::Tensor number = wrapped(other);
    return scalar_left ? pointwise(op, number, self, alpha)
                       : pointwise(op, self, number, alpha);
}

at::Tensor &assign(at::Tensor &self, const at::Tensor &result) {
    TORCH_CHECK(at::canCast(result.scalar_type(), self.scalar_type()), "result type ",
                result.scalar_type(), " can't be cast to the desired output type ",
                self.scalar_type());
    return self.copy_(result);
}

at::Tensor where(const at::Tensor &condition, const at::Tensor &self,
                 const at::Tensor &other) {
    const auto type = promoted(self, other);
    TORCH_CHECK(is_integer(type), "Vulkan integer where requires integer operands");
    return elementwise(Op::Where, self, other, type, condition);
}

at::Tensor unary(Op op, const at::Tensor &self) {
    return elementwise(op, self, at::scalar_tensor(0, at::TensorOptions(at::kLong)),
                       self.scalar_type());
}

at::Tensor convert(const at::Tensor &self, at::ScalarType type) {
    return in_operation(self, [&]() -> at::Tensor {
        const bool half_source = self.scalar_type() == at::kHalf;
        const bool half_output = type == at::kHalf;
        // The shader converts float16 to and from float32 only.
        if (half_source != half_output && self.scalar_type() != at::kFloat && type != at::kFloat)
            return convert(convert(self, at::kFloat), type);
        const at::Tensor source = self.contiguous();
        at::Tensor output = allocate(self.sizes(), self, type);
        // One invocation per written word: two float16 elements share one.
        const int64_t invocations = half_output ? (output.numel() + 1) / 2 : output.numel();
        if (output.numel() != 0)
            dispatch(Op::Convert, source, {}, {}, output, output.numel(), invocations);
        return output;
    });
}

at::Tensor full(const at::Tensor &like, const at::Scalar &value) {
    return in_operation(like, [&]() -> at::Tensor {
        at::Tensor output = allocate(like.sizes(), like, like.scalar_type());
        const int64_t number = value.isFloatingPoint()
                                   ? static_cast<int64_t>(value.toDouble())
                                   : value.toLong();
        TORCH_CHECK(like.scalar_type() != at::kFloat,
                    "Vulkan integer fill does not produce floating tensors");
        if (output.numel() != 0)
            dispatch(Op::Convert, Operand::number(number), {}, {}, output, output.numel(),
                     output.numel());
        return output;
    });
}

at::Tensor sum(const at::Tensor &self, at::OptionalIntArrayRef dims, bool keepdim) {
    // A 0-dim tensor still accepts dimension 0 or -1.
    std::vector<bool> reduced(std::max<int64_t>(self.dim(), 1), !dims || dims->empty());
    if (dims)
        for (const int64_t dim : *dims) {
            const int64_t axis = at::maybe_wrap_dim(dim, self.dim());
            TORCH_CHECK(dims->size() == 1 || !reduced[axis],
                        "sum() dimension ", dim, " appears multiple times");
            reduced[axis] = true;
        }
    return in_operation(self, [&]() -> at::Tensor {
        at::Tensor result = self.scalar_type() == at::kLong ? self : convert(self, at::kLong);
        // Highest first, so that lower dimension numbers stay valid.
        for (int64_t dim = self.dim() - 1; dim >= 0; --dim)
            if (reduced[dim])
                result = reduce_line(Op::SumLine, result, dim, keepdim);
        if (self.dim() == 0)
            result = result.clone();
        return result;
    });
}

at::Tensor cumsum(const at::Tensor &self, int64_t dim) {
    if (self.dim() == 0)
        return convert(self, at::kLong);
    return whole_lines(Op::Cumsum, self, at::maybe_wrap_dim(dim, self.dim()), 0);
}

at::Tensor arg_extreme(const at::Tensor &self, c10::optional<int64_t> dim, bool keepdim,
                       bool largest) {
    TORCH_CHECK(self.scalar_type() != at::kBool, largest ? "argmax" : "argmin",
                "(): does not support bool input");
    const at::Tensor &source = self;
    const Op op = largest ? Op::ArgMax : Op::ArgMin;
    if (!dim) {
        const at::Tensor flat = source.contiguous().view({-1});
        const at::Tensor result = reduce_line(op, flat, 0, false);
        if (!keepdim)
            return result;
        return result.view(std::vector<int64_t>(self.dim(), 1));
    }
    const at::Tensor lined = ranked(source);
    const int64_t axis = at::maybe_wrap_dim(*dim, lined.dim());
    const at::Tensor result = reduce_line(op, lined, axis, keepdim);
    return self.dim() == 0 ? result.view(at::IntArrayRef{}) : result;
}

at::Tensor extreme(const at::Tensor &self, bool largest) {
    TORCH_CHECK(self.numel() != 0, "max()/min() of an empty tensor has no identity");
    const at::Tensor flat = self.contiguous().view({-1});
    return std::get<0>(extreme_along(flat, 0, false, largest));
}

at::Tensor index_select(const at::Tensor &self, int64_t dim, const at::Tensor &index) {
    return in_operation(self, [&]() -> at::Tensor {
        const at::Tensor source = ranked(self).contiguous();
        const int64_t axis = at::maybe_wrap_dim(dim, source.dim());
        const at::Tensor checked = checked_index(ranked(index), source.size(axis), false);
        std::vector<int64_t> along(source.dim(), 1), shape = source.sizes().vec();
        along[axis] = shape[axis] = checked.numel();
        const at::Tensor expanded = checked.contiguous().view(along).expand(shape);
        at::Tensor result = gather_values(source, axis, expanded.contiguous(), false);
        return self.dim() == 0 ? result.view(at::IntArrayRef{}) : result;
    });
}

at::Tensor &write_out(const at::Tensor &result, at::Tensor &out) {
    TORCH_CHECK(out.scalar_type() == result.scalar_type(),
                "Vulkan out tensor has the wrong dtype");
    // resize_ is float32-only, so other empty outputs take the result's storage.
    if (out.scalar_type() != at::kFloat && out.sizes() != result.sizes()) {
        TORCH_CHECK(out.numel() == 0, "Vulkan out tensor has the wrong shape");
        const at::Tensor dense = result.is_contiguous() ? result : result.contiguous();
        out.unsafeGetTensorImpl()->set_storage_keep_dtype(dense.storage());
        out.unsafeGetTensorImpl()->set_storage_offset(dense.storage_offset());
        out.unsafeGetTensorImpl()->set_sizes_contiguous(dense.sizes());
        return out;
    }
    at::native::resize_output(out, result.sizes());
    return out.copy_(result);
}

} // namespace pytorch_vulkan::integer

namespace {
// Fills the true positions of the mask, in order, from the front of source.
at::Tensor &masked_scatter_(at::Tensor &self, const at::Tensor &mask,
                            const at::Tensor &source) {
    TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_scatter_ expects a bool mask");
    TORCH_CHECK(source.scalar_type() == self.scalar_type(),
                "masked_scatter_ expects self and source to have one dtype");
    const at::Tensor wide = mask.expand(self.sizes()).contiguous();
    const int64_t count = at::nonzero(wide).size(0);
    TORCH_CHECK(source.numel() >= count,
                "masked_scatter_ source has fewer elements than the mask selects");
    if (count != 0)
        self.index_put_({c10::optional<at::Tensor>(wide)},
                        source.contiguous().view({-1}).narrow(0, 0, count));
    return self;
}
}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    using namespace pytorch_vulkan::integer;
    m.impl("masked_scatter_", pytorch_vulkan::half::promoting<&masked_scatter_>);
    m.impl("index.Tensor_out", pytorch_vulkan::half::promoting<&index_out>);
    m.impl("_index_put_impl_", pytorch_vulkan::half::promoting<&index_put_>);
    m.impl("gather.out", pytorch_vulkan::half::promoting<&gather_out>);
    m.impl("scatter.src_out", pytorch_vulkan::half::promoting<&scatter_src_out>);
    m.impl("scatter.value_out", pytorch_vulkan::half::promoting<&scatter_value_out>);
    m.impl("scatter_.src", pytorch_vulkan::half::promoting<&scatter_src_>);
    m.impl("scatter_.value", pytorch_vulkan::half::promoting<&scatter_value_>);
    m.impl("scatter_add.out", pytorch_vulkan::half::promoting<&scatter_add_out>);
    m.impl("scatter_add_", pytorch_vulkan::half::promoting<&scatter_add_>);
    m.impl("index_add.out", pytorch_vulkan::half::promoting<&index_add_out>);
    m.impl("index_add_", pytorch_vulkan::half::promoting<&index_add_>);
    m.impl("max.dim", pytorch_vulkan::half::promoting<&max_dim>);
    m.impl("min.dim", pytorch_vulkan::half::promoting<&min_dim>);
    m.impl("sort", pytorch_vulkan::half::promoting<&sort>);
    m.impl("sort.stable", pytorch_vulkan::half::promoting<&sort_stable>);
    m.impl("topk", pytorch_vulkan::half::promoting<&topk>);
    m.impl("bincount", &bincount);
    m.impl("remainder.Tensor_out", &remainder_tensor_out);
    m.impl("remainder.Scalar_out", &remainder_scalar_out);
    m.impl("remainder.Scalar_Tensor_out", &remainder_scalar_tensor_out);
    m.impl("remainder.Scalar_Tensor", &remainder_scalar_tensor);
    m.impl("fmod.Tensor_out", &fmod_tensor_out);
    m.impl("fmod.Scalar_out", &fmod_scalar_out);
    m.impl("floor_divide", pytorch_vulkan::half::promoting<&floor_divide>);
    m.impl("floor_divide.out", pytorch_vulkan::half::promoting<&floor_divide_out>);
}
