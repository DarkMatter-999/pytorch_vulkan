// Comparisons, selection and boolean reductions. Operands are broadcast and
// materialized here, so select.comp only sees equal-length contiguous buffers.
#include "integer.h"
#include "select.h"
#include "half.h"

#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"

#include <ATen/ExpandUtils.h>
#include <ATen/native/Resize.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <limits>
#include <optional>

namespace {

// Keep in step with select.comp.
enum class Op : uint32_t {
    Eq, Ne, Gt, Ge, Lt, Le, Where, Maximum, Minimum, Fmax, Fmin, Sign, Or, Xor
};

// A tensor operand on vk:0, or a Python/CPU scalar.
struct Operand {
    Operand(const at::Tensor &value) {
        if (value.device().is_cpu() && value.dim() == 0)
            scalar = static_cast<float>(value.item<double>());
        else
            tensor = value;
    }
    Operand(const at::Scalar &value) : scalar(static_cast<float>(value.toDouble())) {}
    std::optional<at::Tensor> tensor;
    float scalar = 0.0F;
};

bool on_vulkan(const at::Tensor &tensor) {
    return tensor.device().type() == c10::DeviceType::PrivateUse1 &&
           tensor.device().index() == 0;
}

at::Tensor select(Op op, const Operand &a, const Operand &b,
                  const std::optional<at::Tensor> &mask, at::ScalarType operand_type,
                  at::ScalarType result_type) {
    std::vector<int64_t> shape;
    const at::Tensor *first = nullptr;
    for (const auto *operand : {mask ? &*mask : nullptr, a.tensor ? &*a.tensor : nullptr,
                                b.tensor ? &*b.tensor : nullptr}) {
        if (!operand)
            continue;
        TORCH_CHECK(on_vulkan(*operand), "Vulkan comparison requires tensors on vk:0");
        shape = at::infer_size(shape, operand->sizes());
        if (!first)
            first = operand;
    }
    TORCH_CHECK(first, "Vulkan comparison requires at least one tensor operand");
    for (const auto *operand : {&a, &b})
        TORCH_CHECK(!operand->tensor || operand->tensor->scalar_type() == operand_type,
                    "Vulkan comparison requires ",
                    operand_type == at::kBool ? "bool" : "float32", " operands");
    TORCH_CHECK(!mask || mask->scalar_type() == at::kBool, "where condition must be Bool");

    return pytorch_vulkan::with_vulkan_operation(
        pytorch_vulkan::allocation_runtime(first->storage().data_ptr()), [&]() -> at::Tensor {
            at::Tensor output = at::empty(shape, first->options().dtype(result_type));
            const int64_t count = output.numel();
            if (count == 0)
                return output;
            TORCH_CHECK(count <= std::numeric_limits<uint32_t>::max(),
                        "Vulkan comparison element count exceeds the supported range");
            const auto dense = [&](const at::Tensor &value) {
                return value.expand(shape).contiguous();
            };
            // Unused bindings repeat the first tensor; the shader never reads them.
            const at::Tensor filler = dense(*first);
            const at::Tensor values[] = {a.tensor ? dense(*a.tensor) : filler,
                                         b.tensor ? dense(*b.tensor) : filler,
                                         mask ? dense(*mask) : filler};
            SelectParams params{};
            params.count = static_cast<uint32_t>(count);
            params.operation = static_cast<uint32_t>(op);
            params.flags = (a.tensor ? 0U : 1U) | (b.tensor ? 0U : 2U);
            params.a_offset = static_cast<uint32_t>(values[0].storage_offset());
            params.b_offset = static_cast<uint32_t>(values[1].storage_offset());
            params.mask_offset = static_cast<uint32_t>(values[2].storage_offset());
            params.a_scalar = a.scalar;
            params.b_scalar = b.scalar;
            std::vector<VulkanTensorLayout> layouts;
            const VulkanBuffer *buffers[3];
            for (int i = 0; i < 3; ++i) {
                layouts.push_back(
                    pytorch_vulkan::inspect_vulkan_tensor_layout(values[i], "comparison"));
                buffers[i] =
                    &pytorch_vulkan::allocation_buffer(values[i].storage().data_ptr());
            }
            const VulkanTensorLayout *layout_pointers[] = {&layouts[0], &layouts[1],
                                                           &layouts[2]};
            const auto &data = output.storage().data_ptr();
            pytorch_vulkan::allocation_platform(data).compute().select(
                buffers, layout_pointers, pytorch_vulkan::allocation_buffer(data),
                pytorch_vulkan::inspect_vulkan_tensor_layout(output, "comparison output"),
                params);
            return output;
        });
}

at::Tensor compare(Op op, const Operand &a, const Operand &b) {
    return select(op, a, b, std::nullopt, at::kFloat, at::kBool);
}

at::Tensor &write_out(const at::Tensor &result, at::Tensor &out) {
    TORCH_CHECK(out.scalar_type() == result.scalar_type(),
                "Vulkan comparison out tensor has the wrong dtype");
    // resize_ is float32-only, so an empty Bool output takes the result's storage.
    if (out.scalar_type() == at::kBool && out.sizes() != result.sizes()) {
        TORCH_CHECK(out.numel() == 0, "Vulkan Bool out tensor has the wrong shape");
        out.unsafeGetTensorImpl()->set_storage_keep_dtype(result.storage());
        out.unsafeGetTensorImpl()->set_storage_offset(0);
        out.unsafeGetTensorImpl()->set_sizes_contiguous(result.sizes());
        return out;
    }
    at::native::resize_output(out, result.sizes());
    return out.copy_(result);
}

#define VK_COMPARE(name, op)                                                           \
    at::Tensor &name##_tensor_out(const at::Tensor &self, const at::Tensor &other,     \
                                  at::Tensor &out) {                                   \
        namespace ints = pytorch_vulkan::integer;                                      \
        if (ints::handles(self, other))                                                \
            return ints::write_out(ints::binary(ints::Op::op, self, other), out);      \
        return write_out(compare(Op::op, self, other), out);                           \
    }                                                                                  \
    at::Tensor &name##_scalar_out(const at::Tensor &self, const at::Scalar &other,     \
                                  at::Tensor &out) {                                   \
        namespace ints = pytorch_vulkan::integer;                                      \
        if (ints::is_integer(self.scalar_type()))                                      \
            return ints::write_out(ints::binary(ints::Op::op, self, other), out);      \
        return write_out(compare(Op::op, self, other), out);                           \
    }
VK_COMPARE(gt, Gt)
VK_COMPARE(ge, Ge)
VK_COMPARE(lt, Lt)
VK_COMPARE(le, Le)
#undef VK_COMPARE

at::Tensor &ne_tensor_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    namespace ints = pytorch_vulkan::integer;
    if (ints::handles(self, other))
        return ints::write_out(ints::binary(ints::Op::Ne, self, other), out);
    return write_out(compare(Op::Ne, self, other), out);
}

#define VK_EXTREMUM(name, op, EXTREMUM)                                                          \
    at::Tensor &name##_out(const at::Tensor &self, const at::Tensor &other,            \
                           at::Tensor &out) {                                          \
        namespace ints = pytorch_vulkan::integer;                                      \
        if (ints::handles(self, other))                                                \
            return ints::write_out(ints::binary(ints::Op::EXTREMUM, self, other), out); \
        return write_out(select(Op::op, self, other, std::nullopt, at::kFloat,         \
                                at::kFloat), out);                                     \
    }
VK_EXTREMUM(maximum, Maximum, Max)
VK_EXTREMUM(minimum, Minimum, Min)
VK_EXTREMUM(fmax, Fmax, Max)
VK_EXTREMUM(fmin, Fmin, Min)
#undef VK_EXTREMUM

at::Tensor &sign_out(const at::Tensor &self, at::Tensor &out) {
    return write_out(select(Op::Sign, self, self, std::nullopt, at::kFloat, at::kFloat), out);
}

at::Tensor bool_binary(Op op, const at::Tensor &self, const at::Tensor &other) {
    return select(op, self, other, std::nullopt, at::kBool, at::kBool);
}

// Logical ops accept float operands, where any non-zero value (and NaN) is true.
at::Tensor truth(const at::Tensor &value) {
    return value.scalar_type() == at::kBool ? value : compare(Op::Ne, value, at::Scalar(0.0));
}

at::Tensor &bitwise_or_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    return write_out(bool_binary(Op::Or, self, other), out);
}
at::Tensor &bitwise_xor_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    return write_out(bool_binary(Op::Xor, self, other), out);
}
at::Tensor &bitwise_not_out(const at::Tensor &self, at::Tensor &out) {
    TORCH_CHECK(self.scalar_type() == at::kBool, "Vulkan bitwise_not supports only Bool");
    return write_out(at::logical_not(self), out);
}
at::Tensor &logical_or_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    return write_out(bool_binary(Op::Or, truth(self), truth(other)), out);
}
at::Tensor &logical_xor_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    return write_out(bool_binary(Op::Xor, truth(self), truth(other)), out);
}
at::Tensor logical_and(const at::Tensor &self, const at::Tensor &other) {
    const auto shape = at::infer_size(self.sizes(), other.sizes());
    return at::bitwise_and(truth(self).expand(shape).contiguous(),
                           truth(other).expand(shape).contiguous());
}
at::Tensor &logical_and_out(const at::Tensor &self, const at::Tensor &other, at::Tensor &out) {
    return write_out(::logical_and(self, other), out);
}
at::Tensor &logical_and_(at::Tensor &self, const at::Tensor &other) {
    return self.copy_(::logical_and(self, other));
}

at::Tensor &where_out(const at::Tensor &condition, const at::Tensor &self,
                      const at::Tensor &other, at::Tensor &out) {
    namespace ints = pytorch_vulkan::integer;
    if (ints::handles(self, other))
        return ints::write_out(ints::where(condition, self, other), out);
    const Operand a(self), b(other);
    const auto type = a.tensor ? self.scalar_type() : other.scalar_type();
    if (type == at::kBool) {
        TORCH_CHECK(a.tensor && b.tensor, "Vulkan Bool where requires two tensors");
        const auto shape = at::infer_size(
            at::infer_size(condition.sizes(), self.sizes()), other.sizes());
        const auto chosen = ::logical_and(condition, self);
        const auto rest = ::logical_and(at::logical_not(condition), other);
        return write_out(bool_binary(Op::Or, chosen.expand(shape), rest.expand(shape)), out);
    }
    return write_out(select(Op::Where, a, b, condition, at::kFloat, at::kFloat), out);
}

at::Tensor where_functional(const at::Tensor &condition, const at::Tensor &self,
                            const at::Tensor &other) {
    const bool scalar_self = self.device().is_cpu() && self.dim() == 0;
    const auto &typed = scalar_self ? other : self;
    at::Tensor out = at::empty({0}, typed.options());
    return ::where_out(condition, self, other, out);
}

// any/all as sums of non-negative flags: a sum is zero only if every flag is.
at::Tensor reduce_flags(const at::Tensor &self, at::OptionalIntArrayRef dims, bool keepdim,
                        bool all) {
    const at::Tensor value = truth(self);
    const at::Tensor flags = select(Op::Where, at::Scalar(all ? 0.0 : 1.0),
                                    at::Scalar(all ? 1.0 : 0.0), value, at::kFloat, at::kFloat);
    const at::Tensor total = dims && !dims->empty() ? at::sum(flags, *dims, keepdim)
                                                    : at::sum(flags);
    return compare(all ? Op::Eq : Op::Gt, total, at::Scalar(0.0));
}
at::Tensor &any_all_out(const at::Tensor &self, at::Tensor &out) {
    return write_out(reduce_flags(self, std::nullopt, false, false), out);
}
at::Tensor &any_dim_out(const at::Tensor &self, int64_t dim, bool keepdim, at::Tensor &out) {
    return write_out(reduce_flags(self, at::IntArrayRef(dim), keepdim, false), out);
}
at::Tensor &all_dim_out(const at::Tensor &self, int64_t dim, bool keepdim, at::Tensor &out) {
    return write_out(reduce_flags(self, at::IntArrayRef(dim), keepdim, true), out);
}

// Reads back one element, so it synchronizes with the device.
bool equal(const at::Tensor &self, const at::Tensor &other) {
    if (!self.sizes().equals(other.sizes()))
        return false;
    const at::Tensor differs = self.scalar_type() == at::kBool
                                   ? bool_binary(Op::Xor, self, other)
                                   : compare(Op::Ne, self, other);
    return !reduce_flags(differs, std::nullopt, false, false).item<bool>();
}

} // namespace

namespace pytorch_vulkan {

at::Tensor gt_float(const at::Tensor &self, const at::Scalar &other) {
    return compare(Op::Gt, self, other);
}
at::Tensor lt_float(const at::Tensor &self, const at::Scalar &other) {
    return compare(Op::Lt, self, other);
}
at::Tensor ne_float(const at::Tensor &self, const at::Tensor &other) {
    return compare(Op::Ne, self, other);
}

} // namespace pytorch_vulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("gt.Tensor_out", pytorch_vulkan::half::promoting<&gt_tensor_out>);
    m.impl("gt.Scalar_out", pytorch_vulkan::half::promoting<&gt_scalar_out>);
    m.impl("ge.Tensor_out", pytorch_vulkan::half::promoting<&ge_tensor_out>);
    m.impl("ge.Scalar_out", pytorch_vulkan::half::promoting<&ge_scalar_out>);
    m.impl("lt.Tensor_out", pytorch_vulkan::half::promoting<&lt_tensor_out>);
    m.impl("lt.Scalar_out", pytorch_vulkan::half::promoting<&lt_scalar_out>);
    m.impl("le.Tensor_out", pytorch_vulkan::half::promoting<&le_tensor_out>);
    m.impl("le.Scalar_out", pytorch_vulkan::half::promoting<&le_scalar_out>);
    m.impl("ne.Tensor_out", pytorch_vulkan::half::promoting<&ne_tensor_out>);
    m.impl("maximum.out", pytorch_vulkan::half::promoting<&maximum_out>);
    m.impl("minimum.out", pytorch_vulkan::half::promoting<&minimum_out>);
    m.impl("fmax.out", &fmax_out);
    m.impl("fmin.out", &fmin_out);
    m.impl("sign.out", &sign_out);
    m.impl("sgn.out", &sign_out);
    m.impl("bitwise_or.Tensor_out", &bitwise_or_out);
    m.impl("bitwise_xor.Tensor_out", &bitwise_xor_out);
    m.impl("bitwise_not.out", &bitwise_not_out);
    m.impl("logical_or.out", &logical_or_out);
    m.impl("logical_xor.out", &logical_xor_out);
    m.impl("logical_and.out", &logical_and_out);
    m.impl("logical_and_", &logical_and_);
    m.impl("where.self", pytorch_vulkan::half::promoting<&where_functional>);
    m.impl("where.self_out", pytorch_vulkan::half::promoting<&where_out>);
    m.impl("any.all_out", &any_all_out);
    m.impl("any.out", &any_dim_out);
    m.impl("all.out", &all_dim_out);
    m.impl("equal", &equal);
}
