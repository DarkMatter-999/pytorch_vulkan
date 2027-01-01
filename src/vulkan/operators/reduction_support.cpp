#include "reduction_support.h"
#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <torch/library.h>
#include <limits>
#include "half.h"

namespace pytorch_vulkan {
namespace {
void check_long_word_order() {
    const uint16_t one = 1;
    TORCH_CHECK(*reinterpret_cast<const uint8_t *>(&one) == 1,
                "Vulkan count word-pair storage requires little-endian host representation");
}
VulkanTensorLayout checked(const at::Tensor &tensor, at::ScalarType dtype,
                           const char *name) {
    TORCH_CHECK(tensor.device() == c10::Device(c10::DeviceType::PrivateUse1, 0),
                "Vulkan ", name, " requires vk:0");
    TORCH_CHECK(tensor.scalar_type() == dtype, "Vulkan ", name,
                " has unsupported dtype (expected ", dtype, ")");
    const auto layout = inspect_vulkan_tensor_layout(tensor, name);
    TORCH_CHECK(layout.rank <= 8, "Vulkan ", name, " supports ranks up to 8");
    TORCH_CHECK(!layout.numel || allocation_platform(tensor.storage().data_ptr()).supports_bool_pointwise(),
                "Vulkan ", name, " requires bool pointwise capability");
    return layout;
}
}

at::Tensor reduction_bool_sum(const at::Tensor &self, c10::optional<at::ScalarType> dtype) {
    check_long_word_order();
    TORCH_CHECK(!dtype || *dtype == at::kLong,
                "Vulkan Bool sum supports only int64 output");
    const auto layout = checked(self, at::kBool, "Bool sum");
    TORCH_CHECK(!layout.numel || layout.internal_overlap == VulkanOverlap::No,
                "Vulkan Bool sum does not support overlapping input");
    // uint32 partials/tree are exact up to UINT32_MAX; subtraction-guarded
    // shader iteration never wraps. Actual resident ranges also obey device limits.
    TORCH_CHECK(static_cast<uint64_t>(layout.numel) <= std::numeric_limits<uint32_t>::max(),
                "Vulkan Bool sum count exceeds uint32 range");
    return with_vulkan_operation(allocation_runtime(self.storage().data_ptr()), [&]() {
        at::Tensor out;
        {
            VulkanCountAllocationGuard guard;
            out = at::empty({}, self.options().dtype(at::kLong));
        }
        const auto &data = out.storage().data_ptr();
        const auto &platform = allocation_platform(data);
        TORCH_CHECK(platform.supports_bool_pointwise(), "Vulkan Bool sum requires bool capability");
        if (layout.numel)
            TORCH_CHECK(&platform == &allocation_platform(self.storage().data_ptr()),
                        "Vulkan Bool sum requires one Vulkan platform");
        // Empty inputs need no native buffer. Bind the valid eight-byte output
        // at offset zero as an unread dummy input, with an eight-byte descriptor
        // range (not the input's zero-byte allocation). The count shader's empty
        // loop performs no input load. No staging/host count calculation occurs.
        auto input_layout = layout;
        if (!layout.numel) input_layout.allocation_bytes = allocation_buffer(data).size();
        platform.compute().reduction_bool_count(
            allocation_buffer(layout.numel ? self.storage().data_ptr() : data).buffer(),
            input_layout, allocation_buffer(data).buffer(),
            inspect_vulkan_tensor_layout(out, "Bool count output"));
        return out;
    });
}

at::Tensor reduction_div_long_scalar(const at::Tensor &self, const at::Tensor &other) {
    check_long_word_order();
    const auto lhs = checked(self, at::kFloat, "count division input");
    checked(other, at::kLong, "count division divisor");
    TORCH_CHECK(other.dim() == 0, "Vulkan count division requires a Long scalar");
    const auto &rhs_data = other.storage().data_ptr();
    const auto rhs_view = other.expand(self.sizes());
    const auto rhs = inspect_vulkan_tensor_layout(rhs_view, "count division broadcast divisor");
    const auto &platform = allocation_platform(rhs_data);
    if (lhs.numel)
        TORCH_CHECK(&platform == &allocation_platform(self.storage().data_ptr()),
                    "Vulkan count division requires one Vulkan platform");
    return with_vulkan_operation(allocation_runtime(rhs_data), [&]() {
        auto out = at::empty(self.sizes(), self.options());
        if (lhs.numel) {
            TORCH_CHECK(&platform == &allocation_platform(out.storage().data_ptr()),
                        "Vulkan count division requires one Vulkan platform");
            platform.compute().reduction_div_long(
                allocation_buffer(self.storage().data_ptr()).buffer(), lhs,
                allocation_buffer(rhs_data).buffer(), rhs,
                allocation_buffer(out.storage().data_ptr()).buffer(),
                inspect_vulkan_tensor_layout(out, "count division output"));
        }
        return out;
    });
}

at::Tensor reduction_isnan(const at::Tensor &self) {
    const auto input_layout = checked(self, at::kFloat, "isnan");
    const auto &data = self.storage().data_ptr();
    return with_vulkan_operation(allocation_runtime(data), [&]() {
        auto out = at::empty(self.sizes(), self.options().dtype(at::kBool));
        const auto output_layout = inspect_vulkan_tensor_layout(out, "isnan output");
        if (self.numel())
            allocation_platform(data).compute().comparison_tensor(
                allocation_buffer(data).buffer(), input_layout,
                allocation_buffer(data).buffer(), input_layout,
                allocation_buffer(out.storage().data_ptr()).buffer(), output_layout, 10);
        return out;
    });
}

at::Tensor &reduction_masked_fill_tensor_(at::Tensor &self, const at::Tensor &mask,
                                        const at::Tensor &value) {
    const auto output_layout = checked(self, at::kFloat, "masked_fill_ destination");
    checked(mask, at::kBool, "masked_fill_ mask");
    checked(value, at::kFloat, "masked_fill_ value");
    TORCH_CHECK(value.dim() == 0, "Vulkan masked_fill_ value must be a 0-dimensional tensor");
    TORCH_CHECK(output_layout.internal_overlap == VulkanOverlap::No,
                "Vulkan masked_fill_ destination has internal overlap");
    // Distinct storage is unambiguously safe. Shared storage is deliberately
    // rejected, including scalar aliases whose concurrent read could race writes.
    for (const auto *operand : {&mask, &value})
        TORCH_CHECK(!self.is_alias_of(*operand),
                    "Vulkan masked_fill_ destination aliases mask or value");
    const auto mask_view = mask.expand(self.sizes());
    const auto value_view = value.expand(self.sizes());
    const auto mask_layout = inspect_vulkan_tensor_layout(mask_view, "masked_fill_ broadcast mask");
    const auto value_layout = inspect_vulkan_tensor_layout(value_view, "masked_fill_ broadcast value");
    if (!self.numel())
        return self;
    const auto &data = self.storage().data_ptr();
    const auto &platform = allocation_platform(data);
    TORCH_CHECK(&platform == &allocation_platform(mask.storage().data_ptr()) &&
                    &platform == &allocation_platform(value.storage().data_ptr()),
                "Vulkan masked_fill_ requires one Vulkan platform");
    if (self.numel())
        platform.compute().reduction_masked_fill(
            allocation_buffer(mask.storage().data_ptr()).buffer(), mask_layout,
            allocation_buffer(value.storage().data_ptr()).buffer(), value_layout,
            allocation_buffer(data).buffer(), output_layout);
    return self;
}

at::Tensor &isneginf_out(const at::Tensor &self, at::Tensor &out) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self.eq(-std::numeric_limits<double>::infinity()));
    return out;
}

at::Tensor &index_fill_scalar(at::Tensor &self, int64_t dim, const at::Tensor &index,
                              const at::Scalar &value) {
    c10::List<c10::optional<at::Tensor>> indices;
    for (int64_t axis = 0; axis < at::maybe_wrap_dim(dim, self.dim()); ++axis)
        indices.push_back(c10::nullopt);
    indices.push_back(index);
    if (self.dim() == 0) return self.fill_(value);
    return self.index_put_(indices, at::scalar_tensor(value, self.options()));
}
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("isneginf.out", &pytorch_vulkan::isneginf_out);
    m.impl("index_fill_.int_Scalar", &pytorch_vulkan::index_fill_scalar);
    m.impl("isnan", &pytorch_vulkan::reduction_isnan);
    m.impl("masked_fill_.Tensor", pytorch_vulkan::half::promoting<&pytorch_vulkan::reduction_masked_fill_tensor_>);
}
