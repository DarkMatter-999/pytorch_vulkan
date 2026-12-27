#include "integer.h"
#include "formatter_double.h"
#include "capability.h"

#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_platform.h"
#include "vulkan_transfer.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <limits>

namespace {

at::Tensor allocate_vulkan_transfer_output(
    const at::Tensor &input, const at::TensorOptions &options,
    c10::optional<at::MemoryFormat> memory_format) {
    const auto requested = memory_format.value_or(at::MemoryFormat::Preserve);
    if (input.scalar_type() != at::kFloat) {
        const bool preserve_channels_last =
            input.dim() == 4 &&
            input.suggest_memory_format() == at::MemoryFormat::ChannelsLast &&
            (!memory_format || *memory_format == at::MemoryFormat::Preserve);
        if (requested == at::MemoryFormat::ChannelsLast || preserve_channels_last)
            return at::empty(input.sizes(), options, at::MemoryFormat::ChannelsLast);
        return at::empty(input.sizes(), options);
    }
    if (requested == at::MemoryFormat::Preserve)
        return at::empty_like(input, options, at::MemoryFormat::Preserve);
    if (requested == at::MemoryFormat::ChannelsLast) {
        TORCH_CHECK(input.dim() == 4,
                    "channels_last memory format requires a 4D tensor");
        return at::empty(input.sizes(), options, requested);
    }
    if (requested == at::MemoryFormat::ChannelsLast3d) {
        TORCH_CHECK(input.dim() == 5,
                    "channels_last_3d memory format requires a 5D tensor");
        return at::empty(input.sizes(), options, requested);
    }
    if (requested == at::MemoryFormat::Contiguous)
        return at::empty(input.sizes(), options, at::MemoryFormat::Contiguous);
    TORCH_CHECK(false, "Vulkan _to_copy received an unsupported memory format");
}

// Labels are validated where the class count and ignore_index are known, at the NLL call
// (see nll_loss.cpp). Upload keeps only the structural requirement; any int64 value may be
// uploaded, because shaders guard every label read and never index with an unchecked label.
void validate_cpu_nll_labels(const at::Tensor &input) {
    TORCH_CHECK(input.is_contiguous(),
                "Vulkan label transfer requires contiguous CPU int64 labels");
}

at::Tensor f32_to_double(const at::Tensor &input, c10::optional<c10::ScalarType> dtype,
                         c10::optional<at::Layout> layout,
                         c10::optional<c10::Device> device,
                         c10::optional<bool> pin_memory, bool non_blocking,
                         c10::optional<at::MemoryFormat> memory_format) {
    const auto output_device = device.value_or(input.device());
    const auto requested_dtype = dtype.value_or(input.scalar_type());
    // CPU-origin entry learns its runtime only at actual inner admission. The
    // deferred frame then owns that permit through copy/error/temporary tails,
    // without eager initialization or a cache snapshot racing Closing/reopen.
    auto* runtime = input.device().is_cpu()
        ? nullptr
        : pytorch_vulkan::allocation_runtime(input.storage().data_ptr());
    return pytorch_vulkan::with_vulkan_operation(runtime, [&]() -> at::Tensor {
    const auto convertible = [](c10::ScalarType type) {
        return type == at::kFloat || type == at::kHalf || type == at::kBool ||
               pytorch_vulkan::integer::is_integer(type);
    };
    if (requested_dtype != input.scalar_type() && convertible(requested_dtype) &&
        convertible(input.scalar_type())) {
        if (output_device.is_cpu())
            return input.to(at::kCPU).to(requested_dtype);
        if (input.device().is_cpu())
            return input.to(requested_dtype).to(output_device);
        return pytorch_vulkan::integer::convert(input, requested_dtype);
    }
    // Printing widens float16 to double; go through float32.
    if (input.scalar_type() == at::kHalf && requested_dtype == at::kDouble &&
        !input.device().is_cpu() && !output_device.is_cpu())
        return pytorch_vulkan::integer::convert(input, at::kFloat)
            .to(output_device, at::kDouble);
    // non_blocking is a hint; only float32 transfers can honour it.
    if (input.scalar_type() != at::kFloat && requested_dtype != at::kDouble)
        non_blocking = false;
    if (output_device.is_cpu()) {
        TORCH_CHECK(input.device().type() != c10::DeviceType::PrivateUse1 ||
                        input.scalar_type() != at::kDouble,
                    "Vulkan formatter Double payload readback to CPU is unsupported");
        TORCH_CHECK(requested_dtype == input.scalar_type(),
                    "Vulkan _to_copy requested dtype does not match source dtype");
        at::Tensor output;
        if (requested_dtype == at::kFloat) {
            TORCH_CHECK(!layout || *layout == at::kStrided,
                        "Vulkan _to_copy requires strided tensors");
            // D4: a non_blocking readback of a strided Vulkan tensor allocates a
            // Vulkan-pinned CPU result (CUDA pin_out analog). Like PyTorch 2.4's
            // _to_copy, an explicit pin_memory=True for CPU output is accepted but
            // does not itself pin (only pin_out does).
            const bool pin_out = non_blocking && input.is_privateuseone() &&
                                 input.layout() == at::kStrided;
            output = allocate_vulkan_transfer_output(
                input,
                input.options()
                    .dtype(requested_dtype)
                    .device(output_device)
                    .pinned_memory(pin_out),
                memory_format);
        } else {
            output = at::empty(input.sizes(), input.options()
                                                  .dtype(requested_dtype)
                                                  .device(output_device));
        }
        pytorch_vulkan::copy_tensor(output, input, non_blocking);
        return output;
    }
    if (input.device().is_cpu()) {
        TORCH_CHECK(requested_dtype != at::kDouble,
                    "Vulkan formatter conversion supports only Vulkan float32 to "
                    "Vulkan Double");
        TORCH_CHECK(requested_dtype == input.scalar_type(),
                    "Vulkan _to_copy requested dtype does not match source dtype");
        if (requested_dtype == at::kFloat) {
            TORCH_CHECK(!layout || *layout == at::kStrided,
                        "Vulkan _to_copy requires strided tensors");
            TORCH_CHECK(!pin_memory || !*pin_memory,
                        "Vulkan _to_copy does not support pinned memory");
        }
        TORCH_CHECK(
            requested_dtype == at::kFloat || requested_dtype == at::kBool ||
                requested_dtype == at::kLong || requested_dtype == at::kInt ||
                requested_dtype == at::kHalf,
            "Vulkan _to_copy supports only float32, bool, int32 and int64");
        c10::optional<pytorch_vulkan::VulkanLabelAllocationGuard> label_guard;
        if (requested_dtype == at::kLong) {
            validate_cpu_nll_labels(input);
            label_guard.emplace();
        }
        auto output = allocate_vulkan_transfer_output(
            input, input.options().dtype(requested_dtype).device(output_device),
            memory_format);
        pytorch_vulkan::copy_tensor(output, input, non_blocking);
        return output;
    }
    if (input.scalar_type() == at::kDouble && requested_dtype == at::kFloat &&
        !output_device.is_cpu()) {
        return pytorch_vulkan::formatter_double_narrow(input);
    }
    if (requested_dtype != at::kDouble) {
        TORCH_CHECK(requested_dtype == input.scalar_type(),
                    "Vulkan _to_copy requested dtype does not match source dtype");
        TORCH_CHECK(convertible(input.scalar_type()),
                    "Vulkan _to_copy supports only float32, bool, int32 and int64 tensors");
        TORCH_CHECK(!device || !device->is_cpu(),
                    "Vulkan _to_copy requires a Vulkan output device");
        TORCH_CHECK(!layout || *layout == at::kStrided,
                    "Vulkan _to_copy requires strided tensors");
        TORCH_CHECK(!pin_memory || !*pin_memory,
                    "Vulkan _to_copy does not support pinned memory");
        TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                        input.device().index() == 0,
                    "Vulkan _to_copy requires a Vulkan device index 0 input");
        TORCH_CHECK(output_device == input.device(),
                    "Vulkan _to_copy requires the same Vulkan device");
        auto output = allocate_vulkan_transfer_output(
            input, input.options().dtype(requested_dtype), memory_format);
        pytorch_vulkan::copy_tensor(output, input, non_blocking);
        return output;
    }
    TORCH_CHECK(
        input.scalar_type() == at::kFloat,
        "Vulkan formatter conversion supports only Vulkan float32 to Vulkan Double");
    TORCH_CHECK(!device || !device->is_cpu(),
                "Vulkan formatter conversion requires a Vulkan output device");
    TORCH_CHECK(!layout || *layout == at::kStrided,
                "Vulkan formatter conversion requires strided tensors");
    TORCH_CHECK(!pin_memory || !*pin_memory,
                "Vulkan formatter conversion does not support pinned memory");
    TORCH_CHECK(!memory_format || *memory_format == at::MemoryFormat::Contiguous,
                "Vulkan formatter conversion requires contiguous output");
    TORCH_CHECK(!non_blocking,
                "Vulkan formatter conversion does not support non_blocking=True");
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                    input.device().index() == 0,
                "Vulkan formatter conversion requires a Vulkan device index 0 input");
    TORCH_CHECK(input.layout() == at::kStrided && input.is_contiguous(),
                "Vulkan formatter conversion requires a contiguous input");
    TORCH_CHECK(input.storage_offset() == 0,
                "Vulkan formatter conversion does not support tensors with non-zero "
                "storage_offset()");
    TORCH_CHECK(
        pytorch_vulkan::formatter_double_supported(),
        "Vulkan formatter Double support requires the shaderFloat64 device feature");
    TORCH_CHECK(input.numel() >= 0,
                "Vulkan formatter conversion has a negative element count");
    TORCH_CHECK(static_cast<uint64_t>(input.numel()) <=
                    std::numeric_limits<uint32_t>::max(),
                "Vulkan formatter conversion element count exceeds uint32 range");

    const auto count = static_cast<uint64_t>(input.numel());
    TORCH_CHECK(count <= std::numeric_limits<size_t>::max() / sizeof(float) &&
                    count <= std::numeric_limits<size_t>::max() / sizeof(double),
                "Vulkan formatter conversion byte count does not fit size_t");
    const size_t input_bytes = static_cast<size_t>(count * sizeof(float));
    const size_t output_bytes = static_cast<size_t>(count * sizeof(double));
    TORCH_CHECK(input_bytes <= std::numeric_limits<VkDeviceSize>::max() &&
                    output_bytes <= std::numeric_limits<VkDeviceSize>::max(),
                "Vulkan formatter conversion byte count does not fit VkDeviceSize");

    TORCH_CHECK(output_device == input.device(),
                "Vulkan formatter conversion requires the same Vulkan device");
    auto output = at::empty(input.sizes(), input.options().dtype(at::kDouble));
    if (count == 0)
        return output;

    const auto &input_data = input.storage().data_ptr();
    const auto &output_data = output.storage().data_ptr();
    pytorch_vulkan::validate_allocation(input_data, input_bytes, "conversion input");
    pytorch_vulkan::validate_allocation(output_data, output_bytes, "conversion output");
    const auto &input_platform = pytorch_vulkan::allocation_platform(input_data);
    const auto &output_platform = pytorch_vulkan::allocation_platform(output_data);
    TORCH_CHECK(&input_platform == &output_platform,
                "Vulkan formatter conversion requires the same Vulkan platform");
    input_platform.compute().f32_to_double(
        pytorch_vulkan::allocation_buffer(input_data).buffer(),
        pytorch_vulkan::allocation_buffer(output_data).buffer(),
        static_cast<VkDeviceSize>(input_bytes), static_cast<VkDeviceSize>(output_bytes),
        static_cast<uint32_t>(count));
    return output;
    });
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) { m.impl("_to_copy", &f32_to_double); }
