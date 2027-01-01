#include "scan.h"
#include "half.h"
#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"
#include <ATen/WrapDimUtils.h>
#include <torch/library.h>

namespace pytorch_vulkan {
namespace {
at::Tensor scan_copy(const at::Tensor &self, uint32_t parameter, bool reverse) {
    TORCH_CHECK(self.device() == c10::Device(c10::DeviceType::PrivateUse1, 0),
                "Vulkan scan requires vk:0");
    TORCH_CHECK(self.scalar_type() == at::kFloat, "Vulkan scan supports only float32");
    const auto layout = inspect_vulkan_tensor_layout(self, "scan input");
    TORCH_CHECK(layout.rank <= 8, "Vulkan scan supports ranks up to 8");
    TORCH_CHECK(!layout.numel || layout.internal_overlap == VulkanOverlap::No,
                "Vulkan scan does not support overlapping input");
    return with_vulkan_operation(allocation_runtime(self.storage().data_ptr()), [&]() {
        // Fresh contiguous output even for identity flips and scalar scans.
        auto out = at::empty(self.sizes(), self.options());
        if (layout.numel) {
            const auto &platform = allocation_platform(self.storage().data_ptr());
            TORCH_CHECK(&platform == &allocation_platform(out.storage().data_ptr()),
                        "Vulkan scan requires one Vulkan platform");
            platform.compute().scan_copy(
                allocation_buffer(self.storage().data_ptr()).buffer(), layout,
                allocation_buffer(out.storage().data_ptr()).buffer(),
                inspect_vulkan_tensor_layout(out, "scan output"), parameter, reverse);
        }
        return out;
    });
}
}

at::Tensor cumprod_tensor(const at::Tensor &self, int64_t dim,
                          c10::optional<at::ScalarType> dtype) {
    TORCH_CHECK(!dtype || *dtype == at::kFloat,
                "Vulkan cumprod supports only float32 output");
    dim = at::maybe_wrap_dim(dim, self.dim());
    return scan_copy(self, static_cast<uint32_t>(dim), false);
}

at::Tensor flip_tensor(const at::Tensor &self, at::IntArrayRef dims) {
    uint32_t mask = 0;
    // Validate rank before shifting; scalar dimensions wrap as a virtual dim0.
    TORCH_CHECK(self.dim() <= 8, "Vulkan flip supports ranks up to 8");
    for (const auto dim : dims) {
        const auto wrapped = at::maybe_wrap_dim(dim, self.dim());
        const uint32_t bit = 1U << wrapped;
        TORCH_CHECK(!(mask & bit), "dim ", wrapped,
                    " appears multiple times in the list of dims");
        mask |= bit;
    }
    // Broadcast-expanded inputs, which cumsum's gradient flips, are read from a
    // dense copy. Other overlapping layouts stay rejected below.
    for (int64_t i = 0; i < self.dim(); ++i)
        if (self.stride(i) == 0 && self.size(i) > 1)
            return scan_copy(self.contiguous(), mask, true);
    return scan_copy(self, mask, true);
}
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("cumprod", &pytorch_vulkan::cumprod_tensor);
    m.impl("flip", pytorch_vulkan::half::promoting<&pytorch_vulkan::flip_tensor>);
}
