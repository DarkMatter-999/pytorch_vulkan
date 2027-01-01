#pragma once

#include "vulkan_allocator.h"

#include <c10/util/Exception.h>
#include <limits>

namespace pytorch_vulkan {

inline void resize_vulkan_backward_output(at::Tensor &out,
                                         at::IntArrayRef sizes,
                                         const char *name) {
    int64_t requested_numel = 1;
    for (const int64_t size : sizes) {
        TORCH_CHECK(size >= 0 && (size == 0 ||
                                      requested_numel <=
                                          std::numeric_limits<int64_t>::max() / size),
                    "Vulkan ", name, " output size is invalid");
        requested_numel *= size;
    }
    if (requested_numel == 0) {
        const at::DataPtr &data = out.storage().data_ptr();
        TORCH_CHECK(is_vulkan_allocation(data) && data.device() == out.device(),
                    "Vulkan ", name,
                    " output has invalid Vulkan storage provenance");
        if (!out.sizes().equals(sizes))
            out.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
        return;
    }

    const c10::Device before_device = out.device();
    const at::DataPtr &before_data = out.storage().data_ptr();
    const auto before_deleter = before_data.get_deleter();
    const bool preserves_layout =
        out.numel() == requested_numel && out.sizes().equals(sizes);
    TORCH_CHECK(is_vulkan_allocation(before_data) &&
                    before_data.device() == before_device,
                "Vulkan ", name,
                " output has invalid Vulkan storage provenance");
    if (out.numel() != requested_numel) {
        at::Tensor resized;
        try {
            resized = at::empty(sizes, out.options().device(out.device()));
            out.unsafeGetTensorImpl()->set_storage_keep_dtype(resized.storage());
        } catch (const std::exception &error) {
            TORCH_CHECK(false, "Vulkan ", name,
                        " does not support resizing the output: ", error.what());
        }
    }
    if (!out.sizes().equals(sizes))
        out.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
    const at::DataPtr &after_data = out.storage().data_ptr();
    TORCH_CHECK(out.device() == before_device && is_vulkan_allocation(after_data) &&
                    after_data.get_deleter() == before_deleter &&
                    out.layout() == at::kStrided &&
                    (out.scalar_type() == at::kFloat || out.scalar_type() == at::kBool) &&
                    (preserves_layout ||
                     (out.storage_offset() == 0 && out.is_contiguous())),
                "Vulkan ", name,
                " cannot safely resize the Vulkan output without replacing it");
}

} // namespace pytorch_vulkan
