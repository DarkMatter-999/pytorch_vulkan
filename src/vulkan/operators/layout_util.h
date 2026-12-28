#pragma once

#include <ATen/MemoryOverlap.h>
#include <ATen/Tensor.h>

namespace pytorch_vulkan {

// For shaders that address a buffer from element zero. A slice such as x[2:] is
// contiguous but starts part-way into its storage, so contiguous() keeps it.
inline at::Tensor zero_offset(const at::Tensor &tensor) {
    return tensor.is_contiguous() && tensor.storage_offset() == 0
               ? tensor
               : tensor.clone(at::MemoryFormat::Contiguous);
}

// A Vulkan data pointer names an allocation rather than addressing its bytes, so
// ATen's address-range test says nothing about two different storages (and it
// answers TooHard for any strided tensor).
inline at::MemOverlapStatus overlap_status(const at::Tensor &first,
                                           const at::Tensor &second) {
    return first.storage().is_alias_of(second.storage())
               ? at::get_overlap_status(first, second)
               : at::MemOverlapStatus::No;
}

} // namespace pytorch_vulkan
