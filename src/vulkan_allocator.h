#pragma once

#include <vulkan/vulkan.h>

#include <c10/core/Allocator.h>
#include <c10/core/ScalarType.h>

#include "vulkan/operators/capability.h"
#include "vulkan_lifecycle.h"

class VulkanBuffer;
class VulkanPlatform;

namespace at {
class Tensor;
}

namespace pytorch_vulkan {

// Vulkan buffers use the native byte representation of the supported dtype.
std::size_t vulkan_storage_bytes(c10::ScalarType dtype);

class VulkanIndexOutputAllocationGuard {
  public:
    VulkanIndexOutputAllocationGuard();
    ~VulkanIndexOutputAllocationGuard();
    VulkanIndexOutputAllocationGuard(const VulkanIndexOutputAllocationGuard &) = delete;
};
class VulkanLabelAllocationGuard {
  public:
    VulkanLabelAllocationGuard();
    ~VulkanLabelAllocationGuard();
    VulkanLabelAllocationGuard(const VulkanLabelAllocationGuard &) = delete;
};

// Only reduction-produced scalar counts; never validated NLL targets/indices.
class VulkanCountAllocationGuard {
  public:
    VulkanCountAllocationGuard();
    ~VulkanCountAllocationGuard();
    VulkanCountAllocationGuard(const VulkanCountAllocationGuard &) = delete;
};

// These accessors borrow objects owned by the DataPtr.  The DataPtr must remain
// alive for the duration of every use of either returned object.
void validate_allocation(const at::DataPtr &data, VkDeviceSize required_bytes,
                         const char *label);
bool is_vulkan_allocation(const at::DataPtr &data);
std::shared_ptr<void> allocation_lease(const at::DataPtr &data);
VulkanBuffer &allocation_buffer(const at::DataPtr &data);
const VulkanPlatform &allocation_platform(const at::DataPtr &data);
// Metadata-only lookup, including zero-byte allocations with no platform.
VulkanRuntimeLifecycle* allocation_runtime(const at::DataPtr &data);
bool is_validated_label_allocation(const at::DataPtr &data);
bool is_produced_count_allocation(const at::DataPtr &data);
// Includes zero-byte coordinate results; never authorizes NLL targets.
bool is_produced_index_allocation(const at::DataPtr &data);
void mark_validated_label_allocation(const at::DataPtr &data);

} // namespace pytorch_vulkan

class VulkanAllocator final : public at::Allocator {
  public:
    at::DataPtr allocate(size_t nbytes) override;
    void copy_data(void *dest, const void *src, std::size_t count) const override;
};

VulkanAllocator *vulkan_allocator_instance();
