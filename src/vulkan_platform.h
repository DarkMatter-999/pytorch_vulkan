#pragma once

#include "vulkan_buffer_pool.h"
#include "vulkan_execution.h"
#include "vulkan_lifecycle.h"

#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

class VulkanUnavailable : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class VulkanDeviceLost : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class VulkanCompute;
class VulkanExecutionContext;
class VulkanShaderRegistry;
class VulkanPipelineCache;
struct PipelineCacheSnapshot;
class VulkanBuffer;
struct VulkanTimestampSample;
struct VulkanAsyncCopyRequest;

// Internal: an exclusive staging buffer bound to one granted transfer slot. Pass
// `staging` as an owner to defer_transfer so it lives until publication/quarantine.
struct VulkanStagingTransfer {
    VulkanTransferReservation reservation;
    std::shared_ptr<VulkanBuffer> staging;
};

struct VulkanDeviceInfo {
    std::string name;
    uint32_t compute_queue_family = 0;
    bool required_capabilities = false;
    bool storage_dispatch_limits = false;
    bool host_visible_memory = false;
    bool shader_capabilities = false;
    bool shader_int64_supported = false;
};

struct VulkanExecutionCounterSnapshot {
    std::size_t dispatches = 0;
    std::size_t vulkan_copies = 0;
    std::size_t explicit_transfers = 0;
    std::size_t fallbacks = 0;
};

struct VulkanLiveResourceSnapshot {
    // Counts currently owned resources. Deferred and quarantined allocations
    // remain counted until their destruction callback actually runs.
    std::size_t descriptor_pools = 0;
    std::size_t descriptor_sets = 0;
    std::size_t pipelines = 0;
    std::size_t shader_modules = 0;
    std::size_t pending_transfers = 0;
    std::size_t pending_compute = 0;
    std::size_t allocations = 0;
    std::size_t pinned_host_allocations = 0;
};

struct VulkanTimingSnapshot {
    double allocation = 0.0;
    double recording = 0.0;
    double submit = 0.0;
    double host_fence_wait = 0.0;
    double total = 0.0;
    // Host-side breakdown for time that the four categories above do not cover:
    // buffer lifetime, host mapping, descriptor writes, and per-operator
    // vkCmd* recording.
    //
    // These fields overlap and must not be summed. `dispatch_host` is the
    // inclusive host time of a whole operator, so it already contains that
    // operator's `descriptor_update`, `command_record`, and any buffer
    // creation and host mapping it performs. Summing every field double
    // counts; sum only the mutually exclusive leaf categories.
    double buffer_create = 0.0;
    double buffer_destroy = 0.0;
    double buffer_map_write = 0.0;
    double buffer_map_read = 0.0;
    double descriptor_update = 0.0;
    double command_record = 0.0;
    // Inclusive of the categories above; see the note on this struct.
    double dispatch_host = 0.0;
    std::size_t buffer_creations = 0;
    std::size_t buffer_requested_bytes = 0;
};

// Lock-free accumulator behind VulkanTimingSnapshot. Buffer lifetime, host
// mapping, and descriptor updates are recorded from the allocator and from
// autograd worker threads without holding queue_mutex_, so the counters must
// be atomic rather than mutex-protected. VulkanTimingSnapshot stays a plain
// value type for callers; timing_snapshot() copies out of this.
struct VulkanTimingCounters {
    std::atomic<double> total{0.0};
    std::atomic<double> allocation{0.0};
    std::atomic<double> recording{0.0};
    std::atomic<double> submit{0.0};
    std::atomic<double> host_fence_wait{0.0};
    std::atomic<double> buffer_create{0.0};
    std::atomic<double> buffer_destroy{0.0};
    std::atomic<double> buffer_map_write{0.0};
    std::atomic<double> buffer_map_read{0.0};
    std::atomic<double> descriptor_update{0.0};
    std::atomic<double> command_record{0.0};
    std::atomic<double> dispatch_host{0.0};
    std::atomic<std::size_t> buffer_creations{0};
    std::atomic<std::size_t> buffer_requested_bytes{0};
};

struct VulkanPendingTransferResources {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

struct VulkanBufferCopy {
    VkBuffer source = VK_NULL_HANDLE;
    VkBuffer destination = VK_NULL_HANDLE;
    VkDeviceSize source_offset = 0;
    VkDeviceSize destination_offset = 0;
    VkDeviceSize size = 0;
};

enum class VulkanTimingCategory {
    Allocation,
    Recording,
    Submit,
    HostFenceWait,
    BufferCreate,
    BufferDestroy,
    BufferMapWrite,
    BufferMapRead,
    DescriptorUpdate,
    CommandRecord,
    DispatchHost,
};

class VulkanPlatform {
  public:
    // The second parameter is a narrow per-instance fixture seam (production
    // default zero): it fails the given number of exclusive staging allocation
    // attempts with std::bad_alloc after the transfer slot was granted and before
    // any Vulkan allocation, so the wrapper's reserve-then-allocate unwind can be
    // exercised without an invalid driver allocation.
    explicit VulkanPlatform(bool enable_validation = false,
                            unsigned injected_staging_allocation_failures = 0);
    ~VulkanPlatform() noexcept;
    pytorch_vulkan::VulkanRuntimeLifecycle& runtime_lifecycle() const noexcept;

    static bool is_available() noexcept;
    // Diagnostic counters: availability probes construct a throwaway platform.
    static std::size_t platform_construction_count() noexcept;
    static std::size_t availability_probe_count() noexcept;

    VulkanPlatform(const VulkanPlatform &) = delete;
    VulkanPlatform &operator=(const VulkanPlatform &) = delete;

    const VulkanDeviceInfo &device_info() const;
    uint32_t api_version() const;
    VkPhysicalDevice physical_device() const;
    VkDevice device() const;
    VkQueue compute_queue() const;
    VkCommandPool command_pool() const;
    VulkanCompute &compute() const;
    // Serializes every use of the shared compute queue and command pool.
    std::mutex &queue_mutex() const;
    // Serializes synchronous transfers that may reuse the shared staging buffer.
    std::mutex &transfer_mutex() const;
    void wait_for_transfer() const;
    // Waits for submitted work and returns with the ordered queue mutex held;
    // callers keep it through direct host-visible memory access.
    std::unique_lock<std::mutex> acquire_host_transfer_lock() const;
    // Exposes lifecycle invariants to native tests.
    std::size_t pending_transfer_count() const;
    std::size_t pending_compute_count() const;
    std::size_t compute_dispatch_count() const;
    std::size_t compute_submitted_count() const;
    std::size_t compute_completed_count() const;
    std::size_t compute_wait_count() const;
    void record_compute_submitted() const;
    void record_compute_completed() const;
    void record_compute_wait() const;
    VulkanExecutionCounterSnapshot execution_counter_snapshot() const;
    void reset_execution_counters() const;
    std::size_t explicit_transfer_count() const;
    void record_explicit_transfer() const;
    // Records an implicit CPU fallback, rejecting it when strict mode is on.
    void record_fallback() const;
    void set_strict_mode(bool enabled) const;
    bool strict_mode() const;
    std::size_t vulkan_copy_count() const;
    void record_vulkan_copy() const;
    // Counts recorded vkCmdCopyBuffer commands, distinct from logical transfers.
    std::size_t copy_command_count() const;
    void record_copy_command() const;
    std::size_t transfer_operation_count() const;
    std::size_t transfer_submission_count() const;
    std::size_t transfer_completion_count() const;
    std::size_t transfer_wait_count() const;
    void record_transfer_operation() const;
    void copy_buffers_sync(const std::vector<VulkanBufferCopy> &copies) const;
    void copy_buffer_sync(VkBuffer source, VkBuffer destination, VkDeviceSize size,
                          VkDeviceSize source_offset = 0,
                          VkDeviceSize destination_offset = 0) const;
    void fill_buffer_sync(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                          uint32_t data) const;
    void copy_buffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) const;
    VulkanBuffer &staging_buffer(VkDeviceSize size) const;
    VulkanBufferPool &buffer_pool() const { return buffer_pool_; }
    // Reserves a transfer slot (flushing an open recording and waiting under capacity
    // pressure), THEN allocates exclusive host-visible staging. Call with no queue,
    // transfer or execution lock held. Never aliases staging_buffer().
    VulkanStagingTransfer reserve_transfer(VkDeviceSize bytes) const;
    // No locks held by caller. Reservation pressure flushes the shared compute
    // lifecycle. Pinned routes reserve only a slot, not a staging allocation.
    VulkanTransferReservation reserve_transfer_slot() const;
    // Host maintenance is unlocked; host records attach→record→submit under the
    // queue lock. D2D uses the compute lifecycle/lease callbacks, id 0 and no slot.
    VulkanCompletionId enqueue_async_copy(VulkanAsyncCopyRequest &&request) const;
    // Definition exists ONLY in the native transfer test translation unit. Keep
    // this declaration unconditional so the platform class is ODR-identical.
    VulkanCompletionId enqueue_async_copy_for_testing(
        VulkanAsyncCopyRequest &&request,
        const std::function<void(VkCommandBuffer)> &record_override) const;
    VulkanTimingSnapshot timing_snapshot() const;
    void reset_timing() const;
    void record_timing(VulkanTimingCategory category, double seconds) const;
    void record_buffer_created(VkDeviceSize bytes) const;
    bool validation_enabled() const;
    bool supports_bool_pointwise() const;
    bool supports_formatter_double() const;
    VulkanExecutionContext &execution_context() const;
    bool query_execution() const;
    void synchronize_execution() const;
    pytorch_vulkan::VulkanQuiescence lifecycle_snapshot() const;
    void synchronize_execution_until(pytorch_vulkan::VulkanHostTime,
                                    const pytorch_vulkan::VulkanHostClock &) const;
    void destroy_empty_native_services();
    VulkanShaderRegistry &shader_registry() const;
    VulkanPipelineCache &pipeline_cache() const;
    PipelineCacheSnapshot pipeline_cache_snapshot() const;
    void mark_device_lost(VkResult result) const;
    bool device_lost() const;
    void throw_if_device_lost() const;
    VulkanLiveResourceSnapshot live_resource_snapshot() const;
    void record_allocation_created() const;
    void record_allocation_destroyed() const;
    void record_pinned_host_allocation_created() const;
    void record_pinned_host_allocation_destroyed() const;
    bool timestamp_queries_supported() const;
    std::string timestamp_query_support_reason() const;
    std::vector<VulkanTimestampSample> timestamp_samples() const;
    void reset_timestamp_samples() const;
    std::size_t timestamp_query_capacity() const;
    std::size_t timestamp_query_in_use() const;
    bool timestamp_query_quarantined() const;
    bool async_execution_enabled() const;
    // Test-only observation hold, never a GPU wait/event. While held tests may
    // only enqueue, query and drop references; release BEFORE blocking public
    // operations/host access (host acquisition otherwise repeats indefinitely).
    void set_completion_hold_for_testing(bool hold) const;
    std::size_t completion_hold_expiry_count_for_testing() const;
    std::size_t execution_fence_wait_count() const;
    std::size_t transfer_reservation_wait_count() const;

  private:
    using PendingTransferResources = VulkanPendingTransferResources;

    void cleanup() noexcept;
    bool
    record_copy_in_training_step(const std::vector<VulkanBufferCopy> &copies) const;
    friend class VulkanCompute;
    friend class VulkanExecutionContext;
    VulkanExecutionOps counting_execution_ops(VulkanExecutionOps ops) const;
    bool completion_held() const;
    void wait_completion_hold() const;
    bool expire_completion_hold_locked() const;
    VulkanCompletionId enqueue_async_copy_impl(
        VulkanAsyncCopyRequest &&request,
        const std::function<void(VkCommandBuffer)> &record_override) const;
    static constexpr unsigned kCompletionHoldMaxMs = 20000;

    // Declared before services so host accounting outlives their destruction.
    mutable pytorch_vulkan::VulkanRuntimeLifecycle runtime_lifecycle_{
        pytorch_vulkan::vulkan_host_clock()};
    VkInstance instance_ = VK_NULL_HANDLE;
    mutable std::unique_ptr<VulkanCompute> compute_;
    mutable std::unique_ptr<VulkanExecutionContext> execution_;
    mutable std::unique_ptr<VulkanShaderRegistry> shader_registry_;
    mutable std::unique_ptr<VulkanPipelineCache> pipeline_cache_;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    bool async_execution_enabled_ = false;
    bool native_services_destroyed_ = false;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    bool validation_enabled_ = false;
    bool bool_pointwise_supported_ = false;
    bool formatter_double_supported_ = false;
    VulkanDeviceInfo device_info_;
    uint32_t api_version_ = VK_API_VERSION_1_1;
    mutable std::vector<PendingTransferResources> pending_transfer_resources_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex transfer_mutex_;
    mutable std::atomic<std::size_t> explicit_transfer_count_{0};
    mutable std::atomic<std::size_t> vulkan_copy_count_{0};
    mutable std::atomic<std::size_t> fallback_count_{0};
    mutable std::atomic<bool> strict_mode_{false};
    mutable std::atomic<std::size_t> copy_command_count_{0};
    mutable std::atomic<std::size_t> transfer_operation_count_{0};
    mutable std::atomic<std::size_t> transfer_submission_count_{0};
    mutable std::atomic<std::size_t> transfer_completion_count_{0};
    mutable std::atomic<std::size_t> transfer_wait_count_{0};
    mutable std::atomic<std::size_t> compute_submitted_count_{0};
    mutable std::atomic<std::size_t> compute_completed_count_{0};
    mutable std::atomic<std::size_t> compute_wait_count_{0};
    mutable std::atomic<int> device_loss_result_{static_cast<int>(VK_SUCCESS)};
    mutable std::atomic<std::size_t> live_allocation_count_{0};
    mutable std::atomic<std::size_t> live_pinned_host_allocation_count_{0};
    // Remaining injected exclusive-staging allocation failures (fixture seam, zero
    // in production). Each wrapper reserve consumes at most one unit.
    mutable std::atomic<unsigned> staging_allocation_failures_{0};
    mutable std::atomic<std::size_t> execution_fence_wait_count_{0};
    mutable std::atomic<std::size_t> transfer_reservation_wait_count_{0};
    mutable std::atomic<bool> completion_hold_{false};
    mutable std::mutex completion_hold_mutex_;
    mutable std::condition_variable completion_hold_cv_;
    mutable std::chrono::steady_clock::time_point completion_hold_deadline_{};
    mutable std::size_t completion_hold_expiry_count_ = 0;
    mutable std::unique_ptr<VulkanBuffer> staging_buffer_;
    mutable VulkanBufferPool buffer_pool_;
    void destroy_device() const {
        VulkanBufferPool::destroy(device_, buffer_pool_.drain());
        vkDestroyDevice(device_, nullptr);
    }
    mutable VulkanTimingCounters timing_;
};

namespace pytorch_vulkan {

namespace testing {
bool candidate_selection_falls_back() noexcept;
}

// A forked child cannot safely reuse Vulkan objects created by its parent.
bool inherited_fork_state() noexcept;
void register_fork_state_handler();
void ensure_process_local_vulkan();

std::shared_ptr<VulkanPlatform> platform();

// Real queue/execution/reservation snapshot and empty-only native teardown.
VulkanLifecycleRoot make_vulkan_lifecycle_root(std::shared_ptr<VulkanPlatform>);

} // namespace pytorch_vulkan
