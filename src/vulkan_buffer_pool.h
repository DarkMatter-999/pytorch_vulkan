#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <vector>

// Freed VkBuffer/VkDeviceMemory pairs, reused by exact size. VulkanBuffer is only
// destroyed once the GPU can no longer reference it (retention and leases), so a
// buffer handed to the pool is safe to reuse. Contents are not preserved or
// cleared. PYTORCH_VULKAN_BUFFER_POOL_MB sets the limit (default 256, 0 disables).
class VulkanBufferPool {
  public:
    struct Entry {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkDeviceSize allocation_size = 0;
        VkMemoryPropertyFlags requested_properties = 0;
        VkMemoryPropertyFlags properties = 0;
        void *mapped = nullptr;
    };
    struct Snapshot {
        uint64_t hits;
        std::size_t buffers;
        VkDeviceSize bytes;
    };

    bool take(VkDeviceSize size, VkMemoryPropertyFlags requested, Entry &out) {
        std::scoped_lock lock(mutex_);
        for (auto entry = free_.rbegin(); entry != free_.rend(); ++entry) {
            if (entry->size == size && entry->requested_properties == requested) {
                out = *entry;
                bytes_ -= entry->allocation_size;
                free_.erase(std::next(entry).base());
                ++hits_;
                return true;
            }
        }
        return false;
    }

    // Returns false if the caller keeps ownership. Entries pushed out to make
    // room are returned in `evicted` for the caller to destroy.
    bool put(const Entry &entry, std::vector<Entry> &evicted) {
        std::scoped_lock lock(mutex_);
        if (entry.allocation_size > limit_)
            return false;
        free_.push_back(entry);
        bytes_ += entry.allocation_size;
        // Every entry is one device allocation; drivers limit how many may exist.
        while (bytes_ > limit_ || free_.size() > kMaximumBuffers) {
            evicted.push_back(free_.front());
            bytes_ -= free_.front().allocation_size;
            free_.pop_front();
        }
        return true;
    }

    // Removes everything, for teardown or to recover from a failed allocation.
    std::vector<Entry> drain() {
        std::scoped_lock lock(mutex_);
        std::vector<Entry> entries(free_.begin(), free_.end());
        free_.clear();
        bytes_ = 0;
        return entries;
    }

    Snapshot snapshot() const {
        std::scoped_lock lock(mutex_);
        return {hits_, free_.size(), bytes_};
    }

    static void destroy(VkDevice device, const std::vector<Entry> &entries) {
        for (const Entry &entry : entries) {
            if (entry.mapped != nullptr)
                vkUnmapMemory(device, entry.memory);
            vkDestroyBuffer(device, entry.buffer, nullptr);
            vkFreeMemory(device, entry.memory, nullptr);
        }
    }

  private:
    static constexpr std::size_t kMaximumBuffers = 1024;

    static VkDeviceSize configured_limit() {
        const char *value = std::getenv("PYTORCH_VULKAN_BUFFER_POOL_MB");
        const unsigned long long megabytes =
            value != nullptr ? std::strtoull(value, nullptr, 10) : 256ULL;
        return static_cast<VkDeviceSize>(megabytes) * 1024 * 1024;
    }

    mutable std::mutex mutex_;
    std::deque<Entry> free_;
    VkDeviceSize bytes_ = 0;
    uint64_t hits_ = 0;
    const VkDeviceSize limit_ = configured_limit();
};
