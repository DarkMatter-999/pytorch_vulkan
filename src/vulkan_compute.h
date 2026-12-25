#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

class VulkanPlatform;
class VulkanBuffer;
class DescriptorArena;
struct DescriptorArenaSnapshot;
#include "vulkan_tensor_layout.h"

using pytorch_vulkan::VulkanTensorLayout;

namespace pytorch_vulkan {
struct VulkanQuiescence;
struct VulkanConvolutionGeometry {
    uint32_t stride_height = 1;
    uint32_t stride_width = 1;
    uint32_t padding_height = 1;
    uint32_t padding_width = 1;
    uint32_t dilation_height = 1;
    uint32_t dilation_width = 1;
    uint32_t groups = 1;
};
} // namespace pytorch_vulkan

struct VulkanPooling2dGeometry {
    uint32_t batch, channels, height, width, out_height, out_width;
    uint32_t kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w;
    uint32_t dilation_h, dilation_w;
    bool count_include_pad;
    bool has_divisor;
    uint32_t divisor;
};

// Push-constant bytes of nll_loss.comp (13 uint32 members; see nll_loss.cpp).
inline constexpr uint32_t kNllLossPushConstantBytes = 52;

struct VulkanInterpolation2dGeometry {
    uint32_t batch, channels, in_height, in_width, out_height, out_width;
    float scale_h, scale_w;
    bool align_corners;
};

// Push constants of transformer.comp.
struct TransformerParams {
    uint32_t operation = 0;
    uint32_t count = 0;
    uint32_t a_offset = 0;
    uint32_t b_offset = 0;
    uint32_t out_offset = 0;
    uint32_t dim0 = 0;
    uint32_t dim1 = 0;
    uint32_t dim2 = 0;
    int32_t start = 0;
    int32_t step = 0;
};

/// Push constants of elementwise.comp.
struct ElementwiseParams {
    uint32_t count;
    uint32_t offset;
    uint32_t operation;
    float a;
    float b;
    float c;
    uint32_t second_offset;
    uint32_t seed_low;
    uint32_t seed_high;
    uint32_t call_low;
    uint32_t call_high;
};

/// Push constants of select.comp.
struct SelectParams {
    uint32_t count;
    uint32_t operation;
    uint32_t flags;
    uint32_t a_offset;
    uint32_t b_offset;
    uint32_t mask_offset;
    float a_scalar;
    float b_scalar;
};

/// Push constants of integer.comp.
struct IntegerParams {
    uint32_t count, operation, a_type, b_type, out_type, flags;
    uint32_t a_offset, b_offset, c_offset, line_length, inner;
    uint32_t a_low, a_high, b_low, b_high;
};

class VulkanCompute final {
  public:
    explicit VulkanCompute(const VulkanPlatform &platform);
    ~VulkanCompute();

    VulkanCompute(const VulkanCompute &) = delete;
    VulkanCompute &operator=(const VulkanCompute &) = delete;

    void add(VkBuffer lhs, const VulkanTensorLayout &lhs_layout, VkBuffer rhs,
             const VulkanTensorLayout &rhs_layout, VkBuffer output,
             const VulkanTensorLayout &output_layout) const;
    void tensor_tensor(VkBuffer lhs, const VulkanTensorLayout &lhs_layout, VkBuffer rhs,
                       const VulkanTensorLayout &rhs_layout, VkBuffer output,
                       const VulkanTensorLayout &output_layout, uint32_t operation = 0,
                       bool bool_dtype = false, float alpha = 1.0F) const;
    void tensor_scalar(VkBuffer tensor, const VulkanTensorLayout &tensor_layout,
                       VkBuffer output, const VulkanTensorLayout &output_layout,
                       float scalar, uint32_t operation = 0,
                       bool bool_dtype = false, float alpha = 1.0F) const;
    void scalar_tensor(float scalar, VkBuffer tensor,
                        const VulkanTensorLayout &tensor_layout, VkBuffer output,
                        const VulkanTensorLayout &output_layout, uint32_t operation = 0,
                        bool bool_dtype = false, float alpha = 1.0F) const;
    void scalar_tensor_alias(float scalar, VkBuffer tensor,
                             const VulkanTensorLayout &tensor_layout, VkBuffer output,
                             const VulkanTensorLayout &output_layout,
                             uint32_t operation = 0, bool bool_dtype = false) const;
    void integer(const VulkanBuffer *const *inputs,
                 const VulkanTensorLayout *const *input_layouts, const VulkanBuffer &output,
                 const VulkanTensorLayout &output_layout, const IntegerParams &params,
                 uint32_t invocations) const;
    void select(const VulkanBuffer *const *inputs,
                const VulkanTensorLayout *const *input_layouts, const VulkanBuffer &output,
                const VulkanTensorLayout &output_layout, const SelectParams &params) const;
    void elementwise(const VulkanBuffer *const *inputs,
                     const VulkanTensorLayout *const *input_layouts,
                     const VulkanBuffer &output, const VulkanTensorLayout &output_layout,
                     const ElementwiseParams &params) const;
    void unary(VkBuffer input, const VulkanTensorLayout &input_layout, VkBuffer output,
               const VulkanTensorLayout &output_layout, uint32_t operation,
               bool bool_dtype = false) const;
    void unary_alias(VkBuffer input, const VulkanTensorLayout &input_layout,
                     VkBuffer output, const VulkanTensorLayout &output_layout,
                     uint32_t operation, bool bool_dtype = false) const;
    void fill_alias(VkBuffer input, const VulkanTensorLayout &input_layout,
                    VkBuffer output, const VulkanTensorLayout &output_layout,
                    float scalar) const;
    void reduction_masked_fill(VkBuffer mask, const VulkanTensorLayout &mask_layout,
                               VkBuffer value, const VulkanTensorLayout &value_layout,
                               VkBuffer output, const VulkanTensorLayout &output_layout) const;
    void reduction_bool_count(VkBuffer input, const VulkanTensorLayout &input_layout,
                               VkBuffer output, const VulkanTensorLayout &output_layout) const;
    void scan_copy(VkBuffer input, const VulkanTensorLayout &input_layout,
                   VkBuffer output, const VulkanTensorLayout &output_layout,
                   uint32_t parameter, bool reverse) const;
    void nonzero(VkBuffer input, const VulkanTensorLayout &input_layout,
                 VkBuffer output, const VulkanTensorLayout &output_layout,
                 bool coordinates) const;
    void reduction_div_long(VkBuffer input, const VulkanTensorLayout &input_layout,
                            VkBuffer divisor, const VulkanTensorLayout &divisor_layout,
                            VkBuffer output, const VulkanTensorLayout &output_layout) const;
    void comparison_scalar(VkBuffer input, const VulkanTensorLayout &input_layout,
                           VkBuffer output, const VulkanTensorLayout &output_layout,
                           float scalar, bool equal = false) const;
    void comparison_tensor(VkBuffer lhs, const VulkanTensorLayout &lhs_layout,
                           VkBuffer rhs, const VulkanTensorLayout &rhs_layout,
                           VkBuffer output, const VulkanTensorLayout &output_layout,
                            uint32_t operation = 0) const;
    void isfinite(VkBuffer input, const VulkanTensorLayout &input_layout,
                  VkBuffer output, const VulkanTensorLayout &output_layout) const;
    void masked_select_count(VkBuffer input, VkBuffer mask, VkBuffer counter,
                             uint32_t element_count) const;
    void masked_select_compact(VkBuffer input, VkBuffer mask, VkBuffer output,
                               VkBuffer counter, uint32_t element_count,
                               uint32_t output_count) const;
    void tensor_tensor_alias(VkBuffer lhs, const VulkanTensorLayout &lhs_layout,
                             VkBuffer rhs, const VulkanTensorLayout &rhs_layout,
                             VkBuffer output, const VulkanTensorLayout &output_layout,
                             uint32_t operation = 0, bool bool_dtype = false,
                             float alpha = 1.0F) const;
    void tensor_scalar_alias(VkBuffer tensor, const VulkanTensorLayout &tensor_layout,
                             VkBuffer output, const VulkanTensorLayout &output_layout,
                             float scalar, uint32_t operation = 0,
                             bool bool_dtype = false) const;
    void compound_tensor_tensor_alias(
        VkBuffer self, const VulkanTensorLayout &self_layout, VkBuffer tensor1,
        const VulkanTensorLayout &tensor1_layout, VkBuffer tensor2,
        const VulkanTensorLayout &tensor2_layout, VkBuffer output,
        const VulkanTensorLayout &output_layout, float value, uint32_t operation) const;
    void reduction(VkBuffer input, const VulkanTensorLayout &input_layout,
                   VkBuffer output, const VulkanTensorLayout &output_layout,
                   uint32_t reduce_mask, uint32_t reduce_numel, uint32_t output_numel,
                   uint32_t operation, uint32_t reduce_dim = 0) const;
    void reduction_backward(
        const VulkanBuffer *input, const VulkanTensorLayout &input_layout,
        const VulkanBuffer *forward, const VulkanTensorLayout &forward_layout,
        const VulkanBuffer *grad_output, const VulkanTensorLayout &grad_output_layout,
        const VulkanBuffer *grad_input, const VulkanTensorLayout &grad_input_layout,
        uint32_t reduce_mask, uint32_t reduce_numel, uint32_t reduce_dim,
        uint32_t operation, bool keepdim) const;
    void mse_loss(const VulkanBuffer *input, const VulkanTensorLayout &input_layout,
                  const VulkanBuffer *target, const VulkanTensorLayout &target_layout,
                  const VulkanBuffer *aux, const VulkanTensorLayout &aux_layout,
                  const VulkanBuffer *output, const VulkanTensorLayout &output_layout,
                  uint32_t element_count, uint32_t reduction, bool backward) const;
    void argmax(VkBuffer input, const VulkanTensorLayout &input_layout, VkBuffer output,
                const VulkanTensorLayout &output_layout, uint32_t dim,
                uint32_t reduce_size, uint32_t output_numel) const;
    void broadcast(VkBuffer input, const VulkanTensorLayout &input_layout,
                   VkBuffer output, const VulkanTensorLayout &output_layout,
                   uint32_t output_numel, float scale) const;
    // Pure metadata/device-limit validation, shared with broadcast dispatch.
    void validate_broadcast_preflight(const VulkanTensorLayout &input_layout,
                                      const VulkanTensorLayout &output_layout,
                                      uint32_t output_numel) const;
    void linear(VkBuffer input, VkBuffer weight, VkBuffer bias, VkBuffer output,
                const VulkanTensorLayout &input_layout,
                const VulkanTensorLayout &weight_layout,
                const VulkanTensorLayout &bias_layout,
                const VulkanTensorLayout &output_layout, uint32_t rows,
                uint32_t features, uint32_t outputs, bool transposed_weight = false,
                bool has_bias = true, uint32_t operation = 0) const;
    void gemm(VkBuffer a, const VulkanTensorLayout &a_layout, VkBuffer b,
              const VulkanTensorLayout &b_layout, VkBuffer c,
              const VulkanTensorLayout &c_layout, VkBuffer output,
              const VulkanTensorLayout &output_layout, VkBuffer bias,
              const VulkanTensorLayout &bias_layout, uint32_t m, uint32_t n, uint32_t k,
              float alpha = 1.0F, float beta = 0.0F, bool has_bias = false,
               uint32_t batch_count = 0, uint32_t batch_stride_a = 0,
                uint32_t batch_stride_b = 0, uint32_t batch_stride_c = 0,
                uint32_t batch_stride_d = 0, bool relu = false) const;
    void validate_gemm_preflight(const VulkanTensorLayout &a_layout,
                                 const VulkanTensorLayout &b_layout,
                                 const VulkanTensorLayout &output_layout, uint32_t m,
                                 uint32_t n, uint32_t k,
                                 bool allow_transposed_a = false,
                                 uint32_t batch_count = 0,
                                 uint32_t batch_stride_a = 0,
                                 uint32_t batch_stride_b = 0,
                                 uint32_t batch_stride_output = 0,
                                 const VulkanTensorLayout *c_layout = nullptr) const;
    void rnn_sequence(VkBuffer input, VkBuffer weight, VkBuffer recurrent_weight,
                      VkBuffer bias, VkBuffer output, uint32_t batch,
                      uint32_t sequence, uint32_t input_dimension,
                      uint32_t hidden_dimension) const;
    void rnn_sequence_backward(
        VkBuffer input, VkBuffer weight, VkBuffer recurrent_weight, VkBuffer bias,
        VkBuffer output, VkBuffer gradient_output, VkBuffer gradient_input,
        VkBuffer partial_input_weight, VkBuffer partial_recurrent_weight,
        VkBuffer partial_bias, VkBuffer gradient_weight, VkBuffer gradient_recurrent_weight,
        VkBuffer gradient_bias, uint32_t batch, uint32_t sequence,
        uint32_t input_dimension, uint32_t hidden_dimension) const;
    void validate_rnn_sequence(uint32_t batch, uint32_t sequence,
                               uint32_t input_dimension,
                               uint32_t hidden_dimension) const;
    void validate_rnn_sequence_backward(uint32_t batch, uint32_t sequence,
                                        uint32_t input_dimension,
                                        uint32_t hidden_dimension) const;
    static void validate_rnn_sequence_limits(uint32_t batch, uint32_t sequence,
                                             uint32_t input_dimension,
                                             uint32_t hidden_dimension,
                                             VkDeviceSize max_storage_buffer_range,
                                             uint32_t max_compute_workgroup_count_x);
    static void validate_rnn_sequence_backward_limits(
        uint32_t batch, uint32_t sequence, uint32_t input_dimension,
        uint32_t hidden_dimension, VkDeviceSize max_storage_buffer_range,
        uint32_t max_compute_workgroup_count_x);
    void linear_relu_backward_input(VkBuffer, VkBuffer, VkBuffer, VkBuffer,
                                    const VulkanTensorLayout &,
                                    const VulkanTensorLayout &,
                                    const VulkanTensorLayout &,
                                    const VulkanTensorLayout &, uint32_t, uint32_t,
                                    uint32_t) const;
    void linear_relu_backward_weight(VkBuffer, VkBuffer, VkBuffer, VkBuffer,
                                     const VulkanTensorLayout &,
                                     const VulkanTensorLayout &,
                                     const VulkanTensorLayout &,
                                     const VulkanTensorLayout &, uint32_t, uint32_t,
                                     uint32_t) const;
    void linear_relu_backward_bias(VkBuffer, VkBuffer, VkBuffer,
                                   const VulkanTensorLayout &,
                                   const VulkanTensorLayout &,
                                   const VulkanTensorLayout &, uint32_t,
                                   uint32_t) const;
    // Records the shared multi-output backward invocation.  The shader and
    // operator integration are intentionally supplied by a later task.
    void linear_relu_backward(
        const VulkanBuffer *grad_output, const VulkanTensorLayout &grad_output_layout,
        const VulkanBuffer *input, const VulkanTensorLayout &input_layout,
        const VulkanBuffer *weight, const VulkanTensorLayout &weight_layout,
        const VulkanBuffer *activation, const VulkanTensorLayout &activation_layout,
        const VulkanBuffer *d_input, const VulkanTensorLayout &d_input_layout,
        const VulkanBuffer *d_weight, const VulkanTensorLayout &d_weight_layout,
        const VulkanBuffer *d_bias, const VulkanTensorLayout &d_bias_layout,
        uint32_t rows, uint32_t features, uint32_t outputs) const;
    void convolution(VkBuffer input, VkBuffer weight, VkBuffer bias, VkBuffer output,
                     const VulkanTensorLayout &input_layout,
                     const VulkanTensorLayout &weight_layout,
                     const VulkanTensorLayout &bias_layout,
                     const VulkanTensorLayout &output_layout, uint32_t operation,
                     uint32_t kernel_height, uint32_t kernel_width,
                     pytorch_vulkan::VulkanConvolutionGeometry geometry,
                     bool has_bias) const;
    void validate_convolution_dispatch(VkDeviceSize input_bytes,
                                       VkDeviceSize weight_bytes,
                                       VkDeviceSize bias_bytes,
                                       VkDeviceSize output_bytes,
                                       uint32_t output_numel,
                                       bool workgroup_per_output) const;
    void pooling(VkBuffer input, VkBuffer output,
                 const VulkanTensorLayout &input_layout,
                 const VulkanTensorLayout &output_layout, uint32_t batch,
                 uint32_t channels, uint32_t height, uint32_t width,
                 uint32_t operation = 0) const;
    // General 2-D pooling, operations 2-6 of pooling.comp (see pooling.cpp).
    // `indices`/`flags` may be VK_NULL_HANDLE for operations that do not use
    // them; the descriptor set is then padded with `input`.
    void pooling2d(uint32_t operation, VkBuffer input, VkBuffer output,
                   VkBuffer indices, VkBuffer flags,
                   const VulkanTensorLayout &input_layout,
                   const VulkanTensorLayout &output_layout,
                   const VulkanTensorLayout *indices_layout, VkDeviceSize flags_bytes,
                   const VulkanPooling2dGeometry &geometry,
                   uint32_t invocations) const;
    // 2-D interpolation, operations 0-5 of interpolation.comp (see interpolation.cpp).
    void interpolate2d(uint32_t operation, VkBuffer input, VkBuffer output,
                       const VulkanTensorLayout &input_layout,
                       const VulkanTensorLayout &output_layout,
                       const VulkanInterpolation2dGeometry &geometry,
                       uint32_t invocations) const;
    void compute_multi_output(const VulkanBuffer *const *inputs,
                              const VulkanTensorLayout *const *input_layouts,
                              const VulkanBuffer *const *outputs,
                              const VulkanTensorLayout *const *output_layouts,
                              uint32_t input_count, uint32_t output_count,
                              uint32_t invocation_count, const void *params,
                              uint32_t params_size, bool nll_loss) const;
    // Two inputs (bindings 0, 1) and two outputs (bindings 2, 3).
    void transformer(const VulkanBuffer *const *inputs,
                     const VulkanTensorLayout *const *input_layouts,
                     const VulkanBuffer *const *outputs,
                     const VulkanTensorLayout *const *output_layouts,
                     const TransformerParams &params) const;
    void f32_to_double(VkBuffer input, VkBuffer output, VkDeviceSize input_bytes,
                       VkDeviceSize output_bytes, uint32_t element_count) const;
    void formatter_double(VkBuffer input, VkBuffer rhs, VkBuffer output,
                          VkDeviceSize input_bytes, VkDeviceSize rhs_bytes,
                          VkDeviceSize output_bytes, uint32_t element_count,
                          uint32_t operation, double scalar, uint32_t output_numel,
                          bool bool_output = false) const;
    std::size_t dispatch_count() const;
    void reset_dispatch_count() const;
    std::size_t submission_count() const;
    void reset_submission_count() const;
    std::size_t descriptor_pool_creation_count() const;
    std::size_t descriptor_set_allocation_count() const;
    std::size_t descriptor_set_reuse_count() const;
    std::size_t live_descriptor_pool_count() const;
    std::size_t live_descriptor_set_count() const;
    void invalidate_device_loss() const;
    DescriptorArenaSnapshot descriptor_arena_snapshot() const;
    void destroy_empty_native_descriptor_services(const pytorch_vulkan::VulkanQuiescence &) const;
    std::size_t pipeline_count() const;
    std::size_t shader_module_count() const;
    void cat_gather(VkBuffer input, VkDeviceSize input_range, VkBuffer output,
                    VkDeviceSize output_range, const std::array<uint32_t, 21>&,
                    uint32_t input_numel) const;
    void validate_cat_gather(VkDeviceSize input_range, VkDeviceSize output_range,
                             uint32_t input_numel) const;
    VkDeviceSize cat_max_storage_buffer_range() const { return max_storage_buffer_range_; }
    uint32_t cat_max_workgroup_count_x() const { return max_compute_workgroup_count_x_; }
    void reset_descriptor_resource_counters() const;
    void begin_training_step() const;
    void end_training_step() const;
    void cancel_training_step() const;
    bool training_step_active() const;
    void flush_recording() const;
    // Caller owns VulkanPlatform::queue_mutex(); device phase only.
    void flush_recording_locked() const;
    void test_inject_recording_failure() const;
    void test_inject_pre_dispatch_failure() const;

  private:
    // The internal async-copy engine shares this exact admission/finish/error
    // lifecycle and eager bound. No second batching counter or public hook.
    friend class VulkanPlatform;
    uint32_t validate_dispatch_extra_limits(
        VkDeviceSize input_bytes, VkDeviceSize output_bytes, uint32_t params_size,
        uint32_t output_numel, VkDeviceSize metadata_size,
        bool one_workgroup_per_output = false) const;
    void dispatch(uint32_t mode, VkBuffer lhs, const VulkanTensorLayout *lhs_layout,
                  VkBuffer rhs, const VulkanTensorLayout *rhs_layout, VkBuffer output,
                    const VulkanTensorLayout &output_layout, float scalar,
                    uint32_t operation, bool exact_alias, bool bool_dtype,
                    bool bool_output = false, VkDeviceSize lhs_offset = 0,
                    VkDeviceSize output_offset = 0, float alpha = 1.0F) const;
    void dispatch_compound(VkBuffer self, const VulkanTensorLayout &self_layout,
                           VkBuffer tensor1, const VulkanTensorLayout &tensor1_layout,
                           VkBuffer tensor2, const VulkanTensorLayout &tensor2_layout,
                           VkBuffer output, const VulkanTensorLayout &output_layout,
                           float value, uint32_t operation) const;
    void dispatch_pooling(VkBuffer input, VkBuffer output, VkBuffer indices,
                          VkBuffer flags, VkDeviceSize input_bytes,
                          VkDeviceSize output_bytes, VkDeviceSize indices_bytes,
                          VkDeviceSize flags_bytes, const void *params,
                          uint32_t params_size, uint32_t invocations,
                          const void *metadata, VkDeviceSize metadata_size) const;
    void dispatch_interpolation(VkBuffer input, VkBuffer output, VkDeviceSize input_bytes,
                                VkDeviceSize output_bytes, const void *params,
                                uint32_t params_size, uint32_t invocations,
                                const void *metadata, VkDeviceSize metadata_size) const;
    void dispatch_extra(VkBuffer input, VkBuffer output, VkDeviceSize input_bytes,
                        VkDeviceSize output_bytes, VkPipeline pipeline,
                        VkPipelineLayout pipeline_layout,
                        VkDescriptorSetLayout descriptor_layout, const void *params,
                         uint32_t params_size, uint32_t output_numel,
                         const void *metadata = nullptr,
                         VkDeviceSize metadata_size = 0,
                         bool one_workgroup_per_output = false) const;
    void dispatch_formatter(VkBuffer input, VkBuffer rhs, VkBuffer output,
                            VkDeviceSize input_bytes, VkDeviceSize rhs_bytes,
                            VkDeviceSize output_bytes, const void *params,
                            uint32_t params_size, uint32_t output_numel,
                            bool bool_output) const;
    void dispatch_model(VkBuffer input, VkBuffer weight, VkBuffer bias, VkBuffer output,
                        VkDeviceSize input_bytes, VkDeviceSize weight_bytes,
                        VkDeviceSize bias_bytes, VkDeviceSize output_bytes,
                        const void *params, uint32_t params_size, uint32_t output_numel,
                        VkPipeline pipeline = VK_NULL_HANDLE,
                         VkPipelineLayout pipeline_layout = VK_NULL_HANDLE,
                         VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE,
                         const void *metadata = nullptr,
                         VkDeviceSize metadata_size = 0,
                         bool workgroup_per_output = false) const;
    void dispatch_multi_output(const VulkanBuffer *const *inputs,
                               const VulkanTensorLayout *const *input_layouts,
                               const VulkanBuffer *const *outputs,
                               const VulkanTensorLayout *const *output_layouts,
                               const void *params, uint32_t params_size,
                               const void *metadata, VkDeviceSize metadata_size,
                               VkPipeline pipeline, VkPipelineLayout pipeline_layout,
                               VkDescriptorSetLayout descriptor_layout,
                               uint32_t invocation_count, uint32_t input_count = 4,
                               uint32_t output_count = 3,
                                uint32_t descriptor_capacity = 0,
                                bool initialize_unused_bindings = false) const;
    void dispatch_masked(VkBuffer input, VkBuffer mask, VkBuffer output,
                         VkBuffer counter, uint32_t element_count,
                         VkDeviceSize output_bytes, VkPipeline pipeline,
                         VkPipelineLayout pipeline_layout,
                         VkDescriptorSetLayout descriptor_layout,
                         uint32_t descriptor_count) const;
    void record_dispatch(const char *scope = "operator") const;
    void record_dispatch_command(VkCommandBuffer command_buffer, uint32_t groups_x,
                                 uint32_t groups_y, uint32_t groups_z) const;
    void finish_dispatch() const;
    void cancel_recording() const;
    [[noreturn]] void fail_recording(const char *operation,
                                    const std::exception &error) const;
    void throw_if_pending_batch_failure() const;
    VkDescriptorSet acquire_descriptor_set(VkDescriptorSetLayout descriptor_layout,
                                           uint32_t descriptor_count,
                                           uint32_t pool_capacity = 64) const;
    const VulkanPlatform &platform_;
    VkDevice device_ = VK_NULL_HANDLE;
    std::unique_ptr<DescriptorArena> descriptor_arena_;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layouts_[11]{};
    VkPipelineLayout pipeline_layouts_[11]{};
    VkShaderModule shader_modules_[11]{};
    VkPipeline pipelines_[11]{};
    VkDescriptorSetLayout compound_descriptor_layouts_[2]{};
    VkPipelineLayout compound_pipeline_layouts_[2]{};
    VkShaderModule compound_shader_modules_[2]{};
    VkPipeline compound_pipelines_[2]{};
    VkDescriptorSetLayout reduction_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout reduction_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule reduction_shader_ = VK_NULL_HANDLE;
    VkPipeline reduction_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout reduction_backward_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout reduction_backward_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule reduction_backward_shader_ = VK_NULL_HANDLE;
    VkPipeline reduction_backward_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout loss_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout loss_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule loss_shader_ = VK_NULL_HANDLE;
    VkPipeline loss_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout indexing_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout indexing_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule indexing_shader_ = VK_NULL_HANDLE;
    VkPipeline indexing_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout broadcast_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout broadcast_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule broadcast_shader_ = VK_NULL_HANDLE;
    VkPipeline broadcast_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout model_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout model_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule model_shader_ = VK_NULL_HANDLE;
    VkPipeline model_pipeline_ = VK_NULL_HANDLE;
    // Kept separate from model_* to preserve the existing five-binding ABI.
    VkDescriptorSetLayout backward_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout backward_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule backward_shader_ = VK_NULL_HANDLE;
    VkPipeline backward_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout convolution_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout convolution_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule convolution_shader_ = VK_NULL_HANDLE;
    VkPipeline convolution_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pooling_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pooling_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule pooling_shader_ = VK_NULL_HANDLE;
    VkPipeline pooling_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout interpolation_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout interpolation_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule interpolation_shader_ = VK_NULL_HANDLE;
    VkPipeline interpolation_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout normalization_descriptor_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout elementwise_descriptor_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout select_op_descriptor_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout int_op_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout normalization_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout elementwise_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout select_op_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout int_op_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule normalization_shader_ = VK_NULL_HANDLE;
    VkShaderModule elementwise_shader_ = VK_NULL_HANDLE;
    VkShaderModule select_op_shader_ = VK_NULL_HANDLE;
    VkShaderModule int_op_shader_ = VK_NULL_HANDLE;
    VkPipeline normalization_pipeline_ = VK_NULL_HANDLE;
    VkPipeline elementwise_pipeline_ = VK_NULL_HANDLE;
    VkPipeline select_op_pipeline_ = VK_NULL_HANDLE;
    VkPipeline int_op_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout nll_loss_descriptor_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout transformer_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout nll_loss_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout transformer_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule nll_loss_shader_ = VK_NULL_HANDLE;
    VkShaderModule transformer_shader_ = VK_NULL_HANDLE;
    VkPipeline nll_loss_pipeline_ = VK_NULL_HANDLE;
    VkPipeline transformer_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout masked_count_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout masked_count_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule masked_count_shader_ = VK_NULL_HANDLE;
    VkPipeline masked_count_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout masked_compact_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout masked_compact_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule masked_compact_shader_ = VK_NULL_HANDLE;
    VkPipeline masked_compact_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout f32_to_double_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout f32_to_double_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule f32_to_double_shader_ = VK_NULL_HANDLE;
    VkPipeline f32_to_double_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout formatter_double_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout formatter_double_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule formatter_double_shader_ = VK_NULL_HANDLE;
    VkPipeline formatter_double_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gemm_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout gemm_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule gemm_shader_ = VK_NULL_HANDLE;
    VkPipeline gemm_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout rnn_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout rnn_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule rnn_shader_ = VK_NULL_HANDLE;
    VkPipeline rnn_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cat_descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout cat_pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule cat_shader_ = VK_NULL_HANDLE;
    VkPipeline cat_pipeline_ = VK_NULL_HANDLE;
    VkDeviceSize max_storage_buffer_range_ = 0;
    uint32_t max_push_constants_size_ = 0;
    uint32_t max_compute_workgroup_count_x_ = 0;
    uint32_t max_compute_workgroup_count_y_ = 0;
    uint32_t max_compute_workgroup_count_z_ = 0;
    uint32_t max_compute_shared_memory_size_ = 0;
    mutable std::atomic<std::size_t> dispatch_count_{0};
    mutable std::atomic<std::size_t> submission_count_{0};
    mutable std::size_t descriptor_pool_baseline_ = 0;
    mutable std::size_t descriptor_allocation_baseline_ = 0;
    mutable std::size_t descriptor_reuse_baseline_ = 0;
    mutable bool training_step_ = false;
    mutable std::size_t eager_dispatches_ = 0;
    mutable bool current_dispatch_setup_ = false;
    mutable bool current_dispatch_recorded_ = false;
    mutable std::exception_ptr pending_batch_failure_;
};
