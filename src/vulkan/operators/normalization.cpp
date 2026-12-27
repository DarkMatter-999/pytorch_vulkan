#include "normalization.h"
#include "half.h"

#include "capability.h"
#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"

#include <ATen/native/layer_norm.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>

namespace pytorch_vulkan {
namespace {
// The kernels of normalization.comp index raw contiguous storage from offset 0,
// so every operand is made dense first, as the CPU kernels do with .contiguous().
constexpr uint32_t kBatchNormTrain = 0, kBatchNormTrainBackward = 1, kBatchNormEval = 7,
                   kBatchNormEvalBackward = 8, kCounterAdd = 9, kBatchNormApply = 10, kBatchNormInputBackward = 11;
constexpr uint32_t kLayerNormStats = 2, kLayerNormApply = 3, kLayerNormRows = 4,
                   kLayerNormColumns = 5, kLayerNormInput = 6;

void check_layer_norm_tensor(const at::Tensor &tensor, const char *op, const char *name) {
    TORCH_CHECK(tensor.device() == c10::Device(c10::DeviceType::PrivateUse1, 0),
                "Vulkan ", op, " ", name, " requires vk:0");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat && tensor.layout() == at::kStrided,
                "Vulkan ", op, " ", name, " requires strided float32");
}

// at::layer_norm forwards an absent weight/bias as an undefined tensor wrapped
// in an optional that reports has_value(); treat that as absent.
c10::optional<at::Tensor> present(const c10::optional<at::Tensor> &tensor) {
    if (tensor.has_value() && tensor->defined())
        return tensor;
    return c10::nullopt;
}

at::Tensor dense(const at::Tensor &tensor) {
    if (tensor.numel() == 0)
        return tensor;
    if (!tensor.is_contiguous())
        return tensor.contiguous();
    if (tensor.storage_offset() != 0)
        return tensor.clone(at::MemoryFormat::Contiguous);
    return tensor;
}

struct LayerNormShape {
    int64_t rows, cols;
    std::vector<int64_t> stats;
};

LayerNormShape check_layer_norm(const char *op, const at::Tensor &input,
                                at::IntArrayRef normalized_shape,
                                const c10::optional<at::Tensor> &weight,
                                const c10::optional<at::Tensor> &bias) {
    check_layer_norm_tensor(input, op, "input");
    TORCH_CHECK(input.dim() <= 8, "Vulkan ", op, " supports ranks up to 8, got ",
                input.dim());
    if (weight)
        check_layer_norm_tensor(*weight, op, "weight");
    if (bias)
        check_layer_norm_tensor(*bias, op, "bias");
    const auto [rows, cols] = at::native::_check_layer_norm_inputs(
        input, normalized_shape, weight.value_or(at::Tensor()),
        bias.value_or(at::Tensor()));
    TORCH_CHECK(static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) <=
                    std::numeric_limits<uint32_t>::max(),
                "Vulkan ", op, " element count exceeds the uint32_t shader limit");
    LayerNormShape result{rows, cols, {}};
    const int64_t lead = input.dim() - static_cast<int64_t>(normalized_shape.size());
    for (int64_t i = 0; i < input.dim(); ++i)
        result.stats.push_back(i < lead ? input.size(i) : 1);
    return result;
}

// The push constants of normalization.comp.
struct NormalizationParams {
    uint32_t mode, batch, channels, spatial, classes;
    int32_t ignore;
    uint32_t p0, p1;
    float momentum, eps;
};

void normalization_dispatch(const NormalizationParams &params,
                            std::initializer_list<const at::Tensor *> inputs,
                            std::initializer_list<const at::Tensor *> outputs,
                            uint32_t invocations) {
    const auto &platform = allocation_platform((*outputs.begin())->storage().data_ptr());
    const VulkanBuffer *input_buffers[7];
    const VulkanBuffer *output_buffers[3];
    VulkanTensorLayout input_layouts[7], output_layouts[3];
    const VulkanTensorLayout *input_layout_ptrs[7], *output_layout_ptrs[3];
    uint32_t count = 0;
    for (const auto *tensor : inputs) {
        input_buffers[count] = &allocation_buffer(tensor->storage().data_ptr());
        input_layouts[count] = inspect_vulkan_tensor_layout(*tensor, "normalization");
        input_layout_ptrs[count] = &input_layouts[count];
        ++count;
    }
    const uint32_t input_count = count;
    count = 0;
    for (const auto *tensor : outputs) {
        output_buffers[count] = &allocation_buffer(tensor->storage().data_ptr());
        output_layouts[count] = inspect_vulkan_tensor_layout(*tensor, "normalization");
        output_layout_ptrs[count] = &output_layouts[count];
        ++count;
    }
    platform.compute().compute_multi_output(
        input_buffers, input_layout_ptrs, output_buffers, output_layout_ptrs,
        input_count, count, invocations, &params, sizeof(params), false);
}

void layer_norm_dispatch(uint32_t mode, std::initializer_list<const at::Tensor *> inputs,
                         std::initializer_list<const at::Tensor *> outputs,
                         uint32_t invocations, uint32_t rows, uint32_t cols,
                         uint32_t flags, double eps) {
    normalization_dispatch(
        {mode, rows, cols, flags, 0, 0, 0, 0, 0.0F, static_cast<float>(eps)}, inputs,
        outputs, invocations);
}

struct BatchNormShape {
    uint32_t batch, channels, spatial, elements;
};

void check_batch_norm_tensor(const at::Tensor &tensor, const char *op, const char *name) {
    check_layer_norm_tensor(tensor, op, name);
}

BatchNormShape check_batch_norm(const char *op, const at::Tensor &input) {
    check_batch_norm_tensor(input, op, "input");
    TORCH_CHECK(input.dim() >= 2 && input.dim() <= 8, "Vulkan ", op,
                " requires an (N, C, ...) input of rank 2 to 8, got ", input.dim());
    TORCH_CHECK(input.numel() > 0, "Vulkan ", op, " does not support empty inputs");
    TORCH_CHECK(static_cast<uint64_t>(input.numel()) <=
                    std::numeric_limits<uint32_t>::max(),
                "Vulkan ", op, " element count exceeds the uint32_t shader limit");
    const auto batch = static_cast<uint32_t>(input.size(0));
    const auto channels = static_cast<uint32_t>(input.size(1));
    const auto elements = static_cast<uint32_t>(input.numel());
    return {batch, channels, elements / (batch * channels), elements};
}

// Per-channel operand: present ones must hold one value per channel.
at::Tensor channel_operand(const c10::optional<at::Tensor> &tensor, const char *op,
                           const char *name, const BatchNormShape &shape,
                           const at::Tensor &like, float fallback) {
    if (!tensor || !tensor->defined())
        return at::empty({shape.channels}, like.options()).fill_(fallback);
    check_batch_norm_tensor(*tensor, op, name);
    TORCH_CHECK(tensor->dim() == 1 && tensor->size(0) == shape.channels, "Vulkan ", op,
                " ", name, " requires ", shape.channels, " channels");
    return dense(*tensor);
}

} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_batch_norm(const at::Tensor &input, const c10::optional<at::Tensor> &weight_arg,
                  const c10::optional<at::Tensor> &bias_arg,
                  const c10::optional<at::Tensor> &running_mean_arg,
                  const c10::optional<at::Tensor> &running_var_arg, bool training,
                  double momentum, double eps) {
    constexpr const char *op = "native_batch_norm";
    const auto shape = check_batch_norm(op, input);
    const auto weight_opt = present(weight_arg);
    const auto bias_opt = present(bias_arg);
    const auto running_mean = present(running_mean_arg);
    const auto running_var = present(running_var_arg);
    TORCH_CHECK(training || (running_mean && running_var),
                "Vulkan native_batch_norm needs running statistics outside training");
    // The training kernel updates the running statistics in place.
    for (const auto *running : {&running_mean, &running_var})
        if (*running) {
            check_batch_norm_tensor(**running, op, "running statistics");
            TORCH_CHECK((*running)->is_contiguous() && (*running)->storage_offset() == 0 &&
                            (*running)->numel() == shape.channels,
                        "Vulkan native_batch_norm running statistics must be dense "
                        "with one value per channel");
        }
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> std::tuple<at::Tensor, at::Tensor, at::Tensor> {
    const at::Tensor x = dense(input);
    const at::Tensor weight = channel_operand(weight_opt, op, "weight", shape, x, 1.0F);
    const at::Tensor bias = channel_operand(bias_opt, op, "bias", shape, x, 0.0F);
    at::Tensor mean_stats = channel_operand(running_mean, op, "running_mean", shape, x, 0.0F);
    at::Tensor var_stats = channel_operand(running_var, op, "running_var", shape, x, 1.0F);
    auto output = at::empty(input.sizes(), input.options());
    const NormalizationParams params{
        training ? kBatchNormTrain : kBatchNormEval, shape.batch, shape.channels,
        shape.spatial, 0, 0, 0, 0, static_cast<float>(momentum), static_cast<float>(eps)};
    if (!training) {
        normalization_dispatch(params, {&x, &weight, &bias, &mean_stats, &var_stats},
                               {&output}, shape.elements);
        return {output, at::empty({0}, input.options()), at::empty({0}, input.options())};
    }
    auto mean = at::empty({shape.channels}, input.options());
    auto invstd = at::empty({shape.channels}, input.options());
    normalization_dispatch(params, {&x, &weight, &bias, &mean_stats, &var_stats},
                           {&mean, &invstd}, shape.channels);
    NormalizationParams apply = params;
    apply.mode = kBatchNormApply;
    normalization_dispatch(apply, {&x, &weight, &bias, &mean, &invstd}, {&output},
                           shape.elements);
    return {output, mean, invstd};
    });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_batch_norm_backward(const at::Tensor &grad_out, const at::Tensor &input,
                           const c10::optional<at::Tensor> &weight_arg,
                           const c10::optional<at::Tensor> &running_mean_arg,
                           const c10::optional<at::Tensor> &running_var_arg,
                           const c10::optional<at::Tensor> &save_mean,
                           const c10::optional<at::Tensor> &save_invstd, bool training,
                           double eps, std::array<bool, 3> mask) {
    constexpr const char *op = "native_batch_norm_backward";
    const auto shape = check_batch_norm(op, input);
    check_batch_norm_tensor(grad_out, op, "grad_out");
    TORCH_CHECK(grad_out.sizes().equals(input.sizes()),
                "Vulkan native_batch_norm_backward shape mismatch");
    const auto weight_opt = present(weight_arg);
    // All validation precedes any copy or dispatch.
    if (training) {
        TORCH_CHECK(save_mean && save_invstd,
                    "Vulkan native_batch_norm_backward requires the saved statistics");
        const std::pair<const char *, const at::Tensor *> saved[] = {
            {"save_mean", &*save_mean}, {"save_invstd", &*save_invstd}};
        for (const auto &[name, tensor] : saved) {
            check_batch_norm_tensor(*tensor, op, name);
            TORCH_CHECK(tensor->dim() == 1 && tensor->size(0) == shape.channels, "Vulkan ",
                        op, " ", name, " requires ", shape.channels, " channels");
        }
    }
    return with_vulkan_operation(allocation_runtime(input.storage().data_ptr()), [&]() -> std::tuple<at::Tensor, at::Tensor, at::Tensor> {
    const at::Tensor dy = dense(grad_out), x = dense(input);
    const at::Tensor weight = channel_operand(weight_opt, op, "weight", shape, x, 1.0F);
    auto dx = at::empty(input.sizes(), input.options());
    auto dw = at::empty({shape.channels}, input.options());
    auto db = at::empty({shape.channels}, input.options());
    const NormalizationParams params{
        training ? kBatchNormTrainBackward : kBatchNormEvalBackward, shape.batch,
        shape.channels, shape.spatial, 0, 0, 0, 0, 0.0F, static_cast<float>(eps)};
    const uint32_t invocations = std::max(shape.channels, shape.elements);
    if (training) {
        const at::Tensor mean = dense(*save_mean), invstd = dense(*save_invstd);
        normalization_dispatch(params, {&dy, &x, &weight, &mean, &invstd}, {&dw, &db},
                               shape.channels);
        NormalizationParams per_element = params;
        per_element.mode = kBatchNormInputBackward;
        normalization_dispatch(per_element, {&dy, &x, &weight, &mean, &invstd, &dw, &db},
                               {&dx}, shape.elements);
    } else {
        const at::Tensor mean = channel_operand(present(running_mean_arg), op,
                                                "running_mean", shape, x, 0.0F);
        const at::Tensor var = channel_operand(present(running_var_arg), op,
                                               "running_var", shape, x, 1.0F);
        normalization_dispatch(params, {&dy, &x, &weight, &mean, &var}, {&dx, &dw, &db},
                               invocations);
    }
    return {mask[0] ? dx : at::Tensor(), mask[1] ? dw : at::Tensor(),
            mask[2] ? db : at::Tensor()};
    });
}

at::Tensor &add_to_int64_counter(at::Tensor &self, int64_t value) {
    TORCH_CHECK(self.numel() == 1 && self.storage_offset() == 0,
                "Vulkan int64 add_ supports only a single-element counter at offset 0");
    return with_vulkan_operation(allocation_runtime(self.storage().data_ptr()), [&]() -> at::Tensor & {
    const auto bits = static_cast<uint64_t>(value);
    const NormalizationParams params{
        kCounterAdd, 0, 0, 0, static_cast<uint32_t>(bits),
        static_cast<int32_t>(static_cast<uint32_t>(bits >> 32U)), 0, 0, 0.0F, 0.0F};
    // The dispatch needs one output besides the counter, which the kernel
    // reaches through binding 0; this one is never written.
    auto unused = at::empty({1}, self.options().dtype(at::kFloat));
    normalization_dispatch(params, {&self}, {&unused}, 1);
    return self;
    });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_layer_norm(const at::Tensor &input, at::IntArrayRef normalized_shape,
                  const c10::optional<at::Tensor> &weight_arg,
                  const c10::optional<at::Tensor> &bias_arg, double eps) {
    const auto weight = present(weight_arg);
    const auto bias = present(bias_arg);
    const auto shape = check_layer_norm("native_layer_norm", input, normalized_shape,
                                        weight, bias);
    at::Tensor runtime_tensor = input.numel() > 0 ? input : (weight ? *weight : at::Tensor());
    auto *runtime = runtime_tensor.defined() && runtime_tensor.numel() > 0
        ? allocation_runtime(runtime_tensor.storage().data_ptr())
        : nullptr;
    return with_vulkan_operation(runtime, [&]() -> std::tuple<at::Tensor, at::Tensor, at::Tensor> {
    auto output = at::empty(input.sizes(), input.options());
    auto mean = at::empty(shape.stats, input.options());
    auto rstd = at::empty(shape.stats, input.options());
    if (shape.rows == 0)
        return {output, mean, rstd};
    const uint32_t rows = static_cast<uint32_t>(shape.rows);
    const uint32_t cols = static_cast<uint32_t>(shape.cols);
    const at::Tensor x = shape.cols == 0 ? at::empty({1}, input.options()) : dense(input);
    layer_norm_dispatch(kLayerNormStats, {&x}, {&mean, &rstd}, rows, rows, cols, 0, eps);
    if (shape.cols == 0)
        return {output, mean, rstd};
    const at::Tensor w = weight ? dense(*weight) : mean;
    const at::Tensor b = bias ? dense(*bias) : mean;
    layer_norm_dispatch(kLayerNormApply, {&x, &mean, &rstd, &w, &b}, {&output},
                        rows * cols, rows, cols,
                        (weight ? 1U : 0U) | (bias ? 2U : 0U), eps);
    return {output, mean, rstd};
    });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_backward(
    const at::Tensor &grad_out, const at::Tensor &input, at::IntArrayRef normalized_shape,
    const at::Tensor &mean, const at::Tensor &rstd,
    const c10::optional<at::Tensor> &weight_arg,
    const c10::optional<at::Tensor> &bias_arg, std::array<bool, 3> mask) {
    const auto weight = present(weight_arg);
    const auto bias = present(bias_arg);
    const auto shape = check_layer_norm("native_layer_norm_backward", input,
                                        normalized_shape, weight, bias);
    check_layer_norm_tensor(grad_out, "native_layer_norm_backward", "grad_out");
    check_layer_norm_tensor(mean, "native_layer_norm_backward", "mean");
    check_layer_norm_tensor(rstd, "native_layer_norm_backward", "rstd");
    TORCH_CHECK(grad_out.sizes().equals(input.sizes()),
                "Vulkan native_layer_norm_backward grad_out shape ", grad_out.sizes(),
                " does not match input shape ", input.sizes());
    TORCH_CHECK(mean.numel() == shape.rows && rstd.numel() == shape.rows,
                "Vulkan native_layer_norm_backward mean and rstd must have ", shape.rows,
                " elements, got ", mean.numel(), " and ", rstd.numel());
    TORCH_CHECK(!mask[1] || weight, "Vulkan native_layer_norm_backward output_mask[1] "
                                    "requires weight");
    TORCH_CHECK(!mask[2] || bias, "Vulkan native_layer_norm_backward output_mask[2] "
                                  "requires bias");
    at::Tensor runtime_tensor = input.numel() > 0 ? input : mean;
    auto *runtime = runtime_tensor.numel() > 0
        ? allocation_runtime(runtime_tensor.storage().data_ptr())
        : nullptr;
    return with_vulkan_operation(runtime, [&]() -> std::tuple<at::Tensor, at::Tensor, at::Tensor> {
    at::Tensor dx, dw, db;
    const bool parameters = mask[1] || mask[2];
    if (mask[0])
        dx = at::empty(input.sizes(), input.options());
    if (parameters) {
        dw = shape.rows == 0 ? at::zeros(normalized_shape, input.options())
                             : at::empty(normalized_shape, input.options());
        db = shape.rows == 0 ? at::zeros(normalized_shape, input.options())
                             : at::empty(normalized_shape, input.options());
    }
    const auto finish = [&]() -> std::tuple<at::Tensor, at::Tensor, at::Tensor> {
        return {mask[0] ? dx : at::Tensor(), mask[1] ? dw : at::Tensor(),
                mask[2] ? db : at::Tensor()};
    };
    if (shape.rows == 0 || shape.cols == 0)
        return finish();
    const uint32_t rows = static_cast<uint32_t>(shape.rows);
    const uint32_t cols = static_cast<uint32_t>(shape.cols);
    const at::Tensor dy = dense(grad_out), x = dense(input), m = dense(mean),
                     r = dense(rstd);
    if (parameters)
        layer_norm_dispatch(kLayerNormColumns, {&dy, &x, &m, &r}, {&dw, &db}, cols,
                            rows, cols, 0, 0.0);
    if (mask[0]) {
        const at::Tensor w = weight ? dense(*weight) : m;
        auto ds = at::empty({shape.rows}, input.options());
        auto dbias = at::empty({shape.rows}, input.options());
        const uint32_t flags = weight ? 1U : 0U;
        layer_norm_dispatch(kLayerNormRows, {&dy, &x, &m, &r, &w}, {&ds, &dbias}, rows,
                            rows, cols, flags, 0.0);
        layer_norm_dispatch(kLayerNormInput, {&dy, &x, &m, &r, &w, &ds, &dbias}, {&dx},
                            rows * cols, rows, cols, flags, 0.0);
    }
    return finish();
    });
}
} // namespace pytorch_vulkan

namespace pytorch_vulkan {
namespace {

bool is_half(const at::Tensor &t) { return t.defined() && t.scalar_type() == at::kHalf; }
c10::optional<at::Tensor> widened(const c10::optional<at::Tensor> &t) {
    if (t && is_half(*t))
        return t->to(at::kFloat);
    return t;
}

// The data may be float16 while weights and running statistics stay float32
// (autocast), or everything float16 (module.half()). The saved mean and rstd
// stay float32 for the backward pass.
std::tuple<at::Tensor, at::Tensor, at::Tensor>
batch_norm_any_precision(const at::Tensor &input, const c10::optional<at::Tensor> &weight,
                         const c10::optional<at::Tensor> &bias,
                         const c10::optional<at::Tensor> &running_mean,
                         const c10::optional<at::Tensor> &running_var, bool training,
                         double momentum, double eps) {
    const auto mean = widened(running_mean), var = widened(running_var);
    auto [output, saved_mean, saved_rstd] = pytorch_vulkan::native_batch_norm(
        is_half(input) ? input.to(at::kFloat) : input, widened(weight), widened(bias), mean,
        var, training, momentum, eps);
    if (training) {
        // The kernel updated the float32 copies of float16 statistics.
        for (const auto &[original, wide] : {std::pair{&running_mean, &mean},
                                             std::pair{&running_var, &var}})
            if (*original && is_half(**original))
                at::Tensor(**original).copy_(**wide);
    }
    return {is_half(input) ? output.to(at::kHalf) : output, saved_mean, saved_rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> batch_norm_backward_any_precision(
    const at::Tensor &grad_out, const at::Tensor &input,
    const c10::optional<at::Tensor> &weight, const c10::optional<at::Tensor> &running_mean,
    const c10::optional<at::Tensor> &running_var, const c10::optional<at::Tensor> &saved_mean,
    const c10::optional<at::Tensor> &saved_rstd, bool training, double eps,
    std::array<bool, 3> mask) {
    auto [grad_input, grad_weight, grad_bias] = pytorch_vulkan::native_batch_norm_backward(
        is_half(grad_out) ? grad_out.to(at::kFloat) : grad_out,
        is_half(input) ? input.to(at::kFloat) : input, widened(weight), widened(running_mean),
        widened(running_var), saved_mean, saved_rstd, training, eps, mask);
    const auto narrowed = [](const at::Tensor &t, bool narrow) {
        return narrow && t.defined() ? t.to(at::kHalf) : t;
    };
    const bool half_weight = weight && is_half(*weight);
    return {narrowed(grad_input, is_half(input)), narrowed(grad_weight, half_weight),
            narrowed(grad_bias, half_weight)};
}

} // namespace
} // namespace pytorch_vulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("native_batch_norm", &pytorch_vulkan::batch_norm_any_precision);
    m.impl("native_batch_norm_backward", &pytorch_vulkan::batch_norm_backward_any_precision);
    m.impl("native_layer_norm", pytorch_vulkan::half::matching<&pytorch_vulkan::native_layer_norm>);
    m.impl("native_layer_norm_backward", pytorch_vulkan::half::matching<&pytorch_vulkan::native_layer_norm_backward>);
}
