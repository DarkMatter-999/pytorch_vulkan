#include "integer.h"
#include "transformer.h"
#include "half.h"

#include "nll_loss.h"
#include "reduction_support.h"
#include "vulkan_allocator.h"
#include "vulkan_buffer.h"
#include "vulkan_compute.h"
#include "vulkan_layout.h"
#include "vulkan_platform.h"

#include <ATen/native/Resize.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

// Stage 1 Transformer leaves: index_select, embedding_dense_backward, exact GELU,
// triangle / logical_not / scalar masked_fill masks, Bool fill and arange.
// Operands are made dense before the dispatch, so the shader only needs offsets.
namespace pytorch_vulkan {
namespace {
enum Operation : uint32_t {
    kIndexSelect = 0,
    kCheckIndices = 1,
    kEmbeddingBackward = 2,
    kGelu = 3,
    kGeluBackward = 4,
    kTril = 5,
    kTriu = 6,
    kLogicalNot = 7,
    kFillBool = 8,
    kArange = 9,
    kCheckAll = 10
};

const c10::Device kVulkan(c10::DeviceType::PrivateUse1, 0);

void check(const at::Tensor &tensor, at::ScalarType dtype, const char *name) {
    TORCH_CHECK(tensor.device() == kVulkan && tensor.scalar_type() == dtype &&
                    tensor.layout() == at::kStrided,
                "Vulkan ", name, " requires a strided ", dtype, " vk:0 tensor");
}

at::Tensor dense(const at::Tensor &tensor) {
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

uint32_t narrow(int64_t value) {
    TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int32_t>::max(),
                "Vulkan tensor size or offset exceeds the supported range");
    return static_cast<uint32_t>(value);
}

// Outputs must not alias inputs; `params.count` invocations are dispatched.
void dispatch(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
              const at::Tensor &status, TransformerParams params) {
    const at::Tensor *tensors[4] = {&a, &b, &out, &status};
    VulkanTensorLayout layouts[4];
    const VulkanTensorLayout *layout_ptrs[4];
    const VulkanBuffer *buffers[4];
    for (int i = 0; i < 4; ++i) {
        layouts[i] = inspect_vulkan_tensor_layout(*tensors[i], "transformer operand");
        layout_ptrs[i] = &layouts[i];
        buffers[i] = &allocation_buffer(tensors[i]->storage().data_ptr());
    }
    allocation_platform(out.storage().data_ptr())
        .compute()
        .transformer(buffers, layout_ptrs, buffers + 2, layout_ptrs + 2, params);
}

// One input (or none that matters) and one output.
void dispatch(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out,
              TransformerParams params) {
    dispatch(a, b, out, at::empty({4}, out.options().dtype(at::kFloat)), params);
}

// CPU raises IndexError for an index outside [0, rows); reading a flag needs a
// synchronization, which a recording training scope cannot perform.
void check_indices(const at::Tensor &index, int64_t rows) {
    if (index.numel() == 0)
        return;
    const auto &platform = allocation_platform(index.storage().data_ptr());
    TORCH_CHECK(!platform.compute().training_step_active(),
                "Vulkan index validation requires synchronization, which a recording "
                "training scope cannot perform");
    const auto options = index.options().dtype(at::kFloat);
    at::Tensor status = at::zeros({4}, options);
    at::Tensor unused = at::empty({1}, options);
    TransformerParams params;
    params.operation = kCheckIndices;
    params.count = narrow(index.numel());
    params.b_offset = narrow(index.storage_offset());
    params.dim0 = narrow(rows);
    dispatch(unused, index, unused.clone(), status, params);
    uint32_t words[4] = {0, 0, 0, 0};
    read_status_words(status, words);
    TORCH_CHECK_INDEX(words[0] == 0, "index out of range in self");
}

// resize_ is float32-only, so a Bool output of the wrong shape takes fresh storage.
void write_out(at::Tensor &out, const at::Tensor &result) {
    if (out.sizes() != result.sizes() && out.scalar_type() == at::kBool) {
        TORCH_CHECK(out.numel() == 0, "Vulkan Bool out tensor has the wrong shape");
        const at::Tensor fresh = at::empty(result.sizes(), result.options());
        out.unsafeGetTensorImpl()->set_storage_keep_dtype(fresh.storage());
        out.unsafeGetTensorImpl()->set_storage_offset(0);
        out.unsafeGetTensorImpl()->set_sizes_contiguous(result.sizes());
    }
    at::native::resize_output(out, result.sizes());
    out.copy_(result);
}

at::Tensor index_select(const at::Tensor &self, int64_t dim, const at::Tensor &index) {
    if (self.scalar_type() != at::kFloat)
        return integer::index_select(self, dim, index);
    check(self, at::kFloat, "index_select input");
    TORCH_CHECK(index.device() == kVulkan && index.scalar_type() == at::kLong,
                "Vulkan index_select requires an int64 vk:0 index");
    TORCH_CHECK(index.dim() <= 1, "index_select: index must be a vector");
    dim = at::maybe_wrap_dim(dim, self.dim());
    TORCH_CHECK(self.dim() != 0 || index.numel() == 1,
                "index_select: Index to scalar can have only 1 value");
    const int64_t rows = self.dim() == 0 ? 1 : self.size(dim);
    std::vector<int64_t> shape = self.sizes().vec();
    int64_t outer = 1, inner = 1;
    if (self.dim() > 0) {
        for (int64_t d = 0; d < dim; ++d)
            outer *= self.size(d);
        for (int64_t d = dim + 1; d < self.dim(); ++d)
            inner *= self.size(d);
        shape[dim] = index.numel();
    }
    const at::Tensor ids = dense(index);
    check_indices(ids, rows);
    at::Tensor out = at::empty(shape, self.options());
    if (out.numel() == 0)
        return out;
    const at::Tensor source = dense(self);
    TransformerParams params;
    params.operation = kIndexSelect;
    params.count = narrow(outer * ids.numel() * inner);
    params.a_offset = narrow(source.storage_offset());
    params.b_offset = narrow(ids.storage_offset());
    params.dim0 = narrow(rows);
    params.dim1 = narrow(inner);
    params.dim2 = narrow(ids.numel());
    dispatch(source, ids, out, params);
    return out;
}

at::Tensor embedding_dense_backward(const at::Tensor &grad_output, const at::Tensor &indices,
                                    c10::SymInt num_weights, c10::SymInt padding_idx,
                                    bool scale_grad_by_freq) {
    TORCH_CHECK(!scale_grad_by_freq,
                "Vulkan embedding does not support scale_grad_by_freq");
    check(grad_output, at::kFloat, "embedding_dense_backward gradient");
    check(indices, at::kLong, "embedding_dense_backward indices");
    TORCH_CHECK(grad_output.dim() == indices.dim() + 1,
                "Vulkan embedding_dense_backward gradient rank must be indices rank + 1");
    TORCH_CHECK(grad_output.sizes().slice(0, indices.dim()) == indices.sizes(),
                "Vulkan embedding_dense_backward gradient shape ", grad_output.sizes(),
                " does not match indices shape ", indices.sizes());
    const int64_t rows = num_weights.expect_int();
    const int64_t width = grad_output.size(-1);
    const at::Tensor ids = dense(indices);
    check_indices(ids, rows);
    at::Tensor out = at::zeros({rows, width}, grad_output.options());
    if (ids.numel() == 0 || out.numel() == 0)
        return out;
    const at::Tensor grad = dense(grad_output);
    TransformerParams params;
    params.operation = kEmbeddingBackward;
    params.count = narrow(width);
    params.a_offset = narrow(grad.storage_offset());
    params.b_offset = narrow(ids.storage_offset());
    params.dim0 = narrow(ids.numel());
    const int64_t padding = padding_idx.expect_int();
    params.start = padding < 0 ? -1 : static_cast<int32_t>(narrow(padding));
    dispatch(grad, ids, out, params);
    return out;
}

at::Tensor triangle(const at::Tensor &self, int64_t diagonal, Operation operation) {
    TORCH_CHECK(self.dim() >= 2, "tril/triu: input tensor must have at least 2 dimensions");
    TORCH_CHECK(self.device() == kVulkan && self.layout() == at::kStrided &&
                    (self.scalar_type() == at::kFloat || self.scalar_type() == at::kBool),
                "Vulkan tril/triu requires a strided float32 or bool vk:0 tensor");
    at::Tensor out = at::empty(self.sizes(), self.options());
    if (out.numel() == 0)
        return out;
    const at::Tensor source = dense(self);
    TransformerParams params;
    params.operation = operation;
    params.count = narrow(out.numel());
    params.a_offset = narrow(source.storage_offset());
    params.dim0 = narrow(self.size(-2));
    params.dim1 = narrow(self.size(-1));
    params.dim2 = self.scalar_type() == at::kBool ? 1U : 0U;
    constexpr int64_t kLimit = std::numeric_limits<int32_t>::max();
    params.start = static_cast<int32_t>(std::clamp(diagonal, -kLimit, kLimit));
    dispatch(source, source, out, params);
    return out;
}

at::Tensor &tril_out(const at::Tensor &self, int64_t diagonal, at::Tensor &out) {
    write_out(out, triangle(self, diagonal, kTril));
    return out;
}

at::Tensor &triu_out(const at::Tensor &self, int64_t diagonal, at::Tensor &out) {
    write_out(out, triangle(self, diagonal, kTriu));
    return out;
}

at::Tensor &logical_not_out(const at::Tensor &self, at::Tensor &out) {
    const bool floating = self.scalar_type() == at::kFloat;
    check(self, floating ? at::kFloat : at::kBool, "logical_not input");
    check(out, at::kBool, "logical_not output");
    at::Tensor result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    if (result.numel() != 0) {
        const at::Tensor source = dense(self);
        TransformerParams params;
        params.operation = kLogicalNot;
        params.dim0 = floating ? 1U : 0U;
        params.count = narrow(result.numel());
        params.a_offset = narrow(source.storage_offset());
        dispatch(source, source, result, params);
    }
    write_out(out, result);
    return out;
}

// bool(mask.all()), which PyTorch uses to detect causal attention masks.
at::Tensor &all_out(const at::Tensor &input, at::Tensor &out) {
    // A float is true when non-zero, NaN included.
    const at::Tensor self = input.scalar_type() == at::kFloat ? at::ne(input, 0.0) : input;
    check(self, at::kBool, "all input");
    check(out, at::kBool, "all output");
    bool every = true;
    if (self.numel() != 0) {
        const auto &platform = allocation_platform(self.storage().data_ptr());
        TORCH_CHECK(!platform.compute().training_step_active(),
                    "Vulkan all requires synchronization, which a recording training "
                    "scope cannot perform");
        const at::Tensor source = dense(self);
        const auto options = self.options().dtype(at::kFloat);
        at::Tensor status = at::zeros({4}, options);
        at::Tensor unused = at::empty({1}, options);
        TransformerParams params;
        params.operation = kCheckAll;
        params.count = narrow(source.numel());
        params.a_offset = narrow(source.storage_offset());
        dispatch(source, source, unused, status, params);
        uint32_t words[4] = {0, 0, 0, 0};
        read_status_words(status, words);
        every = words[0] == 0;
    }
    at::Tensor result = at::empty({}, self.options());
    fill_bool(result, every);
    write_out(out, result);
    return out;
}

at::Tensor &masked_fill_scalar(at::Tensor &self, const at::Tensor &mask,
                               const at::Scalar &value) {
    if (integer::is_integer(self.scalar_type()))
        return self.copy_(integer::where(mask, integer::full(self, value), self));
    return reduction_masked_fill_tensor_(self, mask,
                                         at::full({}, value, self.options()));
}

bool integral(const at::Scalar &value) { return value.isIntegral(true); }

// Sizes and values follow ATen's CPU arange; integers are limited to int32.
at::Tensor &arange_into(const at::Scalar &start, const at::Scalar &end,
                        const at::Scalar &step, at::Tensor &out) {
    const double first = start.toDouble(), last = end.toDouble(), delta = step.toDouble();
    TORCH_CHECK(delta > 0 || delta < 0, "step must be nonzero");
    TORCH_CHECK(std::isfinite(first) && std::isfinite(last), "unsupported range: ", first,
                " -> ", last);
    TORCH_CHECK(delta > 0 ? last >= first : last <= first,
                "upper bound and lower bound inconsistent with step sign");
    const double length = std::ceil((last - first) / delta);
    TORCH_CHECK(length <= std::numeric_limits<int32_t>::max(),
                "Vulkan arange length exceeds the supported range");
    const auto size = static_cast<int64_t>(length);
    if (out.scalar_type() == at::kInt) {
        const at::Tensor wide = at::arange(start, end, step, out.options().dtype(at::kLong));
        return integer::write_out(integer::convert(wide, at::kInt), out);
    }
    const bool is_long = out.scalar_type() == at::kLong;
    TORCH_CHECK(out.device() == kVulkan && (is_long || out.scalar_type() == at::kFloat),
                "Vulkan arange supports int64 and float32 outputs");
    TransformerParams params;
    params.operation = kArange;
    if (is_long) {
        TORCH_CHECK(integral(start) && integral(end) && integral(step),
                    "Vulkan int64 arange requires integer bounds");
        constexpr double kLow = std::numeric_limits<int32_t>::min();
        constexpr double kHigh = std::numeric_limits<int32_t>::max();
        TORCH_CHECK(first >= kLow && first <= kHigh && last >= kLow && last <= kHigh &&
                        delta >= kLow && delta <= kHigh,
                    "Vulkan int64 arange values are limited to int32");
        params.start = static_cast<int32_t>(first);
        params.step = static_cast<int32_t>(delta);
    } else {
        const float float_first = static_cast<float>(first);
        const float float_delta = static_cast<float>(delta);
        std::memcpy(&params.start, &float_first, sizeof(float));
        std::memcpy(&params.step, &float_delta, sizeof(float));
        params.dim0 = 1;
    }
    at::native::resize_output(out, {size});
    if (size == 0)
        return out;
    TORCH_CHECK(out.is_contiguous(), "Vulkan arange requires a contiguous output");
    params.count = narrow(size);
    params.out_offset = narrow(out.storage_offset());
    const at::Tensor unused = at::empty({1}, out.options().dtype(at::kFloat));
    dispatch(unused, unused, out, params);
    return out;
}

at::Tensor arange_new(const at::Scalar &start, const at::Scalar &end, const at::Scalar &step,
                      c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout,
                      c10::optional<at::Device> device, c10::optional<bool> pin_memory) {
    const bool integers = integral(start) && integral(end) && integral(step);
    const auto type = dtype.value_or(integers ? at::kLong : at::kFloat);
    const auto options = at::TensorOptions()
                             .dtype(type)
                             .device(device.value_or(kVulkan))
                             .layout(layout.value_or(at::kStrided))
                             .pinned_memory(pin_memory.value_or(false));
    at::Tensor out;
    if (type == at::kLong) {
        VulkanIndexOutputAllocationGuard guard;
        out = at::empty({0}, options);
    } else {
        out = at::empty({0}, options);
    }
    if (type != at::kLong) {
        arange_into(start, end, step, out);
        return out;
    }
    // Resizing allocates the int64 storage, so it runs under the same guard.
    const double length = std::ceil((end.toDouble() - start.toDouble()) / step.toDouble());
    if (step.toDouble() != 0 && length > 0 &&
        length <= std::numeric_limits<int32_t>::max()) {
        VulkanIndexOutputAllocationGuard guard;
        out = at::empty({static_cast<int64_t>(length)}, options);
    }
    arange_into(start, end, step, out);
    mark_validated_label_allocation(out.storage().data_ptr());
    return out;
}

at::Tensor arange(const at::Scalar &end, c10::optional<at::ScalarType> dtype,
                  c10::optional<at::Layout> layout, c10::optional<at::Device> device,
                  c10::optional<bool> pin_memory) {
    return arange_new(0, end, 1, dtype, layout, device, pin_memory);
}

at::Tensor arange_start(const at::Scalar &start, const at::Scalar &end,
                        c10::optional<at::ScalarType> dtype,
                        c10::optional<at::Layout> layout,
                        c10::optional<at::Device> device, c10::optional<bool> pin_memory) {
    return arange_new(start, end, 1, dtype, layout, device, pin_memory);
}
// The eval fast path (CPU: native/transformers/attention.cpp) as a composite of
// existing Vulkan operators. Only reached without autograd.
at::Tensor transformer_encoder_layer_fwd(
    const at::Tensor &src, int64_t embed_dim, int64_t num_heads,
    const at::Tensor &qkv_weight, const at::Tensor &qkv_bias, const at::Tensor &proj_weight,
    const at::Tensor &proj_bias, bool use_gelu, bool norm_first, double eps,
    const at::Tensor &norm_weight_1, const at::Tensor &norm_bias_1,
    const at::Tensor &norm_weight_2, const at::Tensor &norm_bias_2,
    const at::Tensor &ffn_weight_1, const at::Tensor &ffn_bias_1,
    const at::Tensor &ffn_weight_2, const at::Tensor &ffn_bias_2,
    const c10::optional<at::Tensor> &mask, c10::optional<int64_t> mask_type) {
    TORCH_CHECK(src.dim() == 3 && src.size(2) == embed_dim && num_heads > 0 &&
                    embed_dim % num_heads == 0,
                "Vulkan _transformer_encoder_layer_fwd expects (batch, length, embed_dim)");
    const int64_t batch = src.size(0), length = src.size(1);
    const int64_t head = embed_dim / num_heads;

    at::Tensor additive;
    if (mask.has_value()) {
        TORCH_CHECK(mask_type.has_value(), "Vulkan transformer mask requires a mask_type");
        TORCH_CHECK(mask->scalar_type() == at::kFloat,
                    "Vulkan transformer masks must be additive float32");
        if (*mask_type == 0)
            additive = mask->reshape({1, 1, length, length});
        else if (*mask_type == 1)
            additive = mask->reshape({batch, 1, 1, length});
        else {
            TORCH_CHECK(*mask_type == 2 && mask->dim() == 4,
                        "Vulkan transformer mask_type must be 0, 1 or 2");
            additive = *mask;
        }
    }

    const auto norm = [&](const at::Tensor &x, const at::Tensor &weight,
                          const at::Tensor &bias) {
        return at::layer_norm(x, {embed_dim}, weight, bias, eps);
    };
    const auto attention = [&](const at::Tensor &x) {
        const at::Tensor qkv = at::linear(x, qkv_weight, qkv_bias)
                                   .view({batch, length, 3, num_heads, head})
                                   .permute({2, 0, 3, 1, 4});
        const auto part = [&](int64_t i) {
            return qkv.select(0, i).contiguous().view({batch * num_heads, length, head});
        };
        at::Tensor scores = at::bmm(at::mul(part(0), 1.0 / std::sqrt(double(head))),
                                    part(1).transpose(1, 2).contiguous())
                                .view({batch, num_heads, length, length});
        if (additive.defined())
            scores = at::add(scores, additive.contiguous());
        const at::Tensor weights = at::softmax(scores, -1).view(
            {batch * num_heads, length, length});
        const at::Tensor context = at::bmm(weights, part(2))
                                       .view({batch, num_heads, length, head})
                                       .permute({0, 2, 1, 3})
                                       .contiguous()
                                       .view({batch, length, embed_dim});
        return at::linear(context, proj_weight, proj_bias);
    };
    const auto feed_forward = [&](const at::Tensor &x) {
        at::Tensor hidden = at::linear(x, ffn_weight_1, ffn_bias_1);
        hidden = use_gelu ? at::gelu(hidden, "none") : at::relu(hidden);
        return at::linear(hidden, ffn_weight_2, ffn_bias_2);
    };

    if (norm_first) {
        const at::Tensor x = at::add(src, attention(norm(src, norm_weight_1, norm_bias_1)));
        return at::add(x, feed_forward(norm(x, norm_weight_2, norm_bias_2)));
    }
    const at::Tensor x = norm(at::add(src, attention(src)), norm_weight_1, norm_bias_1);
    return norm(at::add(x, feed_forward(x)), norm_weight_2, norm_bias_2);
}
} // namespace

at::Tensor gelu_exact(const at::Tensor &input) {
    check(input, at::kFloat, "gelu input");
    at::Tensor out = at::empty(input.sizes(), input.options());
    if (out.numel() == 0)
        return out;
    const at::Tensor source = dense(input);
    TransformerParams params;
    params.operation = kGelu;
    params.count = narrow(out.numel());
    params.a_offset = narrow(source.storage_offset());
    dispatch(source, source, out, params);
    return out;
}

at::Tensor gelu_exact_backward(const at::Tensor &grad_output, const at::Tensor &input) {
    check(input, at::kFloat, "gelu backward input");
    check(grad_output, at::kFloat, "gelu backward gradient");
    TORCH_CHECK(grad_output.sizes() == input.sizes(),
                "Vulkan exact gelu backward requires matching shapes");
    at::Tensor out = at::empty(input.sizes(), input.options());
    if (out.numel() == 0)
        return out;
    const at::Tensor source = dense(input);
    const at::Tensor grad = dense(grad_output);
    TransformerParams params;
    params.operation = kGeluBackward;
    params.count = narrow(out.numel());
    params.a_offset = narrow(source.storage_offset());
    params.b_offset = narrow(grad.storage_offset());
    dispatch(source, grad, out, params);
    return out;
}

at::Tensor &fill_bool(at::Tensor &self, bool value) {
    if (self.numel() == 0)
        return self;
    if (!self.is_contiguous()) {
        at::Tensor filled = at::empty(self.sizes(), self.options());
        fill_bool(filled, value);
        return self.copy_(filled);
    }
    TransformerParams params;
    params.operation = kFillBool;
    params.count = narrow(self.numel());
    params.out_offset = narrow(self.storage_offset());
    params.start = value ? 1 : 0;
    const at::Tensor unused = at::empty({1}, self.options().dtype(at::kFloat));
    dispatch(unused, unused, self, params);
    return self;
}
} // namespace pytorch_vulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("index_select", pytorch_vulkan::half::promoting<&pytorch_vulkan::index_select>);
    m.impl("all.all_out", &pytorch_vulkan::all_out);
    m.impl("_transformer_encoder_layer_fwd",
           &pytorch_vulkan::transformer_encoder_layer_fwd);
    m.impl("embedding_dense_backward", pytorch_vulkan::half::promoting<&pytorch_vulkan::embedding_dense_backward>);
    m.impl("tril.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::tril_out>);
    m.impl("triu.out", pytorch_vulkan::half::promoting<&pytorch_vulkan::triu_out>);
    m.impl("logical_not.out", &pytorch_vulkan::logical_not_out);
    m.impl("masked_fill_.Scalar", pytorch_vulkan::half::promoting<&pytorch_vulkan::masked_fill_scalar>);
    m.impl("arange", &pytorch_vulkan::arange);
    m.impl("arange.start", &pytorch_vulkan::arange_start);
    m.impl("arange.start_step", &pytorch_vulkan::arange_new);
    m.impl("arange.start_out", &pytorch_vulkan::arange_into);
}
