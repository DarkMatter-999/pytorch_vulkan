#pragma once

#include "binary.h"

#include <ATen/ATen.h>

#include <optional>

// int32/int64 arithmetic, dtype conversion and indexing on integer.comp. The
// float kernels call into these when an operand is an integer.
namespace pytorch_vulkan::integer {

// Keep in step with integer.comp.
enum class Op : uint32_t {
    Add = 0, Sub, Mul, FloorDiv, TruncDiv, Remainder, Fmod, Min, Max, Neg, Abs,
    Convert, Where, Eq, Ne, Gt, Ge, Lt, Le, SumLine,
    ArgMax = 20, ArgMin = 22, Cumsum = 24, Sort = 25, Take = 26, Put = 27,
    PutAdd = 28, Bincount = 29
};

bool is_integer(at::ScalarType type);
// True when either operand is an int32/int64 tensor.
bool handles(const at::Tensor &self, const at::Tensor &other);

// Operands may be Python numbers wrapped as CPU scalars. Results follow PyTorch
// type promotion, so a floating operand gives a floating result.
at::Tensor binary(Op op, const at::Tensor &self, const at::Tensor &other);
at::Tensor binary(Op op, const at::Tensor &self, const at::Scalar &other,
                  bool scalar_left = false);
// add/sub/mul/div as the float kernels name them; `alpha` scales the second operand.
at::Tensor pointwise(PointwiseOperation op, const at::Tensor &self, const at::Tensor &other,
                     const at::Scalar &alpha);
at::Tensor pointwise(PointwiseOperation op, const at::Tensor &self, const at::Scalar &other,
                     const at::Scalar &alpha, bool scalar_left);
// In-place forms keep self's dtype, so a floating result is an error.
at::Tensor &assign(at::Tensor &self, const at::Tensor &result);
at::Tensor where(const at::Tensor &condition, const at::Tensor &self,
                 const at::Tensor &other);
at::Tensor unary(Op op, const at::Tensor &self);
at::Tensor convert(const at::Tensor &self, at::ScalarType type);
at::Tensor full(const at::Tensor &like, const at::Scalar &value);

at::Tensor sum(const at::Tensor &self, at::OptionalIntArrayRef dims, bool keepdim);
at::Tensor cumsum(const at::Tensor &self, int64_t dim);
at::Tensor extreme(const at::Tensor &self, bool largest); // over all elements
// argmax/argmin for any dtype; without dim, over the flattened tensor.
at::Tensor arg_extreme(const at::Tensor &self, c10::optional<int64_t> dim, bool keepdim,
                       bool largest);
at::Tensor index_select(const at::Tensor &self, int64_t dim, const at::Tensor &index);

// Copies result into out, which may be an empty placeholder of any shape.
at::Tensor &write_out(const at::Tensor &result, at::Tensor &out);

} // namespace pytorch_vulkan::integer
