#pragma once

#include <ATen/ATen.h>

#include <cstdint>

namespace pytorch_vulkan::random {

// Random operations of elementwise.comp.
enum class Fill : uint32_t { Uniform = 40, Normal, Bernoulli, BernoulliFrom, Integers };

// Philox key and counter base of one fill.
struct Stream {
    uint64_t seed;
    uint64_t call;
};

// Returns `like`-shaped float32 values. `like` is read only by BernoulliFrom,
// where it holds the probabilities.
at::Tensor generate(Fill fill, const at::Tensor &like, double a, double b,
                    const Stream &stream);

void manual_seed(uint64_t seed);
Stream state();
void set_state(const Stream &state);

}  // namespace pytorch_vulkan::random
