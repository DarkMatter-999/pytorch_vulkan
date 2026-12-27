// Device random numbers. Every fill takes the next position of one global
// (seed, call) stream, and elementwise.comp derives each element from that and
// its index, so a seed reproduces a run. The values differ from the CPU's.
#include "random.h"
#include "half.h"

#include "integer.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/mul.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <mutex>
#include <optional>
#include <tuple>

namespace pytorch_vulkan::random {

namespace {
std::mutex mutex;
// The stock CPU generator's default seed.
Stream current{67280421310721ULL, 0};

Stream next() {
    std::scoped_lock lock(mutex);
    const Stream stream = current;
    ++current.call;
    return stream;
}

using Generator = c10::optional<at::Generator>;

void require_default(const Generator &generator) {
    TORCH_CHECK(!generator,
                "Vulkan random operations support only the default generator; "
                "seed it with torch.manual_seed");
}

at::Tensor &fill(at::Tensor &self, Fill kind, double a, double b,
                 const at::Tensor *probabilities = nullptr) {
    TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
                "Vulkan random operation requires a tensor on vk:0");
    if (self.numel() == 0)
        return self;
    const at::Tensor values =
        generate(kind, probabilities ? *probabilities : self, a, b, next());
    self.copy_(values);
    return self;
}

void require_floating(const at::Tensor &self, const char *name) {
    TORCH_CHECK(self.scalar_type() == at::kFloat, "Vulkan ", name,
                " supports only float32 tensors, got ", self.scalar_type());
}

at::Tensor &uniform_(at::Tensor &self, double from, double to, Generator generator) {
    require_default(generator);
    require_floating(self, "uniform_");
    TORCH_CHECK(from <= to, "uniform_ expects to return a [from, to) range, but found from=",
                from, " > to=", to);
    return fill(self, Fill::Uniform, from, to);
}

at::Tensor &normal_(at::Tensor &self, double mean, double std, Generator generator) {
    require_default(generator);
    require_floating(self, "normal_");
    TORCH_CHECK(std >= 0, "normal_ expects std >= 0.0, but found std=", std);
    return fill(self, Fill::Normal, mean, std);
}

at::Tensor &bernoulli_float_(at::Tensor &self, double p, Generator generator) {
    require_default(generator);
    TORCH_CHECK(p >= 0 && p <= 1,
                "bernoulli_ expects p to be in [0, 1], but got p=", p);
    return fill(self, Fill::Bernoulli, p, 0);
}

// Probabilities are not range-checked: that would need a readback per call.
at::Tensor &bernoulli_tensor_(at::Tensor &self, const at::Tensor &p, Generator generator) {
    require_default(generator);
    require_floating(p, "bernoulli_ probability");
    const at::Tensor wide = p.expand(self.sizes()).contiguous();
    return fill(self, Fill::BernoulliFrom, 0, 0, &wide);
}

at::Tensor &integers(at::Tensor &self, int64_t from, c10::optional<int64_t> to,
                     const Generator &generator) {
    require_default(generator);
    TORCH_CHECK(to, "Vulkan random_ requires an explicit upper bound");
    TORCH_CHECK(from < *to, "random_ expects from < to, but got from=", from, " >= to=", *to);
    // Values pass through float32, which is exact only up to 2^24.
    constexpr int64_t limit = int64_t{1} << 24;
    TORCH_CHECK(from >= -limit && *to <= limit && *to - from <= limit,
                "Vulkan random_ supports only ranges within +/-2^24");
    return fill(self, Fill::Integers, static_cast<double>(from),
                static_cast<double>(*to - from));
}

at::Tensor &random_from_(at::Tensor &self, int64_t from, c10::optional<int64_t> to,
                         Generator generator) {
    return integers(self, from, to, generator);
}
at::Tensor &random_to_(at::Tensor &self, int64_t to, Generator generator) {
    return integers(self, 0, to, generator);
}

std::tuple<at::Tensor, at::Tensor> native_dropout(const at::Tensor &input, double p,
                                                  c10::optional<bool> train) {
    TORCH_CHECK(p >= 0 && p <= 1,
                "dropout probability has to be between 0 and 1, but got ", p);
    require_floating(input, "dropout");
    const bool active = !train || *train;
    const double keep = active ? 1 - p : 1;
    at::Tensor mask = at::empty(input.sizes(), input.options().dtype(at::kBool));
    fill(mask, Fill::Bernoulli, keep, 0);
    const at::Tensor scaled =
        at::mul(input, integer::convert(mask, at::kFloat));
    return {keep == 0 ? scaled : at::mul(scaled, at::Scalar(1 / keep)), mask};
}

at::Tensor native_dropout_backward(const at::Tensor &grad, const at::Tensor &mask,
                                   double scale) {
    return at::mul(at::mul(grad, integer::convert(mask, at::kFloat)), at::Scalar(scale));
}

}  // namespace

void manual_seed(uint64_t seed) {
    std::scoped_lock lock(mutex);
    current = {seed, 0};
}
Stream state() {
    std::scoped_lock lock(mutex);
    return current;
}
void set_state(const Stream &state) {
    std::scoped_lock lock(mutex);
    current = state;
}

}  // namespace pytorch_vulkan::random

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    using namespace pytorch_vulkan::random;
    m.impl("uniform_", pytorch_vulkan::half::promoting<&uniform_>);
    m.impl("normal_", pytorch_vulkan::half::promoting<&normal_>);
    m.impl("bernoulli_.float", &bernoulli_float_);
    m.impl("bernoulli_.Tensor", &bernoulli_tensor_);
    m.impl("random_.from", &random_from_);
    m.impl("random_.to", &random_to_);
    m.impl("native_dropout", &native_dropout);
    m.impl("native_dropout_backward", &native_dropout_backward);
}
