// The two kernels torch.amp.GradScaler needs, matching the CPU and CUDA ones.
#include <ATen/ATen.h>
#include <torch/library.h>

#include <cmath>

namespace pytorch_vulkan {
namespace {

void amp_foreach_non_finite_check_and_unscale(at::TensorList grads, at::Tensor &found_inf,
                                              const at::Tensor &inv_scale) {
    for (const at::Tensor &grad : grads) {
        if (grad.numel() == 0)
            continue;
        at::Tensor values = grad;
        values.mul_(inv_scale);
        // Stays on the device; GradScaler reads found_inf once, in step().
        const at::Tensor bad = at::isfinite(values).all().logical_not();
        found_inf.copy_(at::maximum(found_inf, bad.to(found_inf.scalar_type())));
    }
}

at::Tensor &amp_update_scale(at::Tensor &current_scale, at::Tensor &growth_tracker,
                             const at::Tensor &found_inf, double growth_factor,
                             double backoff_factor, int64_t growth_interval) {
    const double scale = current_scale.item<double>();
    if (found_inf.item<double>() != 0) {
        growth_tracker.fill_(0);
        return current_scale.fill_(scale * backoff_factor);
    }
    const int64_t successful = growth_tracker.item<int64_t>() + 1;
    if (successful != growth_interval) {
        growth_tracker.fill_(successful);
        return current_scale;
    }
    growth_tracker.fill_(0);
    const float grown = static_cast<float>(scale * growth_factor);
    if (std::isfinite(grown))
        current_scale.fill_(grown);
    return current_scale;
}

} // namespace
} // namespace pytorch_vulkan

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_amp_foreach_non_finite_check_and_unscale_",
           &pytorch_vulkan::amp_foreach_non_finite_check_and_unscale);
    m.impl("_amp_update_scale_", &pytorch_vulkan::amp_update_scale);
}
