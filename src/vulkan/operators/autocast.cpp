// torch.autocast for the Vulkan backend. The operator lists and casting
// policies are PyTorch's own, so a region behaves as it does on CUDA.
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <torch/library.h>

namespace at::autocast {
namespace {

// Operators without a casting rule run as they are.
TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
    m.fallback(torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
#define _(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, lower_precision_fp);
    AT_FORALL_LOWER_PRECISION_FP(_)
#undef _
#define _(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32);
    AT_FORALL_FP32(_)
#undef _
#define _(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32_set_opt_dtype);
    AT_FORALL_FP32_SET_OPT_DTYPE(_)
#undef _
#define _(...) KERNEL_DIFFERENT_REDISPATCH_SIGNATURE_PRIVATEUSEONE(__VA_ARGS__);
    AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE(_)
#undef _
#define _(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, promote);
    AT_FORALL_PROMOTE(_)
#undef _
}

} // namespace
} // namespace at::autocast
