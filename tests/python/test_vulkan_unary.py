import pytest
import torch

import pytorch_vulkan


@pytest.fixture
def vulkan_backend():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk"


UNARY_OPERATIONS = [torch.neg, torch.abs, torch.relu]
ACTIVATION_OPERATIONS = [torch.sigmoid, torch.tanh]


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (torch.neg, [3.5, 0.0, -0.0, -2.25]),
        (torch.abs, [3.5, 0.0, 0.0, 2.25]),
        (torch.relu, [-0.0, -0.0, 0.0, 2.25]),
    ],
)
def test_cpu_only_unary_remains_normal_pytorch_behavior(operation, expected):
    values = torch.tensor([-3.5, -0.0, 0.0, 2.25], dtype=torch.float32)

    torch.testing.assert_close(
        operation(values), torch.tensor(expected, dtype=torch.float32), rtol=0, atol=0
    )


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_functional_values_and_metadata(vulkan_backend, operation):
    values = torch.tensor([-3.5, -0.0, 0.0, 2.25], dtype=torch.float32)
    tensor = values.to(vulkan_backend)

    result = operation(tensor)

    expected = operation(values)
    assert result.device.type == "vk"
    assert result.device.index == 0
    assert result.shape == values.shape
    assert result.dtype is torch.float32
    assert result.is_contiguous()
    assert result.data_ptr() != tensor.data_ptr()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(tensor.cpu(), values, rtol=0, atol=0)


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_functional_multidimensional_values(vulkan_backend, operation):
    values = torch.tensor([[-3.5, 0.0], [2.25, -0.0]], dtype=torch.float32)
    tensor = values.to(vulkan_backend)

    result = operation(tensor)

    assert result.shape == (2, 2)
    assert result.is_contiguous()
    torch.testing.assert_close(result.cpu(), operation(values), rtol=0, atol=0)
    torch.testing.assert_close(tensor.cpu(), values, rtol=0, atol=0)


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_repeated_unary_operations_are_independent(vulkan_backend, operation):
    tensor = torch.tensor([1.0, -2.0, 0.0], dtype=torch.float32).to(vulkan_backend)
    expected = torch.tensor([1.0, -2.0, 0.0], dtype=torch.float32)

    for _ in range(32):
        tensor = operation(tensor)
        expected = operation(expected)

    torch.testing.assert_close(tensor.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_empty_unary_result_preserves_metadata(vulkan_backend, operation):
    tensor = torch.empty((0, 3), dtype=torch.float32, device=vulkan_backend)

    result = operation(tensor)

    assert result.device == tensor.device
    assert result.shape == (0, 3)
    assert result.dtype is torch.float32
    assert result.numel() == 0
    assert result.is_contiguous()


def _assert_unary_rejected(operation, message=None):
    with pytest.raises((RuntimeError, TypeError), match=message):
        operation()


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_out_variant_is_supported(vulkan_backend, operation):
    tensor = torch.empty((2,), dtype=torch.float32, device=vulkan_backend)
    output = torch.empty_like(tensor)

    if operation is torch.relu:
        assert torch.ops.aten.relu.out(tensor, out=output) is output
    else:
        assert operation(tensor, out=output) is output


def test_abs_inplace_is_rejected(vulkan_backend):
    tensor = torch.tensor([1.0, -2.0], dtype=torch.float32, device=vulkan_backend)
    before = tensor.cpu()

    _assert_unary_rejected(tensor.abs_, "in-place")
    torch.testing.assert_close(tensor.cpu(), before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int64])
def test_neg_inplace_matches_cpu_and_keeps_its_storage(vulkan_backend, dtype):
    cpu = torch.tensor([1, -2, 0, 5], dtype=dtype)
    tensor = cpu.to(vulkan_backend)
    storage = tensor.data_ptr()

    assert tensor.neg_() is tensor

    assert tensor.data_ptr() == storage
    torch.testing.assert_close(tensor.cpu(), cpu.neg_(), rtol=0, atol=0)


def test_neg_inplace_gradient_matches_cpu(vulkan_backend):
    gradients = []
    for device in ("cpu", vulkan_backend):
        leaf = torch.tensor([1.0, -2.0, 3.0]).to(device).requires_grad_()
        leaf.mul(2).neg_().sum().backward()
        gradients.append(leaf.grad.cpu())
    torch.testing.assert_close(*gradients)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_relu_inplace_matches_cpu(vulkan_backend, dtype):
    cpu = torch.tensor([1, -2, 0, 5], dtype=dtype)
    tensor = cpu.to(vulkan_backend)
    assert tensor.relu_() is tensor
    torch.testing.assert_close(tensor.cpu(), cpu.relu_(), rtol=0, atol=0)


def test_relu_inplace_gradient_matches_cpu(vulkan_backend):
    values = torch.tensor([1.0, -2.0, 3.0])
    gradients = []
    for device in ("cpu", vulkan_backend):
        leaf = values.clone().to(device).requires_grad_()
        leaf.mul(2).relu_().sum().backward()
        pytorch_vulkan._C.synchronize()
        gradients.append(leaf.grad.cpu())
    torch.testing.assert_close(*gradients)


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_float64_input_is_rejected(vulkan_backend, operation):
    if pytorch_vulkan.formatter_double_supported():
        torch.empty((2,), dtype=torch.float64, device=vulkan_backend)
    else:
        with pytest.raises(RuntimeError, match="shaderFloat64"):
            torch.empty((2,), dtype=torch.float64, device=vulkan_backend)


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_stride_aware_inputs_match_cpu(vulkan_backend, operation):
    base_cpu = torch.tensor([[-3.0, 1.0, 2.0], [4.0, -5.0, 6.0]], dtype=torch.float32)
    base = base_cpu.to(vulkan_backend)
    cpu_views = [
        base_cpu.transpose(0, 1),
        base_cpu[:, 1:],
        torch.as_strided(base_cpu, (2, 3), (0, 1), storage_offset=0),
        torch.as_strided(base_cpu, (2, 2), (1, 2), storage_offset=1),
    ]
    views = [
        base.transpose(0, 1),
        base[:, 1:],
        torch.as_strided(base, (2, 3), (0, 1), storage_offset=0),
        torch.as_strided(base, (2, 2), (1, 2), storage_offset=1),
    ]

    for tensor, cpu_view in zip(views, cpu_views):
        result = operation(tensor)
        expected = operation(cpu_view)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_unary_rejects_rank_above_eight_before_dispatch(vulkan_backend):
    tensor = torch.empty((1,) * 9, dtype=torch.float32, device=vulkan_backend)

    _assert_unary_rejected(lambda: torch.neg(tensor), "rank.*8")


def test_ceil_nonzero_storage_offset_matches_expected(vulkan_backend):
    base = torch.tensor([0.25, 1.25, 2.25], dtype=torch.float32, device=vulkan_backend)
    tensor = torch.as_strided(base, (2,), (1,), storage_offset=1)
    assert tensor.storage_offset() != 0

    torch.testing.assert_close(torch.ceil(tensor).cpu(), torch.tensor([2.0, 3.0]))


def test_ceil_special_values_match_cpu_including_signed_zero(vulkan_backend):
    values = torch.tensor(
        [-1.5, -0.5, -0.0, 0.2, 1.0, 2.7, float("inf"), float("-inf"), float("nan")]
    )
    result = torch.ceil(values.to(vulkan_backend)).cpu()
    expected = torch.ceil(values)

    torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(result.signbit(), expected.signbit())


def test_ceil_zero_dimensional_and_empty_inputs_match_cpu(vulkan_backend):
    scalar = torch.ceil(torch.tensor(1.2).to(vulkan_backend))
    empty = torch.ceil(torch.empty((0, 3)).to(vulkan_backend))

    assert scalar.shape == () and scalar.cpu().item() == 2.0
    assert tuple(empty.shape) == (0, 3) and empty.device.type == scalar.device.type


def test_ceil_gradient_is_constant_zero_without_history(vulkan_backend):
    values = torch.tensor([0.5, 1.5, -0.5])
    cpu_input = values.clone().requires_grad_(True)
    (cpu_gradient,) = torch.autograd.grad(torch.ceil(cpu_input).sum(), cpu_input, create_graph=True)
    tensor = values.to(vulkan_backend).requires_grad_(True)
    result = torch.ceil(tensor)

    assert type(result.grad_fn).__name__ == "CeilBackward0"
    (gradient,) = torch.autograd.grad(result.sum(), tensor, create_graph=True)
    torch.testing.assert_close(gradient.cpu(), cpu_gradient, rtol=0, atol=0)
    assert gradient.device == tensor.device
    assert gradient.requires_grad is cpu_gradient.requires_grad is False


def test_ceil_transposed_input_matches_values_with_fresh_contiguous_output(vulkan_backend):
    base = torch.arange(6.0).reshape(2, 3) + 0.3
    result = torch.ceil(base.to(vulkan_backend).t())

    torch.testing.assert_close(result.cpu(), torch.ceil(base.t()), rtol=0, atol=0)
    # Recorded limitation: CPU preserves the transposed strides (1, 3); Vulkan
    # unary operators return a fresh contiguous output.
    assert result.is_contiguous()
    assert torch.ceil(base.t()).stride() == (1, 3)


def test_ceil_inplace_form_is_explicitly_rejected_while_out_form_is_supported(vulkan_backend):
    tensor = torch.tensor([0.5, 1.5]).to(vulkan_backend)
    out = torch.empty_like(tensor)
    assert torch.ceil(tensor, out=out) is out
    torch.testing.assert_close(out.cpu(), torch.tensor([1.0, 2.0]))
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match="Vulkan ceil in-place variants are unsupported"):
        tensor.ceil_()
    assert pytorch_vulkan._C.compute_dispatch_count() == 0


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_second_vulkan_device_is_rejected(vulkan_backend, operation):
    _assert_unary_rejected(
        lambda: operation(torch.empty((2,), dtype=torch.float32, device="vk:1")),
        "only device index 0",
    )


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_zero_dimensional_input_is_supported(vulkan_backend, operation):
    tensor = torch.empty((), dtype=torch.float32, device=vulkan_backend)

    result = operation(tensor)
    assert result.dim() == 0


@pytest.mark.parametrize("operation", UNARY_OPERATIONS)
def test_unary_bool_input_is_rejected_by_capability_matrix(vulkan_backend, operation):
    tensor = torch.tensor([True, False], dtype=torch.bool, device=vulkan_backend)

    _assert_unary_rejected(lambda: operation(tensor), "bool|float32|support")


@pytest.mark.parametrize("operation", ACTIVATION_OPERATIONS)
def test_activation_functional_values_stay_on_vulkan(vulkan_backend, operation):
    values = torch.tensor([-3.5, -0.0, 0.0, 2.25], dtype=torch.float32)
    tensor = values.to(vulkan_backend)
    pytorch_vulkan._C.reset_execution_counters()

    result = operation(tensor)

    assert result.device == tensor.device
    assert result.dtype is torch.float32
    assert pytorch_vulkan._C.compute_dispatch_count() > 0
    assert pytorch_vulkan._C.vulkan_copy_count() == 0
    assert pytorch_vulkan._C.explicit_transfer_count() == 0
    assert pytorch_vulkan._C.fallback_count() == 0
    torch.testing.assert_close(result.cpu(), operation(values), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "operation", [torch.sigmoid, torch.tanh, torch.nn.functional.gelu]
)
def test_activation_empty_result_is_vulkan_resident(vulkan_backend, operation):
    tensor = torch.empty((0, 3), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.reset_execution_counters()

    if operation is torch.nn.functional.gelu:
        result = operation(tensor, approximate="tanh")
    else:
        result = operation(tensor)

    assert result.device == tensor.device
    assert result.shape == (0, 3)
    assert result.numel() == 0
    assert pytorch_vulkan._C.compute_dispatch_count() == 0
    assert pytorch_vulkan._C.vulkan_copy_count() == 0
    assert pytorch_vulkan._C.fallback_count() == 0


def test_gelu_tanh_and_exact_mode_match_cpu(vulkan_backend):
    values = torch.tensor([-4.0, -1.5, 0.0, 1.5, 4.0], dtype=torch.float32)
    tensor = values.to(vulkan_backend)

    result = torch.nn.functional.gelu(tensor, approximate="tanh")
    torch.testing.assert_close(
        result.cpu(),
        torch.nn.functional.gelu(values, approximate="tanh"),
        rtol=2e-5,
        atol=2e-6,
    )

    pytorch_vulkan._C.reset_execution_counters()
    exact = torch.nn.functional.gelu(tensor, approximate="none")
    assert pytorch_vulkan._C.fallback_count() == 0
    torch.testing.assert_close(
        exact.cpu(),
        torch.nn.functional.gelu(values, approximate="none"),
        rtol=2e-6,
        atol=2e-6,
    )


# sigmoid.out and tanh.out are supported since the unary out= suite in
# test_vulkan_out.py replaced their old rejection; gelu.out accepts "tanh" and
# "none", so only an unknown approximation stays rejected.
def test_gelu_out_with_unsupported_approximation_does_not_dispatch(vulkan_backend):
    tensor = torch.ones(2, dtype=torch.float32, device=vulkan_backend)
    output = torch.empty_like(tensor)
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(RuntimeError, match="approximate argument must be either"):
        torch._C._nn.gelu(tensor, approximate="erf", out=output)
    assert pytorch_vulkan._C.compute_dispatch_count() == 0
    assert pytorch_vulkan._C.vulkan_copy_count() == 0
    assert pytorch_vulkan._C.fallback_count() == 0


@pytest.mark.parametrize("method", ["tanh_"])
def test_activation_inplace_variant_is_rejected(vulkan_backend, method):
    tensor = torch.ones(2, dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(
        (RuntimeError, TypeError), match="Vulkan|Could not run|unsupported"
    ):
        getattr(tensor, method)()
    assert pytorch_vulkan._C.compute_dispatch_count() == 0
    assert pytorch_vulkan._C.vulkan_copy_count() == 0
    assert pytorch_vulkan._C.fallback_count() == 0


@pytest.mark.parametrize("operation", [torch.sigmoid, torch.tanh])
def test_activation_rejects_bool_and_float16_matches_cpu(vulkan_backend, operation):
    bool_tensor = torch.tensor([True, False], dtype=torch.bool, device=vulkan_backend)
    with pytest.raises(RuntimeError, match="float32|dtype|support"):
        operation(bool_tensor)
    half = torch.tensor([-1.0, 0.5], dtype=torch.float16)
    actual = operation(half.to(vulkan_backend))
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(actual.cpu(), operation(half))


@pytest.mark.parametrize(
    "operation",
    [
        torch.sigmoid,
        torch.tanh,
        lambda value: torch.nn.functional.gelu(value, approximate="tanh"),
    ],
)
def test_activation_rejects_device_and_rank_limits(vulkan_backend, operation):
    with pytest.raises(RuntimeError, match="device index 0"):
        operation(torch.empty((2,), dtype=torch.float32, device="vk:1"))
    with pytest.raises(RuntimeError, match="rank.*8"):
        operation(torch.empty((1,) * 9, dtype=torch.float32, device=vulkan_backend))
