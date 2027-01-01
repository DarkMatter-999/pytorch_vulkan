"""CPU-reference and Vulkan tests for avg_pool2d_backward.grad_input."""
import pytest
import torch

import pytorch_vulkan


aten = torch.ops.aten
AVG_POOL_ARGS = ([2, 2], [2, 2], [0, 0], False, True, None)


@pytest.fixture
def vulkan_backend():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk:0"


def _cpu_tensors():
    grad_output = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
    input = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    return grad_output, input


def _call_out(grad_output, input, grad_input):
    return aten.avg_pool2d_backward.grad_input(
        grad_output, input, *AVG_POOL_ARGS, grad_input=grad_input
    )


def _call_default(grad_output, input):
    return aten.avg_pool2d_backward.default(grad_output, input, *AVG_POOL_ARGS)


def _assert_one_compute_dispatch():
    dispatches, _, _, fallbacks = pytorch_vulkan._C.execution_counter_snapshot()
    assert dispatches == 1
    assert fallbacks == 0


def test_avg_pool2d_backward_out_returns_and_resizes_grad_input():
    grad_output, input = _cpu_tensors()
    grad_input = torch.empty((0,), dtype=torch.float32)

    result = _call_out(grad_output, input, grad_input)

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(input.shape)
    torch.testing.assert_close(grad_input, _call_default(grad_output, input))


def test_avg_pool2d_backward_out_matches_cpu_and_allocating_vulkan(vulkan_backend):
    cpu_grad_output, cpu_input = _cpu_tensors()
    expected = _call_default(cpu_grad_output, cpu_input)
    grad_output = cpu_grad_output.to(vulkan_backend)
    input = cpu_input.to(vulkan_backend)
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = _call_out(grad_output, input, grad_input)
    pytorch_vulkan._C.synchronize()
    _assert_one_compute_dispatch()
    allocating = aten.avg_pool2d_backward.default(
        grad_output, input, *AVG_POOL_ARGS
    )
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(input.shape)
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(grad_input.cpu(), allocating.cpu(), rtol=0, atol=0)


def test_avg_pool2d_backward_out_preserves_strided_output(vulkan_backend):
    cpu_grad_output, cpu_input = _cpu_tensors()
    expected = _call_default(cpu_grad_output, cpu_input)
    grad_output = cpu_grad_output.to(vulkan_backend)
    input = cpu_input.to(vulkan_backend)
    grad_input = torch.empty(
        (1, 1, 4, 4), dtype=torch.float32, device=vulkan_backend
    ).transpose(-1, -2)
    original_stride = grad_input.stride()
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = _call_out(grad_output, input, grad_input)
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert grad_input.stride() == original_stride
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=2e-5, atol=1e-6)
    _assert_one_compute_dispatch()


def test_avg_pool2d_backward_out_empty_batch_does_not_dispatch(vulkan_backend):
    grad_output = torch.empty((0, 1, 2, 2), dtype=torch.float32, device=vulkan_backend)
    input = torch.empty((0, 1, 4, 4), dtype=torch.float32, device=vulkan_backend)
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = _call_out(grad_output, input, grad_input)

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(input.shape)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


def test_avg_pool2d_backward_out_resizes_nonzero_output(vulkan_backend):
    cpu_grad_output, cpu_input = _cpu_tensors()
    expected = _call_default(cpu_grad_output, cpu_input)
    grad_output = cpu_grad_output.to(vulkan_backend)
    input = cpu_input.to(vulkan_backend)
    grad_input = torch.empty((1,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = _call_out(grad_output, input, grad_input)
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(input.shape)
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=2e-5, atol=1e-6)
    _assert_one_compute_dispatch()


def test_avg_pool2d_backward_out_supports_unbatched_rank3(vulkan_backend):
    cpu_input = torch.zeros((1, 4, 4), dtype=torch.float32)
    cpu_grad_output = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
    args = ([2, 2], [2, 2], [0, 0], False, True, None)
    expected = aten.avg_pool2d_backward.default(cpu_grad_output, cpu_input, *args)
    grad_output = cpu_grad_output.to(vulkan_backend)
    input = cpu_input.to(vulkan_backend)
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = aten.avg_pool2d_backward.grad_input(
        grad_output, input, *args, grad_input=grad_input
    )
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(input.shape)
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=2e-5, atol=1e-6)
    _assert_one_compute_dispatch()


@pytest.mark.parametrize(
    "kernel, stride, padding, ceil_mode, count_include_pad, divisor_override",
    [
        ((2, 2), (2, 2), (1, 1), True, False, None),
        ((2, 3), (1, 2), (1, 0), True, True, 5),
    ],
)
def test_avg_pool2d_backward_out_matches_cpu_for_pooling_geometry(
    vulkan_backend, kernel, stride, padding, ceil_mode, count_include_pad,
    divisor_override,
):
    cpu_input = torch.arange(20, dtype=torch.float32).reshape(1, 1, 4, 5)
    cpu_output = aten.avg_pool2d.default(
        cpu_input, kernel, stride, padding, ceil_mode, count_include_pad,
        divisor_override,
    )
    cpu_grad_output = torch.ones_like(cpu_output)
    args = (kernel, stride, padding, ceil_mode, count_include_pad, divisor_override)
    expected = aten.avg_pool2d_backward.default(cpu_grad_output, cpu_input, *args)
    grad_output = cpu_grad_output.to(vulkan_backend)
    input = cpu_input.to(vulkan_backend)
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = aten.avg_pool2d_backward.grad_input(
        grad_output, input, *args, grad_input=grad_input
    )
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=2e-5, atol=1e-6)
    _assert_one_compute_dispatch()


@pytest.mark.parametrize("alias", ["grad_output", "self"])
def test_avg_pool2d_backward_out_exact_alias_matches_cpu(vulkan_backend, alias):
    cpu_grad_output = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    cpu_input = torch.tensor([[[[-1.0, -2.0], [-3.0, -4.0]]]])
    args = (1, 1), (1, 1), (0, 0), False, True, None
    expected = aten.avg_pool2d_backward.default(cpu_grad_output, cpu_input, *args)

    vk_grad_output = cpu_grad_output.to(vulkan_backend)
    vk_input = cpu_input.to(vulkan_backend)
    grad_input = vk_grad_output if alias == "grad_output" else vk_input
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    result = aten.avg_pool2d_backward.grad_input(
        vk_grad_output, vk_input, *args, grad_input=grad_input
    )
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=0, atol=0)
    _assert_one_compute_dispatch()


def test_avg_pool2d_backward_out_rejects_partial_overlap_before_dispatch(vulkan_backend):
    cpu_storage = torch.arange(5, dtype=torch.float32)
    cpu_grad_output = cpu_storage[:4].view(1, 1, 2, 2)
    cpu_out = cpu_storage[1:].view(1, 1, 2, 2)
    cpu_input = torch.zeros((1, 1, 2, 2), dtype=torch.float32)
    identity_args = ([1, 1], [1, 1], [0, 0], False, True, None)
    # PyTorch 2.4 CPU permits this overlap, but parallel Vulkan writes/reads
    # cannot safely reproduce it. This is an explicit backend restriction.
    cpu_result = aten.avg_pool2d_backward.grad_input(
        cpu_grad_output, cpu_input, *identity_args, grad_input=cpu_out
    )
    assert cpu_result is cpu_out

    storage = torch.arange(5, dtype=torch.float32).to(vulkan_backend)
    grad_output = storage[:4].view(1, 1, 2, 2)
    grad_input = storage[1:].view(1, 1, 2, 2)
    input = torch.zeros((1, 1, 2, 2), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(RuntimeError, match="overlap"):
        aten.avg_pool2d_backward.grad_input(
            grad_output, input, *identity_args, grad_input=grad_input
        )

    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize("requires_grad_arg", ["grad_output", "self", "grad_input"])
def test_avg_pool2d_backward_out_rejects_autograd_before_dispatch(
    vulkan_backend, requires_grad_arg
):
    grad_output, input = (tensor.to(vulkan_backend) for tensor in _cpu_tensors())
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    tensors = {
        "grad_output": grad_output,
        "self": input,
        "grad_input": grad_input,
    }
    tensors[requires_grad_arg].requires_grad_()
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
        _call_out(grad_output, input, grad_input)

    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
