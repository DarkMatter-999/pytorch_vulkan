"""CPU-reference and Vulkan tests for interpolation backward out overloads."""
import pytest
import torch

import pytorch_vulkan


aten = torch.ops.aten
OUTPUT_SIZE = [4, 5]
INPUT_SIZE = [1, 2, 2, 3]
MODE_CASES = (
    ("bilinear", aten.upsample_bilinear2d_backward.grad_input,
     aten.upsample_bilinear2d_backward.default, (False, None, None), 1e-5),
    ("nearest", aten.upsample_nearest2d_backward.grad_input,
     aten.upsample_nearest2d_backward.default, (None, None), 0.0),
    ("nearest_exact", aten._upsample_nearest_exact2d_backward.grad_input,
     aten._upsample_nearest_exact2d_backward.default, (None, None), 0.0),
)


@pytest.fixture
def vulkan_backend():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk:0"


def _arguments(mode, grad_output, *, identity=False, align_corners=False):
    output_size = [2, 3] if identity else OUTPUT_SIZE
    input_size = [1, 2, 2, 3]
    if mode == "bilinear":
        return (grad_output, output_size, input_size, align_corners, None, None)
    return (grad_output, output_size, input_size, None, None)


def _seeded_grad(mode, *, identity=False):
    generator = torch.Generator().manual_seed(311)
    shape = (1, 2, 2, 3) if identity else (1, 2, *OUTPUT_SIZE)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def _assert_one_compute_dispatch():
    dispatches, _, _, fallbacks = pytorch_vulkan._C.execution_counter_snapshot()
    assert dispatches == 1
    assert fallbacks == 0


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
def test_interpolation_backward_out_returns_and_resizes_cpu(
    mode, out_op, default_op, extra, tolerance
):
    grad_output = _seeded_grad(mode)
    args = _arguments(mode, grad_output, align_corners=extra[0] if mode == "bilinear" else False)
    expected = default_op(*args)
    grad_input = torch.empty((0,), dtype=torch.float32)

    result = out_op(*args, grad_input=grad_input)

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(INPUT_SIZE)
    torch.testing.assert_close(grad_input, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
def test_interpolation_backward_out_matches_cpu_and_allocating_vulkan(
    vulkan_backend, mode, out_op, default_op, extra, tolerance
):
    cpu_grad_output = _seeded_grad(mode)
    align_corners = extra[0] if mode == "bilinear" else False
    cpu_args = _arguments(mode, cpu_grad_output, align_corners=align_corners)
    expected = default_op(*cpu_args)
    grad_output = cpu_grad_output.to(vulkan_backend)
    args = _arguments(mode, grad_output, align_corners=align_corners)
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = out_op(*args, grad_input=grad_input)
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(INPUT_SIZE)
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=tolerance, atol=tolerance)
    _assert_one_compute_dispatch()
    allocating = default_op(*args)
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(grad_input.cpu(), allocating.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
def test_interpolation_backward_out_preserves_noncontiguous_output(
    vulkan_backend, mode, out_op, default_op, extra, tolerance
):
    cpu_grad_output = _seeded_grad(mode)
    align_corners = extra[0] if mode == "bilinear" else False
    expected = default_op(
        *_arguments(mode, cpu_grad_output, align_corners=align_corners)
    )
    grad_output = cpu_grad_output.to(vulkan_backend)
    args = _arguments(mode, grad_output, align_corners=align_corners)
    grad_input = torch.empty(
        (INPUT_SIZE[0], INPUT_SIZE[1], INPUT_SIZE[3], INPUT_SIZE[2]),
        dtype=torch.float32,
        device=vulkan_backend,
    ).transpose(-1, -2)
    original_stride = grad_input.stride()
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = out_op(*args, grad_input=grad_input)
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert grad_input.stride() == original_stride
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=tolerance, atol=tolerance)
    _assert_one_compute_dispatch()


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
def test_interpolation_backward_out_resizes_nonempty_output(
    vulkan_backend, mode, out_op, default_op, extra, tolerance
):
    cpu_grad_output = _seeded_grad(mode)
    align_corners = extra[0] if mode == "bilinear" else False
    expected = default_op(
        *_arguments(mode, cpu_grad_output, align_corners=align_corners)
    )
    grad_output = cpu_grad_output.to(vulkan_backend)
    args = _arguments(mode, grad_output, align_corners=align_corners)
    grad_input = torch.empty((1,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = out_op(*args, grad_input=grad_input)
    pytorch_vulkan._C.synchronize()

    assert result is grad_input
    assert tuple(grad_input.shape) == tuple(INPUT_SIZE)
    torch.testing.assert_close(grad_input.cpu(), expected, rtol=tolerance, atol=tolerance)
    _assert_one_compute_dispatch()


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
def test_interpolation_backward_out_identity_alias_is_safe(
    vulkan_backend, mode, out_op, default_op, extra, tolerance
):
    cpu_grad_output = _seeded_grad(mode, identity=True)
    align_corners = extra[0] if mode == "bilinear" else False
    args_cpu = _arguments(mode, cpu_grad_output, identity=True,
                          align_corners=align_corners)
    expected = default_op(*args_cpu)
    grad_output = cpu_grad_output.to(vulkan_backend)
    args = _arguments(mode, grad_output, identity=True, align_corners=align_corners)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = out_op(*args, grad_input=grad_output)
    pytorch_vulkan._C.synchronize()

    assert result is grad_output
    torch.testing.assert_close(grad_output.cpu(), expected, rtol=tolerance, atol=tolerance)
    _assert_one_compute_dispatch()


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
def test_interpolation_backward_out_empty_batch_does_not_dispatch(
    vulkan_backend, mode, out_op, default_op, extra, tolerance
):
    grad_output = torch.empty((0, 2, *OUTPUT_SIZE), dtype=torch.float32,
                              device=vulkan_backend)
    args = list(_arguments(mode, grad_output,
                           align_corners=extra[0] if mode == "bilinear" else False))
    args[2] = [0, 2, 2, 3]
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    result = out_op(*args, grad_input=grad_input)

    assert result is grad_input
    assert tuple(grad_input.shape) == (0, 2, 2, 3)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize("mode,out_op,default_op,extra,tolerance", MODE_CASES)
@pytest.mark.parametrize("requires_grad_arg", ["grad_output", "grad_input"])
def test_interpolation_backward_out_rejects_autograd_before_dispatch(
    vulkan_backend, mode, out_op, default_op, extra, tolerance, requires_grad_arg
):
    grad_output = _seeded_grad(mode).to(vulkan_backend)
    args = _arguments(mode, grad_output,
                      align_corners=extra[0] if mode == "bilinear" else False)
    grad_input = torch.empty((0,), dtype=torch.float32, device=vulkan_backend)
    (grad_output if requires_grad_arg == "grad_output" else grad_input).requires_grad_()
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
        out_op(*args, grad_input=grad_input)

    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


def test_nearest_and_nearest_exact_backward_remain_distinct_on_cpu():
    grad_output = _seeded_grad("nearest")
    args = _arguments("nearest", grad_output)
    nearest = aten.upsample_nearest2d_backward.default(*args)
    exact_args = (grad_output, OUTPUT_SIZE, INPUT_SIZE, None, None)
    nearest_exact = aten._upsample_nearest_exact2d_backward.default(*exact_args)
    assert not torch.equal(nearest, nearest_exact)


def test_interpolation_backward_out_rejects_nonidentical_full_alias_before_dispatch(
    vulkan_backend,
):
    cpu_grad_output = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
    cpu_out = cpu_grad_output.transpose(-1, -2)
    cpu_result = aten.upsample_nearest2d_backward.grad_input(
        cpu_grad_output, [2, 2], [1, 1, 2, 2], None, None, grad_input=cpu_out
    )
    assert cpu_result is cpu_out

    grad_output = cpu_grad_output.to(vulkan_backend)
    grad_input = grad_output.transpose(-1, -2)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(RuntimeError, match="overlaps grad_output"):
        aten.upsample_nearest2d_backward.grad_input(
            grad_output, [2, 2], [1, 1, 2, 2], None, None,
            grad_input=grad_input,
        )

    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize("overlap", ["partial", "internal"])
def test_interpolation_backward_out_rejects_unsafe_overlap_before_dispatch(
    vulkan_backend, overlap,
):
    cpu_storage = torch.arange(5, dtype=torch.float32)
    cpu_grad_output = cpu_storage[:4].reshape(1, 1, 2, 2)
    cpu_input = torch.zeros((1, 1, 2, 2), dtype=torch.float32)
    if overlap == "partial":
        cpu_grad_input = cpu_storage[1:].reshape(1, 1, 2, 2)
    else:
        cpu_grad_input = torch.empty((1, 1, 1, 2), dtype=torch.float32).expand(1, 1, 2, 2)
    if overlap == "partial":
        # PyTorch CPU accepts partial overlap; the backend rejects it because
        # parallel shader reads/writes cannot preserve the CPU iteration order.
        aten.upsample_nearest2d_backward.grad_input(
            cpu_grad_output, [2, 2], [1, 1, 2, 2], None, None,
            grad_input=cpu_grad_input,
        )
    else:
        # PyTorch itself rejects an internally overlapping out tensor.
        with pytest.raises(RuntimeError, match="single memory location"):
            aten.upsample_nearest2d_backward.grad_input(
                cpu_grad_output, [2, 2], [1, 1, 2, 2], None, None,
                grad_input=cpu_grad_input,
            )

    storage = cpu_storage.to(vulkan_backend)
    grad_output = storage[:4].reshape(1, 1, 2, 2)
    input = cpu_input.to(vulkan_backend)
    if overlap == "partial":
        grad_input = storage[1:].reshape(1, 1, 2, 2)
        message = "overlaps grad_output"
    else:
        grad_input = torch.empty(
            (1, 1, 1, 2), dtype=torch.float32, device=vulkan_backend
        ).expand(1, 1, 2, 2)
        message = "internal overlap"
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()

    with pytest.raises(RuntimeError, match=message):
        aten.upsample_nearest2d_backward.grad_input(
            grad_output, [2, 2], [1, 1, 2, 2], None, None,
            grad_input=grad_input,
        )

    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
