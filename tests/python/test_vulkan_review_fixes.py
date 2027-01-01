"""Regressions found by code review of the PyTorch 2.16 branch."""

import pytest
import torch

import pytorch_vulkan


pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)


def _random(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed + sum(shape) + len(shape))
    return torch.randn(*shape, generator=generator)


# The descriptor arena holds 4096 sets per layout, so these run well past that
# without ever reading a result back.
def test_long_run_of_operators_without_a_host_sync():
    x = torch.zeros(4).to("vk")
    for _ in range(10_000):
        x = x + 1
    assert x.cpu().tolist() == [10_000.0] * 4


def test_long_sequence_lstm_backward_without_a_host_sync():
    torch.manual_seed(0)
    reference = torch.nn.LSTM(4, 4, num_layers=2)
    model = torch.nn.LSTM(4, 4, num_layers=2)
    model.load_state_dict(reference.state_dict())
    model.to("vk")
    inputs = _random(96, 2, 4)

    for _ in range(3):
        reference(inputs)[0].sum().backward()
        model(inputs.to("vk"))[0].sum().backward()

    for expected, actual in zip(reference.parameters(), model.parameters()):
        torch.testing.assert_close(actual.grad.cpu(), expected.grad, rtol=1e-3, atol=1e-3)


def test_truncating_division_matches_cpu():
    divisors = [3.0, 7.0, 10.0, 0.1, 0.7, -3.0, -0.1, 1e-3]
    pairs = [(n * y, y) for y in divisors for n in (-97, -9, -3, -1, 1, 2, 3, 9, 97)]
    pairs += [(x, y) for y in divisors for x in (1.0, -1.0, 7.5, 100.0, 0.05)]
    pairs += [(1.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (0.0, -3.0), (3.0, float("inf"))]
    x, y = (torch.tensor(values) for values in zip(*pairs))

    expected = torch.div(x, y, rounding_mode="trunc")
    actual = torch.div(x.to("vk"), y.to("vk"), rounding_mode="trunc").cpu()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("weighting", ["plain", "weight", "pos_weight"])
def test_bce_with_logits_loss_backward(reduction, weighting):
    logits = _random(3, 4)
    target = _random(3, 4, seed=1).sigmoid()
    options = {} if weighting == "plain" else {weighting: _random(4, seed=2).exp()}

    results = []
    for device in ("cpu", "vk"):
        leaf = logits.clone().to(device).requires_grad_()
        loss = torch.nn.BCEWithLogitsLoss(
            reduction=reduction, **{k: v.to(device) for k, v in options.items()}
        )(leaf, target.to(device))
        loss.sum().backward()
        results.append((loss.detach().cpu(), leaf.grad.cpu()))

    torch.testing.assert_close(results[1], results[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sigmoid_inplace_matches_cpu_through_a_strided_view(dtype):
    values = _random(3, 4).to(dtype)

    results = []
    for device in ("cpu", "vk"):
        leaf = values.clone().to(device).requires_grad_()
        hidden = leaf * 2
        view = hidden.t()
        assert view.sigmoid_() is view
        (hidden * hidden).sum().backward()
        results.append((hidden.detach().cpu(), leaf.grad.cpu()))

    torch.testing.assert_close(results[1], results[0])


@pytest.mark.parametrize("length", [1, 2, 3, 17, 1024, 1025, 5000])
@pytest.mark.parametrize("descending", [False, True])
def test_sort_and_topk_match_cpu(length, descending):
    # Rounding leaves many ties, which a stable sort must keep in order.
    values = (_random(2, length, 3) * 8).round()
    values[0, ::7, 0] = float("nan")

    for dim, x in ((1, values), (-1, values.transpose(1, 2).long().contiguous())):
        expected = x.sort(dim=dim, descending=descending, stable=True)
        actual = x.to("vk").sort(dim=dim, descending=descending, stable=True)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, equal_nan=True)

    k = min(length, 5)
    torch.testing.assert_close(
        values.to("vk").topk(k, dim=1, largest=descending).values.cpu(),
        values.topk(k, dim=1, largest=descending).values,
        equal_nan=True,
    )


# One dispatch sorting a whole line on one thread outlives the GPU watchdog on
# long inputs, so the work must be spread over one dispatch per merge pass.
def test_long_sort_is_split_into_passes():
    x = _random(4096).to("vk")
    pytorch_vulkan._C.reset_execution_counters()
    x.sort()
    assert pytorch_vulkan._C.compute_dispatch_count() >= 12


# These backward functions compute untracked gradients. Asking for a graph has
# to fail: the second derivative would otherwise be silently wrong.
FIRST_ORDER_ONLY = {
    "relu": (torch.relu, (2, 3)),
    "sigmoid": (torch.sigmoid, (2, 3)),
    "tanh": (torch.tanh, (2, 3)),
    "abs": (torch.abs, (2, 3)),
    "neg": (torch.neg, (2, 3)),
    "sub": (lambda x: x - x, (2, 3)),
    "sub_scalar": (lambda x: x - 1, (2, 3)),
    "rsub_scalar": (lambda x: 3 - x, (2, 3)),
    "mean": (lambda x: x.mean(1), (2, 3)),
    "amax": (lambda x: x.amax(1), (2, 3)),
    "amin": (lambda x: x.amin(1), (2, 3)),
    "prod": (lambda x: x.prod(1), (2, 3)),
    "softmax": (lambda x: x.softmax(1), (2, 3)),
    "log_softmax": (lambda x: x.log_softmax(1), (2, 3)),
    "stack": (lambda x: torch.stack([x, x]), (2, 3)),
    "adaptive_avg_pool2d": (
        lambda x: torch.nn.functional.adaptive_avg_pool2d(x, 1), (1, 2, 3, 3)),
}


@pytest.mark.parametrize("name", sorted(FIRST_ORDER_ONLY))
def test_create_graph_is_rejected_instead_of_giving_wrong_gradients(name):
    function, shape = FIRST_ORDER_ONLY[name]
    x = _random(*shape).to("vk").requires_grad_()
    output = function(x)
    with pytest.raises(RuntimeError, match="higher-order"):
        torch.autograd.grad(output, x, torch.ones_like(output), create_graph=True)


# PyTorch differentiates these itself, so second derivatives keep working.
@pytest.mark.parametrize("function", [
    lambda x: x + x, lambda x: x + 1, lambda x: x * x, lambda x: x * 2,
    lambda x: x.sum(1), lambda x: x @ x.t(),
], ids=["add", "add_scalar", "mul", "mul_scalar", "sum", "mm"])
def test_second_derivative_matches_cpu(function):
    results = []
    for device in ("cpu", "vk"):
        x = _random(2, 3).to(device).requires_grad_()
        first, = torch.autograd.grad(function(x).square().sum(), x, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), x)
        results.append(second.cpu())
    torch.testing.assert_close(results[1], results[0])


def test_softmax_backward_after_transpose():
    values, weight = _random(3, 4), _random(4, 3)
    for name in ("softmax", "log_softmax"):
        results = []
        for device in ("cpu", "vk"):
            x = values.clone().to(device).requires_grad_()
            y = getattr(x.t(), name)(1)
            (y * weight.to(device)).sum().backward()
            results.append(x.grad.cpu())
        torch.testing.assert_close(results[1], results[0])


@pytest.mark.parametrize("size", [1, 4])
def test_int64_vector_increment(size):
    results = []
    for device in ("cpu", "vk"):
        counter = torch.arange(size).to(device)
        counter += 1
        counter.add_(2)
        results.append(counter.cpu())
    torch.testing.assert_close(results[1], results[0])


def test_relu_keeps_nan():
    values = torch.tensor([float("nan"), -1.0, 0.0, 2.0, float("-inf")])
    for dtype in (torch.float32, torch.float16):
        x = values.to(dtype)
        for function in (torch.relu, torch.relu_, torch.nn.functional.relu):
            torch.testing.assert_close(
                function(x.clone().to("vk")).cpu(), function(x.clone()), equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int64, torch.bool])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_single_element_to_python_scalar(dtype, shape):
    x = torch.ones(shape, dtype=dtype).to("vk")
    expected = torch.ones(shape, dtype=dtype)
    assert x.item() == expected.item()
    assert bool(x) == bool(expected)
    assert float(x) == float(expected)


def test_float16_tensor_prints():
    values = torch.tensor([1.5, -2.0], dtype=torch.float16)
    assert "1.5000, -2.0000" in repr(values.to("vk"))


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.bool, torch.float16])
def test_non_blocking_copy_to_device(dtype):
    values = torch.arange(5).to(dtype)
    moved = values.to("vk", non_blocking=True)
    torch.testing.assert_close(moved.cpu(), values)


@pytest.mark.parametrize("operation", ["__mod__", "__floordiv__", "remainder", "fmod"])
def test_integer_division_by_a_zero_scalar_raises_like_cpu(operation):
    for device in ("cpu", "vk"):
        x = torch.arange(3).to(device)
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            getattr(x, operation)(0)
