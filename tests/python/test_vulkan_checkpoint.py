"""torch.utils.checkpoint over operators with their own backward functions.

Non-reentrant checkpointing re-runs the forward pass when backward first reads a
saved tensor, so that read has to happen with autograd enabled.
"""

import gc

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import pytorch_vulkan


pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)

F = torch.nn.functional


def _random(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed + sum(shape) + len(shape))
    return torch.randn(*shape, generator=generator)


OPERATIONS = {
    "relu": (torch.relu, [(3, 4)]),
    "sigmoid": (torch.sigmoid, [(3, 4)]),
    "tanh": (torch.tanh, [(3, 4)]),
    "abs": (torch.abs, [(3, 4)]),
    "gelu": (F.gelu, [(3, 4)]),
    "gelu_tanh": (lambda x: F.gelu(x, approximate="tanh"), [(3, 4)]),
    "add": (torch.add, [(3, 4), (3, 4)]),
    "sub": (torch.sub, [(3, 4), (3, 4)]),
    "mul": (torch.mul, [(3, 4), (3, 4)]),
    "mm": (torch.mm, [(3, 4), (4, 2)]),
    "sum": (lambda x: x.sum(1), [(3, 4)]),
    "mean": (lambda x: x.mean(1), [(3, 4)]),
    "amax": (lambda x: x.amax(1), [(3, 4)]),
    "amin": (lambda x: x.amin(0), [(3, 4)]),
    "prod": (lambda x: x.prod(1), [(3, 4)]),
    "softmax": (lambda x: x.softmax(1), [(3, 4)]),
    "log_softmax": (lambda x: x.log_softmax(1), [(3, 4)]),
    "stack": (lambda a, b: torch.stack([a, b]), [(3, 4), (3, 4)]),
    "adaptive_avg_pool2d": (lambda x: F.adaptive_avg_pool2d(x, 2), [(1, 2, 4, 4)]),
    "linear_relu": (
        lambda x, w, b: F.relu(F.linear(x, w, b)), [(3, 4), (2, 4), (2,)]),
    "fused_linear_relu": (
        lambda x, w, b: torch.ops.pytorch_vulkan.linear_relu(x, w, b)
        if x.device.type == "vk" else F.relu(F.linear(x, w, b)),
        [(3, 4), (2, 4), (2,)]),
    "two_saved_layers": (lambda x: torch.tanh(torch.relu(x) * x), [(3, 4)]),
}


def _gradients(operation, shapes, device, dtype, use_reentrant):
    inputs = [
        _random(*shape, seed=index).to(dtype).to(device).requires_grad_()
        for index, shape in enumerate(shapes)
    ]
    if use_reentrant is None:
        output = operation(*inputs)
    else:
        output = checkpoint(operation, *inputs, use_reentrant=use_reentrant)
    output.float().square().sum().backward()
    pytorch_vulkan._C.synchronize()
    return [value.grad.cpu() for value in inputs]


@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("name", sorted(OPERATIONS))
def test_checkpointed_gradients_match_cpu(name, use_reentrant):
    operation, shapes = OPERATIONS[name]
    expected = _gradients(operation, shapes, "cpu", torch.float32, None)
    actual = _gradients(operation, shapes, "vk", torch.float32, use_reentrant)
    for reference, result in zip(expected, actual):
        torch.testing.assert_close(result, reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("name", ["relu", "sigmoid", "tanh", "gelu", "softmax"])
def test_checkpointed_float16_gradients_match_cpu(name):
    operation, shapes = OPERATIONS[name]
    expected = _gradients(operation, shapes, "cpu", torch.float16, None)
    actual = _gradients(operation, shapes, "vk", torch.float16, False)
    for reference, result in zip(expected, actual):
        assert result.dtype == torch.float16
        torch.testing.assert_close(result.float(), reference.float(), rtol=3e-2, atol=2e-2)


@pytest.mark.parametrize("layer", [torch.nn.RNN, torch.nn.LSTM, torch.nn.GRU])
def test_checkpointed_recurrent_layer_matches_cpu(layer):
    def run(device, use_checkpoint):
        torch.manual_seed(0)
        model = layer(4, 3, batch_first=True).to(device)
        data = _random(2, 5, 4).to(device).requires_grad_()
        forward = lambda value: model(value)[0]
        output = (checkpoint(forward, data, use_reentrant=False)
                  if use_checkpoint else forward(data))
        output.square().sum().backward()
        pytorch_vulkan._C.synchronize()
        return [data.grad.cpu()] + [p.grad.cpu() for p in model.parameters()]

    for reference, result in zip(run("cpu", False), run("vk", True)):
        torch.testing.assert_close(result, reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("mixed", [False, True])
def test_checkpointed_model_trains(mixed):
    def run(device, use_checkpoint):
        torch.manual_seed(0)
        blocks = [
            torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU(), torch.nn.Tanh())
            for _ in range(3)
        ]
        model = torch.nn.ModuleList(blocks).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        data = _random(4, 8).to(device)
        losses = []
        for _ in range(3):
            optimizer.zero_grad()
            with torch.autocast("vk", enabled=mixed and device == "vk"):
                value = data
                for block in model:
                    value = (checkpoint(block, value, use_reentrant=False)
                             if use_checkpoint else block(value))
                loss = F.mse_loss(value, data)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return losses

    assert run("vk", True) == pytest.approx(run("cpu", False), rel=2e-2)


SAVES_OUTPUT = ["relu", "sigmoid", "tanh", "amax", "prod", "softmax", "fused_linear_relu"]


def _live_allocations():
    gc.collect()
    pytorch_vulkan._C.synchronize()
    return pytorch_vulkan._C.live_resource_snapshot()[6]


@pytest.mark.parametrize("name", SAVES_OUTPUT + ["rnn_sequence"])
def test_failed_save_does_not_leak_the_output(name):
    """Checkpoint's early stop throws from the pack hook in the middle of a forward."""
    if name == "rnn_sequence":
        operation = torch.ops.pytorch_vulkan.rnn_sequence
        shapes = [(5, 2, 4), (3, 4), (3, 3), (3,)]
    else:
        operation, shapes = OPERATIONS[name]
    inputs = [_random(*shape).to("vk").requires_grad_() for shape in shapes]

    def pack(tensor):
        raise ValueError("stop")

    def attempt():
        with pytest.raises(ValueError, match="stop"):
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
                operation(*inputs)

    attempt()
    before = _live_allocations()
    for _ in range(5):
        attempt()
    assert _live_allocations() <= before


@pytest.mark.parametrize("name", SAVES_OUTPUT)
def test_modifying_a_saved_output_in_place_is_still_detected(name):
    operation, shapes = OPERATIONS[name]
    inputs = [_random(*shape).to("vk").requires_grad_() for shape in shapes]
    output = operation(*inputs)
    output.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()
