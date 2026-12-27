"""Mixed-precision training: autocast, float16 gradients and GradScaler."""

import pytest
import torch

import pytorch_vulkan


pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)

F = torch.nn.functional


def _random(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed + sum(shape) + len(shape))
    return torch.randn(*shape, generator=generator)


def _sync():
    pytorch_vulkan._C.synchronize()


def _autocast():
    return torch.autocast("vk", dtype=torch.float16)


def _to(tensor, like):
    return tensor.to(like.device)


# PyTorch's CUDA autocast policy: which dtype each result has.
POLICY = {
    "mm": (lambda a, b: a @ b, torch.float16),
    "matmul": (lambda a, b: torch.matmul(a, b), torch.float16),
    "linear": (lambda a, b: F.linear(a, b), torch.float16),
    "conv2d": (lambda a, b: F.conv2d(a.reshape(1, 1, 4, 4), b.reshape(1, 1, 4, 4)), torch.float16),
    "relu": (lambda a, b: a.relu(), torch.float32),
    "add": (lambda a, b: a + b, torch.float32),
    "relu_after_mm": (lambda a, b: (a @ b).relu(), torch.float16),
    "add_mixed": (lambda a, b: (a @ b) + b, torch.float32),
    "softmax": (lambda a, b: (a @ b).softmax(-1), torch.float32),
    "log_softmax": (lambda a, b: (a @ b).log_softmax(-1), torch.float32),
    "exp": (lambda a, b: (a @ b).exp(), torch.float32),
    "layer_norm": (lambda a, b: F.layer_norm(a @ b, (4,)), torch.float32),
    "mse_loss": (lambda a, b: F.mse_loss(a @ b, b), torch.float32),
    "cross_entropy": (
        lambda a, b: F.cross_entropy(a @ b, _to(torch.tensor([0, 1, 2, 3]), a)),
        torch.float32,
    ),
    "cat": (lambda a, b: torch.cat([a @ b, a]), torch.float32),
}


@pytest.mark.parametrize("name", sorted(POLICY))
def test_autocast_result_dtype_follows_the_cuda_policy(name):
    operation, expected = POLICY[name]
    a, b = _random(4, 4).to("vk"), _random(4, 4, seed=1).to("vk")
    with torch.no_grad(), _autocast():
        result = operation(a, b)
    with torch.no_grad():
        reference = operation(a.cpu(), b.cpu())
    _sync()
    assert result.dtype == expected
    torch.testing.assert_close(result.cpu().float(), reference, rtol=2e-2, atol=1e-2)


def test_autocast_defaults_to_float16_and_can_be_nested_off():
    a = _random(3, 3).to("vk")
    with torch.autocast("vk"):
        assert (a @ a).dtype == torch.float16
        with torch.autocast("vk", enabled=False):
            assert (a @ a).dtype == torch.float32
    assert (a @ a).dtype == torch.float32


# Gradients with float16 operands, as inside an autocast region.
GRADIENTS = {
    "layer_norm": (lambda a, w, b: F.layer_norm(a, (4,), w, b), [(3, 4), (4,), (4,)]),
    "embedding": (
        lambda w: F.embedding(_to(torch.tensor([[0, 2], [2, 1]]), w), w), [(4, 3)]),
    "conv2d": (
        lambda x, w, b: F.conv2d(x, w, b, padding=1), [(2, 3, 5, 5), (4, 3, 3, 3), (4,)]),
    "conv1d": (lambda x, w: F.conv1d(x, w), [(2, 3, 6), (4, 3, 3)]),
    "max_pool2d": (lambda x: F.max_pool2d(x, 2), [(2, 3, 4, 4)]),
    "avg_pool2d": (lambda x: F.avg_pool2d(x, 2), [(2, 3, 4, 4)]),
    "adaptive_avg_pool2d": (lambda x: F.adaptive_avg_pool2d(x, 1), [(2, 3, 4, 4)]),
    "upsample_nearest": (lambda x: F.interpolate(x, scale_factor=2), [(1, 2, 3, 3)]),
    "upsample_bilinear": (
        lambda x: F.interpolate(x, scale_factor=2, mode="bilinear"), [(1, 2, 3, 3)]),
    "index_select": (
        lambda a: a.index_select(0, _to(torch.tensor([2, 0, 2]), a)), [(3, 4)]),
    "leaky_relu": (F.leaky_relu, [(3, 4)]),
    "elu": (F.elu, [(3, 4)]),
    "hardtanh": (F.hardtanh, [(3, 4)]),
    "hardswish": (F.hardswish, [(3, 4)]),
    "softplus": (F.softplus, [(3, 4)]),
    "mish": (F.mish, [(3, 4)]),
    "glu": (F.glu, [(3, 4)]),
}


@pytest.mark.parametrize("name", sorted(GRADIENTS))
def test_float16_gradients_match_cpu(name):
    operation, shapes = GRADIENTS[name]
    values = [_random(*shape, seed=index).half() for index, shape in enumerate(shapes)]
    host = [value.clone().requires_grad_() for value in values]
    device = [value.to("vk").requires_grad_() for value in values]
    operation(*host).float().square().sum().backward()
    operation(*device).float().square().sum().backward()
    _sync()
    for expected, actual in zip(host, device):
        assert actual.grad.dtype == torch.float16
        torch.testing.assert_close(
            actual.grad.cpu().float(), expected.grad.float(), rtol=3e-2, atol=2e-2)


def test_batch_norm_trains_with_float16_input_and_float32_weights():
    data = _random(4, 3, 5, 5)
    reference = torch.nn.BatchNorm2d(3)
    device = torch.nn.BatchNorm2d(3).to("vk")
    host_input = data.clone().requires_grad_()
    device_input = data.half().to("vk").requires_grad_()
    expected = reference(host_input)
    actual = device(device_input)
    assert actual.dtype == torch.float16
    weights = _random(*data.shape, seed=3)
    (expected * weights).sum().backward()
    (actual.float() * weights.to("vk")).sum().backward()
    _sync()

    def close(a, b):
        torch.testing.assert_close(a.cpu().float(), b, rtol=2e-2, atol=2e-2)

    close(actual, expected)
    close(device_input.grad, host_input.grad)
    for name in ("weight", "bias"):
        assert getattr(device, name).grad.dtype == torch.float32
        close(getattr(device, name).grad, getattr(reference, name).grad)
    close(device.running_mean, reference.running_mean)
    close(device.running_var, reference.running_var)


def test_half_batch_norm_updates_its_running_statistics():
    data = _random(4, 3, 5, 5) + 2
    reference = torch.nn.BatchNorm2d(3)
    reference(data)
    module = torch.nn.BatchNorm2d(3).half().to("vk")
    module(data.half().to("vk"))
    _sync()
    torch.testing.assert_close(
        module.running_mean.cpu().float(), reference.running_mean, rtol=1e-2, atol=1e-2)


def test_double_reciprocal_and_narrowing_match_cpu():
    if not pytorch_vulkan.formatter_double_supported():
        pytest.skip("no shaderFloat64")
    for value in (65536.0, 3.0, 0.125):
        scale = torch.full((), value, device="vk")
        result = scale.double().reciprocal().float()
        _sync()
        assert result.dtype == torch.float32
        assert result.cpu() == torch.tensor(value).double().reciprocal().float()


def test_scaler_unscales_gradients():
    weight = torch.ones(3, device="vk", requires_grad=True)
    optimizer = torch.optim.SGD([weight], lr=0.5)
    scaler = torch.amp.GradScaler("vk", init_scale=1024.0)
    scaled = scaler.scale((weight * torch.tensor([1.0, 2.0, 3.0]).to("vk")).sum())
    scaled.backward()
    scaler.unscale_(optimizer)
    _sync()
    assert torch.equal(weight.grad.cpu(), torch.tensor([1.0, 2.0, 3.0]))
    scaler.step(optimizer)
    scaler.update()
    _sync()
    assert torch.equal(weight.detach().cpu(), torch.tensor([0.5, 0.0, -0.5]))
    assert scaler.get_scale() == 1024.0


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_scaler_skips_the_step_and_backs_off_on_non_finite_gradients(bad):
    weights = [torch.ones(2, device="vk", requires_grad=True) for _ in range(2)]
    optimizer = torch.optim.SGD(weights, lr=0.5)
    scaler = torch.amp.GradScaler("vk", init_scale=8.0)
    factor = torch.tensor([1.0, bad]).to("vk")
    scaler.scale((weights[0] * 2).sum() + (weights[1] * factor).sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    _sync()
    assert scaler.get_scale() == 4.0
    for weight in weights:
        assert torch.equal(weight.detach().cpu(), torch.ones(2))


def test_scaler_grows_the_scale_after_clean_steps():
    weight = torch.ones(2, device="vk", requires_grad=True)
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler("vk", init_scale=8.0, growth_interval=2)
    for _ in range(2):
        optimizer.zero_grad()
        scaler.scale(weight.sum()).backward()
        scaler.step(optimizer)
        scaler.update()
    assert scaler.get_scale() == 16.0


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.convolution = torch.nn.Conv2d(1, 4, 3, padding=1)
        self.norm = torch.nn.BatchNorm2d(4)
        self.hidden = torch.nn.Linear(64, 16)
        self.layer_norm = torch.nn.LayerNorm(16)
        self.output = torch.nn.Linear(16, 3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.norm(self.convolution(x))), 2)
        x = F.gelu(self.hidden(x.flatten(1)))
        return self.output(self.layer_norm(x))


class _Sequence(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 16)
        self.block = torch.nn.TransformerEncoderLayer(
            16, 2, 32, dropout=0.0, batch_first=True, norm_first=True)
        self.output = torch.nn.Linear(16, 8)

    def forward(self, tokens):
        return self.output(self.block(self.embedding(tokens))).flatten(0, 1)


def _train(model, inputs, targets, device, mixed, optimizer_type):
    torch.manual_seed(0)
    model = model().to(device)
    optimizer = optimizer_type(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("vk", enabled=mixed)
    inputs, targets = inputs.to(device), targets.to(device)
    losses = []
    for _ in range(4):
        optimizer.zero_grad()
        with torch.autocast("vk", dtype=torch.float16, enabled=mixed):
            loss = F.cross_entropy(model(inputs), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return losses


@pytest.mark.parametrize("optimizer", [torch.optim.SGD, torch.optim.AdamW])
@pytest.mark.parametrize(
    "model, inputs, targets",
    [
        (_Net, _random(6, 1, 8, 8), torch.tensor([0, 1, 2, 0, 1, 2])),
        (_Sequence, torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([2, 3, 4, 5, 6, 7])),
    ],
    ids=["convolutional", "transformer"],
)
def test_mixed_precision_training_follows_float32(model, inputs, targets, optimizer):
    reference = _train(model, inputs, targets, "cpu", False, optimizer)
    mixed = _train(model, inputs, targets, "vk", True, optimizer)
    assert mixed[-1] < mixed[0]
    assert mixed == pytest.approx(reference, rel=5e-2, abs=2e-2)


def _index(values, like):
    return _to(torch.tensor(values), like)


# Operators that run on the float16 output of an earlier layer in a region.
AFTER_A_LAYER = {
    "argmax": lambda h: h.argmax(-1),
    "max_dim": lambda h: h.max(-1).values,
    "min_dim": lambda h: h.min(1).values,
    "amax_dim": lambda h: h.amax(dim=0),
    "topk": lambda h: h.topk(2).values,
    "sort": lambda h: h.sort().values,
    "gather": lambda h: h.gather(1, _index([[1], [0], [2]], h)),
    "scatter": lambda h: h.scatter(1, _index([[1], [0], [2]], h), 0.5),
    "advanced_index": lambda h: h[_index([2, 0], h)],
    "index_put": lambda h: h.index_put((_index([0], h),), h[:1] * 2),
    "tril": torch.tril,
    "repeat": lambda h: h.repeat(2, 2),
    "roll": lambda h: h.roll(1),
    "cumsum": lambda h: h.cumsum(1),
    "normalize": lambda h: F.normalize(h, dim=-1),
    "masked_select": lambda h: h.masked_select(h > 0),
}


@pytest.mark.parametrize("name", sorted(AFTER_A_LAYER))
def test_operators_work_on_float16_layer_outputs(name):
    operation = AFTER_A_LAYER[name]
    a, b = _random(3, 4), _random(4, 4, seed=1)
    host = a.clone().requires_grad_()
    expected = operation(F.linear(host, b))
    device = a.to("vk").requires_grad_()
    with _autocast():
        actual = operation(F.linear(device, b.to("vk")))
    _sync()
    torch.testing.assert_close(
        actual.cpu().float() if actual.is_floating_point() else actual.cpu(),
        expected, rtol=2e-2, atol=1e-2)
    if expected.requires_grad:
        expected.sum().backward()
        actual.float().sum().backward()
        _sync()
        torch.testing.assert_close(device.grad.cpu(), host.grad, rtol=3e-2, atol=2e-2)


def test_float16_random_fill():
    values = torch.empty(4000, dtype=torch.float16, device="vk")
    values.normal_()
    _sync()
    host = values.cpu().float()
    assert abs(host.mean()) < 0.1 and abs(host.std() - 1) < 0.1
    values.uniform_(2, 3)
    _sync()
    host = values.cpu().float()
    assert host.min() >= 2 and host.max() <= 3 and abs(host.mean() - 2.5) < 0.05
