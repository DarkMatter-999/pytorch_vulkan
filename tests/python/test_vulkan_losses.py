"""Losses, xlogy and PReLU, compared with the CPU reference."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_vulkan

DEVICE = "vk:0"
REDUCTIONS = ["none", "mean", "sum"]


def values(*shape, seed=0, low=-3.0, high=3.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=generator) * (high - low) + low


def compare(function, inputs, grad=(0,), rtol=1e-4, atol=1e-5):
    results = []
    for device in ("cpu", DEVICE):
        moved = [x.clone().to(device) for x in inputs]
        for i in grad:
            moved[i].requires_grad_()
        out = function(*moved)
        outs = [out]
        if grad:
            seed = torch.arange(1, out.numel() + 1, dtype=torch.float32,
                                device=out.device).reshape(out.shape) / out.numel()
            out.backward(seed)
            outs += [moved[i].grad for i in grad]
        pytorch_vulkan._C.synchronize()
        results.append([o.detach().cpu() for o in outs])
    for want, got in zip(*results):
        assert got.shape == want.shape and got.dtype == want.dtype
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0, 2.5])
def test_smooth_l1(reduction, beta):
    compare(lambda x, t: F.smooth_l1_loss(x, t, reduction=reduction, beta=beta),
            [values(4, 5, seed=1), values(4, 5, seed=2)], grad=(0, 1))


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("delta", [0.3, 1.0, 2.5])
def test_huber(reduction, delta):
    compare(lambda x, t: F.huber_loss(x, t, reduction=reduction, delta=delta),
            [values(4, 5, seed=1), values(4, 5, seed=2)], grad=(0, 1))


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("weighted", [False, True])
def test_binary_cross_entropy(reduction, weighted):
    inputs = [values(4, 5, seed=1, low=0.02, high=0.98),
              values(4, 5, seed=2, low=0, high=1)]
    if weighted:
        inputs.append(values(5, seed=3, low=0, high=2))
    compare(lambda x, t, w=None: F.binary_cross_entropy(x, t, w, reduction=reduction),
            inputs)


def test_binary_cross_entropy_at_the_ends_is_clamped_like_cpu():
    x = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.5])
    t = torch.tensor([0.0, 1.0, 1.0, 0.0, 0.5])
    compare(lambda x, t: F.binary_cross_entropy(x, t, reduction="none"), [x, t])


@pytest.mark.parametrize("reduction", ["none", "mean", "sum", "batchmean"])
@pytest.mark.parametrize("log_target", [False, True])
def test_kl_div(reduction, log_target):
    target = values(4, 5, seed=2).softmax(1)
    target[0, 0] = 0.0
    if log_target:
        target = values(4, 5, seed=2).log_softmax(1)
    compare(lambda x, t: F.kl_div(x, t, reduction=reduction, log_target=log_target),
            [values(4, 5, seed=1).log_softmax(1), target])


def test_xlogy():
    x = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, -1.0, float("nan")])
    y = torch.tensor([0.0, -1.0, float("nan"), 0.0, 3.0, 2.0, 1.0])
    compare(torch.xlogy, [x, y], grad=())
    compare(torch.xlogy, [values(3, 4, low=0, high=2), values(4, seed=1, low=0.1, high=2)],
            grad=(0, 1))
    compare(lambda y: torch.xlogy(2.0, y), [values(5, low=0.1, high=2)])
    compare(lambda x: torch.xlogy(x, 3.0), [values(5, low=0.1, high=2)])


@pytest.mark.parametrize("shape,channels", [
    ((6,), 1), ((4, 3), 1), ((4, 3), 3), ((2, 3, 5), 3), ((2, 3, 4, 5), 3)])
def test_prelu(shape, channels):
    weight = values(channels, seed=1, low=-0.5, high=1)
    compare(F.prelu, [values(*shape), weight], grad=(0, 1))


def test_loss_modules_and_prelu_train():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 16), nn.PReLU(16), nn.Linear(16, 1),
                          nn.Sigmoid()).to(DEVICE)
    x = torch.randn(64, 6, device=DEVICE)
    y = (x[:, :1] > 0).float()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = nn.BCELoss()(model(x), y) + nn.SmoothL1Loss()(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 2


@pytest.mark.parametrize("name", ["smooth_l1_loss", "huber_loss", "mse_loss"])
def test_loss_broadcasts_target_like_cpu(name):
    function = getattr(F, name)
    for device in ("cpu", DEVICE):
        with pytest.warns(UserWarning, match="target size"):
            result = function(values(3, 4).to(device), values(4, seed=1).to(device))
        pytorch_vulkan._C.synchronize()
        if device == "cpu":
            expected = result
    torch.testing.assert_close(result.cpu(), expected)
