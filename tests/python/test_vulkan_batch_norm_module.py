"""nn.BatchNorm on Vulkan, through the ordinary module API, against the CPU."""
import time

import pytest
import torch
from torch import nn

import pytorch_vulkan


@pytest.fixture(scope="module")
def vk():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk:0"


def _run(make, shape, device, *, training, steps=1, prepare=lambda m: None):
    torch.manual_seed(11)
    model = make().to(device).train(training)
    if not training:
        for buffer_name in ("running_mean", "running_var"):
            buffer = getattr(model, buffer_name)
            if buffer is not None:
                buffer.copy_(torch.linspace(0.5, 1.5, buffer.numel()).to(device))
    prepare(model)
    results = []
    for _ in range(steps):
        x = torch.randn(*shape).to(device).requires_grad_()
        y = model(x)
        model.zero_grad()
        (y * y).sum().backward()
        results += [y, x.grad]
        results += [p.grad for p in model.parameters() if p.grad is not None]
        results += [b.clone() for b in model.buffers()]
    return [r.detach().cpu() for r in results]


def _compare(vk, make, shape, tolerance=1e-4, **options):
    expected = _run(make, shape, "cpu", **options)
    actual = _run(make, shape, vk, **options)
    assert len(actual) == len(expected)
    for got, reference in zip(actual, expected):
        torch.testing.assert_close(got, reference, rtol=tolerance, atol=tolerance)


LAYERS = {
    "bn1d": (lambda: nn.BatchNorm1d(5), (4, 5)),
    "bn1d-sequence": (lambda: nn.BatchNorm1d(5), (4, 5, 6)),
    "bn2d": (lambda: nn.BatchNorm2d(3), (4, 3, 5, 7)),
}


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_batch_norm_matches_cpu(vk, layer, training):
    make, shape = LAYERS[layer]
    _compare(vk, make, shape, training=training, steps=3 if training else 1)


OPTIONS = {
    "cumulative-momentum": dict(momentum=None),
    "momentum-and-eps": dict(momentum=0.3, eps=1e-3),
    "no-affine": dict(affine=False),
    "no-running-stats": dict(track_running_stats=False),
}


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_batch_norm_options_match_cpu(vk, option, training):
    _compare(vk, lambda: nn.BatchNorm2d(3, **OPTIONS[option]), (4, 3, 5, 5),
             training=training, steps=3 if training else 1)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_batch_norm_with_frozen_weight(vk, training):
    _compare(vk, lambda: nn.BatchNorm2d(3), (4, 3, 5, 5), training=training,
             prepare=lambda model: model.weight.requires_grad_(False))


def test_batch_norm_of_non_contiguous_input(vk):
    torch.manual_seed(3)
    cpu = torch.randn(4, 6, 5)
    model = nn.BatchNorm1d(5).eval()
    expected = model(cpu.transpose(1, 2))
    actual = model.to(vk)(cpu.to(vk).transpose(1, 2))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)


def test_training_batch_norm_rejects_one_value_per_channel_like_cpu(vk):
    model = nn.BatchNorm1d(4).to(vk)
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        model(torch.ones(1, 4, device=vk))


def test_int64_counter_increments_past_32_bits(vk):
    counter = torch.tensor(2**32 - 1).to(vk)
    counter.add_(1)
    counter.add_(1)
    assert counter.item() == 2**32 + 1


def test_training_batch_norm_cost_is_linear_in_the_feature_map(vk):
    # Recomputing channel statistics per element took about 300 ms here and would
    # trip the GPU watchdog on ordinary image sizes.
    make = lambda: nn.BatchNorm2d(2)
    # Gradients that cancel towards zero over 65k float32 terms round differently.
    _compare(vk, make, (4, 2, 128, 128), training=True, tolerance=1e-2)
    model = make().to(vk)
    x = torch.randn(4, 2, 128, 128).to(vk).requires_grad_()
    for _ in range(2):  # the first pass also builds pipelines
        start = time.perf_counter()
        model(x).sum().backward()
        pytorch_vulkan._C.synchronize()
        elapsed = time.perf_counter() - start
    assert elapsed < 0.06
