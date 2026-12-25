"""Device random numbers and dropout.

The stream differs from the CPU's (as CUDA's does), so these tests check the
distribution, seeding and gradients rather than particular values.
"""
import math

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

import pytorch_vulkan

DEVICE = "vk:0"
N = 200_000


def read(tensor):
    pytorch_vulkan._C.synchronize()
    return tensor.detach().cpu()


def seeded(make, seed=1234):
    torch.manual_seed(seed)
    return read(make())


FILLS = {
    "rand": lambda: torch.rand(64, device=DEVICE),
    "randn": lambda: torch.randn(64, device=DEVICE),
    "uniform_": lambda: torch.empty(64, device=DEVICE).uniform_(-2, 3),
    "normal_": lambda: torch.empty(64, device=DEVICE).normal_(1, 2),
    "bernoulli_": lambda: torch.empty(64, device=DEVICE).bernoulli_(0.3),
    "randint": lambda: torch.randint(0, 100, (64,), device=DEVICE),
    "dropout": lambda: F.dropout(torch.ones(64, device=DEVICE), 0.5),
}


@pytest.mark.parametrize("name", FILLS)
def test_seed_repeats_and_advances(name):
    make = FILLS[name]
    first, again = seeded(make), seeded(make)
    torch.testing.assert_close(first, again, rtol=0, atol=0)
    # The next draw and another seed both give different values.
    assert not torch.equal(first, read(make()))
    assert not torch.equal(first, seeded(make, 99))


def test_uniform_distribution():
    x = seeded(lambda: torch.rand(N, device=DEVICE))
    assert x.min() >= 0 and x.max() < 1
    assert abs(x.mean().item() - 0.5) < 0.005
    counts = torch.histc(x, 20, 0, 1) / N
    assert (counts - 0.05).abs().max() < 0.004
    y = seeded(lambda: torch.empty(N, device=DEVICE).uniform_(-2, 6))
    assert y.min() >= -2 and y.max() < 6 and abs(y.mean().item() - 2) < 0.05


def test_normal_distribution():
    x = seeded(lambda: torch.randn(N, device=DEVICE))
    assert torch.isfinite(x).all()
    assert abs(x.mean().item()) < 0.01 and abs(x.std().item() - 1) < 0.01
    assert abs((x.abs() < 1).float().mean().item() - 0.6827) < 0.01
    y = seeded(lambda: torch.empty(N, device=DEVICE).normal_(3, 0.5))
    assert abs(y.mean().item() - 3) < 0.01 and abs(y.std().item() - 0.5) < 0.01
    # Neighbouring elements are independent.
    assert abs(torch.corrcoef(torch.stack([x[:-1], x[1:]]))[0, 1].item()) < 0.01


def test_views_and_shapes_are_filled_in_place():
    base = torch.zeros(4, 6, device=DEVICE)
    base[1:3].uniform_(1, 2)
    base[3].normal_(10, 0.1)
    out = read(base)
    assert (out[0] == 0).all() and (out[1:3] >= 1).all() and (out[3] > 9).all()
    assert torch.empty(0, device=DEVICE).normal_().numel() == 0
    assert torch.rand((), device=DEVICE).shape == ()
    assert torch.randn_like(base).shape == base.shape
    assert torch.rand_like(base).shape == base.shape


def test_bernoulli_and_randint():
    x = seeded(lambda: torch.empty(N, device=DEVICE).bernoulli_(0.3))
    assert set(x.unique().tolist()) == {0.0, 1.0} and abs(x.mean().item() - 0.3) < 0.01
    probabilities = torch.tensor([0.0, 0.25, 1.0]).repeat(20000, 1)
    y = seeded(lambda: torch.bernoulli(probabilities.to(DEVICE)))
    torch.testing.assert_close(y.mean(0), torch.tensor([0.0, 0.25, 1.0]), atol=0.02, rtol=0)
    z = seeded(lambda: torch.empty(3, 20000, device=DEVICE).bernoulli_(
        probabilities.t().contiguous().to(DEVICE)))
    torch.testing.assert_close(z.mean(1), torch.tensor([0.0, 0.25, 1.0]), atol=0.02, rtol=0)
    r = seeded(lambda: torch.randint(-3, 5, (N,), device=DEVICE))
    assert r.dtype == torch.int64 and r.min() == -3 and r.max() == 4
    assert (torch.bincount(r + 3).float() / N - 0.125).abs().max() < 0.01


@pytest.mark.parametrize("p", [0.0, 0.3, 0.9, 1.0])
def test_dropout_scales_kept_values_and_gradients(p):
    torch.manual_seed(5)
    x = torch.full((N,), 2.0, device=DEVICE).requires_grad_()
    y = F.dropout(x, p)
    grad_output = torch.full((N,), 3.0, device=DEVICE)
    y.backward(grad_output)
    out, grad = read(y), read(x.grad)
    scale = 0.0 if p == 1 else 1 / (1 - p)
    kept = out != 0
    assert abs(kept.float().mean().item() - (1 - p)) < 0.01
    torch.testing.assert_close(out[kept], torch.full_like(out[kept], 2 * scale))
    torch.testing.assert_close(grad, kept.float() * 3 * scale)


def test_dropout_eval_and_inplace():
    x = torch.arange(6.0, device=DEVICE)
    torch.testing.assert_close(read(F.dropout(x, 0.5, training=False)), read(x))
    torch.testing.assert_close(read(torch.nn.Dropout(0.5).eval()(x)), read(x))
    torch.manual_seed(3)
    y = torch.ones(1000, device=DEVICE)
    assert F.dropout(y, 0.5, inplace=True) is y
    assert set(read(y).unique().tolist()) == {0.0, 2.0}


@pytest.mark.parametrize("layer", [torch.nn.Dropout1d, torch.nn.Dropout2d,
                                   torch.nn.Dropout3d])
def test_channel_dropout_drops_whole_channels(layer):
    rank = {torch.nn.Dropout1d: 3, torch.nn.Dropout2d: 4, torch.nn.Dropout3d: 5}[layer]
    shape = (4, 64) + (3,) * (rank - 2)
    torch.manual_seed(2)
    out = read(layer(0.5)(torch.ones(shape, device=DEVICE))).flatten(2)
    assert ((out == 0).all(-1) | (out == 2).all(-1)).all()
    assert 0.3 < (out[..., 0] == 0).float().mean() < 0.7


def test_alpha_dropout_keeps_mean_and_variance():
    torch.manual_seed(4)
    x = torch.randn(N, device=DEVICE)
    out = read(F.alpha_dropout(x, 0.2))
    assert abs(out.mean().item()) < 0.02 and abs(out.std().item() - 1) < 0.02


def test_checkpoint_replays_the_same_mask():
    weight = torch.ones(512, device=DEVICE).requires_grad_()
    seen = []

    def block(w):
        y = F.dropout(w * 2, 0.5)
        seen.append(y)
        return y

    torch.manual_seed(11)
    for reentrant in (False, True):
        seen.clear()
        out = torch.utils.checkpoint.checkpoint(block, weight, use_reentrant=reentrant)
        weight.grad = None
        out.sum().backward()
        # y = w * 2 * mask / 0.5 and w is ones, so the gradient equals y.
        torch.testing.assert_close(read(weight.grad), read(seen[0]))


def test_rng_state_round_trip():
    state = torch.vk.get_rng_state()
    first = read(torch.rand(16, device=DEVICE))
    torch.vk.set_rng_state(state)
    torch.testing.assert_close(read(torch.rand(16, device=DEVICE)), first, rtol=0, atol=0)


def test_dropout_in_a_model_trains():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(),
                                torch.nn.Dropout(0.2), torch.nn.Linear(32, 1)).to(DEVICE)
    x = torch.randn(64, 8, device=DEVICE)
    y = x.sum(1, keepdim=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 3


@pytest.mark.parametrize("batch_first", [False, True])
def test_transformer_encoder_layer_with_dropout_trains(batch_first):
    torch.manual_seed(0)
    layer = torch.nn.TransformerEncoderLayer(16, 2, 32, dropout=0.2,
                                             batch_first=batch_first).to(DEVICE)
    out = layer(torch.randn(3, 4, 16, device=DEVICE))
    out.sum().backward()
    assert all(torch.isfinite(read(p.grad)).all() for p in layer.parameters())


def test_cpu_generator_is_rejected_for_vulkan_fill():
    with pytest.raises(RuntimeError):
        torch.empty(4, device=DEVICE).uniform_(generator=torch.Generator())


def test_checkpoint_of_cpu_tensors_still_works():
    weight = torch.ones(8).requires_grad_()
    out = torch.utils.checkpoint.checkpoint(
        lambda w: F.dropout(w, 0.5), weight, use_reentrant=False)
    out.sum().backward()
    torch.testing.assert_close(weight.grad, 2 * (out != 0).float())
