"""Shape, padding, pooling and reduction operations, compared with the CPU."""
import pytest
import torch
import torch.nn.functional as F

import pytorch_vulkan

DEVICE = "vk:0"


def values(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=generator) * 4 - 2


def compare(function, x, grad=True, rtol=1e-4, atol=1e-5):
    results = []
    for device in ("cpu", DEVICE):
        leaf = x.clone().to(device)
        leaf.requires_grad_(grad and leaf.is_floating_point())
        out = function(leaf)
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        if leaf.requires_grad:
            total = sum((o * torch.arange(1, o.numel() + 1, dtype=torch.float32,
                                          device=o.device).reshape(o.shape) / o.numel()).sum()
                        for o in outs)
            total.backward()
            outs.append(leaf.grad)
        pytorch_vulkan._C.synchronize()
        results.append([o.detach().cpu() for o in outs])
    for want, got in zip(*results):
        assert got.dtype == want.dtype and got.shape == want.shape
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol, equal_nan=True)


UNFOLD = [(0, 2, 1), (1, 3, 2), (2, 1, 1), (-1, 4, 1)]


@pytest.mark.parametrize("dim,size,step", UNFOLD)
def test_unfold(dim, size, step):
    compare(lambda x: x.unfold(dim, size, step) + 0, values(3, 5, 4))


@pytest.mark.parametrize("shifts,dims", [
    (1, None), (-7, None), (2, 1), ((1, -1), (0, 2)), ((3, 2), (1, 1)), (0, 0)])
def test_roll(shifts, dims):
    compare(lambda x: torch.roll(x, shifts, dims), values(3, 4, 5))


def test_roll_integers():
    compare(lambda x: x.roll(2, 1), torch.arange(12).reshape(3, 4), grad=False)


@pytest.mark.parametrize("args", [(0, 1, 5), (-3, 7, 100), (5, -5, 8), (2, 2, 3),
                                  (0, 1, 1), (0, 1, 0)])
def test_linspace(args):
    expected = torch.linspace(*args)
    actual = torch.linspace(*args, device=DEVICE)
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-6, atol=1e-6)


def test_linspace_integers_and_logspace():
    for make in (lambda d: torch.linspace(0, 10, 6, dtype=torch.int64, device=d),
                 lambda d: torch.logspace(-1, 2, 7, device=d),
                 lambda d: torch.logspace(0, 4, 5, base=2, device=d)):
        actual = make(DEVICE)
        pytorch_vulkan._C.synchronize()
        torch.testing.assert_close(actual.cpu(), make("cpu"), rtol=1e-5, atol=1e-6)


DIMS = [None, 0, 1, -1, (0, 2), (1, 2)]


@pytest.mark.parametrize("name", ["var", "std", "logsumexp"])
@pytest.mark.parametrize("dim", DIMS, ids=str)
@pytest.mark.parametrize("keepdim", [False, True])
def test_reductions(name, dim, keepdim):
    function = getattr(torch, name)
    if name == "logsumexp":
        dim = (0, 1, 2) if dim is None else dim
    compare(lambda x: function(x, dim=dim, keepdim=keepdim), values(3, 4, 5))


@pytest.mark.parametrize("name", ["var", "std"])
@pytest.mark.parametrize("correction", [0, 1, 2])
def test_variance_correction(name, correction):
    compare(lambda x: getattr(torch, name)(x, dim=1, correction=correction),
            values(3, 6))


def test_variance_variants():
    compare(lambda x: x.var(unbiased=False), values(4, 5))
    compare(lambda x: x.std(), values(17))
    compare(lambda x: torch.var_mean(x, dim=1), values(4, 5))
    compare(lambda x: torch.std_mean(x), values(4, 5))


def test_logsumexp_is_stable():
    compare(lambda x: torch.logsumexp(x, 1),
            torch.tensor([[1000.0, 999.0], [-1000.0, -1001.0]]))


def test_sum_and_mean_resize_their_out_argument():
    for name in ("sum", "mean"):
        results = []
        for device in ("cpu", DEVICE):
            out = torch.empty(0, device=device)
            getattr(torch, name)(values(3, 4).to(device), dim=1, out=out)
            pytorch_vulkan._C.synchronize()
            results.append(out.cpu())
        torch.testing.assert_close(results[1], results[0])


@pytest.mark.parametrize("factor", [2, 3])
def test_pixel_shuffle_and_unshuffle(factor):
    compare(lambda x: F.pixel_shuffle(x, factor), values(2, factor * factor * 2, 3, 4))
    compare(lambda x: F.pixel_unshuffle(x, factor), values(2, 2, factor * 3, factor * 2))


@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
@pytest.mark.parametrize("shape,padding", [
    ((2, 3, 5), (2, 1)), ((3, 5), (0, 3)),
    ((2, 3, 4, 5), (1, 2, 3, 0)), ((3, 4, 5), (2, 2, 1, 1)),
    ((2, 2, 3, 4, 5), (1, 1, 2, 0, 0, 2))])
def test_padding_modes(mode, shape, padding):
    compare(lambda x: F.pad(x, padding, mode=mode), values(*shape))


def test_reflect_padding_larger_than_input_is_rejected():
    for device in ("cpu", DEVICE):
        with pytest.raises(RuntimeError):
            F.pad(values(1, 1, 3).to(device), (3, 0), mode="reflect")


@pytest.mark.parametrize("size", [1, 2, 3, (2, 5), (4, 1), (7, 9), (None, 2)], ids=str)
def test_adaptive_avg_pool2d(size):
    compare(lambda x: F.adaptive_avg_pool2d(x, size), values(2, 3, 5, 7))
    compare(lambda x: F.adaptive_avg_pool2d(x, size), values(3, 5, 7))


@pytest.mark.parametrize("size", [1, 3, 8])
def test_adaptive_avg_pool1d(size):
    compare(lambda x: F.adaptive_avg_pool1d(x, size), values(2, 3, 7))


@pytest.mark.parametrize("target,source", [
    ((slice(None), 0), (slice(None), 1)),
    ((slice(None), 2), (slice(None), 0)),
    ((slice(None), slice(0, 2)), (slice(None), slice(3, 5))),
    ((0,), (2,))])
def test_copy_between_disjoint_slices_of_one_tensor(target, source):
    def assign(x):
        y = x.clone()
        y[target] = y[source]
        return y

    compare(assign, values(3, 5), grad=False)


@pytest.mark.parametrize("target,source", [
    (slice(1, 5), slice(0, 4)), (slice(0, 4), slice(2, 6))])
def test_copy_between_overlapping_slices_is_still_rejected(target, source):
    x = values(6).to(DEVICE)
    with pytest.raises(RuntimeError, match="overlap"):
        x[target] = x[source]


OVERLAPPING = {
    "sum": lambda w: w.sum(-1), "mean": lambda w: w.mean(-1),
    "amax": lambda w: w.amax(-1), "var": lambda w: w.var(-1),
    "total": lambda w: w.sum(), "mul": lambda w: w * w,
    "relu": torch.relu, "matmul": lambda w: w @ w.new_ones(3, 2),
    "softmax": lambda w: w.softmax(-1),
}


@pytest.mark.parametrize("name", OVERLAPPING)
def test_operations_on_overlapping_unfold_views(name):
    compare(lambda x: OVERLAPPING[name](x.unfold(1, 3, 1)), values(2, 6))
