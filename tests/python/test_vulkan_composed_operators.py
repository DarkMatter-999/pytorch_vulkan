"""Operators composed from existing Vulkan kernels, compared with the CPU."""

import math

import pytest
import torch
import torch.nn.functional as F

import pytorch_vulkan


pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)

INF, NAN = math.inf, math.nan


def _values(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator)


def _outputs(result):
    return (result,) if isinstance(result, torch.Tensor) else tuple(result)


def _compare(operation, *arguments, rtol=1e-5, atol=1e-6):
    """Forward and first gradients on both devices."""
    results = []
    for device in ("cpu", "vk"):
        placed = [a.to(device, copy=True) for a in arguments]
        leaves = [a.requires_grad_() for a in placed if a.is_floating_point()]
        outputs = _outputs(operation(*placed))
        record = [o.detach().cpu() for o in outputs]
        differentiable = [o for o in outputs if o.requires_grad]
        if differentiable:
            seeds = [_values(*o.shape, seed=7).to(o.dtype).to(device) for o in differentiable]
            record += [g.cpu() for g in torch.autograd.grad(differentiable, leaves, seeds)]
        results.append(record)

    for want, got in zip(*results, strict=True):
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol, equal_nan=True)


# ---- bool masks in arithmetic -----------------------------------------------

@pytest.mark.parametrize("mask_first", [False, True])
@pytest.mark.parametrize("name", ["add", "mul", "div"])
def test_bool_mask_arithmetic_matches_cpu(name, mask_first):
    value = torch.tensor([1.5, -2.0, 3.0])
    mask = torch.tensor([True, False, True])

    def operation(x, m):
        return getattr(torch, name)(*((m, x) if mask_first else (x, m)))

    _compare(operation, value, mask)


@pytest.mark.parametrize("value", [
    torch.tensor([3, -1, 7, 2**40]),
    torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
], ids=["int64", "int32"])
def test_masked_select_of_integers_matches_cpu(value):
    mask = value % 2 == 1

    actual = torch.masked_select(value.to("vk"), mask.to("vk"))

    torch.testing.assert_close(actual.cpu(), torch.masked_select(value, mask))


# ---- argmin and argmax ------------------------------------------------------

TIES = torch.tensor([[2.0, -1.0, -1.0, 5.0], [0.0, -0.0, 3.0, 3.0], [NAN, 1.0, -INF, NAN],
                     [INF, INF, -INF, -INF]])
BIG = 2**40  # past float32's exact range


@pytest.mark.parametrize("dim,keepdim", [(None, False), (0, False), (1, True), (-1, False)])
@pytest.mark.parametrize("name", ["argmin", "argmax"])
@pytest.mark.parametrize(
    "value",
    [
        TIES,
        torch.tensor([[BIG + 1, BIG, BIG + 1], [-(2**63), 2**63 - 1, -(2**63)]]),
        torch.tensor([[3, -4, -4, 3], [0, 0, 7, 7]], dtype=torch.int32),
    ],
    ids=["float", "int64", "int32"],
)
def test_argmin_and_argmax_match_cpu(value, name, dim, keepdim):
    expected = getattr(value, name)(dim, keepdim)

    actual = getattr(value.to("vk"), name)(dim, keepdim)

    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("name", ["argmin", "argmax"])
def test_argmin_and_argmax_reject_bool_as_the_cpu_does(name):
    value = torch.tensor([True, False])
    for device in ("cpu", "vk"):
        with pytest.raises((RuntimeError, NotImplementedError), match="bool"):
            getattr(value.to(device), name)()


def test_argmin_writes_an_out_tensor():
    value = _values(3, 4)
    out = torch.empty(3, dtype=torch.int64, device="vk")

    torch.argmin(value.to("vk"), 1, out=out)

    torch.testing.assert_close(out.cpu(), value.argmin(1))


# ---- elementwise ------------------------------------------------------------

SPECIAL = [-INF, -3.5, -2.0, -1.5, -0.5, -1e-7, -0.0, 0.0, 1e-7, 0.25, 0.5, 2.5, 80.0, INF, NAN]


@pytest.mark.parametrize(
    "name", ["log1p", "expm1", "log2", "log10", "trunc", "frac", "nan_to_num"]
)
def test_elementwise_special_values_match_cpu(name):
    value = torch.tensor(SPECIAL)

    actual = getattr(torch, name)(value.to("vk")).cpu()

    torch.testing.assert_close(
        actual, getattr(torch, name)(value), rtol=1e-5, atol=1e-6, equal_nan=True
    )


@pytest.mark.parametrize("name", ["log1p", "expm1"])
def test_small_arguments_keep_relative_precision(name):
    value = torch.tensor([sign * 10.0**-power for power in range(1, 12) for sign in (1, -1)])

    actual = getattr(torch, name)(value.to("vk")).cpu()

    torch.testing.assert_close(actual, getattr(torch, name)(value), rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "operation",
    [torch.log1p, torch.expm1, torch.log2, torch.log10, torch.trunc, torch.frac],
    ids=["log1p", "expm1", "log2", "log10", "trunc", "frac"],
)
def test_elementwise_gradients_match_cpu(operation):
    _compare(operation, _values(3, 4).abs() * 0.9 + 0.05)


@pytest.mark.parametrize("name", ["log1p_", "expm1_", "log2_", "log10_", "trunc_", "frac_"])
def test_elementwise_inplace_matches_cpu(name):
    value = _values(3, 4).abs() + 0.05
    target = value.to("vk", copy=True)

    getattr(target, name)()

    torch.testing.assert_close(target.cpu(), getattr(value.clone(), name)())


def test_nan_to_num_replacements_and_gradient():
    value = torch.tensor([NAN, INF, -INF, 1.5])
    _compare(lambda x: torch.nan_to_num(x, nan=2.0, posinf=3.0, neginf=-4.0), value)


@pytest.mark.parametrize("eps", [None, 0.1])
def test_logit_matches_cpu(eps):
    _compare(lambda x: torch.logit(x, eps), torch.tensor([0.05, 0.3, 0.5, 0.95]))


@pytest.mark.parametrize("shape", [(3, 3), (2, 4), (4, 2)])
def test_trace_matches_cpu(shape):
    _compare(torch.trace, _values(*shape))


# ---- randperm ---------------------------------------------------------------

@pytest.mark.parametrize("n", [0, 1, 2, 17, 1000])
def test_randperm_is_a_permutation(n):
    result = torch.randperm(n, device="vk")

    assert result.dtype == torch.int64 and result.device.type == "vk"
    torch.testing.assert_close(result.cpu().sort().values, torch.arange(n))


def test_randperm_follows_the_seed():
    torch.manual_seed(5)
    first, second = (torch.randperm(100, device="vk").cpu() for _ in range(2))
    torch.manual_seed(5)
    again = torch.randperm(100, device="vk").cpu()

    torch.testing.assert_close(again, first)
    assert not torch.equal(first, second)
    assert not torch.equal(first, torch.arange(100))


def test_randperm_rejects_an_explicit_generator():
    with pytest.raises(RuntimeError, match="default generator"):
        torch.randperm(4, generator=torch.Generator(), device="vk")


# ---- adaptive max pooling ---------------------------------------------------

@pytest.mark.parametrize(
    "shape,output_size",
    [((2, 3, 6, 8), (2, 3)), ((2, 3, 5, 7), (3, 4)), ((3, 5, 4), (7, 2)), ((1, 2, 4, 4), (1, 1))],
)
def test_adaptive_max_pool2d_matches_cpu(shape, output_size):
    _compare(lambda x: F.adaptive_max_pool2d(x, output_size), _values(*shape))


def test_adaptive_max_pool2d_ties_and_indices_match_cpu():
    value = torch.tensor([[[1.0, 1.0, 0.0, 2.0], [1.0, 1.0, 2.0, 2.0]],
                          [[NAN, 1.0, -INF, -INF], [3.0, NAN, -INF, -INF]]])
    expected = F.adaptive_max_pool2d(value, (1, 2), return_indices=True)

    actual = F.adaptive_max_pool2d(value.to("vk"), (1, 2), return_indices=True)

    for want, got in zip(expected, actual, strict=True):
        torch.testing.assert_close(got.cpu(), want, equal_nan=True)


def test_adaptive_max_pool1d_matches_cpu():
    _compare(lambda x: F.adaptive_max_pool1d(x, 3), _values(2, 4, 8))


# ---- losses -----------------------------------------------------------------

@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_binary_cross_entropy_target_gradient_matches_cpu(reduction):
    probability = _values(3, 4).sigmoid()
    target = _values(3, 4, seed=1).sigmoid()

    _compare(lambda x, y: F.binary_cross_entropy(x, y, reduction=reduction), probability, target)


@pytest.mark.parametrize("ignore_index", [-100, 2])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_weighted_smoothed_cross_entropy_matches_cpu(reduction, ignore_index):
    target = torch.tensor([0, 2, 1, 3, 2])
    weight = torch.tensor([0.5, 2.0, 1.5, 0.25])

    _compare(
        lambda x, t: F.cross_entropy(
            x, t, weight=weight.to(x.device), reduction=reduction, label_smoothing=0.1,
            ignore_index=ignore_index,
        ),
        _values(5, 4), target,
    )
