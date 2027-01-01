"""Elementwise math and activations: CPU is the reference for values and gradients."""

import pytest
import torch
import torch.nn.functional as F

import pytorch_vulkan  # noqa: F401

DEVICE = "vk:0"
INF, NAN = float("inf"), float("nan")

# Zeros, breakpoints of every piecewise function, halves for rounding, large magnitudes.
VALUES = [-200.0, -31.5, -7.0, -6.0, -3.0, -2.5, -1.5, -1.0, -0.5, -1e-3, -1e-6, -0.0,
          0.0, 1e-6, 1e-3, 0.3, 0.5, 1.0, 1.5, 2.5, 3.0, 6.0, 7.0, 21.0, 31.5, 80.0]
MODERATE = [-6.0, -3.0, -2.5, -1.5, -0.5, -0.1, 0.0, 0.1, 0.5, 1.5, 2.5, 3.0, 6.0]
POSITIVE = [1e-6, 1e-3, 0.3, 0.5, 1.0, 1.5, 2.5, 7.0, 80.0, 1e4]

# name: (function, inputs, gradient inputs)
CASES = {
    "exp": (torch.exp, VALUES, MODERATE),
    "log": (torch.log, POSITIVE + [0.0, -1.0, INF], POSITIVE),
    "sin": (torch.sin, VALUES + [1000.5, -5000.25], MODERATE),
    "cos": (torch.cos, VALUES + [1000.5, -5000.25], MODERATE),
    "erf": (torch.erf, VALUES, MODERATE),
    "rsqrt": (torch.rsqrt, POSITIVE + [0.0, -1.0, INF], POSITIVE),
    "floor": (torch.floor, VALUES + [INF, -INF, 1e9], MODERATE),
    "round": (torch.round, VALUES + [INF, -INF, 1e9], MODERATE),
    "square": (lambda x: x ** 2, VALUES, VALUES),
    "cube": (lambda x: x ** 3, VALUES, MODERATE),
    "pow_half": (lambda x: x ** 0.5, POSITIVE + [0.0, -1.0], POSITIVE),
    "pow_neg_one": (lambda x: x ** -1, POSITIVE + [-2.0, 0.0], POSITIVE),
    "pow_neg_two": (lambda x: x ** -2, POSITIVE + [-2.0, 0.0], POSITIVE),
    "pow_frac": (lambda x: x ** 2.5, POSITIVE + [0.0, -2.0, INF], POSITIVE),
    "pow_five": (lambda x: x ** 5, MODERATE, MODERATE),
    "pow_zero": (lambda x: x ** 0, MODERATE + [NAN], MODERATE),
    "silu": (F.silu, VALUES, VALUES),
    "leaky_relu": (lambda x: F.leaky_relu(x, 0.2), VALUES, VALUES),
    "elu": (lambda x: F.elu(x, 0.7), VALUES, VALUES),
    "celu": (lambda x: F.celu(x, 0.7), VALUES, MODERATE),
    "selu": (F.selu, VALUES, MODERATE),
    "mish": (F.mish, VALUES, VALUES),
    "softplus": (F.softplus, VALUES, VALUES),
    "softplus_beta": (lambda x: F.softplus(x, beta=3.0, threshold=5.0), VALUES, VALUES),
    "hardswish": (F.hardswish, VALUES, VALUES),
    "relu6": (F.relu6, VALUES, VALUES),
    "hardtanh": (lambda x: F.hardtanh(x, -0.5, 1.5), VALUES, VALUES),
    "logsigmoid": (F.logsigmoid, VALUES, VALUES),
    "hardsigmoid": (F.hardsigmoid, VALUES, VALUES),
}
FORWARD_ONLY = {
    "clamp": lambda x: x.clamp(-1.0, 2.0),
    "clamp_min": lambda x: x.clamp(min=0.3),
    "clamp_max": lambda x: x.clamp(max=0.3),
    "clamp_crossed": lambda x: x.clamp(2.0, -1.0),
}


def check(actual, expected):
    actual = actual.cpu()
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6, equal_nan=True)


@pytest.mark.parametrize("name", CASES)
def test_forward_matches_cpu(name):
    function, values, _ = CASES[name]
    x = torch.tensor(values)
    check(function(x.to(DEVICE)), function(x))


@pytest.mark.parametrize("name", CASES)
def test_gradient_matches_cpu(name):
    function, _, values = CASES[name]
    weight = torch.linspace(-1.5, 2.0, len(values))
    x = torch.tensor(values, requires_grad=True)
    y = torch.tensor(values).to(DEVICE).requires_grad_()
    (function(x) * weight).sum().backward()
    (function(y) * weight.to(DEVICE)).sum().backward()
    check(y.grad, x.grad)


@pytest.mark.parametrize("name", FORWARD_ONLY)
def test_clamp_forward_matches_cpu(name):
    x = torch.tensor(VALUES + [NAN, INF, -INF])
    check(FORWARD_ONLY[name](x.to(DEVICE)), FORWARD_ONLY[name](x))


@pytest.mark.parametrize("name", ["exp", "silu", "softplus", "pow_frac"])
def test_strided_and_offset_views(name):
    function = CASES[name][0]
    x = torch.linspace(0.1, 3.0, 24).reshape(4, 6)
    y = x.to(DEVICE)
    for view in (lambda t: t.t(), lambda t: t[1:], lambda t: t[:, 1::2], lambda t: t[2, 3]):
        check(function(view(y)), function(view(x)))


def test_empty_input():
    x = torch.empty(0, 3)
    check(F.silu(x.to(DEVICE)), F.silu(x))


@pytest.mark.parametrize("name", ["silu_", "hardswish_", "relu6_", "leaky_relu_", "elu_"])
def test_inplace_activations(name):
    function = getattr(F, name[:-1])
    x = torch.tensor(VALUES)
    y = x.to(DEVICE)
    function(y, inplace=True)
    check(y, function(x))


def test_out_argument_may_alias_input():
    x = torch.tensor(MODERATE)
    y = x.to(DEVICE)
    torch.exp(y, out=y)
    check(y, torch.exp(x))


@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_glu_forward_and_gradient(dim):
    values = torch.linspace(-3.0, 3.0, 24).reshape(4, 6)
    x = values.clone().requires_grad_()
    y = values.to(DEVICE).requires_grad_()
    a, b = F.glu(x, dim), F.glu(y, dim)
    check(b.detach(), a.detach())
    a.pow(2).sum().backward()
    b.pow(2).sum().backward()
    check(y.grad, x.grad)


@pytest.mark.parametrize("kwargs", [
    {}, {"ord": 1}, {"ord": 3}, {"dim": 1}, {"dim": (0, 1), "keepdim": True},
    {"ord": 1, "dim": -1},
])
def test_vector_norm_forward(kwargs):
    x = torch.linspace(-2.0, 3.0, 12).reshape(3, 4)
    check(torch.linalg.vector_norm(x.to(DEVICE), **kwargs),
          torch.linalg.vector_norm(x, **kwargs))


def test_stack_of_scalars_and_vectors_keeps_gradients():
    for shape in [(), (3,)]:
        parts = [torch.full(shape, float(i + 1)) for i in range(3)]
        cpu = [p.clone().requires_grad_() for p in parts]
        gpu = [p.to(DEVICE).requires_grad_() for p in parts]
        a, b = torch.stack(cpu), torch.stack(gpu)
        check(b.detach(), a.detach())
        (a * a).sum().backward()
        (b * b).sum().backward()
        for p, q in zip(cpu, gpu):
            check(q.grad, p.grad)


@pytest.mark.parametrize("max_norm", [1.0, 1e3])
def test_clip_grad_norm(max_norm):
    shapes = [(3, 4), (5,), ()]
    cpu = [torch.nn.Parameter(torch.zeros(s)) for s in shapes]
    gpu = [torch.nn.Parameter(torch.zeros(s).to(DEVICE)) for s in shapes]
    for index, (p, q) in enumerate(zip(cpu, gpu)):
        grad = torch.linspace(-1.0, 2.0 + index, max(p.numel(), 1)).reshape(p.shape)
        p.grad, q.grad = grad.clone(), grad.to(DEVICE)
    expected = torch.nn.utils.clip_grad_norm_(cpu, max_norm)
    actual = torch.nn.utils.clip_grad_norm_(gpu, max_norm)
    check(actual, expected)
    for p, q in zip(cpu, gpu):
        check(q.grad, p.grad)


def test_inplace_clamp():
    x = torch.tensor(VALUES)
    y = x.to(DEVICE)
    check(y.clamp_(-1.0, 2.0), x.clone().clamp_(-1.0, 2.0))
    check(y.clamp_(min=0.0), x.clone().clamp_(-1.0, 2.0).clamp_(min=0.0))
    check(y.clamp_(max=1.0), x.clone().clamp_(0.0, 1.0))


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_cumsum_forward_and_gradient(dim):
    values = torch.linspace(-2.0, 3.0, 24).reshape(2, 3, 4)
    x = values.clone().requires_grad_()
    y = values.to(DEVICE).requires_grad_()
    a, b = x.cumsum(dim), y.cumsum(dim)
    check(b.detach(), a.detach())
    a.pow(2).sum().backward()
    b.pow(2).sum().backward()
    check(y.grad, x.grad)
    check(y.detach().transpose(0, 2).cumsum(dim), values.transpose(0, 2).cumsum(dim))


@pytest.mark.parametrize("dim", [0, 1])
def test_cumsum_gradient_of_a_plain_sum(dim):
    x = torch.ones(3, 4, requires_grad=True)
    y = torch.ones(3, 4).to(DEVICE).requires_grad_()
    x.cumsum(dim).sum().backward()
    y.cumsum(dim).sum().backward()
    check(y.grad, x.grad)
