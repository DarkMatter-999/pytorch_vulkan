"""Comparisons, selection, boolean logic and the gradients that need them."""

import pytest
import torch

import pytorch_vulkan  # noqa: F401

DEVICE = "vk:0"
INF, NAN = float("inf"), float("nan")

A = torch.tensor([[-INF, -2.0, -0.0, 0.0], [0.5, 2.0, INF, NAN], [NAN, 1.0, -1.0, 3.0]])
B = torch.tensor([[-INF, 2.0, 0.0, -0.0], [0.5, -2.0, 1.0, 1.0], [NAN, NAN, -3.0, 3.0]])
COMPARISONS = ["eq", "ne", "gt", "ge", "lt", "le"]


def check(actual, expected):
    actual = actual.cpu()
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)


def pair(a, b):
    return a.to(DEVICE), b.to(DEVICE)


@pytest.mark.parametrize("name", COMPARISONS)
def test_tensor_comparison_with_broadcasting(name):
    op = getattr(torch, name)
    a, b = pair(A, B)
    check(op(a, b), op(A, B))
    check(op(a, b[1]), op(A, B[1]))
    check(op(a[:, :1], b), op(A[:, :1], B))
    check(op(a.t(), b.t()), op(A.t(), B.t()))


@pytest.mark.parametrize("name", COMPARISONS)
def test_scalar_comparison(name):
    op = getattr(torch, name)
    a = A.to(DEVICE)
    for value in (0.0, 0.5, -2.0, INF):
        check(op(a, value), op(A, value))
        check(op(a[1:, 1:], value), op(A[1:, 1:], value))


@pytest.mark.parametrize("name", ["maximum", "minimum", "fmax", "fmin"])
def test_elementwise_extrema(name):
    op = getattr(torch, name)
    a, b = pair(A, B)
    check(op(a, b), op(A, B))
    check(op(a, b[2]), op(A, B[2]))


@pytest.mark.parametrize("name", ["isnan", "isinf", "sign", "sgn"])
def test_value_classes(name):
    op = getattr(torch, name)
    finite = torch.where(torch.isnan(A), torch.zeros_like(A), A)
    x = finite if name in ("sign", "sgn") else A
    check(op(x.to(DEVICE)), op(x))


def test_where():
    cond = A > B
    a, b = pair(A, B)
    c = cond.to(DEVICE)
    check(torch.where(c, a, b), torch.where(cond, A, B))
    check(torch.where(c[0], a, b[:, :1]), torch.where(cond[0], A, B[:, :1]))
    check(torch.where(c, a, 7.0), torch.where(cond, A, 7.0))
    check(torch.where(c, -1.0, b), torch.where(cond, -1.0, B))
    check(torch.where(c, c, ~c), torch.where(cond, cond, ~cond))


def test_boolean_logic():
    p, q = A > 0, B > 0
    x, y = pair(p, q)
    for op in (torch.logical_and, torch.logical_or, torch.logical_xor,
               torch.bitwise_and, torch.bitwise_or, torch.bitwise_xor):
        check(op(x, y), op(p, q))
        check(op(x, y[0]), op(p, q[0]))
    check(~x, ~p)
    check(torch.logical_not(x), torch.logical_not(p))
    a, b = pair(A, B)
    check(torch.logical_and(a, b), torch.logical_and(A, B))
    check(torch.logical_or(a, b), torch.logical_or(A, B))


def test_masked_fill():
    cond = A > B
    a, c = A.to(DEVICE), cond.to(DEVICE)
    check(a.masked_fill(c, -1e9), A.masked_fill(cond, -1e9))
    check(a.masked_fill(c[0], 4.0), A.masked_fill(cond[0], 4.0))


@pytest.mark.parametrize("name", ["any", "all"])
def test_any_all(name):
    for values in (A > 0, torch.ones(3, 4, dtype=torch.bool),
                   torch.zeros(3, 4, dtype=torch.bool), torch.zeros(0, 4, dtype=torch.bool)):
        x = values.to(DEVICE)
        check(getattr(x, name)(), getattr(values, name)())
        for dim in (0, 1, -1):
            check(getattr(x, name)(dim), getattr(values, name)(dim))
        check(getattr(x, name)(1, keepdim=True), getattr(values, name)(1, keepdim=True))
    check(getattr(A.to(DEVICE), name)(), getattr(A, name)())


def test_equal_and_allclose():
    a = torch.linspace(-1.0, 1.0, 6)
    for other in (a.clone(), a + 1e-3, a[:3]):
        assert torch.equal(a.to(DEVICE), other.to(DEVICE)) == torch.equal(a, other)
    assert torch.allclose(a.to(DEVICE), (a + 1e-9).to(DEVICE))
    assert not torch.allclose(a.to(DEVICE), (a + 1e-2).to(DEVICE))


def gradients(function, *values):
    cpu = [v.clone().requires_grad_() for v in values]
    gpu = [v.to(DEVICE).requires_grad_() for v in values]
    expected, actual = function(*cpu), function(*gpu)
    check(actual.detach(), expected.detach())
    weight = torch.linspace(-1.5, 2.0, max(expected.numel(), 1)).reshape(expected.shape)
    (expected * weight).sum().backward()
    (actual * weight.to(DEVICE)).sum().backward()
    for x, y in zip(cpu, gpu):
        check(y.grad, x.grad)


# Ties and values on the bounds are where these gradient rules differ.
X = torch.tensor([[-2.0, -1.0, 0.0, 0.5], [1.0, 2.0, 3.0, -0.5]])
Y = torch.tensor([[-2.0, 1.0, 0.0, -0.5], [2.0, 2.0, -3.0, -0.5]])


@pytest.mark.parametrize("function", [
    lambda x: x.clamp(-1.0, 2.0),
    lambda x: x.clamp(min=0.0),
    lambda x: x.clamp(max=0.5),
    lambda x: torch.where(x > 0, x * 2, 0.0),
    lambda x: x.masked_fill(x > 0, -1.0),
    lambda x: torch.linalg.vector_norm(x),
    lambda x: torch.linalg.vector_norm(x, ord=1, dim=1),
    lambda x: torch.linalg.vector_norm(x, ord=3),
    lambda x: torch.linalg.vector_norm(x * 0),
], ids=["clamp", "clamp_min", "clamp_max", "where", "masked_fill", "norm2", "norm1", "norm3",
        "norm_zero"])
def test_unary_gradients(function):
    gradients(function, X)


@pytest.mark.parametrize("function", [
    torch.maximum, torch.minimum, lambda x, y: torch.where(x > y, x, y),
    lambda x, y: torch.maximum(x, y[0]),
], ids=["maximum", "minimum", "where", "broadcast"])
def test_binary_gradients(function):
    gradients(function, X, Y)
