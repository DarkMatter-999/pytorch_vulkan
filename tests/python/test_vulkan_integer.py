"""int32/int64 arithmetic, conversion, indexing and ordering against CPU."""

import pytest
import torch
import torch.nn.functional as F

import pytorch_vulkan  # noqa: F401

DEVICE = "vk:0"
INTS = [torch.int32, torch.int64]
NAN = float("nan")


def check(actual, expected):
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check(a, b)
        return
    actual = actual.cpu()
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    torch.testing.assert_close(actual, expected, equal_nan=True)


def both(function, *values):
    expected = function(*values)
    check(function(*[v.to(DEVICE) for v in values]), expected)


def operands(dtype):
    a = torch.tensor([[-7, -3, -1, 0], [1, 2, 5, 9], [100, -100, 46341, -46341]], dtype=dtype)
    b = torch.tensor([[2, -2, 3, 5], [-1, 2, -3, 4], [7, 7, 46341, 3]], dtype=dtype)
    return a, b


@pytest.mark.parametrize("dtype", INTS)
def test_storage_and_views(dtype):
    a, _ = operands(dtype)
    both(lambda x: x, a)
    both(lambda x: x.t().contiguous(), a)
    both(lambda x: x[1:, 1::2].clone(), a)
    both(lambda x: torch.cat([x, x[:1]]), a)
    both(lambda x: torch.cat([x, x], dim=1), a)
    both(lambda x: torch.stack([x, x], dim=1), a)
    check(torch.zeros(3, dtype=dtype, device=DEVICE), torch.zeros(3, dtype=dtype))
    check(torch.full((2, 2), -5, dtype=dtype, device=DEVICE), torch.full((2, 2), -5, dtype=dtype))
    check(torch.arange(5, dtype=dtype, device=DEVICE), torch.arange(5, dtype=dtype))


@pytest.mark.parametrize("dtype", INTS)
@pytest.mark.parametrize("function", [
    lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a, b: a // b,
    lambda a, b: a % b, lambda a, b: torch.fmod(a, b), lambda a, b: a / b,
    lambda a, b: torch.add(a, b, alpha=3), lambda a, b: torch.maximum(a, b),
    lambda a, b: torch.minimum(a, b), lambda a, b: a + b[0], lambda a, b: a + 2,
    lambda a, b: 2 - a, lambda a, b: a * -3, lambda a, b: a // 3, lambda a, b: a % -3,
    lambda a, b: a * 1.5, lambda a, b: a / 2, lambda a, b: -a, lambda a, b: a.abs(),
    lambda a, b: a.clamp(-2, 3), lambda a, b: a.clamp(min=0),
    lambda a, b: a == b, lambda a, b: a != b, lambda a, b: a > b, lambda a, b: a >= 0,
    lambda a, b: a < 2, lambda a, b: a <= b, lambda a, b: a > 0.5,
    lambda a, b: torch.where(a > 0, a, b), lambda a, b: torch.where(a > 0, a, 0),
    lambda a, b: a.sum(), lambda a, b: a.sum(0), lambda a, b: a.sum(1, keepdim=True),
    lambda a, b: a.cumsum(0), lambda a, b: a.cumsum(1), lambda a, b: a.max(),
    lambda a, b: a.min(), lambda a, b: (a == b).sum(), lambda a, b: (a == b).sum(1),
])
def test_arithmetic(dtype, function):
    both(function, *operands(dtype))


@pytest.mark.parametrize("dtype", INTS)
def test_inplace_arithmetic(dtype):
    a, b = operands(dtype)
    x, y = a.to(DEVICE), b.to(DEVICE)
    for op in (lambda t, o: t.add_(o), lambda t, o: t.sub_(1), lambda t, o: t.mul_(o),
               lambda t, o: t.fill_(3), lambda t, o: t.zero_()):
        op(a, b)
        op(x, y)
        check(x, a)


def test_wide_values_survive():
    a = torch.tensor([2 ** 40 + 3, -(2 ** 52) - 7, 2 ** 31], dtype=torch.int64)
    both(lambda x: x * 3 + 1, a)
    both(lambda x: x // 1000, a)
    both(lambda x: x.sum(), a)


@pytest.mark.parametrize("source", [torch.float32, torch.int32, torch.int64, torch.bool])
@pytest.mark.parametrize("target", [torch.float32, torch.int32, torch.int64, torch.bool])
def test_conversion(source, target):
    x = torch.tensor([[-2.7, -1.0, 0.0], [0.4, 3.9, 1000.0]]).to(source)
    both(lambda t: t.to(target), x)
    y = x.to(DEVICE).to(target)
    check(y.cpu(), x.to(target))
    check(x.to(DEVICE, dtype=target), x.to(target))
    destination = torch.empty(2, 3, dtype=target).to(DEVICE)
    destination.copy_(x.to(DEVICE))
    check(destination, x.to(target))


X = torch.tensor([[3.0, -1.0, 2.0, 2.0], [0.5, 5.0, -4.0, 5.0], [1.0, 1.0, 1.0, 1.0]])
IDX = torch.tensor([[3, 0], [1, 1], [2, 0]])


@pytest.mark.parametrize("function", [
    lambda x, i: x.gather(1, i), lambda x, i: x.gather(0, i[:, :1] % 3),
    lambda x, i: x.scatter(1, i, 9.0), lambda x, i: x.scatter(1, i, x[:, :2]),
    lambda x, i: x.scatter_add(0, i % 3, x[:, :2]),
    lambda x, i: x.index_add(0, i[:, 0] % 3, x), lambda x, i: x.index_add(1, i[:, 0], x[:, :3]),
    lambda x, i: x.index_select(1, i[:, 0]), lambda x, i: x[i[:, 0] % 3], lambda x, i: x[i % 3],
    lambda x, i: x[i[:, 0] % 3, i[:, 1]], lambda x, i: x[:, i[:, 0]], lambda x, i: x[-i[:, 0] % 3 - 3],
    lambda x, i: x[x > 0], lambda x, i: x[x[:, 0] > 0.75], lambda x, i: i[x.argmax(1) % 3],
    lambda x, i: F.one_hot(i, 5),
])
def test_indexing(function):
    both(function, X, IDX)


def test_index_assignment():
    for assign in (lambda t, i, m: t.__setitem__(i, 0.0), lambda t, i, m: t.__setitem__(m, 7.0),
                   lambda t, i, m: t.index_put_((i,), torch.ones(3, 4).to(t.device)[:2]),
                   lambda t, i, m: t.index_add_(0, i, torch.ones(2, 4).to(t.device))):
        a, x = X.clone(), X.to(DEVICE)
        index = torch.tensor([2, 0])
        assign(a, index, a > 1)
        assign(x, index.to(DEVICE), x > 1)
        check(x, a)


@pytest.mark.parametrize("function", [
    lambda x, i: x.gather(1, i).pow(2), lambda x, i: x.scatter_add(1, i, x[:, :2]).pow(2),
    lambda x, i: x.index_select(1, i[:, 0]).pow(2), lambda x, i: x[i[:, 0] % 3].pow(2),
    lambda x, i: x.index_add(0, i[:, 0] % 3, x).pow(2), lambda x, i: x.max(1).values,
    lambda x, i: x.min(0).values, lambda x, i: x.sort(1).values * torch.arange(4.0).to(x.device),
    lambda x, i: x.topk(2, 1).values.pow(2),
])
def test_indexing_gradients(function):
    a = (X + torch.arange(12.0).reshape(3, 4) * 0.01).requires_grad_()
    x = a.detach().to(DEVICE).requires_grad_()
    expected, actual = function(a, IDX), function(x, IDX.to(DEVICE))
    check(actual.detach(), expected.detach())
    expected.sum().backward()
    actual.sum().backward()
    check(x.grad, a.grad)


ORDER = torch.tensor([[3.0, -1.0, 7.0, 2.0, NAN, 0.0], [0.5, 9.0, -4.0, 5.0, 8.0, -6.0]])


@pytest.mark.parametrize("function", [
    lambda x: x.sort(), lambda x: x.sort(0), lambda x: x.sort(1, descending=True),
    lambda x: x.argsort(), lambda x: x.topk(3), lambda x: x.topk(2, 1, largest=False),
    lambda x: x.max(1), lambda x: x.min(1), lambda x: x.max(0, keepdim=True),
])
def test_ordering(function):
    both(function, ORDER)


def test_sort_ties_are_stable_and_long_lines():
    ties = torch.tensor([2, 1, 2, 1, 2, 1])
    check(ties.to(DEVICE).sort(stable=True), ties.sort(stable=True))
    check(ties.to(DEVICE).sort(descending=True, stable=True), ties.sort(descending=True, stable=True))
    values = torch.randperm(3000, generator=torch.Generator().manual_seed(0)).float()
    both(lambda x: x.sort(), values)


@pytest.mark.parametrize("minlength", [0, 8])
def test_bincount(minlength):
    both(lambda x: torch.bincount(x, minlength=minlength), torch.tensor([1, 3, 1, 0, 1]))


@pytest.mark.parametrize("function", [
    lambda x, i: x.gather(1, i + 9), lambda x, i: x[i[:, 0] + 9], lambda x, i: x.index_select(0, i[:, 0] - 9),
])
def test_out_of_range_index_is_rejected(function):
    with pytest.raises((IndexError, RuntimeError), match="out of range"):
        function(X.to(DEVICE), IDX.to(DEVICE))


def test_labels_computed_on_the_device_feed_the_loss():
    logits = torch.randn(4, 5, generator=torch.Generator().manual_seed(0))
    labels = torch.tensor([0, 1, 2, 3])
    expected = F.cross_entropy(logits, (labels + 1) % 5)
    actual = F.cross_entropy(logits.to(DEVICE), (labels.to(DEVICE) + 1) % 5)
    check(actual, expected)
    predicted = (logits.to(DEVICE).argmax(1) == labels.to(DEVICE)).float().mean()
    check(predicted, (logits.argmax(1) == labels).float().mean())


@pytest.mark.parametrize("dims", [[1], [2], [0, 0], [1, -1]])
def test_integer_sum_rejects_bad_dimensions_like_cpu(dims):
    shape = () if dims in ([1], [2]) else (2, 3)
    for device in ("cpu", DEVICE):
        x = torch.ones(shape, dtype=torch.int64).to(device)
        with pytest.raises((IndexError, RuntimeError)):
            torch.sum(x, dim=dims)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_masked_scatter_matches_cpu(dtype):
    def evaluate(x, mask, source):
        out = x.clone()
        out.masked_scatter_(mask, source)
        return out, x.masked_scatter(mask, source)

    both(evaluate, torch.arange(6, dtype=dtype).reshape(2, 3),
         torch.tensor([True, False, True]),
         torch.arange(10, 16, dtype=dtype))


@pytest.mark.parametrize("mask_shape", [(2, 3), (3,), (2, 1)])
def test_masked_select_broadcasts_and_has_gradient_like_cpu(mask_shape):
    results = []
    for device in ("cpu", DEVICE):
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(device).requires_grad_()
        mask = torch.ones(mask_shape, dtype=torch.bool)
        mask.view(-1)[0] = False
        y = torch.masked_select(x, mask.to(device))
        y.backward(torch.arange(1, y.numel() + 1, dtype=torch.float32).to(device))
        results.append((y.detach(), x.grad))
    check(results[1], results[0])


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_item_of_an_integer_view_matches_cpu(dtype):
    value = torch.arange(-2, 4, dtype=dtype).reshape(2, 3)
    moved = value.to(DEVICE)
    for index in ((0, 0), (1, 2)):
        assert moved[index].item() == value[index].item()
