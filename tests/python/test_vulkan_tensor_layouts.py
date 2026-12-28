"""Every operator must give the CPU answer however its arguments are laid out.

A slice such as ``x[2:]`` is still contiguous but starts part-way into its
storage, and a transpose or stepped slice has unusual strides. Each case runs on
both devices with every tensor argument laid out that way: results, gradients
(seeded by a laid-out upstream gradient) and, for in-place operators, the whole
backing storage are compared.
"""

import pytest
import torch
import torch.nn.functional as F

import pytorch_vulkan


pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)

LAYOUTS = ["offset", "transposed", "stepped", "inner_offset"]


def _place(value, layout):
    """Return (parent, view_of_parent) where the view holds ``value``."""
    if value.dim() == 0:
        parent = torch.stack([value + 3, value + 5, value])
        return parent, lambda p: p[2]
    if layout == "offset":
        pad = value.new_full((2, *value.shape[1:]), 1)
        return torch.cat([pad, value]).contiguous(), lambda p: p[2:]
    if layout == "transposed":
        if value.dim() < 2:
            return _place(value, "offset")
        parent = value.transpose(-1, -2).contiguous()
        pad = parent.new_full((1, *parent.shape[1:]), 1)
        return torch.cat([pad, parent]).contiguous(), lambda p: p[1:].transpose(-1, -2)
    if layout == "stepped":
        parent = torch.stack([value.new_full(value.shape, 1), value], -1)
        return parent.flatten(-2).contiguous(), lambda p: p[..., 1::2]
    pad = value.new_full((*value.shape[:-1], 1), 1)
    return torch.cat([pad, value], -1).contiguous(), lambda p: p[..., 1:]


def _values(*shape, seed=0):
    generator = torch.Generator().manual_seed(1000 + seed * 31 + sum(shape) + len(shape))
    return torch.randn(shape, generator=generator)


def _positive(*shape, seed=0):
    return _values(*shape, seed=seed).abs() + 0.5


def _probability(*shape, seed=0):
    return _values(*shape, seed=seed).sigmoid()


def _indices(high, *shape, seed=0):
    generator = torch.Generator().manual_seed(2000 + seed * 31 + high)
    return torch.randint(0, high, shape, generator=generator)


def _outputs(result):
    if isinstance(result, torch.Tensor):
        return [result]
    return [t for item in result for t in _outputs(item)]


def _run(operation, arguments, device, layout):
    parents, views = [], []
    for value in arguments:
        parent, view = _place(value, layout)
        parent = parent.to(device)
        if parent.is_floating_point():
            parent.requires_grad_()
        parents.append(parent)
        views.append(view(parent))
    outputs = _outputs(operation(*views))
    results = [out.detach().cpu() for out in outputs]

    differentiable = [out for out in outputs if out.requires_grad]
    leaves = [p for p in parents if p.requires_grad]
    if not differentiable:
        return results, []
    seeds = []
    for number, out in enumerate(differentiable):
        seed = _values(*out.shape, seed=90 + number).to(out.dtype)
        parent, view = _place(seed, layout)
        seeds.append(view(parent.to(device)))
    grads = torch.autograd.grad(differentiable, leaves, seeds, allow_unused=True)
    return results, [None if g is None else g.cpu() for g in grads]


def _check(operation, arguments, layout):
    expected, expected_grads = _run(operation, arguments, "cpu", layout)
    actual, actual_grads = _run(operation, arguments, "vk", layout)
    tolerance = {"rtol": 2e-3, "atol": 2e-3, "equal_nan": True}
    for want, got in zip(expected, actual, strict=True):
        torch.testing.assert_close(got, want, **tolerance, msg=lambda m: f"forward: {m}")
    for want, got in zip(expected_grads, actual_grads, strict=True):
        if want is None:
            assert got is None or not got.any()
            continue
        torch.testing.assert_close(got, want, **tolerance, msg=lambda m: f"backward: {m}")


M = lambda: [_values(4, 6)]
P = lambda: [_positive(4, 6)]
MM = lambda: [_values(4, 6), _values(4, 6, seed=1)]
IMAGE = lambda: [_values(2, 4, 6, 6)]
CLASSES = lambda: [_values(5, 4), _indices(4, 5)]

CASES = {
    # pointwise
    **{
        name: (getattr(torch, name), M)
        for name in [
            "neg", "abs", "exp", "sigmoid", "tanh", "relu", "sin", "cos",
            "floor", "ceil", "round", "sign", "isnan", "isinf", "isfinite",
        ]
    },
    **{name: (getattr(torch, name), P) for name in ["log", "sqrt", "rsqrt", "reciprocal"]},
    "gelu": (F.gelu, M),
    "silu": (F.silu, M),
    "leaky_relu": (F.leaky_relu, M),
    "elu": (F.elu, M),
    "softplus": (F.softplus, M),
    "hardswish": (F.hardswish, M),
    "relu6": (F.relu6, M),
    "mish": (F.mish, M),
    "clamp": (lambda x: x.clamp(-0.5, 0.5), M),
    "add": (torch.add, MM),
    "add_alpha": (lambda a, b: torch.add(a, b, alpha=2.5), MM),
    "sub": (torch.sub, MM),
    "mul": (torch.mul, MM),
    "div": (torch.div, lambda: [_values(4, 6), _positive(4, 6)]),
    "pow_scalar": (lambda x: x.pow(3), M),
    "pow_tensor": (torch.pow, lambda: [_positive(4, 6), _values(4, 6, seed=1)]),
    "maximum": (torch.maximum, MM),
    "minimum": (torch.minimum, MM),
    "eq": (torch.eq, MM),
    "lt": (torch.lt, MM),
    "where": (lambda a, b: torch.where(a > 0, a, b), MM),
    "broadcast_add": (torch.add, lambda: [_values(4, 6), _values(6, seed=1)]),
    "scalar_ops": (lambda x: 2 - x * 3 + x / 4, M),
    # reductions
    "sum": (lambda x: x.sum(), M),
    "sum_dim": (lambda x: x.sum(1), M),
    "mean": (lambda x: x.mean(), M),
    "mean_dim": (lambda x: x.mean(0), M),
    "prod": (lambda x: x.prod(), M),
    "prod_dim": (lambda x: x.prod(1), M),
    "amax": (lambda x: x.amax(1), M),
    "amin": (lambda x: x.amin(0), M),
    "amax_keepdim": (lambda x: x.amax(1, keepdim=True), M),
    "max_dim": (lambda x: x.max(1), M),
    "min_dim": (lambda x: x.min(0), M),
    "argmax": (lambda x: x.argmax(1), M),
    "var": (lambda x: x.var(1), M),
    "std": (lambda x: x.std(), M),
    "norm": (lambda x: x.norm(), M),
    "cumsum": (lambda x: x.cumsum(1), M),
    "cumprod": (lambda x: x.cumprod(0), M),
    "logsumexp": (lambda x: x.logsumexp(1), M),
    "all": (lambda x: (x > 0).all(1), M),
    "softmax": (lambda x: x.softmax(1), M),
    "softmax_dim0": (lambda x: x.softmax(0), M),
    "log_softmax": (lambda x: x.log_softmax(1), M),
    "sort": (lambda x: x.sort(1), M),
    "topk": (lambda x: x.topk(2, 1), M),
    # linear algebra
    "matmul": (torch.matmul, lambda: [_values(4, 6), _values(6, 3, seed=1)]),
    "matvec": (torch.matmul, lambda: [_values(4, 6), _values(6, seed=1)]),
    "dot": (torch.dot, lambda: [_values(6), _values(6, seed=1)]),
    "bmm": (torch.bmm, lambda: [_values(2, 3, 4), _values(2, 4, 3, seed=1)]),
    "linear": (F.linear, lambda: [_values(4, 6), _values(3, 6, seed=1), _values(3, seed=2)]),
    "addmm": (torch.addmm, lambda: [_values(4, 3), _values(4, 6, seed=1), _values(6, 3, seed=2)]),
    # shape and indexing
    "cat": (lambda a, b: torch.cat([a, b], 1), MM),
    "stack": (lambda a, b: torch.stack([a, b]), MM),
    "split": (lambda x: x.split(2), M),
    "reshape": (lambda x: x.reshape(3, 8) * 2, M),
    "permute": (lambda x: x.permute(1, 0) * 2, M),
    "expand": (lambda x: x.unsqueeze(0).expand(2, 4, 6) * 2, M),
    "flip": (lambda x: x.flip(1), M),
    "roll": (lambda x: x.roll(1, 1), M),
    "repeat": (lambda x: x.repeat(2, 1), M),
    "tril": (torch.tril, M),
    "triu": (torch.triu, M),
    "constant_pad": (lambda x: F.pad(x, (1, 2, 1, 1), value=2.0), M),
    "reflect_pad": (lambda x: F.pad(x, (1, 1), mode="reflect"), M),
    "index_select": (lambda x, i: x.index_select(1, i), lambda: [_values(4, 6), _indices(6, 3)]),
    "gather": (lambda x, i: x.gather(1, i), lambda: [_values(4, 6), _indices(6, 4, 3)]),
    "advanced_index": (lambda x, i: x[i], lambda: [_values(4, 6), _indices(4, 3)]),
    "embedding": (lambda i, w: F.embedding(i, w), lambda: [_indices(5, 3, 4), _values(5, 6)]),
    "masked_fill": (lambda x, y: x.masked_fill(y > 0, -1.0), MM),
    "masked_select": (lambda x, y: x.masked_select(y > 0), MM),
    "scatter": (
        lambda x, i, s: x.scatter(1, i, s),
        lambda: [_values(4, 6), torch.stack([torch.arange(3)] * 4), _values(4, 3, seed=1)],
    ),
    "scatter_add": (
        lambda x, i, s: x.scatter_add(1, i, s),
        lambda: [_values(4, 6), _indices(6, 4, 3), _values(4, 3, seed=1)],
    ),
    "one_hot": (lambda i: F.one_hot(i, 4), lambda: [_indices(4, 3, 5)]),
    # integers
    "int_add": (torch.add, lambda: [_indices(9, 4, 6), _indices(9, 4, 6, seed=1)]),
    "int_sum": (lambda x: x.sum(1), lambda: [_indices(9, 4, 6)]),
    "int_sort": (lambda x: x.sort(dim=1, stable=True), lambda: [_indices(9, 4, 6)]),
    "int_matmul_index": (lambda x: x * 3 % 5, lambda: [_indices(9, 4, 6)]),
    "to_float": (lambda x: x.float() * 2, lambda: [_indices(9, 4, 6)]),
    "to_long": (lambda x: (x * 3).long(), M),
    # float16
    "half_add": (lambda a, b: a.half() + b.half(), MM),
    "half_matmul": (
        lambda a, b: a.half() @ b.half(),
        lambda: [_values(4, 6), _values(6, 3, seed=1)],
    ),
    "half_sum": (lambda x: x.half().sum(1), M),
    "half_softmax": (lambda x: x.half().softmax(1), M),
    # layers
    "conv1d": (F.conv1d, lambda: [_values(2, 3, 8), _values(4, 3, 3, seed=1), _values(4, seed=2)]),
    "conv2d": (F.conv2d, lambda: [_values(2, 3, 6, 6), _values(4, 3, 3, 3, seed=1), _values(4, seed=2)]),
    "conv3d": (F.conv3d, lambda: [_values(1, 2, 4, 4, 4), _values(3, 2, 3, 3, 3, seed=1)]),
    "conv_transpose2d": (F.conv_transpose2d, lambda: [_values(2, 3, 4, 4), _values(3, 2, 3, 3, seed=1)]),
    "max_pool2d": (lambda x: F.max_pool2d(x, 2), IMAGE),
    "avg_pool2d": (lambda x: F.avg_pool2d(x, 3, 2, 1), IMAGE),
    "adaptive_avg_pool2d": (lambda x: F.adaptive_avg_pool2d(x, (2, 3)), IMAGE),
    "nearest": (lambda x: F.interpolate(x, scale_factor=2, mode="nearest"), IMAGE),
    "bilinear": (lambda x: F.interpolate(x, (9, 9), mode="bilinear"), IMAGE),
    "layer_norm": (
        lambda x, w, b: F.layer_norm(x, (6,), w, b),
        lambda: [_values(4, 6), _values(6, seed=1), _values(6, seed=2)],
    ),
    "batch_norm_train": (
        lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
        lambda: [_values(4, 6), _values(6, seed=1), _values(6, seed=2)],
    ),
    "group_norm": (
        lambda x, w, b: F.group_norm(x, 2, w, b),
        lambda: [_values(3, 4, 5), _values(4, seed=1), _values(4, seed=2)],
    ),
    "instance_norm": (F.instance_norm, lambda: [_values(2, 3, 5)]),
    "prelu": (F.prelu, lambda: [_values(4, 6), _values(6, seed=1)]),
    "dropout_eval": (lambda x: F.dropout(x, 0.5, training=False), M),
    # recurrent
    "lstm": (
        lambda x, h, c, w, u, b, d: torch.lstm(
            x, (h, c), [w, u, b, d], True, 1, 0.0, True, False, False
        ),
        lambda: [
            _values(3, 2, 4), _values(1, 2, 3, seed=1), _values(1, 2, 3, seed=2),
            _values(12, 4, seed=3), _values(12, 3, seed=4),
            _values(12, seed=5), _values(12, seed=6),
        ],
    ),
    "gru": (
        lambda x, h, w, u, b, d: torch.gru(
            x, h, [w, u, b, d], True, 1, 0.0, True, False, False
        ),
        lambda: [
            _values(3, 2, 4), _values(1, 2, 3, seed=1),
            _values(9, 4, seed=3), _values(9, 3, seed=4),
            _values(9, seed=5), _values(9, seed=6),
        ],
    ),
    "attention": (
        F.scaled_dot_product_attention,
        lambda: [_values(2, 3, 4), _values(2, 5, 4, seed=1), _values(2, 5, 4, seed=2)],
    ),
    # losses
    **{
        f"mse_{reduction}": (
            lambda a, b, r=reduction: F.mse_loss(a, b, reduction=r), MM
        )
        for reduction in ["mean", "sum", "none"]
    },
    "l1": (F.l1_loss, MM),
    "smooth_l1": (F.smooth_l1_loss, MM),
    "huber": (F.huber_loss, MM),
    "bce": (
        lambda x, t: F.binary_cross_entropy(x, t.detach()),
        lambda: [_probability(4, 6), _probability(4, 6, seed=1)],
    ),
    "bce_logits": (
        lambda x, t, w: F.binary_cross_entropy_with_logits(x, t, weight=w.detach()),
        lambda: [_values(4, 6), _probability(4, 6, seed=1), _positive(6, seed=2)],
    ),
    "cross_entropy": (F.cross_entropy, CLASSES),
    "cross_entropy_none": (lambda x, t: F.cross_entropy(x, t, reduction="none"), CLASSES),
    "cross_entropy_weighted": (
        lambda x, t, w: F.cross_entropy(x, t, weight=w.detach()),
        lambda: [*CLASSES(), _positive(4, seed=2)],
    ),
    "cross_entropy_smoothed": (
        lambda x, t: F.cross_entropy(x, t, label_smoothing=0.1), CLASSES
    ),
    "cross_entropy_ignore": (lambda x, t: F.cross_entropy(x, t, ignore_index=1), CLASSES),
    "nll": (F.nll_loss, CLASSES),
    "kl_div": (
        lambda x, y: F.kl_div(x.log_softmax(1), y.softmax(1), reduction="batchmean"), MM
    ),
}


# Layouts that are rejected on purpose (other tests assert it), not yet supported.
REJECTED = {
    ("conv1d", "transposed"),
    # AdamW, RMSprop and Adagrad update through addcmul_ and addcdiv_.
    *((name, layout) for name in ["addcmul_", "addcdiv_", "adamw", "rmsprop", "adagrad"]
      for layout in ["transposed", "stepped", "inner_offset"]),
    *((name, layout) for name in ["sgd", "adam"] for layout in LAYOUTS),
}


def _expect_rejection(request, name, layout):
    if (name, layout) in REJECTED:
        request.applymarker(pytest.mark.xfail(strict=True, raises=RuntimeError))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", list(CASES))
def test_operator_matches_cpu_for_every_layout(request, name, layout):
    _expect_rejection(request, name, layout)
    operation, arguments = CASES[name]
    _check(operation, arguments(), layout)


# Missing operators, on any layout. Strict, so each must move into CASES once it works.
UNSUPPORTED = {
    "adaptive_max_pool2d": (lambda x: F.adaptive_max_pool2d(x, (2, 3)), IMAGE),
    "bce_target_gradient": (
        F.binary_cross_entropy,
        lambda: [_probability(4, 6), _probability(4, 6, seed=1)],
    ),
    "weighted_smoothed_cross_entropy": (
        lambda x, t, w: F.cross_entropy(x, t, weight=w.detach(), label_smoothing=0.1),
        lambda: [*CLASSES(), _positive(4, seed=2)],
    ),
}


@pytest.mark.parametrize("name", list(UNSUPPORTED))
@pytest.mark.xfail(strict=True, raises=(NotImplementedError, RuntimeError))
def test_operator_not_yet_supported(name):
    operation, arguments = UNSUPPORTED[name]
    _check(operation, arguments(), "offset")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "optimizer",
    [
        lambda p: torch.optim.SGD(p, 0.1, momentum=0.9, weight_decay=0.01),
        lambda p: torch.optim.Adam(p, 0.1, weight_decay=0.01),
        lambda p: torch.optim.AdamW(p, 0.1),
        lambda p: torch.optim.RMSprop(p, 0.1),
        lambda p: torch.optim.Adagrad(p, 0.1),
    ],
    ids=["sgd", "adam", "adamw", "rmsprop", "adagrad"],
)
def test_optimizer_steps_on_parameters_that_are_slices(request, optimizer, layout):
    _expect_rejection(request, request.node.callspec.id.split("-")[0], layout)
    storage = []
    for device in ("cpu", "vk"):
        parent, view = _place(_values(4, 6), layout)
        grad_parent, grad_view = _place(_values(4, 6, seed=1), layout)
        parent = parent.to(device)
        parameter = view(parent).detach()
        parameter.requires_grad_()
        parameter.grad = grad_view(grad_parent.to(device))
        step = optimizer([parameter])
        for _ in range(3):
            step.step()
        storage.append(parent.cpu())

    torch.testing.assert_close(storage[1], storage[0], rtol=2e-3, atol=2e-3)


INPLACE = {
    "add_": lambda x, y: x.add_(y),
    "sub_": lambda x, y: x.sub_(y),
    "mul_": lambda x, y: x.mul_(y),
    "div_": lambda x, y: x.div_(y.abs() + 0.5),
    "add_scalar_": lambda x, y: x.add_(2.0),
    "mul_scalar_": lambda x, y: x.mul_(3.0),
    "clamp_": lambda x, y: x.clamp_(-0.5, 0.5),
    "relu_": lambda x, y: x.relu_(),
    "sigmoid_": lambda x, y: x.sigmoid_(),
    "zero_": lambda x, y: x.zero_(),
    "fill_": lambda x, y: x.fill_(7.0),
    "copy_": lambda x, y: x.copy_(y),
    "masked_fill_": lambda x, y: x.masked_fill_(y > 0, -1.0),
    "addcmul_": lambda x, y: x.addcmul_(y, y, value=0.5),
    "addcdiv_": lambda x, y: x.addcdiv_(y, y.abs() + 0.5, value=0.5),
    "lerp_": lambda x, y: x.lerp_(y, 0.25),
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", list(INPLACE))
def test_inplace_operator_writes_only_its_view(request, name, layout):
    _expect_rejection(request, name, layout)
    storage = []
    for device in ("cpu", "vk"):
        target, target_view = _place(_values(4, 6), layout)
        other, other_view = _place(_values(4, 6, seed=1), layout)
        target = target.to(device)
        INPLACE[name](target_view(target), other_view(other.to(device)))
        storage.append(target.cpu())
    torch.testing.assert_close(storage[1], storage[0], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    "operation",
    [
        lambda x: x.sort(),
        lambda x: x.sort(descending=True),
        lambda x: x.topk(1),
    ],
    ids=["sort", "sort_descending", "topk"],
)
@pytest.mark.parametrize("value", [torch.tensor(1.5), torch.tensor(7)], ids=["float", "int"])
def test_zero_dimensional_sort_keeps_the_dtype(operation, value):
    expected = operation(value)
    actual = operation(value.to("vk"))

    for want, got in zip(expected, actual, strict=True):
        torch.testing.assert_close(got.cpu(), want)
