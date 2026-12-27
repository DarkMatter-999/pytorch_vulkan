import pytest
import torch

import pytorch_vulkan


pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)

# Ties, subnormals, overflow, signed zero and non-finite values.
SPECIAL = [
    0.0, -0.0, 1.0, -2.5, 1.0 + 2**-11, 1.0 + 3 * 2**-11, 1.0 + 2**-11 + 2**-20,
    65504.0, 65519.0, 65520.0, -1e6, 2**-14, 2**-24, 2**-25, 1.5 * 2**-25, 2**-26,
    6.1e-5, 1e-40, float("inf"), float("-inf"), float("nan"),
]


def _sync():
    pytorch_vulkan._C.synchronize()


def _bits(tensor):
    """Bit patterns, with every NaN mapped to one value."""
    cpu = tensor.cpu().contiguous()
    return torch.where(cpu.isnan(), torch.full_like(cpu, float("nan")), cpu).view(torch.int16)


def _assert_same(actual, expected):
    _sync()
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if expected.dtype == torch.float16:
        assert torch.equal(_bits(actual), _bits(expected))
    else:
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("shape", [(), (1,), (2,), (3,), (2, 3), (3, 0)])
def test_round_trip(shape):
    source = torch.arange(int(torch.tensor(shape).prod()) if shape else 1).reshape(shape).half() - 1
    device = source.to("vk")
    assert device.dtype == torch.float16
    assert device.element_size() == 2
    _assert_same(device, source)


def test_empty_zeros_ones_full():
    for shape in [(3,), (2, 2)]:
        assert torch.empty(shape, dtype=torch.half, device="vk").dtype == torch.float16
        for make in (torch.zeros, torch.ones):
            _assert_same(make(shape, dtype=torch.half, device="vk"), make(shape, dtype=torch.half))
        _assert_same(
            torch.full(shape, 0.1, dtype=torch.half, device="vk"),
            torch.full(shape, 0.1, dtype=torch.half),
        )


@pytest.mark.parametrize("start,stop", [(0, 3), (1, 4), (1, 2), (3, 7)])
def test_fill_and_copy_into_slice_keep_neighbours(start, stop):
    expected = torch.arange(7).half()
    actual = expected.to("vk")
    expected[start:stop].fill_(9)
    actual[start:stop].fill_(9)
    _assert_same(actual, expected)
    patch = torch.arange(stop - start).float() + 0.25
    expected[start:stop].copy_(patch)
    actual[start:stop].copy_(patch.to("vk"))
    _assert_same(actual, expected)


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("length", [1, 4, 5])
def test_float32_to_float16_rounds_like_cpu(offset, length):
    values = torch.tensor(SPECIAL, dtype=torch.float32)
    for start in range(0, len(SPECIAL), length):
        chunk = values[start:start + length]
        _assert_same(chunk.to("vk").to(torch.half), chunk.half())
    padded = torch.cat([torch.zeros(offset), values])
    _assert_same(padded.to("vk")[offset:].to(torch.half), values.half())


@pytest.mark.parametrize("offset", [0, 1])
def test_float16_to_float32_is_exact_for_every_value(offset):
    source = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.half)
    padded = torch.cat([torch.zeros(offset, dtype=torch.half), source])
    _assert_same(padded.to("vk")[offset:].to(torch.float32), source.float())


def test_random_values_round_like_cpu():
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(4097, generator=generator) * torch.logspace(-9, 6, 4097)
    _assert_same(values.to("vk").half(), values.half())


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.bool])
def test_converts_to_and_from_integer_and_bool(dtype):
    source = torch.tensor([0.0, 1.0, -3.0, 40.5], dtype=torch.half)
    _assert_same(source.to("vk").to(dtype), source.to(dtype))
    back = source.to(dtype)
    _assert_same(back.to("vk").to(torch.half), back.half())


def test_dtype_and_device_change_in_one_call():
    source = torch.tensor([0.1, 2.0, 3.0])
    _assert_same(source.to("vk", torch.half), source.half())
    _assert_same(source.half().to("vk", torch.float32), source.half().float())
    _assert_same(source.half().to("vk").to("cpu", torch.float32), source.half().float())


def test_views_clone_and_strided_copies():
    source = torch.arange(12).half().reshape(3, 4)
    device = source.to("vk")
    for view in (
        lambda t: t.t(),
        lambda t: t[:, 1],
        lambda t: t[1:, 1:],
        lambda t: t.reshape(-1)[1::3],
        lambda t: t.unsqueeze(0).expand(2, 3, 4),
    ):
        _assert_same(view(device), view(source))
        _assert_same(view(device).clone(), view(source).clone())
        _assert_same(view(device).contiguous(), view(source).contiguous())
        _assert_same(view(device).float(), view(source).float())


def test_copy_to_non_contiguous_destination():
    expected = torch.zeros(2, 3, dtype=torch.half)
    actual = expected.to("vk")
    source = torch.arange(6).half().reshape(3, 2)
    expected.t().copy_(source)
    actual.t().copy_(source.to("vk"))
    _assert_same(actual, expected)


def test_module_half_moves_weights():
    module = torch.nn.Linear(3, 2).half()
    reference = module.weight.detach().clone()
    module.to("vk")
    assert module.weight.dtype == torch.float16
    _assert_same(module.weight.detach(), reference)


def _half(*shape):
    generator = torch.Generator().manual_seed(sum(shape) + len(shape))
    return torch.randn(*shape, generator=generator).half()


A, B = _half(3, 4), _half(3, 4) + 3
M, V = _half(4, 5), _half(4)
IMAGE, KERNEL = _half(2, 3, 6, 6), _half(4, 3, 3, 3)
SEQUENCE = _half(2, 5, 8)


def _on(tensor, like):
    return tensor.to(like.device)


F = torch.nn.functional

# Rounded once from float32 on both sides, so the results are identical.
EXACT = {
    "add": (torch.add, (A, B)),
    "sub": (torch.sub, (A, B)),
    "mul": (torch.mul, (A, B)),
    "div": (torch.div, (A, B)),
    "add_scalar": (lambda a: a + 1.5, (A,)),
    "mul_scalar": (lambda a: a * 0.1, (A,)),
    "add_mixed": (lambda a, b: a + b.float(), (A, B)),
    "add_inplace": (lambda a, b: a.clone().add_(b), (A, B)),
    "mul_inplace": (lambda a: a.clone().mul_(0.3), (A,)),
    "neg": (torch.neg, (A,)),
    "abs": (torch.abs, (A,)),
    "relu": (torch.relu, (A,)),
    "relu_inplace": (lambda a: a.clone().relu_(), (A,)),
    "clamp": (lambda a: a.clamp(-0.5, 0.5), (A,)),
    "eq": (torch.eq, (A, B)),
    "gt_scalar": (lambda a: a > 0, (A,)),
    "where": (lambda a, b: torch.where(a > 0, a, b), (A, B)),
    "masked_fill": (lambda a: a.masked_fill(a > 0, 0.25), (A,)),
    "index_select": (lambda a: a.index_select(0, _on(torch.tensor([2, 0]), a)), (A,)),
    "embedding": (lambda w: F.embedding(_on(torch.tensor([[0, 2], [1, 1]]), w), w), (M,)),
    "cat": (lambda a, b: torch.cat([a, b]), (A, B)),
    "stack": (lambda a, b: torch.stack([a, b]), (A, B)),
    "flip": (lambda a: a.flip(0), (A,)),
    "pad": (lambda a: F.pad(a, (1, 2), value=0.5), (A,)),
    "maxpool": (lambda x: F.max_pool2d(x, 2), (IMAGE,)),
    "interpolate": (lambda x: F.interpolate(x, scale_factor=2), (IMAGE,)),
}

CLOSE = {
    "exp": (torch.exp, (A,)),
    "log": (torch.log, (B.abs(),)),
    "sqrt": (torch.sqrt, (B.abs(),)),
    "pow": (lambda a: a**2, (A,)),
    "tanh": (torch.tanh, (A,)),
    "sigmoid": (torch.sigmoid, (A,)),
    "gelu": (F.gelu, (A,)),
    "gelu_tanh": (lambda a: F.gelu(a, approximate="tanh"), (A,)),
    "silu": (F.silu, (A,)),
    "leaky_relu": (F.leaky_relu, (A,)),
    "sum": (torch.sum, (A,)),
    "sum_dim": (lambda a: a.sum(1), (A,)),
    "sum_to_float32": (lambda a: a.sum(1, dtype=torch.float32), (A,)),
    "mean": (torch.mean, (A,)),
    "mean_dim": (lambda a: a.mean(0), (A,)),
    "softmax": (lambda a: a.softmax(1), (A,)),
    "log_softmax": (lambda a: a.log_softmax(1), (A,)),
    "mm": (torch.mm, (A, M)),
    "mv": (torch.mv, (A, V)),
    "dot": (torch.dot, (V, V)),
    "bmm": (torch.bmm, (SEQUENCE, SEQUENCE.transpose(1, 2))),
    "matmul_batched": (torch.matmul, (SEQUENCE, _half(8, 4))),
    "linear": (F.linear, (A, M.t(), _half(5))),
    "linear_no_bias": (F.linear, (A, M.t())),
    "layer_norm": (lambda s, w, b: F.layer_norm(s, (8,), w, b), (SEQUENCE, _half(8), _half(8))),
    "conv2d": (lambda x, w, b: F.conv2d(x, w, b, padding=1), (IMAGE, KERNEL, _half(4))),
    "avgpool": (lambda x: F.avg_pool2d(x, 2), (IMAGE,)),
    "attention": (lambda s: F.scaled_dot_product_attention(s, s, s), (SEQUENCE,)),
}

# Not ported to float16 yet: they must refuse, never return wrong numbers.
UNPORTED = {
    "sort": (lambda a: a.sort().values, (A,)),
    "topk": (lambda a: a.topk(2).values, (A,)),
    "argmax": (lambda a: a.argmax(1), (A,)),
    "cumsum": (lambda a: a.cumsum(1), (A,)),
    "var": (torch.var, (A,)),
    "gather": (lambda a: a.gather(1, _on(torch.tensor([[1], [0], [2]]), a)), (A,)),
    "scatter": (lambda a: a.scatter(1, _on(torch.tensor([[1], [0], [2]]), a), 1.0), (A,)),
    "repeat": (lambda a: a.repeat(2, 3), (A,)),
    "roll": (lambda a: a.roll(1), (A,)),
    "tril": (torch.tril, (A,)),
    "masked_select": (lambda a: a.masked_select(a > 0), (A,)),
    "index_put": (lambda a: a.index_put((_on(torch.tensor([0]), a),), a[:1]), (A,)),
    "nll_loss": (lambda a: F.cross_entropy(a, _on(torch.tensor([0, 1, 3]), a)), (A,)),
    "mse_loss": (F.mse_loss, (A, B)),
    "linear_mixed_dtypes": (lambda a, w: F.linear(a.float(), w), (A, M.t())),
}


def _run(operation, inputs):
    with torch.no_grad():
        return operation(*(value.to("vk") for value in inputs))


@pytest.mark.parametrize("name", sorted(EXACT))
def test_forward_operator_is_exact(name):
    operation, inputs = EXACT[name]
    _assert_same(_run(operation, inputs), operation(*inputs))


@pytest.mark.parametrize("name", sorted(CLOSE))
def test_forward_operator_matches_cpu(name):
    operation, inputs = CLOSE[name]
    expected = operation(*inputs)
    actual = _run(operation, inputs)
    _sync()
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=4e-3, atol=4e-3)


@pytest.mark.parametrize("name", sorted(UNPORTED))
def test_unported_operator_never_returns_wrong_values(name):
    operation, inputs = UNPORTED[name]
    try:
        actual = _run(operation, inputs)
    except RuntimeError:
        return
    expected = operation(*inputs)
    _sync()
    torch.testing.assert_close(actual.cpu(), expected, rtol=4e-3, atol=4e-3)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.qkv = torch.nn.Linear(8, 24)
        self.feed = torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8)
        )

    def forward(self, tokens):
        x = self.embedding(tokens)
        query, key, value = self.qkv(self.norm(x)).chunk(3, dim=-1)
        x = x + F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return (x + self.feed(x)).softmax(-1)


def test_transformer_block_inference():
    torch.manual_seed(1)
    model = _Block().eval()
    tokens = torch.tensor([[1, 4, 7, 2, 9], [3, 3, 0, 15, 8]])
    with torch.no_grad():
        expected = model.half()(tokens)
        actual = model.to("vk")(tokens.to("vk"))
    _sync()
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=2e-2, atol=4e-3)


def test_convolutional_model_inference():
    torch.manual_seed(2)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.BatchNorm2d(4),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Flatten(),
        torch.nn.Linear(36, 5),
    ).eval()
    image = IMAGE.clone()
    with torch.no_grad():
        expected = model.half()(image)
        actual = model.to("vk")(image.to("vk"))
    _sync()
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=2e-2, atol=4e-3)
