"""Stage 1 Transformer leaves: CPU is the reference for every case."""
import pytest
import torch.nn.functional as F
import pytorch_vulkan as torch


def read(tensor):
    torch._C.synchronize()
    return tensor.detach().cpu()


def seeded(*shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(0))


# --- index_select / embedding ----------------------------------------------

@pytest.mark.parametrize("dim,index", [(0, [2, 0, 2]), (1, [3, 3, 0]), (-1, [1]), (0, [])])
def test_index_select(dim, index):
    cpu = seeded(5, 4).t()
    idx = torch.tensor(index, dtype=torch.int64)
    got = cpu.to("vk:0").index_select(dim, idx.to("vk:0"))
    assert torch.equal(read(got), cpu.index_select(dim, idx))


def test_index_select_offset_source_and_int32_rejected():
    cpu = seeded(8, 3)[2:7]
    idx = torch.tensor([4, 0])
    got = seeded(8, 3).to("vk:0")[2:7].index_select(0, idx.to("vk:0"))
    assert torch.equal(read(got), cpu.index_select(0, idx))
    with pytest.raises(RuntimeError):
        cpu.to("vk:0").index_select(0, torch.tensor([1], dtype=torch.int32).to("vk:0"))


@pytest.mark.parametrize("bad", [5, -1, 2 ** 40])
def test_embedding_index_out_of_range(bad):
    weight = seeded(5, 3)
    ids = torch.tensor([[0, bad]])
    with pytest.raises(IndexError):
        F.embedding(ids, weight)
    with pytest.raises(IndexError):
        F.embedding(ids.to("vk:0"), weight.to("vk:0"))


@pytest.mark.parametrize("padding_idx", [None, 0, 4])
def test_embedding_forward_and_backward(padding_idx):
    ids = torch.tensor([[1, 1, 0], [4, 1, 2]])
    weight, upstream = seeded(5, 3), seeded(2, 3, 3)
    outputs, grads = [], []
    for device in ("cpu", "vk:0"):
        w = weight.to(device).detach().requires_grad_(True)
        y = F.embedding(ids.to(device), w, padding_idx=padding_idx)
        y.backward(upstream.to(device))
        outputs.append(read(y))
        grads.append(read(w.grad))
    assert torch.equal(outputs[1], outputs[0])
    torch.testing.assert_close(grads[1], grads[0], atol=1e-6, rtol=1e-6)


def test_scale_grad_by_freq_rejected():
    w = seeded(5, 3).to("vk:0").requires_grad_(True)
    ids = torch.tensor([1, 1]).to("vk:0")
    with pytest.raises(RuntimeError, match="scale_grad_by_freq"):
        F.embedding(ids, w, scale_grad_by_freq=True).sum().backward()


# --- exact gelu --------------------------------------------------------------

GELU_POINTS = [-12.0, -5.0, -2.5, -1.0, -0.3, -1e-4, 0.0, 1e-4, 0.3, 1.0, 2.5, 5.0, 12.0]


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu(approximate):
    x = torch.cat([torch.tensor(GELU_POINTS), torch.linspace(-6, 6, 997)])
    outputs, grads = [], []
    for device in ("cpu", "vk:0"):
        t = x.to(device).detach().requires_grad_(True)
        y = F.gelu(t, approximate=approximate)
        y.backward(torch.full_like(x, 1.5).to(device))
        outputs.append(read(y))
        grads.append(read(t.grad))
    torch.testing.assert_close(outputs[1], outputs[0], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(grads[1], grads[0], atol=2e-6, rtol=2e-6)


def test_exact_gelu_non_finite_and_out():
    x = torch.tensor([float("inf"), float("-inf"), float("nan")])
    torch.testing.assert_close(read(F.gelu(x.to("vk:0"))), F.gelu(x), equal_nan=True)
    out = torch.empty(3, device="vk:0")
    torch.ops.aten.gelu.out(seeded(3).to("vk:0"), approximate="none", out=out)
    torch.testing.assert_close(read(out), F.gelu(seeded(3)), atol=2e-6, rtol=2e-6)


# --- masks -------------------------------------------------------------------

@pytest.mark.parametrize("diagonal", [-7, -1, 0, 1, 7])
@pytest.mark.parametrize("name", ["tril", "triu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_triangle(name, diagonal, dtype):
    cpu = (torch.arange(40).reshape(2, 4, 5) % 3).to(dtype)
    got = getattr(cpu.to("vk:0"), name)(diagonal)
    assert torch.equal(read(got), getattr(cpu, name)(diagonal))


def test_causal_mask_construction():
    ref = torch.nn.Transformer.generate_square_subsequent_mask(5)
    got = torch.nn.Transformer.generate_square_subsequent_mask(5, device="vk:0")
    assert torch.equal(read(got), ref)


def test_logical_not_and_bool_fill():
    cpu = torch.arange(12).reshape(3, 4) % 3 == 0
    assert torch.equal(read(cpu.to("vk:0").logical_not()), cpu.logical_not())
    for value in (True, False):
        got = torch.empty(3, 4, dtype=torch.bool, device="vk:0").fill_(value)
        assert torch.equal(read(got), torch.full((3, 4), value))


def test_masked_fill_scalar_forward_and_backward():
    x = seeded(3, 4)
    mask = torch.tensor([[True, False, False, True]])
    outputs, grads = [], []
    for device in ("cpu", "vk:0"):
        t = x.to(device).detach().requires_grad_(True)
        y = t.masked_fill(mask.to(device), float("-inf"))
        y.backward(torch.ones_like(x).to(device))
        outputs.append(read(y))
        grads.append(read(t.grad))
    assert torch.equal(outputs[1], outputs[0])
    assert torch.equal(grads[1], grads[0])


# --- long arange -------------------------------------------------------------

@pytest.mark.parametrize("args", [(8,), (2, 9), (1, 10, 3), (5, -1, -2), (0,)])
def test_long_arange(args):
    got = torch.arange(*args, device="vk:0")
    assert got.dtype == torch.int64
    assert torch.equal(read(got), torch.arange(*args))


def test_arange_positions_index_an_embedding():
    weight = seeded(8, 3)
    got = F.embedding(torch.arange(8, device="vk:0"), weight.to("vk:0"))
    assert torch.equal(read(got), weight)


def test_other_long_allocation_stays_rejected():
    with pytest.raises(RuntimeError, match="int64"):
        torch.empty(2, dtype=torch.int64, device="vk:0")
    with pytest.raises(RuntimeError):
        torch.arange(2 ** 31, 2 ** 31 + 2, device="vk:0")


@pytest.mark.parametrize("args", [(4.0,), (0.0, 1.0, 0.25), (3.0, -3.0, -1.5)])
def test_float_arange(args):
    got = torch.arange(*args, device="vk:0")
    torch.testing.assert_close(read(got), torch.arange(*args), atol=1e-6, rtol=0)


def test_logical_not_of_float():
    cpu = torch.tensor([[0.0, -0.0, 1.5, float("-inf"), float("nan")]])
    assert torch.equal(read(cpu.to("vk:0").logical_not()), cpu.logical_not())


# --- review findings ---------------------------------------------------------

def tokens():
    return torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])


def test_sliced_token_ids_must_be_sliced_on_cpu():
    """int64 is not a general Vulkan dtype: a sliced 2-D id tensor cannot be copied
    on the device, so it fails loudly. Slicing before the transfer works."""
    weight = seeded(5, 3)
    with pytest.raises(RuntimeError, match="int64 is limited"):
        F.embedding(tokens().to("vk:0")[:, :-1], weight.to("vk:0"))
    got = F.embedding(tokens()[:, :-1].contiguous().to("vk:0"), weight.to("vk:0"))
    assert torch.equal(read(got), F.embedding(tokens()[:, :-1], weight))


@pytest.mark.parametrize("cpu", [
    torch.ones(3, 4, dtype=torch.bool), torch.arange(12).reshape(3, 4) != 7,
    torch.zeros(0, dtype=torch.bool)])
def test_all(cpu):
    got = cpu.to("vk:0").all()
    assert torch.equal(read(got), cpu.all())


def test_scalar_index_select_length_is_checked():
    scalar = torch.tensor(1.0).to("vk:0")
    assert read(scalar.index_select(0, torch.tensor([0]).to("vk:0"))).item() == 1.0
    with pytest.raises((IndexError, RuntimeError), match="only 1 value"):
        scalar.index_select(0, torch.tensor([0, 0, 0]).to("vk:0"))


def test_embedding_backward_shape_is_checked():
    with pytest.raises(RuntimeError, match="shape"):
        torch.ops.aten.embedding_dense_backward(
            torch.ones(1, 4, device="vk:0"), torch.tensor([0, 1, 2]).to("vk:0"), 5, -1, False)
