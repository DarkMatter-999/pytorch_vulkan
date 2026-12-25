import pytest
import torch
import pytorch_vulkan
import math


@pytest.fixture(autouse=True)
def backend():
    if not pytorch_vulkan.is_available():
        pytest.skip('no suitable Vulkan device')


def read(x):
    pytorch_vulkan._C.synchronize()
    return x.cpu()


@pytest.mark.parametrize('case', ['scalar', 'empty', 'empty_offset', 'vector', 'nonfinite', 'transpose', 'step', 'offset_scalar', 'rank8', 'lanes'])
@pytest.mark.parametrize('operation', ['cumprod', 'flip'])
def test_scan_reference(case, operation):
    base = torch.tensor([[2., 0., -3., 4.], [1., -2., 3., 0.], [4., 2., -1., 3.]])
    if case == 'scalar': base = torch.tensor(-2.)
    if case == 'empty': base = torch.empty(2, 0, 3)
    if case == 'vector': base = torch.tensor([2., 0., 3., -2., 0.5])
    if case == 'nonfinite': base = torch.tensor([2., float('inf'), 0., float('nan'), -1.])
    if case == 'rank8': base = base.reshape(1, 1, 1, 1, 1, 1, 3, 4)
    if case == 'lanes': base = torch.linspace(0.995, 1.005, 257).reshape(257, 1)
    def view(x):
        if case == 'transpose': return x.t()
        if case == 'step': return x[1:, 1::2]
        if case == 'offset_scalar': return x[1, 1]
        if case == 'empty_offset': return x[1:1, 1::2]
        return x
    cpu, vk = view(base), view(base.to('vk:0'))
    for dim in range(-max(1, cpu.dim()), max(1, cpu.dim())):
        fn = (lambda x: x.cumprod(dim, dtype=torch.float32)) if operation == 'cumprod' else (lambda x: x.flip([dim]))
        out = fn(vk)
        assert not torch._C._is_alias_of(out, vk)
        assert out.shape == cpu.shape and out.dtype == torch.float32
        torch.testing.assert_close(read(out), fn(cpu), equal_nan=True)


@pytest.mark.parametrize('dims', [[], [0, 1], [-1, 0]])
def test_flip_axes(dims):
    cpu = torch.tensor([[2., 0., 3.], [-1., 4., 2.]])
    vk = cpu.to('vk:0')
    out = vk.flip(dims)
    assert not torch._C._is_alias_of(vk, out)
    torch.testing.assert_close(read(out), cpu.flip(dims))


@pytest.mark.parametrize('operation,arg', [('flip', [0, -2]), ('flip', [2]), ('cumprod', 2), ('cumprod', -3)])
def test_invalid_dims(operation, arg):
    cpu = torch.ones(2, 3)
    with pytest.raises((RuntimeError, IndexError)):
        getattr(cpu, operation)(arg)
    with pytest.raises((RuntimeError, IndexError)):
        getattr(cpu.to('vk:0'), operation)(arg)


def exclusive(x):
    one = x.new_ones((1,))
    left = torch.cat([one, x[:-1]]).cumprod(0)
    right = torch.cat([one, x[1:].flip([0])]).cumprod(0).flip([0])
    return left * right


@pytest.mark.parametrize('values', [[2., 3., -4.], [2., 0., 3.], [0., 0., 3.], [2.]])
def test_exclusive_products_and_seed_graph(values):
    cpu = torch.tensor(values, requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    expected = torch.autograd.grad(cpu.prod(), cpu, create_graph=True)[0]
    derivative = exclusive(vk)
    torch.testing.assert_close(read(derivative), expected)
    seed = torch.tensor(2.5).to('vk:0').requires_grad_()
    weighted = derivative * seed
    assert weighted.requires_grad
    g = torch.autograd.grad(weighted, seed, torch.ones_like(weighted), create_graph=True)[0]
    assert g.requires_grad
    torch.testing.assert_close(read(g), expected.sum())


def test_flip_generated_backward_seed_graph():
    x = torch.tensor([[2., 3.], [4., 5.]]).to('vk:0').requires_grad_()
    seed = torch.tensor([[1., 2.], [3., 4.]]).to('vk:0').requires_grad_()
    g = torch.autograd.grad(x.flip([0, 1]), x, seed, create_graph=True)[0]
    assert g.requires_grad
    torch.testing.assert_close(read(g), torch.tensor([[4., 3.], [2., 1.]]))


@pytest.mark.parametrize('graph', [False, True])
@pytest.mark.parametrize('shape', [(), (1,), (0,)])
def test_cumprod_trivial_generated_backward(shape, graph):
    cpu = torch.full(shape, 2., requires_grad=True)
    seed_cpu = torch.full(shape, 3., requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    seed = seed_cpu.detach().to('vk:0').requires_grad_()
    expected = torch.autograd.grad(cpu.cumprod(0), cpu, seed_cpu, create_graph=graph)[0]
    actual = torch.autograd.grad(vk.cumprod(0), vk, seed, create_graph=graph)[0]
    assert actual.requires_grad == expected.requires_grad
    torch.testing.assert_close(read(actual), expected)


@pytest.mark.parametrize('values', [[2., 3., 4.], [2., 0., 3.], [0., 0., 3.]])
@pytest.mark.parametrize('graph', [False, True])
def test_nontrivial_cumprod_backward_matches_cpu(values, graph):
    cpu = torch.tensor(values, requires_grad=True)
    seed_cpu = torch.tensor([2., 3., 4.], requires_grad=True)
    expected = torch.autograd.grad(cpu.cumprod(0), cpu, seed_cpu, create_graph=graph)[0]
    vk = cpu.detach().to('vk:0').requires_grad_()
    seed = seed_cpu.detach().to('vk:0').requires_grad_()
    if not graph and 0. in values:
        # Stock cumprod_backward locates the first zero with int64 indices,
        # which are not supported yet. A recorded contract, not a detached success.
        with pytest.raises(RuntimeError, match='dtype int64 is limited'):
            torch.autograd.grad(vk.cumprod(0), vk, seed, create_graph=graph)
        return
    actual = torch.autograd.grad(vk.cumprod(0), vk, seed, create_graph=graph)[0]
    assert actual.requires_grad == expected.requires_grad
    torch.testing.assert_close(read(actual), expected)


def test_exclusive_requested_input_graph_matches_cpu():
    cpu = torch.tensor([2., 0., 3.], requires_grad=True)
    expected = torch.autograd.grad(exclusive(cpu), cpu, torch.tensor([2., 3., 4.]), create_graph=True)[0]
    vk = cpu.detach().to('vk:0').requires_grad_()
    actual = torch.autograd.grad(exclusive(vk), vk, torch.tensor([2., 3., 4.]).to('vk:0'), create_graph=True)[0]
    assert actual.requires_grad == expected.requires_grad
    torch.testing.assert_close(read(actual), expected)


def test_flip_of_expanded_input():
    values = torch.arange(3, dtype=torch.float32).reshape(3, 1)
    actual = values.to('vk:0').expand(3, 4).flip((0, 1))
    torch.testing.assert_close(read(actual), values.expand(3, 4).flip((0, 1)))


# Broadcast-expanded flip is supported; only cumprod still rejects that layout.
@pytest.mark.parametrize('operation,case', [
    (operation, case) for operation in ('cumprod', 'flip')
    for case in ('bool', 'rank9', 'expanded', 'dtype')
    if (operation, case) != ('flip', 'expanded')
])
def test_scan_contract_rejections_before_work(operation, case):
    vk = torch.tensor([2., 3.]).to('vk:0')
    if case == 'bool': vk = torch.tensor([True, False]).to('vk:0')
    if case == 'rank9': vk = vk.reshape(1, 1, 1, 1, 1, 1, 1, 1, 2)
    if case == 'expanded': vk = vk[:1].expand(3)
    if case == 'dtype' and operation == 'flip':
        vk = vk.to(torch.float64)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='float32|rank|overlapping'):
        if operation == 'cumprod':
            vk.cumprod(0, dtype=torch.float64 if case == 'dtype' else None)
        else:
            vk.flip([0])
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('operation', ['cumprod', 'flip'])
def test_fresh_results_preserve_input_and_device_only(operation):
    cpu = torch.tensor([2., -0., -3., 4.])
    vk = cpu.to('vk:0')
    version = vk._version
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    result = vk.cumprod(0) if operation == 'cumprod' else vk.flip([])
    pytorch_vulkan._C.synchronize()
    counters = pytorch_vulkan._C.execution_counter_snapshot()
    assert counters == (1, 0, 0, 0)
    assert vk._version == version
    expected = cpu.cumprod(0) if operation == 'cumprod' else cpu
    actual = result.cpu()
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual.signbit(), expected.signbit())
    result.fill_(9.)
    torch.testing.assert_close(read(vk), cpu)


@pytest.mark.parametrize('values', [
    [1e20, 1e20, 1e-20, 1e-20],
    [1e-30, 1e-30, 1e30, 1e30],
    [-1e20, 1e20, -1e-20, 1e-20],
    [-1e-30, 1e-30, -1e30, 1e30],
    [1e30] * 10 + [1e-30] * 10,
    [1e-30] * 10 + [1e30] * 10,
    [1e30] * 11 + [1e-30] * 11,  # actual binary64 overflow stays infinite
    [1e-30] * 11 + [1e30] * 11,  # actual binary64 underflow stays zero
    [-1e30] * 11 + [0.],  # actual double infinity times zero is NaN
    [-1e-30] * 11 + [float('inf')],  # actual double zero times infinity is NaN
    [1e-30] * 10 + [1e-20, 1e20] + [1e30] * 10,  # binary64 subnormal state
    [1e20, 1e20, 0., 1e-20],
    [1e-30, 1e-30, float('inf'), 0.],
    [-0., -2., float('inf'), 3.],
    [float('inf'), -2., 0., 3.],
    [1e20, 1e20, float('nan'), 0.],
])
def test_cumprod_wider_state_range_recovery(values):
    cpu = torch.tensor(values, dtype=torch.float32)
    # The F32 outputs are rounded snapshots, NOT the running state. A double
    # running product remains finite/nonzero past F32 overflow/underflow.
    state = torch.tensor(1., dtype=torch.float64)
    snapshots = []
    for value in cpu:
        state = state * value.double()
        snapshots.append(state.float())
    expected = torch.stack(snapshots)
    torch.testing.assert_close(cpu.cumprod(0), expected, rtol=0, atol=0, equal_nan=True)
    actual = read(cpu.to('vk:0').cumprod(0))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    finite_or_inf = ~expected.isnan()
    assert torch.equal(actual.signbit()[finite_or_inf], expected.signbit()[finite_or_inf])


@pytest.mark.parametrize('multiplier', [0.5, 1.5, 2.5, -1.5, 3.0])
def test_cumprod_binary64_subnormal_rounding(multiplier):
    # Reach exactly the minimum binary64 subnormal, round its multiplication
    # at a nearest/even tie, then recover into observable F32 range. This also
    # exercises renormalization of a tiny double significand (left shift).
    values = [math.ldexp(1., -120)] * 8 + [math.ldexp(1., -114), multiplier]
    values += [math.ldexp(1., 120)] * 9
    cpu = torch.tensor(values, dtype=torch.float32)
    expected = cpu.cumprod(0)
    actual = read(cpu.to('vk:0').cumprod(0))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.signbit(), expected.signbit())
    rounded_units = round(multiplier)  # exact minimum-subnormal units, tie/even
    assert expected[-1].item() == rounded_units * 64.


@pytest.mark.parametrize('seed', [17, 51, 93, 127])
def test_cumprod_wider_rounding_varied_significands(seed):
    generator = torch.Generator().manual_seed(seed)
    # 128 elements; paired opposite exponents keep double state in range while
    # crossing F32 normal/subnormal/overflow boundaries with varying mantissas.
    exponents = torch.randint(-120, 121, (64,), generator=generator)
    paired = torch.stack([exponents, -exponents], dim=1).reshape(-1)
    mantissas = 0.5 + torch.rand(128, generator=generator) * 0.5
    signs = (torch.randint(0, 2, (128,), generator=generator) * 2 - 1).float()
    cpu = torch.ldexp(mantissas * signs, paired)
    for view in [lambda x: x, lambda x: x.reshape(16, 8).t()]:
        expected_input = view(cpu)
        actual_input = view(cpu.to('vk:0'))
        for dim in range(expected_input.dim()):
            expected = expected_input.cumprod(dim)
            actual = read(actual_input.cumprod(dim))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert torch.equal(actual.signbit(), expected.signbit())


@pytest.mark.parametrize('values', [
    [1., math.ldexp(1., -149), math.ldexp(1., 127), math.ldexp(1., 22)],
    [-math.ldexp(1., -149), 0.5, 3., 2., -1.],
    [math.ldexp(1., -126), 0.5, 0.5, math.ldexp(1., 127)],
    [float('inf'), -float('inf'), -0., float('nan')],
    [0., -2., -0., -3., 0.],
])
def test_cumprod_snapshot_subnormal_and_nonfinite_bits(values):
    cpu = torch.tensor(values, dtype=torch.float32)
    expected = cpu.cumprod(0)
    actual = read(cpu.to('vk:0').cumprod(0))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    mask = ~expected.isnan()
    assert torch.equal(actual.signbit()[mask], expected.signbit()[mask])
