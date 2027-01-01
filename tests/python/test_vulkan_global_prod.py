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


@pytest.mark.parametrize('values', [[2., 3., -4.], [0., 3., 2.], [0., 0., 3.], [], [2.], [float('inf'), 2.], [float('nan'), 3.]])
@pytest.mark.parametrize('seed', [2.5, float('inf'), float('nan')])
@pytest.mark.parametrize('method', [False, True])
def test_forward_first_reverse(values, seed, method):
    cpu = torch.tensor(values, requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    fn = (lambda x: x.prod()) if method else torch.prod
    expected, actual = fn(cpu), fn(vk)
    assert type(actual.grad_fn).__name__ == 'ProdBackward0'
    torch.testing.assert_close(read(actual), expected, equal_nan=True)
    cseed = torch.tensor(seed)
    cg = torch.autograd.grad(expected, cpu, cseed)[0]
    vg = torch.autograd.grad(actual, vk, cseed.to('vk:0'))[0]
    torch.testing.assert_close(read(vg), cg, equal_nan=True)


@pytest.mark.parametrize('case', ['scalar', 'offset_scalar', 'transpose', 'step', 'empty_offset'] + list(range(1, 9)))
def test_layouts(case):
    base = torch.tensor([[2., -1., 3.], [4., 0., -2.]])
    def view(x):
        if case == 'scalar': return x[0, 0].clone()
        if case == 'offset_scalar': return x[1, 2]
        if case == 'transpose': return x.t()
        if case == 'step': return x[:, 1::2]
        if case == 'empty_offset': return x[1:1, 1:]
        return x.reshape((1,) * (case - 1) + (6,))
    cpu = view(base).detach().requires_grad_()
    vk = view(base.to('vk:0')).detach().requires_grad_()
    out = vk.prod(dtype=torch.float32)
    assert out.shape == torch.Size([]) and not torch._C._is_alias_of(out, vk)
    torch.testing.assert_close(read(out), cpu.prod())
    actual = torch.autograd.grad(out, vk, torch.tensor(-3.).to('vk:0'))[0]
    expected = torch.autograd.grad(cpu.prod(), cpu, torch.tensor(-3.))[0]
    torch.testing.assert_close(read(actual), expected)


@pytest.mark.parametrize('values', [[1e20, 1e20, 1e-20, 1e-20], [1e-30, 1e-30, 1e30, 1e30], [-1e20, 1e20, 0., 1e-20], [1e30] * 11 + [1e-30] * 11])
def test_global_native_f32_range(values):
    cpu = torch.tensor(values)
    actual = read(cpu.to('vk:0').prod())
    torch.testing.assert_close(actual, cpu.prod(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('scalar', [0., -0., 2., float('inf'), float('nan'), 1e100])
@pytest.mark.parametrize('case', ['vector', 'offset', 'scalar', 'empty'])
def test_scalar_equality(scalar, case):
    cpu = torch.tensor([[0., -0., 2.], [float('inf'), float('nan'), -3.]])
    def view(x):
        return {'vector': lambda: x, 'offset': lambda: x[1:, ::2], 'scalar': lambda: x[1, 1], 'empty': lambda: x[1:1]}[case]()
    vk = view(cpu.to('vk:0'))
    expected = view(cpu) == scalar
    torch.testing.assert_close(read(vk == scalar), expected)
    out = torch.empty(expected.shape, dtype=torch.bool).to('vk:0')
    assert torch.ops.aten.eq.Scalar_out(vk, scalar, out=out) is out
    torch.testing.assert_close(read(out), expected)


@pytest.mark.parametrize('shape', [(), (0,), (3,), (2, 3)])
def test_tensor_division_broadcast(shape):
    lhs = torch.tensor(6., requires_grad=True)
    rhs = torch.full(shape, 2., requires_grad=True)
    vl = lhs.detach().to('vk:0').requires_grad_()
    vr = rhs.detach().to('vk:0').requires_grad_()
    expected, actual = lhs / rhs, vl / vr
    torch.testing.assert_close(read(actual), expected)
    cg = torch.autograd.grad(expected, (lhs, rhs), torch.full(shape, 3.), create_graph=True)
    vg = torch.autograd.grad(actual, (vl, vr), torch.full(shape, 3.).to('vk:0'), create_graph=True)
    for a, b in zip(vg, cg):
        assert a.requires_grad == b.requires_grad
        torch.testing.assert_close(read(a), b)


@pytest.mark.parametrize('values', [[2., 3., -4.], [0., 3., 2.], [0., 0., 3.], [], [2.]])
def test_requested_graph_and_differentiable_seed(values):
    cpu = torch.tensor(values, requires_grad=True)
    seed_cpu = torch.tensor(2.5, requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    seed = seed_cpu.detach().to('vk:0').requires_grad_()
    cg = torch.autograd.grad(cpu.prod(), cpu, seed_cpu, create_graph=True)[0]
    vg = torch.autograd.grad(vk.prod(), vk, seed, create_graph=True)[0]
    assert vg.requires_grad == cg.requires_grad
    torch.testing.assert_close(read(vg), cg)
    # Differentiating the seed edge does not traverse cumprod's input backward.
    cseed = torch.autograd.grad(cg, seed_cpu, torch.ones_like(cg), create_graph=True)[0]
    vseed = torch.autograd.grad(vg, seed, torch.ones_like(vg), create_graph=True)[0]
    assert vseed.requires_grad == cseed.requires_grad
    torch.testing.assert_close(read(vseed), cseed)


@pytest.mark.parametrize('values', [[2., 3., -4.], [0., 3., 2.], [0., 0., 3.], []])
def test_retained_and_accumulated(values):
    cpu = torch.tensor(values, requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    cy, vy = cpu.prod(), vk.prod()
    for weight in [2., -3.]:
        cy.backward(torch.tensor(weight), retain_graph=True)
        vy.backward(torch.tensor(weight).to('vk:0'), retain_graph=True)
        torch.testing.assert_close(read(vk.grad), cpu.grad)


@pytest.mark.parametrize('target', ['input', 'output'])
def test_saved_version(target):
    for device in ['cpu', 'vk:0']:
        x = torch.tensor([2., 3., 4.]).to(device).requires_grad_()
        y = x.prod()
        with torch.no_grad():
            (x if target == 'input' else y).fill_(5.)
        with pytest.raises(RuntimeError, match='modified by an inplace operation'):
            y.backward()


@pytest.mark.parametrize('case', ['dtype', 'bool', 'rank9', 'expanded'])
def test_rejections_before_work(case):
    x = torch.tensor([2., 3.]).to('vk:0')
    if case == 'bool': x = torch.tensor([True, False]).to('vk:0')
    if case == 'rank9': x = x.reshape((1,) * 8 + (2,))
    if case == 'expanded': x = x[:1].expand(3)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='float32|rank|overlapping'):
        x.prod(dtype=torch.float64 if case == 'dtype' else None)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('values', [[2., 3., 4.], []])
def test_second_reverse_nozero_and_empty(values):
    cpu = torch.tensor(values, requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    seed_cpu = torch.tensor(2.5, requires_grad=True)
    seed = seed_cpu.detach().to('vk:0').requires_grad_()
    cg = torch.autograd.grad(cpu.prod(), cpu, seed_cpu, create_graph=True)[0]
    vg = torch.autograd.grad(vk.prod(), vk, seed, create_graph=True)[0]
    cg2 = torch.autograd.grad(cg, cpu, torch.ones_like(cg), create_graph=True)[0]
    vg2 = torch.autograd.grad(vg, vk, torch.ones_like(vg), create_graph=True)[0]
    assert vg2.requires_grad == cg2.requires_grad
    torch.testing.assert_close(read(vg2), cg2)


@pytest.mark.parametrize('values', [[0., 3., 2.], [0., 0., 3.]])
def test_zero_second_reverse_reports_actual_scan_blocker(values):
    cpu = torch.tensor(values, requires_grad=True)
    cg = torch.autograd.grad(cpu.prod(), cpu, create_graph=True)[0]
    assert torch.autograd.grad(cg, cpu, torch.ones_like(cg), create_graph=True)[0].requires_grad
    vk = cpu.detach().to('vk:0').requires_grad_()
    vg = torch.autograd.grad(vk.prod(), vk, create_graph=True)[0]
    assert vg.requires_grad
    torch.testing.assert_close(read(vg), cg)
    with pytest.raises(NotImplementedError, match='aten::any.all_out'):
        torch.autograd.grad(vg, vk, torch.ones_like(vg), create_graph=True)


@pytest.mark.parametrize('length', [31, 32, 33, 63, 64, 65, 255, 256, 257])
@pytest.mark.parametrize('pattern', ['overflow', 'underflow', 'balanced'])
def test_native_global_vector_state(length, pattern):
    exponent = 80 if pattern == 'overflow' else -80
    if pattern == 'balanced':
        # Each vector accumulator sees large then small values; the native F32
        # per-lane state differs from both a sequential scan and a 256-lane tree.
        exponents = ([80] * 32 + [-80] * 32) * 5
    else:
        exponents = [exponent] * (length // 2) + [-exponent] * (length - length // 2)
    cpu = torch.ldexp(torch.ones(length), torch.tensor(exponents[:length]))
    expected = cpu.prod()
    actual = read(cpu.to('vk:0').prod())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('case', ['transpose', 'gapped', 'rows', 'offset'])
def test_native_global_layout_extremes(case):
    base = torch.ldexp(torch.ones(8, 8), torch.tensor(([80] * 32 + [-80] * 32)).reshape(8, 8))
    def view(x):
        if case == 'transpose': return x.t()
        if case == 'gapped': return x[:, ::2]
        if case == 'rows': return x[::2, :]
        return x[1:, 1:]
    cpu, vk = view(base), view(base.to('vk:0'))
    torch.testing.assert_close(read(vk.prod()), cpu.prod(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('values', [
    [math.ldexp(1., -126), 0.5, math.ldexp(1., 100)],
    [math.ldexp(1., -149), 1.5, math.ldexp(1., 127)],
    [-0., -2.], [-0., 2.], [float('inf'), 0.],
    [1e20] * 32 + [1e-20] * 32,
    [1e-30] * 32 + [1e30] * 32,
])
def test_pinned_cpu_product_algorithm(values):
    # ReduceOpsKernel.cpp:152-176 and cpu/Reduce.h:37-92. The pinned
    # reference installation selects AVX2: four vectors of eight F32 lanes,
    # F32 lane-state multiplication, pairwise vector combine, scalar fold/tail.
    cpu = torch.tensor(values)
    blocks = cpu.numel() // 32
    state = torch.tensor(1.)
    if blocks:
        lanes = cpu[:32].clone()
        for block in range(1, blocks):
            lanes = lanes * cpu[32 * block:32 * (block + 1)]
        combined = (lanes[:8] * lanes[8:16]) * (lanes[16:24] * lanes[24:32])
        partial = combined[0]
        for element in combined[1:]: partial = partial * element
        state = state * partial
    for element in cpu[32 * blocks:]: state = state * element
    torch.testing.assert_close(cpu.prod(), state, rtol=0, atol=0, equal_nan=True)
    actual = read(cpu.to('vk:0').prod())
    torch.testing.assert_close(actual, state, rtol=0, atol=0, equal_nan=True)
    if not state.isnan(): assert actual.signbit() == state.signbit()


def test_scalar_requested_seed_graph_and_implicit_seed():
    for shape in [(), (0,), (3,)]:
        cpu = torch.full(shape, 2., requires_grad=True)
        vk = cpu.detach().to('vk:0').requires_grad_()
        cg = torch.autograd.grad(cpu.prod(), cpu, create_graph=True)[0]
        vg = torch.autograd.grad(vk.prod(), vk, create_graph=True)[0]
        assert vg.requires_grad == cg.requires_grad
        torch.testing.assert_close(read(vg), cg)
    cpu = torch.tensor(3., requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    cseed = torch.tensor(2.5, requires_grad=True)
    vseed = cseed.detach().to('vk:0').requires_grad_()
    cg = torch.autograd.grad(cpu.prod(), cpu, cseed, create_graph=True)[0]
    vg = torch.autograd.grad(vk.prod(), vk, vseed, create_graph=True)[0]
    assert vg.requires_grad == cg.requires_grad
    torch.testing.assert_close(read(vg), cg)
    torch.testing.assert_close(read(torch.autograd.grad(vg, vseed)[0]), torch.autograd.grad(cg, cseed)[0])


@pytest.mark.parametrize('seed', [17, 51, 93, 127])
def test_global_product_varied_f32_state(seed):
    rng = torch.Generator().manual_seed(seed)
    # Tiny source-seeded F32 significands, signs, normal/subnormal excursions.
    exponent = torch.randint(-120, 121, (128,), generator=rng)
    mantissa = (0.5 + torch.rand(128, generator=rng) * 0.5)
    sign = (2 * torch.randint(0, 2, (128,), generator=rng) - 1).float()
    cpu = torch.ldexp(mantissa * sign, exponent)
    for length in [3, 17, 32, 33, 64, 127, 128]:
        expected = cpu[:length].prod()
        actual = read(cpu[:length].to('vk:0').prod())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        if not expected.isnan(): assert actual.signbit() == expected.signbit()


def test_scalar_equality_strided_output_and_validation():
    cpu = torch.tensor([[0., 2., -0.], [float('nan'), 0., 3.]])
    vk = cpu.to('vk:0')
    backing = torch.ones(4, 3, dtype=torch.bool).to('vk:0')
    out = backing[1:3].t()
    torch.ops.aten.eq.Scalar_out(vk.t(), 0., out=out)
    expected = torch.ones(4, 3, dtype=torch.bool)
    expected[1:3] = cpu == 0.
    torch.testing.assert_close(read(backing), expected)
    for invalid in [torch.empty(2, 3).to('vk:0'), torch.empty(3, dtype=torch.bool).to('vk:0')]:
        pytorch_vulkan._C.synchronize()
        pytorch_vulkan._C.reset_execution_counters()
        with pytest.raises(RuntimeError, match='bool|shape'):
            torch.ops.aten.eq.Scalar_out(vk, 0., out=invalid)
        assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


def test_global_fresh_copy_and_dispatch_ownership():
    table = torch._C._dispatch_dump('aten::prod')
    assert 'PrivateUse1: registered at ' in table
    assert 'Autograd[alias]' in table and 'AutogradPrivateUse1:' not in table
    base = torch.tensor([2., -3.]).to('vk:0')
    scalar = base[1]
    version = scalar._version
    result = scalar.prod()
    assert not torch._C._is_alias_of(result, scalar)
    result.fill_(7.)
    torch.testing.assert_close(read(base), torch.tensor([2., -3.]))
    assert scalar._version == version
