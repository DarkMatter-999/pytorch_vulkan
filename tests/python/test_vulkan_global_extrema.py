"""Ordinary generated global extrema; never instrument with TorchDispatchMode."""
import math
import pytest
import torch
import pytorch_vulkan


def host(x):
    pytorch_vulkan._C.synchronize()
    return x.cpu()


def call(x, op, method=False):
    return getattr(x, op)() if method else getattr(torch, op)(x)


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('method', [False, True])
@pytest.mark.parametrize('case', ['ties', 'nan', 'all_nan', 'negative_inf', 'positive_inf', 'scalar', 'offset_scalar', 'rank3', 'rank8', 'transpose', 'step'])
@pytest.mark.parametrize('seed', [6., -2., float('inf'), float('nan')])
def test_global_extrema_values_generated_backward(op, method, case, seed):
    cpu = torch.tensor([[1., 3., 3.], [-2., -2., 0.]])
    if case == 'nan': cpu = torch.tensor([float('nan'), 2., float('nan')])
    if case == 'all_nan': cpu = torch.full((3,), float('nan'))
    if case == 'negative_inf': cpu = torch.full((2,), -float('inf'))
    if case == 'positive_inf': cpu = torch.full((2,), float('inf'))
    if case == 'scalar': cpu = torch.tensor(2.)
    if case == 'offset_scalar': cpu = torch.tensor([99., float('nan'), 77.])
    if case == 'rank3': cpu = cpu.reshape(1, 2, 3)
    if case == 'rank8': cpu = cpu.reshape(1, 1, 1, 1, 1, 1, 2, 3)
    vk = cpu.to('vk:0')
    if case == 'offset_scalar': cpu, vk = cpu[1], vk[1]
    if case == 'transpose': cpu, vk = cpu.t(), vk.t()
    if case == 'step': cpu, vk = cpu[:, 1:], vk[:, 1:]
    cpu, vk = cpu.detach().requires_grad_(), vk.detach().requires_grad_()
    expected, actual = call(cpu, op, method), call(vk, op, method)
    assert actual.shape == torch.Size([]) and actual.device.type == 'vk'
    assert type(actual.grad_fn).__name__ == op.capitalize() + 'Backward1'
    torch.testing.assert_close(host(actual), expected.detach(), equal_nan=True)
    s = torch.tensor(seed)
    eg = torch.autograd.grad(expected, cpu, s)[0]
    ag = torch.autograd.grad(actual, vk, s.to('vk:0'))[0]
    assert ag.device.type == 'vk'
    torch.testing.assert_close(host(ag), eg, equal_nan=True)


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('length', [1, 2, 255, 256, 257, 513])
@pytest.mark.parametrize('nan_index', [0, -1])
def test_global_extrema_lane_boundary_nan(op, length, nan_index):
    cpu = torch.arange(length, dtype=torch.float32)
    cpu[nan_index] = float('nan')
    cpu.requires_grad_()
    vk = cpu.detach().to('vk:0').requires_grad_()
    expected, actual = call(cpu, op), call(vk, op)
    torch.testing.assert_close(host(actual), expected.detach(), equal_nan=True)
    torch.testing.assert_close(host(torch.autograd.grad(actual, vk)[0]), torch.autograd.grad(expected, cpu)[0])


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('length', [1, 2, 255, 256, 257, 513])
def test_global_extrema_cross_lane_finite_ties(op, length):
    cpu = torch.zeros(length)
    cpu[0] = 7. if op == 'max' else -7.
    cpu[-1] = cpu[0]
    cpu.requires_grad_()
    vk = cpu.detach().to('vk:0').requires_grad_()
    expected, actual = call(cpu, op), call(vk, op)
    torch.testing.assert_close(host(actual), expected.detach())
    torch.testing.assert_close(host(torch.autograd.grad(actual, vk)[0]), torch.autograd.grad(expected, cpu)[0])


def zero_tree(values, op):
    """Approved fixed lane/local/tree order, not native CPU's vector order.

    Example: CPU max/min([+0, -0, +0]) returns +0 on the pinned build;
    this fixed tree returns -0. Both signs still count equally in backward.
    """
    identity = -math.inf if op == 'max' else math.inf
    def combine(a, b):
        if math.isnan(a): return a
        if math.isnan(b): return b
        return a if (a > b if op == 'max' else a < b) else b
    lanes = [identity] * 256
    for lane in range(256):
        for i in range(lane, len(values), 256): lanes[lane] = combine(lanes[lane], values[i])
    for stride in [128, 64, 32, 16, 8, 4, 2, 1]:
        for lane in range(stride): lanes[lane] = combine(lanes[lane], lanes[lane + stride])
    return torch.tensor(lanes[0])


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('length', [1, 2, 3, 255, 256, 257, 513])
@pytest.mark.parametrize('pattern', ['last_negative', 'all_negative', 'first_negative', 'middle_negative'])
def test_global_extrema_signed_zero_fixed_tree(op, length, pattern):
    cpu = torch.zeros(length)
    if pattern == 'all_negative': cpu.fill_(-0.)
    else:
        index = -1 if pattern == 'last_negative' else length // 2 if pattern == 'middle_negative' else 0
        cpu[index] = -0.
    vk = cpu.to('vk:0').requires_grad_()
    actual = call(vk, op)
    assert torch.signbit(host(actual)).item() == torch.signbit(zero_tree(cpu.tolist(), op)).item()
    torch.testing.assert_close(host(torch.autograd.grad(actual, vk, torch.tensor(6.).to('vk:0'))[0]), torch.full_like(cpu, 6. / length))


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('case', ['empty', 'rank9', 'expanded'])
def test_global_extrema_invalid_zero_work(op, case):
    cpu = torch.empty(0) if case == 'empty' else torch.tensor([1.])
    vk = cpu.to('vk:0')
    if case == 'rank9': vk = vk.reshape((1,) * 9)
    if case == 'expanded': vk = vk.expand(3)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError): call(vk, op)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('dtype', [torch.bool])
def test_global_extrema_unsupported_dtype_zero_work(op, dtype):
    x = torch.tensor([1, 0], dtype=dtype).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError): call(x, op)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('context', [torch.no_grad, torch.inference_mode])
def test_global_extrema_without_graph(op, context):
    x = torch.tensor([1., 3., 3.]).to('vk:0').requires_grad_()
    with context(): y = call(x, op)
    assert not y.requires_grad and y.grad_fn is None
    assert host(y).item() == (3. if op == 'max' else 1.)


@pytest.mark.parametrize('op', ['max', 'min'])
def test_global_extrema_scalar_independent_offset(op):
    x = torch.tensor([99., -0., 88.]).to('vk:0')[1]
    y = call(x, op)
    assert y.data_ptr() != x.data_ptr()
    x.fill_(7.)
    assert host(y).item() == 0. and torch.signbit(host(y)).item()


@pytest.mark.parametrize('op', ['max', 'min'])
def test_global_extrema_retained_accumulation(op):
    cpu = torch.tensor([1., 3., 3.], requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    cy, vy = call(cpu, op), call(vk, op)
    for seed in [2., -3.]:
        cy.backward(torch.tensor(seed), retain_graph=True)
        vy.backward(torch.tensor(seed).to('vk:0'), retain_graph=True)
        torch.testing.assert_close(host(vk.grad), cpu.grad)
    vk.grad = None
    vy.backward()
    cpu.grad = None
    cy.backward()
    torch.testing.assert_close(host(vk.grad), cpu.grad)


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('mutate', ['input', 'result'])
def test_global_extrema_saved_version(op, mutate):
    x = torch.tensor([1., 3., 3.]).to('vk:0').requires_grad_()
    y = call(x, op)
    with torch.no_grad(): (x if mutate == 'input' else y).fill_(4.)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'): y.backward()


@pytest.mark.parametrize('op', ['max', 'min'])
def test_global_extrema_differentiable_seed(op):
    cpu = torch.tensor([1., 3., 3.], requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    cs = torch.tensor(6., requires_grad=True)
    vs = cs.detach().to('vk:0').requires_grad_()
    cg = torch.autograd.grad(call(cpu, op), cpu, cs, create_graph=True)[0]
    vg = torch.autograd.grad(call(vk, op), vk, vs, create_graph=True)[0]
    assert vg.requires_grad and vg.grad_fn is not None
    torch.testing.assert_close(host(vg), cg.detach())
    weights = torch.tensor([2., 4., 6.])
    torch.testing.assert_close(host(torch.autograd.grad(vg, vs, weights.to('vk:0'))[0]), torch.autograd.grad(cg, cs, weights)[0])


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('view', ['transpose', 'offset_step', 'scalar'])
def test_global_extrema_base_view_graph(op, view):
    cpu = torch.tensor([[1., 3., 3.], [-2., -2., 0.]], requires_grad=True)
    vk = cpu.detach().to('vk:0').requires_grad_()
    def apply(x):
        if view == 'transpose': return x.t()
        if view == 'offset_step': return x[:, 1::2]
        return x[1, 1]
    cy, vy = call(apply(cpu), op), call(apply(vk), op)
    torch.testing.assert_close(host(torch.autograd.grad(vy, vk)[0]), torch.autograd.grad(cy, cpu)[0])


@pytest.mark.parametrize('op', ['amax', 'amin'])
@pytest.mark.parametrize('case', ['infinity', 'nan', 'zero'])
@pytest.mark.parametrize('multi_output', [False, True])
def test_shared_extrema_numerical_regression(op, case, multi_output):
    sign = -1 if op == 'amax' else 1
    cpu = torch.full((2, 3), sign * float('inf'))
    if case == 'nan': cpu = torch.tensor([[1., float('nan'), 2.], [3., 4., float('nan')]])
    if case == 'zero': cpu = torch.tensor([[0., -0., 0.], [-0., 0., -0.]])
    # Existing amax/amin autograd router is dimension-only even without grads.
    # Flatten the scalar-result fixture to exercise the shared tree, without
    # claiming a new multidimensional amax/amin API contract.
    if not multi_output: cpu = cpu.flatten()
    dims = (1,) if multi_output else (0,)
    actual = getattr(torch, op)(cpu.to('vk:0'), dims)
    torch.testing.assert_close(host(actual), getattr(torch, op)(cpu, dims), equal_nan=True)
    if case == 'zero':
        expected = torch.tensor([0., -0.]) if multi_output else zero_tree(cpu.flatten().tolist(), op[1:])
        assert torch.equal(torch.signbit(host(actual)), torch.signbit(expected))


@pytest.mark.parametrize('op', ['max', 'min'])
def test_global_extrema_recording_control_is_not_suppressed(op):
    x = torch.tensor([float('nan'), 1., float('nan')]).to('vk:0').requires_grad_()
    y = call(x, op)
    seed = torch.tensor(6.).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.begin_training_step()
    try:
        with pytest.raises(RuntimeError, match='Bool scalar control readback.*recording'):
            torch.autograd.grad(y, x, seed)
    finally:
        pytorch_vulkan._C.cancel_training_step()


def test_produced_bool_control_recording_rejects_directly():
    x = torch.tensor(float('nan')).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.begin_training_step()
    try:
        scalar = x.isnan()
        with pytest.raises(RuntimeError, match='Bool scalar control readback.*recording'):
            scalar.item()
    finally:
        pytorch_vulkan._C.cancel_training_step()


@pytest.mark.parametrize('op', ['max', 'min'])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_global_integer_extrema_match_cpu(op, dtype):
    cpu = torch.tensor([3, -7, 9, 0], dtype=dtype)
    expected = call(cpu, op)
    actual = call(cpu.to('vk:0'), op)
    pytorch_vulkan._C.synchronize()
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual.cpu(), expected)
