"""Ordinary product out/composite contracts, pinned to the CPU oracle."""
import contextlib
import pytest
import torch
import pytorch_vulkan


@pytest.fixture(autouse=True)
def backend():
    assert pytorch_vulkan.is_available()


def read(t):
    pytorch_vulkan._C.synchronize()
    return t.cpu()


def call(x, out, route, keep=False):
    if route == 'global':
        return torch.ops.aten.prod.out(x, out=out)
    return torch.prod(x, dim=-1, keepdim=keep, out=out)


@pytest.mark.parametrize('route', ['global', 'int'])
@pytest.mark.parametrize('keep', [False, True])
@pytest.mark.parametrize('layout', ['empty', 'wrong', 'dense', 'gap', 'offset_empty'])
def test_out_layout_resize_identity(route, keep, layout):
    cpu = torch.arange(1., 7.).reshape(2, 3)
    vk = cpu.to('vk:0')
    shape = () if route == 'global' else ((2, 1) if keep else (2,))
    def output(base):
        if layout == 'empty': return base[:0]
        if layout == 'offset_empty': return base[7:7]
        if layout == 'wrong': return base[1:4]
        if layout == 'gap': return base[2:2 + 2 * max(1, torch.Size(shape).numel()):2].reshape(shape)
        return base[1:1 + max(1, torch.Size(shape).numel())].reshape(shape)
    cb = torch.full((12,), -17.)
    vb = cb.to('vk:0')
    co, vo = output(cb), output(vb)
    expected = call(cpu, co, route, keep)
    actual = call(vk, vo, route, keep)
    assert actual is vo and expected is co
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    torch.testing.assert_close(read(actual), expected)
    torch.testing.assert_close(read(vb), cb)


@pytest.mark.parametrize('route', ['global', 'int'])
@pytest.mark.parametrize('input_grad,out_grad,no_grad', [(False, False, False), (True, False, False), (False, True, False), (True, True, False), (True, False, True), (False, True, True)])
def test_autograd_reference(route, input_grad, out_grad, no_grad):
    def run(device):
        x = torch.arange(1., 7.).reshape(2, 3).to(device).requires_grad_(input_grad)
        out = torch.empty(0, device=device, requires_grad=out_grad)
        if device != 'cpu':
            pytorch_vulkan._C.synchronize()
            pytorch_vulkan._C.reset_execution_counters()
        try:
            with torch.no_grad() if no_grad else contextlib.nullcontext():
                y = call(x, out, route)
        except RuntimeError as e:
            if device != 'cpu':
                assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
            return ('error', 'automatic differentiation' in str(e), out.shape)
        assert y is out
        result = ('ok', y.requires_grad, type(y.grad_fn).__name__, read(y) if device != 'cpu' else y.detach())
        if route == 'global' and input_grad and not no_grad:
            with pytest.raises(RuntimeError, match='derivative for aten::prod is not implemented'):
                y.backward()
        if out_grad and no_grad:
            seed = torch.full_like(y, 2.)
            y.backward(seed)
            torch.testing.assert_close(read(out.grad) if device != 'cpu' else out.grad, seed.cpu())
        return result
    expected, actual = run('cpu'), run('vk:0')
    assert actual[:3] == expected[:3]
    if actual[0] == 'ok': torch.testing.assert_close(actual[3], expected[3])


def test_stock_composite_ownership():
    for schema in ['aten::prod.out']:
        assert not torch._C._dispatch_has_kernel_for_dispatch_key(schema, 'PrivateUse1')


@pytest.mark.parametrize('route,case', [(r, c) for r in ['global', 'int']
    for c in ['scalar', 'empty_reduce', 'empty_output', 'transpose', 'input_offset', 'growth']
    ])
def test_edge_shapes_and_growth(route, case):
    cpu = torch.arange(1., 7.).reshape(2, 3)
    if case == 'scalar':
        cpu = torch.tensor(3.)
    elif case == 'empty_reduce': cpu = torch.empty(2, 0)
    elif case == 'empty_output': cpu = torch.empty(0, 3)
    elif case == 'transpose': cpu = cpu.t()
    vk = cpu.to('vk:0')
    if case == 'input_offset':
        cpu = cpu[1:]
        vk = vk[1:]
    cb = torch.full((1,), -11.)
    vb = cb.to('vk:0')
    co, vo = cb[1:], vb[1:]
    expected, actual = call(cpu, co, route), call(vk, vo, route)
    assert actual is vo
    assert actual.storage_offset() == expected.storage_offset() == 1
    torch.testing.assert_close(read(actual), expected)
    torch.testing.assert_close(read(vb), cb)


@pytest.mark.parametrize('case', ['exact', 'partial', 'internal'])
def test_integer_unqualified_aliases_reject_atomically(case):
    cpu = torch.arange(1., 7.).reshape(2, 3)
    vk = cpu.to('vk:0')
    def output(x):
        if case == 'exact': return x
        if case == 'partial': return x[:, 0]
        return x.reshape(-1)[:1].expand(2)
    co, vo = output(cpu), output(vk)
    # CPU accepts these but initializes aliased output before reading input:
    # results are NOT the mathematical products. Do not introduce device races
    # or silently claim a different result for this unqualified slice.
    torch.prod(cpu, -1, out=co)
    before = (vo.shape, vo.stride(), vo.storage_offset())
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='overlap'):
        torch.prod(vk, -1, out=vo)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert before == (vo.shape, vo.stride(), vo.storage_offset())
    torch.testing.assert_close(read(vk), torch.arange(1., 7.).reshape(2, 3))


@pytest.mark.parametrize('route', ['global', 'int'])
def test_disjoint_shared_storage(route):
    cb = torch.arange(1., 10.)
    vb = cb.to('vk:0')
    cx, vx = cb[:6].reshape(2, 3), vb[:6].reshape(2, 3)
    co, vo = cb[7:9], vb[7:9]
    expected, actual = call(cx, co, route), call(vx, vo, route)
    assert actual is vo
    torch.testing.assert_close(read(actual), expected)
    torch.testing.assert_close(read(vb), cb)


@pytest.mark.parametrize('route', ['int'])
@pytest.mark.parametrize('keep', [False, True])
@pytest.mark.parametrize('initial_size', [0, 1])
@pytest.mark.parametrize('offset', [0, 1])
def test_future_resized_overlap_rejects_atomically(route, keep, initial_size, offset):
    seed = torch.tensor([-17.] * offset + [99., 2., 3., 4., 5., 6., 7., 8., 88.])
    cb, vb = seed.clone(), seed.to('vk:0')
    cx = cb[offset + 1:offset + 7].reshape(2, 3)
    vx = vb[offset + 1:offset + 7].reshape(2, 3)
    co, vo = cb[offset:offset + initial_size], vb[offset:offset + initial_size]
    # CPU accepts a currently disjoint output but initializes its future dense
    # range first, corrupting input. Vulkan deliberately rejects this unsafe
    # alias slice, rather than silently returning mathematical [24, 210].
    expected = call(cx, co, route, keep)
    torch.testing.assert_close(expected.reshape(-1), torch.tensor([12., 210.]))
    torch.testing.assert_close(cx, torch.tensor([[210., 3., 4.], [5., 6., 7.]]))
    metadata = (vo.shape, vo.stride(), vo.storage_offset(), vo.untyped_storage().nbytes())
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='resized.*overlap'):
        call(vx, vo, route, keep)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert metadata == (vo.shape, vo.stride(), vo.storage_offset(), vo.untyped_storage().nbytes())
    torch.testing.assert_close(read(vb), seed)
    torch.testing.assert_close(read(vx), torch.tensor([[2., 3., 4.], [5., 6., 7.]]))


@pytest.mark.parametrize('route', ['int'])
@pytest.mark.parametrize('keep', [False, True])
@pytest.mark.parametrize('initial_size', [0, 1])
def test_future_resized_disjoint_shared_storage(route, keep, initial_size):
    # One-element shift makes the resized range adjacent to, not inside, input.
    cb = torch.tensor([99., 98., 2., 3., 4., 5., 6., 7., 88.])
    vb = cb.to('vk:0')
    cx, vx = cb[2:8].reshape(2, 3), vb[2:8].reshape(2, 3)
    co, vo = cb[:initial_size], vb[:initial_size]
    expected, actual = call(cx, co, route, keep), call(vx, vo, route, keep)
    assert actual is vo
    assert (actual.shape, actual.stride(), actual.storage_offset()) == (expected.shape, expected.stride(), expected.storage_offset())
    torch.testing.assert_close(read(actual), expected)
    torch.testing.assert_close(read(vb), cb)
    torch.testing.assert_close(read(vx), torch.tensor([[2., 3., 4.], [5., 6., 7.]]))


@pytest.mark.parametrize('shape', [(), (1,), (2, 3)])
def test_global_exact_alias_is_safe_composite(shape):
    cpu = torch.full(shape, 2.)
    vk = cpu.to('vk:0')
    expected, actual = call(cpu, cpu, 'global'), call(vk, vk, 'global')
    assert actual is vk
    torch.testing.assert_close(read(actual), expected)


@pytest.mark.parametrize('case', ['dtype', 'explicit_dtype', 'cpu_output', 'bad_dim', 'rank9', 'out_rank9', 'expanded_input'])
def test_integer_preflight_zero_work(case):
    cpu = torch.arange(1., 7.).reshape(2, 3)
    vk = cpu.to('vk:0')
    out = torch.tensor([-3., -4.]).to('vk:0')
    dim = -1
    if case == 'dtype': out = torch.tensor([True, False]).to('vk:0')
    if case == 'cpu_output': out = torch.tensor([-3., -4.])
    if case == 'bad_dim': dim = 2
    if case == 'rank9': vk = vk.reshape((1,) * 7 + (2, 3))
    if case == 'out_rank9': out = out.reshape((1,) * 8 + (2,))
    if case == 'expanded_input': vk = vk[:1].expand(2, 3)
    before = out.clone()
    metadata = (out.shape, out.stride(), out.storage_offset())
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises((RuntimeError, IndexError)):
        torch.prod(vk, dim, out=out, dtype=torch.float64 if case == 'explicit_dtype' else None)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert metadata == (out.shape, out.stride(), out.storage_offset())
    torch.testing.assert_close(read(out) if out.device.type != 'cpu' else out, read(before) if before.device.type != 'cpu' else before)
