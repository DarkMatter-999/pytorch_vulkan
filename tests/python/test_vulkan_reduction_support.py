"""Direct reusable leaves for the stock non-CUDA extrema backward route."""
import pytest
import torch
import pytorch_vulkan


def host(tensor):
    pytorch_vulkan._C.synchronize()
    return tensor.cpu()


@pytest.mark.parametrize('case', ['true', 'false', 'empty', 'all_true', 'all_false', 'transpose', 'offset'])
def test_bool_global_sum_returns_real_long_count(case):
    cpu = torch.tensor([[True, False, True], [False, True, False]])
    if case == 'true': cpu = torch.tensor(True)
    if case == 'false': cpu = torch.tensor(False)
    if case == 'empty': cpu = torch.empty(0, dtype=torch.bool)
    if case == 'all_true': cpu = torch.ones(2, 3, dtype=torch.bool)
    if case == 'all_false': cpu = torch.zeros(2, 3, dtype=torch.bool)
    vk = cpu.to('vk:0')
    if case == 'transpose': cpu, vk = cpu.t(), vk.t()
    if case == 'offset': cpu, vk = cpu[:, 1:], vk[:, 1:]
    count = vk.sum()
    assert count.dtype == torch.int64 and count.shape == torch.Size([])
    torch.testing.assert_close(host(count), cpu.sum())


@pytest.mark.parametrize('mask', [[True, False, True], [False, False, False]])
def test_float_division_by_produced_long_count(mask):
    cpu_mask = torch.tensor(mask)
    seed = torch.tensor([0., 6., -6.])
    count = cpu_mask.to('vk:0').sum()
    result = seed.to('vk:0') / count
    assert result.dtype == torch.float32
    torch.testing.assert_close(host(result), seed / cpu_mask.sum(), equal_nan=True)


@pytest.mark.parametrize('divisor', [0, 3, -3, 2**32 + 257, -(2**63), 2**63 - 1, 2**24 + 1, 2**55 + 2**31 + 1, -(2**55 + 2**31 + 1)])
def test_float_division_by_uploaded_long_scalar(divisor):
    seed = torch.tensor([[0., 6., -6.], [3., -9., 1.]])
    rhs = torch.tensor(divisor, dtype=torch.int64)
    result = seed.to('vk:0').t() / rhs.to('vk:0')
    assert result.dtype == torch.float32
    torch.testing.assert_close(host(result), seed.t() / rhs, equal_nan=True)
    if divisor:
        # Isolate conversion: compare against the existing device F32 division
        # with the CPU-rounded divisor, including ties. GPU reciprocal division
        # itself can be one ULP below one (e.g. 3/3 on Renoir).
        numerator = rhs.to(torch.float32)
        actual = numerator.to('vk:0') / rhs.to('vk:0')
        rounded_reference = numerator.to('vk:0') / numerator.item()
        torch.testing.assert_close(host(actual), host(rounded_reference), rtol=0, atol=0)


@pytest.mark.parametrize('divisor', [0, 3, -3, 2**24 + 1])
def test_float_division_preserves_cpu_long_scalar_adaptation(divisor):
    seed = torch.tensor([0., -0., 6., -9.])
    rhs = torch.tensor(divisor, dtype=torch.long)
    actual = seed.to('vk:0') / rhs
    assert actual.dtype == torch.float32
    torch.testing.assert_close(host(actual), seed / rhs, equal_nan=True)


@pytest.mark.parametrize('divisor', [2**24 + 1, 2**32 + 257, 2**55 + 2**31 + 1, -(2**55 + 2**31 + 1), -(2**63), 2**63 - 1])
def test_long_division_conversion_independent_varied_numerators(divisor):
    # Numerators are independent of the divisor and its conversion. Exact device
    # parity isolates conversion from the existing F32 reciprocal approximation.
    seed = torch.tensor([1., -7.25, 12345.5, -0.03125, 2**24, -(2**40)])
    rhs = torch.tensor(divisor, dtype=torch.long)
    rounded = rhs.to(torch.float32)
    vk = seed.to('vk:0')
    actual = vk / rhs.to('vk:0')
    reference = vk / rounded.item()
    torch.testing.assert_close(host(actual), host(reference), rtol=0, atol=0)
    torch.testing.assert_close(host(actual), seed / rounded, rtol=1e-6, atol=0)


@pytest.mark.parametrize('bad', ['cpu_vector', 'bool', 'meta_device'])
def test_count_division_invalid_operands_zero_work(bad):
    lhs = torch.tensor([6.]).to('vk:0')
    rhs = torch.tensor([3], dtype=torch.int64).to('vk:0')
    if bad == 'cpu_vector': rhs = torch.tensor([3], dtype=torch.int64)
    if bad == 'meta_device': rhs = torch.empty((), dtype=torch.int64, device='meta')
    if bad == 'bool': rhs = torch.tensor(True).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError): lhs / rhs
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bool, torch.int32])
def test_bool_count_with_requested_dtype_matches_cpu(dtype):
    mask = torch.tensor([True, False, True])
    expected = mask.sum(dtype=dtype)
    actual = mask.to('vk:0').sum(dtype=dtype)
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(host(actual), expected)


def test_bool_count_explicit_long_works_as_label():
    mask = torch.tensor([True, False]).to('vk:0')
    count = mask.sum(dtype=torch.int64)
    torch.testing.assert_close(host(count), torch.tensor(1))
    logits = torch.tensor([[1., 2., 3.]]).to('vk:0')
    loss = torch.nn.functional.nll_loss(logits, count.reshape(1))
    torch.testing.assert_close(host(loss), torch.tensor(-2.))


@pytest.mark.parametrize('source', ['vector', 'argmax'])
def test_float_divided_by_integer_tensor_matches_cpu(source):
    def evaluate(device):
        lhs = torch.tensor([6.]).to(device)
        if source == 'vector':
            return lhs / torch.tensor([3]).to(device)
        return lhs / torch.tensor([1., 3., 2.]).to(device).argmax()

    torch.testing.assert_close(host(evaluate('vk:0')), evaluate('cpu'))


def test_eq_incompatible_broadcast_zero_work():
    lhs = torch.tensor([1., 2.]).to('vk:0')
    rhs = torch.tensor([1., 2., 3.]).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError): torch.eq(lhs, rhs)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('length', [255, 256, 257, 513])
def test_bool_count_across_lane_tree_boundaries(length):
    mask = torch.arange(length) % 3 != 0
    torch.testing.assert_close(host(mask.to('vk:0').sum()), mask.sum())


def test_bool_count_offset_scalar_rank8_and_division_offset_empty():
    cpu = torch.tensor([False, True, False])
    vk = cpu.to('vk:0')
    torch.testing.assert_close(host(vk[1].sum()), cpu[1].sum())
    shape = (1, 1, 1, 1, 1, 1, 1, 3)
    torch.testing.assert_close(host(vk.reshape(shape).sum()), cpu.reshape(shape).sum())
    rhs = torch.tensor([-99, 3, -77], dtype=torch.long).to('vk:0')[1]
    seed = torch.tensor([0., -0., 6., float('inf'), float('nan')])
    torch.testing.assert_close(host(seed.to('vk:0') / rhs), seed / 3, equal_nan=True)
    empty = torch.empty(0).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    result = empty / rhs
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    torch.testing.assert_close(host(result), torch.empty(0))


def test_bool_count_rejects_expanded_read_before_work():
    mask = torch.tensor(True).to('vk:0').expand(2, 3)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='overlapping'): mask.sum()
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize("case", ["scalar", "offset", "transpose", "rank8", "empty"])
def test_isnan_logical_layout(case):
    cpu = torch.tensor([[1., float('nan'), 3.], [float('inf'), 5., float('nan')]])
    vk = cpu.to('vk:0')
    if case == 'scalar':
        cpu, vk = cpu[0, 1], vk[0, 1]
    elif case == 'offset':
        cpu, vk = cpu[1:, 1:], vk[1:, 1:]
    elif case == 'transpose':
        cpu, vk = cpu.t(), vk.t()
    elif case == 'rank8':
        cpu, vk = cpu.reshape(1, 1, 1, 1, 1, 1, 2, 3), vk.reshape(1, 1, 1, 1, 1, 1, 2, 3)
    else:
        cpu, vk = cpu[:0], vk[:0]
    result = torch.isnan(vk)
    assert result.dtype == torch.bool
    torch.testing.assert_close(host(result), torch.isnan(cpu))
    if case == 'scalar':
        assert result.item() is True  # Produced Bool scalar control route.


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('rhs_shape', [(), (1,), (2, 1)])
def test_eq_broadcast_without_scalar_overread(reverse, rhs_shape):
    cpu = torch.tensor([[1., 2., 3., 2., 5., 2.], [2., 2., 7., 2., 9., 2.]])
    vk = cpu.to('vk:0')
    cpu, vk = cpu[:, 1::2].t(), vk[:, 1::2].t()
    rhs = torch.full(rhs_shape, 2.)
    # (2,1) broadcasts with transposed (3,2) only after transposition.
    if rhs_shape == (2, 1):
        cpu, vk = cpu.t(), vk.t()
    other = rhs.to('vk:0')
    expected = torch.eq(rhs, cpu) if reverse else torch.eq(cpu, rhs)
    result = torch.eq(other, vk) if reverse else torch.eq(vk, other)
    torch.testing.assert_close(host(result), expected)


@pytest.mark.parametrize('value', [float('inf'), float('nan'), -3.])
@pytest.mark.parametrize('scalar_mask', [False, True])
def test_masked_fill_strided_preserves_backing_and_version(value, scalar_mask):
    cpu = torch.zeros(2, 6)
    mask = torch.tensor(True) if scalar_mask else torch.tensor([[False, True, True], [True, False, False]])
    expected = cpu.clone()
    expected[:, ::2].masked_fill_(mask, torch.tensor(value))
    vk = cpu.to('vk:0')
    out = vk[:, ::2]
    version = out._version
    assert out.masked_fill_(mask.to('vk:0'), torch.tensor(value).to('vk:0')) is out
    assert out._version == version + 1
    torch.testing.assert_close(host(vk), expected, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize('shape', [(), (1, 1, 1, 1, 1, 1, 2, 2), (2, 0)])
def test_masked_fill_rank_and_empty(shape):
    cpu = torch.zeros(shape)
    vk = cpu.to('vk:0')
    mask = torch.tensor(False).to('vk:0')
    value = torch.tensor(float('inf')).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    vk.masked_fill_(mask, value)
    if cpu.numel() == 0:
        assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    torch.testing.assert_close(host(vk), cpu)


@pytest.mark.parametrize('bad', ['mask_dtype', 'mask_shape', 'mask_device', 'value_dtype', 'value_rank', 'value_device', 'internal_overlap', 'value_alias', 'mask_alias'])
def test_masked_fill_rejects_before_work_and_preserves_sentinel(bad):
    base = torch.arange(12.).reshape(2, 6).to('vk:0')
    out = base[:, ::2]
    mask = torch.tensor([[False, True, False], [True, False, True]]).to('vk:0')
    value = torch.tensor(9.).to('vk:0')
    if bad == 'mask_dtype': mask = torch.ones(2, 3).to('vk:0')
    if bad == 'mask_shape': mask = torch.ones(4, dtype=torch.bool).to('vk:0')
    if bad == 'mask_device': mask = torch.tensor(True)
    if bad == 'value_dtype': value = torch.tensor(True).to('vk:0')
    if bad == 'value_rank': value = torch.tensor([9.]).to('vk:0')
    if bad == 'value_device': value = torch.tensor(9.)
    if bad == 'internal_overlap': out = base[:1, :3].expand(2, 3)
    if bad == 'value_alias': value = base[0, 0]
    if bad == 'mask_alias': mask = base.view(torch.bool)[:, :3]
    before = host(base).clone()
    metadata = (out.shape, out.stride(), out.storage_offset())
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError): out.masked_fill_(mask, value)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert metadata == (out.shape, out.stride(), out.storage_offset())
    torch.testing.assert_close(host(base), before, rtol=0, atol=0)


def test_masked_fill_generated_differentiable_value_semantics():
    mask = torch.tensor([[False, True, True], [True, False, False]])
    seed = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    value = torch.tensor(7., requires_grad=True)
    expected = torch.zeros(2, 3).masked_fill_(mask, value)
    expected_grad = torch.autograd.grad(expected, value, seed, create_graph=True)[0]
    vk_value = value.detach().to('vk:0').requires_grad_()
    vk_seed = seed.detach().to('vk:0').requires_grad_()
    actual = torch.zeros(2, 3).to('vk:0').masked_fill_(mask.to('vk:0'), vk_value)
    assert type(actual.grad_fn).__name__ == type(expected.grad_fn).__name__
    grad = torch.autograd.grad(actual, vk_value, vk_seed, create_graph=True)[0]
    assert grad.requires_grad == expected_grad.requires_grad
    torch.testing.assert_close(host(grad), expected_grad)


def test_eq_rank8_empty_and_strided_out():
    cpu = torch.tensor([[2., 1., 2.], [3., 2., 4.]])
    lhs = cpu.to('vk:0')
    rhs_base = torch.tensor([-99., 2., -77.]).to('vk:0')
    rhs = rhs_base[1]
    backing = torch.ones(4, 2, dtype=torch.bool).to('vk:0')
    out = backing[1:].t()
    assert torch.eq(lhs, rhs, out=out) is out
    expected = torch.ones(4, 2, dtype=torch.bool)
    expected[1:] = (cpu == 2.).t()
    torch.testing.assert_close(host(backing), expected)
    shape = (1, 1, 1, 1, 1, 1, 2, 3)
    torch.testing.assert_close(host(torch.eq(lhs.reshape(shape), rhs)), (cpu == 2.).reshape(shape))
    empty = lhs[:0]
    pytorch_vulkan._C.reset_execution_counters()
    result = torch.eq(empty, rhs)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    torch.testing.assert_close(host(result), torch.eq(cpu[:0], torch.tensor(2.)))


def test_eq_invalid_out_preserves_sentinel_before_work():
    lhs = torch.tensor([[1., 2., 3.], [4., 5., 6.]]).to('vk:0')
    rhs = torch.tensor(2.).to('vk:0')
    backing = torch.ones(2, 6, dtype=torch.bool).to('vk:0')
    out = backing[:1, :3].expand(2, 3)
    before = host(backing).clone()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='internal overlap'):
        torch.eq(lhs, rhs, out=out)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    torch.testing.assert_close(host(backing), before)


def test_masked_fill_offset_noncontiguous_mask_and_value():
    cpu = torch.zeros(3, 4)
    mask_base = torch.tensor([[False, True, False], [True, False, True], [False, True, False], [True, True, False]])
    mask = mask_base.t()
    values = torch.tensor([-99., -0., -88.])
    vk = cpu.to('vk:0')
    vk_mask = mask_base.to('vk:0').t()
    vk_value = values.to('vk:0')[1]
    vk[1:, 1::2].masked_fill_(vk_mask[1:, 1::2], vk_value)
    cpu[1:, 1::2].masked_fill_(mask[1:, 1::2], values[1])
    actual = host(vk)
    torch.testing.assert_close(actual, cpu, rtol=0, atol=0)
    assert torch.equal(torch.signbit(actual), torch.signbit(cpu))
