import pytest
import torch

import pytorch_vulkan


@pytest.fixture(autouse=True)
def backend():
    if not pytorch_vulkan.is_available():
        pytest.skip('no suitable Vulkan device')


@pytest.mark.parametrize('dtype', [torch.bool, torch.float32])
@pytest.mark.parametrize('case', ['none', 'one', 'many', 'scalar0', 'scalar1',
                                 'empty', 'empty2', 'empty_offset', 'transpose', 'step', 'offset_scalar', 'rank8', 'lanes'])
def test_nonzero_exact(dtype, case):
    base = torch.tensor([[0., -2., 0., 3.], [4., 0., 5., 0.], [0., 6., 7., 0.]]).to(dtype)
    cpu_base = base
    vk_base = base.to('vk:0')
    def view(x):
        if case == 'none': return x[:1, :1]
        if case == 'one': return x[:1, 1:2]
        if case == 'many': return x
        if case == 'transpose': return x.t()
        if case == 'step': return x[1:, 1::2]
        if case == 'offset_scalar': return x[0, 1]
        if case == 'empty_offset': return x[1:1, 1::2]
        return x
    if case in ('scalar0', 'scalar1', 'empty', 'empty2', 'rank8', 'lanes'):
        cpu_base = {'scalar0': lambda: torch.tensor(0, dtype=dtype),
                    'scalar1': lambda: torch.tensor(1, dtype=dtype),
                    'empty': lambda: torch.empty(0, dtype=dtype),
                    'empty2': lambda: torch.empty(2, 0, 3, dtype=dtype),
                    'rank8': lambda: base.reshape(1, 1, 1, 1, 1, 1, 3, 4),
                    'lanes': lambda: (torch.arange(513) % 3 == 0).to(dtype)}[case]()
        vk_base = cpu_base.to('vk:0')
    cpu, vk = view(cpu_base), view(vk_base)
    version = vk_base._version
    for _ in range(2):
        result = torch.nonzero(vk)
        assert result.device == torch.device('vk:0')
        assert result.dtype == torch.long
        assert result.shape == torch.nonzero(cpu).shape
        assert result.size(0) == torch.nonzero(cpu).size(0)
        assert result.numel() == torch.nonzero(cpu).numel()
        pytorch_vulkan._C.synchronize()
        assert torch.equal(result.cpu(), torch.nonzero(cpu))
    assert vk_base._version == version
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(vk_base.cpu(), cpu_base)


def test_nonzero_nonfinite_and_signed_zero():
    cpu = torch.tensor([0., -0., float('nan'), float('inf'), -float('inf'), -1., 0.,
                        torch.finfo(torch.float32).tiny / 2, -torch.finfo(torch.float32).tiny / 2])
    out = torch.nonzero(cpu.to('vk:0'))
    pytorch_vulkan._C.synchronize()
    assert torch.equal(out.cpu(), torch.nonzero(cpu))


def test_nonzero_produced_indices_are_not_labels():
    indices = torch.nonzero(torch.tensor([False, True]).to('vk:0')).view(-1)
    logits = torch.tensor([[1., 2.]]).to('vk:0')
    with pytest.raises(RuntimeError, match='validated|provenance|label'):
        torch.nn.functional.nll_loss(logits, indices)
    # Ordinary CPU Long upload is the existing separately validated label route.
    pytorch_vulkan._C.synchronize()
    validated = indices.cpu().to('vk:0')
    result = torch.nn.functional.nll_loss(logits, validated)
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(result.cpu(), torch.tensor(-2.))


def test_nonzero_produced_mask_and_changed_input():
    cpu = torch.tensor([[float('nan'), 0.], [0., float('nan')]])
    vk = cpu.to('vk:0')
    first = torch.nonzero(torch.isnan(vk))
    # Change payload after the first dynamically sized result was produced.
    replacement = torch.tensor([[0., float('nan')], [0., 0.]])
    vk.copy_(replacement.to('vk:0'))
    second = torch.nonzero(torch.isnan(vk))
    pytorch_vulkan._C.synchronize()
    assert torch.equal(first.cpu(), torch.nonzero(torch.isnan(cpu)))
    assert torch.equal(second.cpu(), torch.nonzero(torch.isnan(replacement)))


def test_nonzero_nondifferentiable_output():
    x = torch.tensor([0., 1.], requires_grad=True).to('vk:0')
    result = torch.nonzero(x)
    assert not result.requires_grad and result.grad_fn is None


def test_nonzero_metadata_bounds_reject_before_device_work():
    x = torch.tensor([0., 1.]).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    # The normal view API rejects an out-of-allocation reach before nonzero.
    with pytest.raises(RuntimeError, match='bounds|storage|allocation'):
        torch.nonzero(x.as_strided((2,), (2,), 1))
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


@pytest.mark.parametrize('case', ['rank', 'overlap', 'expanded', 'long', 'uploaded_long', 'double'])
def test_nonzero_rejections(case):
    x = torch.tensor([0., 1., 2., 0.]).to('vk:0')
    if case == 'rank': x = x[:1].reshape((1,) * 9)
    if case == 'overlap': x = x.as_strided((2, 2), (1, 1))
    if case == 'expanded': x = x[:1].expand(3)
    if case == 'long': x = torch.argmax(x).reshape(1)
    if case == 'uploaded_long': x = torch.tensor([1, 0], dtype=torch.long).to('vk:0')
    if case == 'double':
        if not pytorch_vulkan.formatter_double_supported():
            pytest.skip('formatter Double storage is unavailable')
        x = x.to(torch.double)
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match='rank|overlap|dtype|Bool|float32'):
        torch.nonzero(x)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


def test_nonzero_recording_rejects_before_metadata_read():
    x = torch.tensor([float('nan'), 0.]).to('vk:0')
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.begin_training_step()
    try:
        mask = torch.isnan(x)
        before = pytorch_vulkan._C.execution_counter_snapshot()
        with pytest.raises(RuntimeError, match='nonzero.*recording'):
            torch.nonzero(mask)
        assert pytorch_vulkan._C.execution_counter_snapshot() == before
    finally:
        pytorch_vulkan._C.cancel_training_step()
