"""Copies must cost a constant number of submissions, never one per element."""
import pytest
import pytorch_vulkan as torch


def _submissions():
    return torch._C.transfer_submission_count() + torch._C.compute_submitted_count()


@pytest.mark.parametrize("shape", [(4096,), (64, 48)])
def test_long_round_trip_submits_a_constant_number_of_times(shape):
    cpu = torch.arange(torch.Size(shape).numel()).reshape(shape) - 7
    before = _submissions()
    vk = cpu.to("vk:0")
    back = vk.cpu()
    torch._C.synchronize()
    assert _submissions() - before <= 2
    assert torch.equal(back, cpu)


def test_long_offset_slice_round_trip():
    cpu = torch.arange(100)[13:77]
    assert torch.equal(cpu.to("vk:0").cpu(), cpu)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_noncontiguous_contiguous_copy_submits_once(dtype):
    cpu = (torch.arange(64 * 48).reshape(64, 48) % 3).to(dtype)
    source = cpu.to("vk:0").t()
    torch._C.synchronize()
    before = _submissions()
    result = source.contiguous()
    torch._C.synchronize()
    assert _submissions() - before <= 1
    assert torch.equal(result.cpu(), cpu.t())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_copy_into_strided_view_keeps_neighbours(dtype):
    cpu = (torch.arange(48).reshape(6, 8) % 2).to(dtype)
    vk = cpu.to("vk:0")
    value = (torch.arange(12).reshape(3, 4) % 3).to(dtype)
    source = value.to("vk:0")
    cpu[1::2, 1::2].copy_(value)
    torch._C.synchronize()
    before = _submissions()
    vk[1::2, 1::2].copy_(source)
    torch._C.synchronize()
    assert _submissions() - before <= 1
    assert torch.equal(vk.cpu(), cpu)


def test_overlapping_copy_behaves_as_before():
    cpu = torch.arange(16.0).reshape(4, 4)
    vk = cpu.to("vk:0")
    with pytest.raises(RuntimeError, match="overlap"):
        vk.copy_(vk.t())
    torch._C.synchronize()
    assert torch.equal(vk.cpu(), cpu)
