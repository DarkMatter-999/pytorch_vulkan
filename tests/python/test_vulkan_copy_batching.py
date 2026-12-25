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
