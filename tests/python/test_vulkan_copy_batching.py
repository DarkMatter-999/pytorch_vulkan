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


# A region list costs one command per element, so large float copies gather on the
# device instead. Small ones keep the plain copy.
def _source_views():
    bits = torch.arange(128 * 96, dtype=torch.int32) * 2654435
    cpu = bits.view(torch.float32).reshape(128, 96).clone()
    cpu[0, :4] = torch.tensor([float("nan"), -0.0, 1e-45, float("-inf")])
    return {
        "transposed": (cpu, lambda t: t.t()),
        "expanded": (cpu[:, :1], lambda t: t.expand(128, 96)),
        "offset": (cpu, lambda t: t[3:120, 5:90]),
    }


@pytest.mark.parametrize("name", ["transposed", "expanded", "offset"])
def test_large_noncontiguous_copy_gathers_bit_exactly(name):
    cpu, view = _source_views()[name]
    source = view(cpu.to("vk:0"))
    torch._C.synchronize()
    before = torch._C.compute_dispatch_count(), torch._C.transfer_submission_count()
    result = source.contiguous()
    torch._C.synchronize()
    assert torch._C.compute_dispatch_count() - before[0] == 1
    assert torch._C.transfer_submission_count() == before[1]
    assert torch.equal(result.cpu().view(torch.int32),
                       view(cpu).contiguous().view(torch.int32))


def test_small_noncontiguous_copy_stays_a_copy():
    source = torch.randn(32, 32).to("vk:0").t()
    torch._C.synchronize()
    before = torch._C.compute_dispatch_count()
    source.contiguous()
    torch._C.synchronize()
    assert torch._C.compute_dispatch_count() == before


def test_large_noncontiguous_copy_into_offset_slice():
    """select_backward copies a transposed gradient into one slice of a zero tensor."""
    cpu = torch.randn(96, 128)
    source = cpu.to("vk:0").t()
    out = torch.zeros(3, 128, 96, device="vk:0")
    torch._C.synchronize()
    before = torch._C.compute_dispatch_count(), _submissions()
    out[1].copy_(source)
    torch._C.synchronize()
    assert torch._C.compute_dispatch_count() - before[0] == 1
    assert _submissions() - before[1] <= 2
    expected = torch.zeros(3, 128, 96)
    expected[1].copy_(cpu.t())
    assert torch.equal(out.cpu(), expected)
