"""Tensor-to-tensor copies must not drain the GPU queue when barriers order them."""
import pytest
import torch

import pytorch_vulkan


@pytest.fixture(scope="module")
def vk():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk:0"


# `.contiguous()` and `reshape` of a transposed tensor are what attention does.
# (A plain `.clone()` keeps the source layout and takes the async copy route.)
@pytest.mark.parametrize(
    "shape,operation",
    [
        ((64, 8, 256), lambda t: t.transpose(0, 1).contiguous()),  # gather shader
        ((64, 8, 256), lambda t: t.transpose(0, 1).reshape(8, -1)),
        ((4, 6), lambda t: t.t().contiguous()),  # below the gather threshold
    ],
    ids=["contiguous", "reshape", "small"],
)
def test_copy_of_queued_work_does_not_wait_for_the_queue(vk, shape, operation):
    torch.manual_seed(3)
    cpu = torch.randn(*shape)
    resident = cpu.to(vk)
    pytorch_vulkan._C.synchronize()

    queued = resident * 2.0  # recorded, not yet complete
    before = pytorch_vulkan._C.transfer_wait_count()
    copied = operation(queued)
    assert pytorch_vulkan._C.transfer_wait_count() == before

    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(copied.cpu(), operation(cpu * 2.0), rtol=0, atol=0)


def test_copies_stay_correct_when_sources_are_freed_at_once(vk):
    # Without a drain the source is released while the copy is still pending, so
    # its memory must not be reused for later tensors before the copy has run.
    torch.manual_seed(5)
    cpu = torch.randn(64, 8, 256)
    resident = cpu.to(vk)
    copies = []
    for scale in range(24):
        source = resident * float(scale)
        copies.append(source.transpose(0, 1).contiguous())
        del source
        copies.append((resident + float(scale)).clone())
    pytorch_vulkan._C.synchronize()
    for scale in range(24):
        torch.testing.assert_close(
            copies[2 * scale].cpu(), (cpu * scale).transpose(0, 1), rtol=0, atol=0
        )
        torch.testing.assert_close(
            copies[2 * scale + 1].cpu(), cpu + scale, rtol=0, atol=0
        )
