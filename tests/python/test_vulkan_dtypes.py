import re

import pytest
import torch

import pytorch_vulkan


@pytest.fixture
def vulkan_backend():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk"


def _assert_rejected(operation, message):
    with pytest.raises(RuntimeError, match=message):
        operation()


def _assert_no_vulkan_work():
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)


def _exact_error(message):
    return re.escape(message)


@pytest.mark.parametrize(
    "source",
    [
        torch.tensor([True, False, True], dtype=torch.bool),
        torch.tensor(True, dtype=torch.bool),
        torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        torch.empty((0, 3), dtype=torch.bool),
    ],
)
def test_bool_cpu_vulkan_cpu_round_trip_preserves_metadata(vulkan_backend, source):
    device_tensor = source.to(vulkan_backend)
    result = device_tensor.to("cpu")

    assert device_tensor.dtype is torch.bool
    assert device_tensor.shape == source.shape
    assert device_tensor.stride() == source.stride()
    assert device_tensor.is_contiguous()
    assert result.dtype is torch.bool
    assert result.shape == source.shape
    assert torch.equal(result, source)


def test_bool_copy_is_in_place_and_synchronous(vulkan_backend):
    source = torch.tensor([True, False, True], dtype=torch.bool)
    destination = torch.empty_like(source, device=vulkan_backend)
    metadata = (destination.dtype, destination.shape, destination.stride())

    assert destination.copy_(source) is destination
    assert (destination.dtype, destination.shape, destination.stride()) == metadata
    assert torch.equal(destination.cpu(), source)


def test_bool_non_contiguous_transfer_is_supported(vulkan_backend):
    source = torch.tensor([[True, False], [False, True]], dtype=torch.bool).t()
    assert not source.is_contiguous()
    result = source.to(vulkan_backend)
    assert torch.equal(result.cpu(), source)


def test_bool_non_blocking_transfer_matches_cpu(vulkan_backend):
    source = torch.tensor([True, False], dtype=torch.bool)
    moved = source.to(vulkan_backend, non_blocking=True)
    assert torch.equal(moved.to("cpu", non_blocking=True), source)


def test_bool_vulkan_to_vulkan_transfer_is_supported(vulkan_backend):
    source = torch.tensor([True, False], dtype=torch.bool).to(vulkan_backend)
    destination = torch.empty_like(source)
    destination.copy_(source)
    assert torch.equal(destination.cpu(), source.cpu())


def test_bool_mismatched_dtype_transfer_converts(vulkan_backend):
    destination = torch.empty((2,), dtype=torch.bool, device=vulkan_backend)
    source = torch.ones((2,), dtype=torch.float32)
    destination.copy_(source)
    pytorch_vulkan._C.synchronize()
    assert torch.equal(destination.cpu(), torch.ones(2, dtype=torch.bool))


def test_bool_non_contiguous_destination_transfer_is_supported(vulkan_backend):
    source = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
    destination = torch.empty((2, 2), dtype=torch.bool, device=vulkan_backend).t()
    assert not destination.is_contiguous()
    destination.copy_(source)
    assert torch.equal(destination.cpu(), source)


def test_bool_invalid_device_index_is_rejected(vulkan_backend):
    _assert_rejected(
        lambda: torch.empty((2,), dtype=torch.bool, device="vk:1"),
        "only device index 0",
    )


@pytest.mark.parametrize("strides", [(2, 1), (1, 2)])
def test_float16_allocation_matches_cpu_metadata(vulkan_backend, strides):
    actual = torch.empty_strided((2, 2), strides, dtype=torch.float16, device=vulkan_backend)
    assert (actual.dtype, actual.shape, actual.stride()) == (torch.float16, (2, 2), strides)


@pytest.mark.parametrize("transpose", [False, True])
def test_float16_transfers_round_trip(vulkan_backend, transpose):
    source = torch.arange(6, dtype=torch.float16).reshape(2, 3)
    source = source.t() if transpose else source
    assert torch.equal(source.to(vulkan_backend).cpu(), source)


def test_float16_copies_convert_in_both_directions(vulkan_backend):
    wide = torch.tensor([0.1, -2.0, 1e5])
    device = torch.empty(3, device=vulkan_backend)
    device.copy_(wide.half())
    torch.testing.assert_close(device.cpu(), wide.half().float(), rtol=0, atol=0)
    narrow = torch.empty(3, dtype=torch.float16)
    narrow.copy_(wide.to(vulkan_backend))
    torch.testing.assert_close(narrow, wide.half(), rtol=0, atol=0)


def test_integer_copy_to_vulkan_float32_converts(vulkan_backend):
    destination = torch.empty((2,), dtype=torch.float32, device=vulkan_backend)
    destination.copy_(torch.tensor([3, -4], dtype=torch.int64))
    pytorch_vulkan._C.synchronize()
    assert torch.equal(destination.cpu(), torch.tensor([3.0, -4.0]))


def test_vulkan_float32_to_cpu_double_conversion_is_rejected_before_dispatch(
    vulkan_backend,
):
    source = torch.ones((2,), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.reset_execution_counters()

    _assert_rejected(
        lambda: source.to(device="cpu", dtype=torch.float64),
        "requested dtype does not match source dtype",
    )
    _assert_no_vulkan_work()


def test_cpu_float32_to_vulkan_bool_conversion_matches_cpu(vulkan_backend):
    source = torch.tensor([1.5, 0.0, -0.0, float("nan")])
    actual = source.to(device=vulkan_backend, dtype=torch.bool)
    pytorch_vulkan._C.synchronize()
    assert torch.equal(actual.cpu(), source.to(torch.bool))


@pytest.mark.parametrize(
    "operation, expected_dtype, expected_shape",
    [
        (
            lambda: torch.add(torch.tensor([1], dtype=torch.float16), 1.0),
            torch.float16,
            (1,),
        ),
        (
            lambda: torch.add(1.0, torch.tensor([1], dtype=torch.float16)),
            torch.float16,
            (1,),
        ),
        (
            lambda: torch.mul(torch.tensor([1], dtype=torch.float16), 2),
            torch.float16,
            (1,),
        ),
        (
            lambda: torch.sub(
                torch.tensor([1], dtype=torch.float16),
                torch.tensor([2], dtype=torch.float32),
            ),
            torch.float32,
            (1,),
        ),
        (
            lambda: torch.add(torch.tensor(1, dtype=torch.float16), 1.0),
            torch.float16,
            (),
        ),
    ],
)
def test_float16_cpu_promotion_observations(operation, expected_dtype, expected_shape):
    result = operation()
    assert result.dtype is expected_dtype
    assert result.shape == expected_shape


def test_float16_operator_and_scalar_form_match_cpu(vulkan_backend):
    source = torch.tensor([1.5, -2.25], dtype=torch.float16)
    device = source.to(vulkan_backend)
    for operation in (torch.neg, lambda value: value + 1.0):
        torch.testing.assert_close(operation(device).cpu(), operation(source), rtol=0, atol=0)
