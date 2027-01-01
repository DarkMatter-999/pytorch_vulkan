import pytest
import torch

import pytorch_vulkan


@pytest.fixture
def vulkan_backend():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return "vk"


@pytest.mark.parametrize("operation", [torch.sum, torch.mean])
@pytest.mark.parametrize(
    "dim,keepdim",
    [(0, True), ((1, 2), True), (0, False), ((0, 2), False), (None, False)],
)
def test_float32_reduction_matches_cpu_and_preserves_gradient(
    vulkan_backend, operation, dim, keepdim
):
    cpu_input = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_()
    vk_input = cpu_input.detach().clone().to(vulkan_backend).requires_grad_()
    kwargs = {"keepdim": keepdim} if dim is not None else {}
    if dim is not None:
        kwargs["dim"] = dim
    cpu_result = operation(cpu_input, **kwargs)
    vk_grad = torch.ones_like(cpu_result).to(vulkan_backend)
    before = pytorch_vulkan._C.live_resource_snapshot()
    service_before = pytorch_vulkan._C.shared_service_snapshot()
    pytorch_vulkan._C.reset_descriptor_resource_counters()
    pytorch_vulkan._C.reset_execution_counters()

    vk_result = operation(vk_input, **kwargs)
    assert vk_result.dtype is torch.float32
    assert vk_result.is_contiguous()

    cpu_result.backward(torch.ones_like(cpu_result))
    vk_result.backward(vk_grad)
    after = pytorch_vulkan._C.live_resource_snapshot()
    service_after = pytorch_vulkan._C.shared_service_snapshot()
    counters = pytorch_vulkan._C.execution_counter_snapshot()
    assert after[2] == before[2]
    assert after[3] == before[3]
    for key in ("pipeline_entries", "pipeline_hits", "pipeline_misses",
                "shader_modules", "shader_hits", "shader_misses"):
        assert service_after[key] == service_before[key]
    assert service_before["pipeline_entries"] > 0
    assert service_before["shader_modules"] > 0
    descriptor_allocations = service_after["descriptor_allocations"] - service_before["descriptor_allocations"]
    descriptor_reuses = service_after["descriptor_reuses"] - service_before["descriptor_reuses"]
    assert descriptor_allocations + descriptor_reuses >= 1
    assert service_after["descriptor_pools"] <= service_after["descriptor_pool_limit"]
    torch.testing.assert_close(vk_result.cpu(), cpu_result, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(vk_input.grad.cpu(), cpu_input.grad, rtol=0, atol=0)
    assert counters[0] == (1 if operation is torch.sum else 2)
    assert counters[1] == (1 if operation is torch.sum else 0)
    assert counters[2] == 0
    assert counters[3] == 0
    pytorch_vulkan._C.synchronize()
    # Async batching can coalesce two dispatches into one queue submission.
    assert pytorch_vulkan._C.pending_compute_count() == 0
    # completed/submitted/waits count different things: submitted counts
    # vkQueueSubmit calls, completed counts fence completions observed from
    # either the blocking-wait or the poll path. Async can place several
    # fences in one submit, so completed may exceed submitted. Only the
    # dispatch count and pending==0 are mode-agnostic exact invariants.
    assert pytorch_vulkan._C.compute_completed_count() >= 1
    assert pytorch_vulkan._C.compute_submitted_count() >= 1


@pytest.mark.parametrize("operation", [torch.sum, torch.mean])
def test_reduction_out_matches_cpu(vulkan_backend, operation):
    cpu_input = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    vk_input = cpu_input.to(vulkan_backend)
    out = torch.empty((2, 1), dtype=torch.float32, device=vulkan_backend)
    result = operation(vk_input, dim=1, keepdim=True, out=out)
    expected = operation(cpu_input, dim=1, keepdim=True)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", [torch.sum, torch.mean])
def test_reduction_bool_contract_and_float16(vulkan_backend, operation):
    mask = torch.ones((2, 3), dtype=torch.bool)
    if operation is torch.sum:
        actual = operation(mask.to(vulkan_backend), dim=1)
        pytorch_vulkan._C.synchronize()
        torch.testing.assert_close(actual.cpu(), operation(mask, dim=1))
    else:
        with pytest.raises(RuntimeError, match="Vulkan|bool"):
            operation(mask.to(vulkan_backend), dim=1)
    half = torch.arange(6, dtype=torch.float16).reshape(2, 3)
    actual = operation(half.to(vulkan_backend), dim=1)
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(actual.cpu(), operation(half, dim=1))


@pytest.mark.parametrize(
    "view",
    [
        lambda x: x.t(),
        lambda x: x[:, 1:],
        lambda x: x.as_strided((2, 2), (3, 1), 1),
    ],
)
def test_reduction_matches_cpu_for_general_views(vulkan_backend, view):
    cpu_base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    cpu_input = view(cpu_base)
    vk_input = view(cpu_base.to(vulkan_backend))
    torch.testing.assert_close(
        torch.sum(vk_input, dim=-1).cpu(), torch.sum(cpu_input, dim=-1)
    )
    torch.testing.assert_close(
        torch.mean(vk_input, dim=0).cpu(), torch.mean(cpu_input, dim=0)
    )


def test_reduction_reads_overlapping_input(vulkan_backend):
    input = (
        torch.arange(6, dtype=torch.float32, device="cpu")
        .reshape(2, 3)
        .to(vulkan_backend)
    )
    overlapping = input.as_strided((2, 2), (1, 1))
    actual = torch.sum(overlapping, dim=1)
    pytorch_vulkan._C.synchronize()
    expected = torch.arange(6.0).reshape(2, 3).as_strided((2, 2), (1, 1)).sum(1)
    torch.testing.assert_close(actual.cpu(), expected)


def test_reduction_rejects_rank_nine(vulkan_backend):
    input = torch.empty((1,) * 9, dtype=torch.float32, device=vulkan_backend)
    with pytest.raises(RuntimeError, match="rank|ranks"):
        torch.sum(input, dim=0)


@pytest.mark.parametrize("operation", [torch.sum, torch.mean])
def test_reduction_matches_cpu_for_empty_reduced_dimension(vulkan_backend, operation):
    input = torch.empty((0, 3), dtype=torch.float32, device=vulkan_backend)
    result = operation(input, dim=0)
    expected = operation(input.cpu(), dim=0)
    assert result.device == input.device
    assert result.device.type == "vk"
    torch.testing.assert_close(result.cpu(), expected, equal_nan=True)


@pytest.mark.parametrize("operation", [torch.amax, torch.amin, torch.prod])
def test_extended_reduction_matches_cpu(vulkan_backend, operation):
    cpu_input = torch.tensor([[1.0, 3.0, 2.0], [4.0, 0.5, 6.0]], requires_grad=True)
    vk_input = cpu_input.detach().clone().to(vulkan_backend).requires_grad_()
    pytorch_vulkan._C.reset_execution_counters()
    cpu_result = operation(cpu_input, dim=1)
    vk_result = operation(vk_input, dim=1)
    torch.testing.assert_close(vk_result.cpu(), cpu_result)
    cpu_result.sum().backward()
    vk_result.sum().backward()
    torch.testing.assert_close(vk_input.grad.cpu(), cpu_input.grad)
    assert pytorch_vulkan._C.compute_dispatch_count() > 0
    assert pytorch_vulkan._C.fallback_count() == 0


@pytest.mark.parametrize("operation", [torch.amax, torch.amin, torch.prod])
def test_extended_reduction_rejects_invalid_and_unsupported_inputs(
    vulkan_backend, operation
):
    input = torch.ones((2, 3), dtype=torch.float32, device=vulkan_backend)
    with pytest.raises(
        (RuntimeError, IndexError), match="dimension|dim|out of range|Dimension"
    ):
        operation(input, dim=2)
    with pytest.raises(RuntimeError, match="bool|dtype|float32"):
        operation(
            torch.ones((2, 3), dtype=torch.bool, device="cpu").to(vulkan_backend), dim=1
        )
    with pytest.raises(RuntimeError, match="int64|dtype|float32"):
        operation(
            torch.ones((2, 3), dtype=torch.int64, device="cpu").to(vulkan_backend),
            dim=1,
        )


@pytest.mark.parametrize("operation", [torch.amax, torch.amin])
def test_extreme_reduction_rejects_empty_reduced_dimension(vulkan_backend, operation):
    with pytest.raises(RuntimeError, match="empty|zero"):
        operation(
            torch.empty((0, 3), dtype=torch.float32, device=vulkan_backend), dim=0
        )


def test_prod_empty_reduced_dimension_matches_cpu(vulkan_backend):
    input = torch.empty((0, 3), dtype=torch.float32, device=vulkan_backend)
    torch.testing.assert_close(
        torch.prod(input, dim=0).cpu(), torch.prod(input.cpu(), dim=0)
    )


@pytest.mark.parametrize("operation", [torch.amax, torch.amin])
def test_extended_reduction_out_requires_contiguous_expected_float32_output(
    vulkan_backend, operation
):
    input = torch.ones((2, 3, 4), dtype=torch.float32, device=vulkan_backend)
    out = torch.empty((3, 2), dtype=torch.float32, device=vulkan_backend).t()
    with pytest.raises(RuntimeError, match="contiguous|shape|metadata|out"):
        operation(input, dim=2, out=out)


def test_prod_out_preserves_transposed_output(vulkan_backend):
    cpu = torch.arange(1., 25.).reshape(2, 3, 4)
    expected = torch.empty((3, 2)).t()
    actual = torch.empty((3, 2), device=vulkan_backend).t()
    assert torch.prod(cpu, dim=2, out=expected) is expected
    assert torch.prod(cpu.to(vulkan_backend), dim=2, out=actual) is actual
    pytorch_vulkan._C.synchronize()
    assert actual.stride() == expected.stride()
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("logarithmic", [False, True])
def test_softmax_and_log_softmax_match_cpu(vulkan_backend, logarithmic):
    cpu_input = torch.tensor([[1.0, 2.0, -1.0], [0.5, 4.0, 3.0]], requires_grad=True)
    vk_input = cpu_input.detach().clone().to(vulkan_backend).requires_grad_()
    pytorch_vulkan._C.reset_execution_counters()
    operation = torch.log_softmax if logarithmic else torch.softmax
    cpu_result = operation(cpu_input, dim=1)
    vk_result = operation(vk_input, dim=1)
    torch.testing.assert_close(vk_result.cpu(), cpu_result, rtol=1e-5, atol=1e-6)
    cpu_result.sum().backward()
    vk_result.sum().backward()
    torch.testing.assert_close(
        vk_input.grad.cpu(), cpu_input.grad, rtol=1e-5, atol=1e-6
    )
    assert pytorch_vulkan._C.compute_dispatch_count() > 0
    assert pytorch_vulkan._C.fallback_count() == 0


@pytest.mark.parametrize("logarithmic", [False, True])
def test_softmax_wide_contiguous_rows_match_cpu_with_nonuniform_gradients(
    vulkan_backend, logarithmic
):
    cpu_input = torch.linspace(-12.0, 12.0, 4 * 512).reshape(4, 512)
    cpu_input[:, 0] += 20.0
    cpu_input[:, -1] -= 17.0
    cpu_input.requires_grad_()
    vk_input = cpu_input.detach().clone().to(vulkan_backend).requires_grad_()
    operation = torch.log_softmax if logarithmic else torch.softmax

    cpu_result = operation(cpu_input, dim=1)
    vk_result = operation(vk_input, dim=1)
    torch.testing.assert_close(vk_result.cpu(), cpu_result, rtol=1e-5, atol=5e-6)

    cpu_grad = torch.linspace(-1.0, 1.0, cpu_result.numel()).reshape_as(cpu_result)
    vk_grad = cpu_grad.to(vulkan_backend)
    cpu_result.backward(cpu_grad)
    vk_result.backward(vk_grad)
    torch.testing.assert_close(
        vk_input.grad.cpu(), cpu_input.grad, rtol=1e-5, atol=5e-6
    )
    assert pytorch_vulkan._C.fallback_count() == 0


@pytest.mark.parametrize("operation", [torch.softmax, torch.log_softmax])
def test_softmax_shared_reduction_reuse_matches_cpu_in_one_scope(
    vulkan_backend, operation
):
    generator = torch.Generator().manual_seed(1730)
    cpu_input = torch.full((512, 128), -10000.0)
    cpu_input[:, 0] = torch.randn(512, generator=generator) * 0.1 + 1.0
    cpu_input[:, 64] = torch.randn(512, generator=generator) * 0.1 + 2.0
    expected = operation(cpu_input, dim=-1)
    vk_input = cpu_input.to(vulkan_backend)
    pytorch_vulkan._C.synchronize()

    pytorch_vulkan._C.reset_execution_counters()
    outputs = []
    pytorch_vulkan._C.begin_training_step()
    try:
        for _ in range(8):
            outputs.append(operation(vk_input, dim=-1))
    except BaseException:
        pytorch_vulkan._C.cancel_training_step()
        raise
    pytorch_vulkan._C.end_training_step()
    pytorch_vulkan._C.synchronize()

    counters = pytorch_vulkan._C.execution_counter_snapshot()
    assert counters[0] == 8
    assert pytorch_vulkan._C.fallback_count() == 0
    assert pytorch_vulkan._C.explicit_transfer_count() == 0
    for output in outputs:
        torch.testing.assert_close(output.cpu(), expected, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("operation", [torch.softmax, torch.log_softmax])
def test_softmax_rejects_invalid_dim_and_unsupported_dtype(vulkan_backend, operation):
    input = torch.ones((2, 3), dtype=torch.float32, device=vulkan_backend)
    with pytest.raises(
        (RuntimeError, IndexError), match="dimension|dim|out of range|Dimension"
    ):
        operation(input, dim=2)
    with pytest.raises(RuntimeError, match="bool|dtype|float32"):
        operation(
            torch.ones((2, 3), dtype=torch.bool, device="cpu").to(vulkan_backend), dim=1
        )


def test_softmax_rejects_empty_reduced_dimension(vulkan_backend):
    input = torch.empty((2, 0), dtype=torch.float32, device=vulkan_backend)
    for operation in (torch.softmax, torch.log_softmax):
        with pytest.raises(RuntimeError, match="empty|zero"):
            operation(input, dim=1)


def test_reduction_rejections_do_not_dispatch_or_fallback(vulkan_backend):
    input = torch.ones((2, 3), dtype=torch.float32, device=vulkan_backend)
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(
        (RuntimeError, IndexError), match="dimension|dim|out of range|Dimension"
    ):
        torch.amax(input, dim=2)
    assert pytorch_vulkan._C.compute_dispatch_count() == 0
    assert pytorch_vulkan._C.fallback_count() == 0
