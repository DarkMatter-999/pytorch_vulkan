import itertools

import pytest
import torch

import pytorch_vulkan


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("rank,reduction,weighted,case", list(itertools.product(
    [1, 2], [0, 1, 2], [False, True], ["normal", "ignored", "empty"]
)))
def test_forward_out_matches_cpu(device, rank, reduction, weighted, case):
    if device != "cpu" and not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device")
    if rank == 1 and case == "empty":
        pytest.skip("rank-one input has a scalar target")
    x = torch.log_softmax(torch.randn(2, 3, generator=torch.Generator().manual_seed(105)), 1)
    target = torch.tensor([2, 0], dtype=torch.int64)
    if rank == 1:
        x, target = x[0], target[0]
    elif case == "empty":
        x, target = x[:0], target[:0]
    if case == "ignored":
        target = torch.full_like(target, -100)
    weight = torch.tensor([0.5, 1.0, 2.0]) if weighted else None
    expected = torch.ops.aten.nll_loss_forward.default(x, target, weight, reduction, -100)
    output, total = torch.empty(0, device=device), torch.empty(0, device=device)
    result = torch.ops.aten.nll_loss_forward.output(
        x.to(device), target.to(device), None if weight is None else weight.to(device),
        reduction, -100, output=output, total_weight=total)
    assert result[0] is output and result[1] is total
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
    for actual, reference in zip(result, expected):
        torch.testing.assert_close(actual.cpu(), reference, equal_nan=True)


def _inputs(device):
    return (torch.tensor([[-1., -2., -3.], [-3., -2., -1.]]).to(device),
            torch.tensor([2, 0]).to(device))


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("layout", ["gapped", "offset", "resize_offset", "reshape"])
def test_forward_out_layout(device, layout):
    x, t = _inputs(device)
    base = torch.full((8,), 71.).to(device)
    output = {"gapped": base[1:5:2], "offset": base[2:4],
              "resize_offset": base[2:5], "reshape": base[2:3]}[layout]
    reduction = 1 if layout == "reshape" else 0
    old_stride, old_offset = output.stride(), output.storage_offset()
    total_base = torch.full((5,), 91.).to(device)
    total = total_base[2:3]
    expected = torch.ops.aten.nll_loss_forward.default(x.cpu(), t.cpu(), None, reduction, -100)
    result = torch.ops.aten.nll_loss_forward.output(
        x, t, None, reduction, -100, output=output, total_weight=total)
    assert result[0] is output and result[1] is total
    if layout in ("gapped", "offset"):
        assert output.stride() == old_stride and output.storage_offset() == old_offset
    if layout == "reshape":
        assert output.storage_offset() == old_offset
    if layout == "resize_offset" and device != "cpu":
        assert output.storage_offset() == 0
    assert total.storage_offset() == 2
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
    for actual, ref in zip(result, expected):
        torch.testing.assert_close(actual.cpu(), ref)
    if layout in ("gapped", "offset"):
        untouched = [0, 2, 4, 5, 6, 7] if layout == "gapped" else [0, 1, 4, 5, 6, 7]
        torch.testing.assert_close(base.cpu()[untouched], torch.full((6,), 71.))
    torch.testing.assert_close(total_base.cpu()[[0, 1, 3, 4]], torch.full((4,), 91.))


@pytest.mark.parametrize("bad", ["cpu", "dtype", "internal", "same", "partial", "input", "weight", "output_internal", "output_input_exact", "output_input_partial"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_forward_out_preflights_both_destinations(bad, reduction):
    x, t = _inputs("vk:0")
    output = torch.tensor([17., 19., 23.]).to("vk:0")
    total = torch.empty(0, device="vk:0")
    weight = None
    if bad == "cpu":
        total = torch.empty(0)
    elif bad == "dtype":
        total = torch.empty(0, dtype=torch.bool, device="vk:0")
    elif bad == "internal":
        total = torch.tensor([31.]).to("vk:0").expand(2)
    elif bad == "same":
        total = output
    elif bad == "partial":
        total = output[1:]
    elif bad == "input":
        total = x
    elif bad == "weight":
        weight = torch.tensor([1., 2., 3.]).to("vk:0")
        total = weight
    elif bad == "output_internal":
        output = output[:1].expand(3)
    elif bad == "output_input_exact":
        output = x.view_as(x)
    elif bad == "output_input_partial":
        output = x[0, :2]
    pytorch_vulkan._C.synchronize()
    before, shape, strides, offset = output.cpu().clone(), output.shape, output.stride(), output.storage_offset()
    total_before = total.cpu().clone()
    total_metadata = (total.shape, total.stride(), total.storage_offset())
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError):
        torch.ops.aten.nll_loss_forward.output(x, t, weight, reduction, -100,
                                             output=output, total_weight=total)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert (output.shape, output.stride(), output.storage_offset()) == (shape, strides, offset)
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(output.cpu(), before)
    assert (total.shape, total.stride(), total.storage_offset()) == total_metadata
    torch.testing.assert_close(total.cpu(), total_before)


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("grad_enabled", [True, False])
def test_forward_out_autograd(device, grad_enabled):
    x, t = _inputs(device)
    x.requires_grad_()
    output, total = torch.empty(0, device=device), torch.empty(0, device=device)
    with torch.set_grad_enabled(grad_enabled):
        if grad_enabled:
            if device != "cpu":
                pytorch_vulkan._C.reset_execution_counters()
            with pytest.raises(RuntimeError, match="autograd|automatic differentiation"):
                torch.ops.aten.nll_loss_forward.output(x, t, None, 1, -100, output=output, total_weight=total)
            if device != "cpu":
                assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
        else:
            torch.ops.aten.nll_loss_forward.output(x, t, None, 1, -100, output=output, total_weight=total)
            if device != "cpu":
                pytorch_vulkan._C.synchronize()
            torch.testing.assert_close(output.cpu(), torch.tensor(3.))


@pytest.mark.parametrize("weighted,ignored", list(itertools.product([False, True], repeat=2)))
def test_allocating_rank_one_none_total_weight(weighted, ignored):
    x = torch.tensor([-1., -2., -3.])
    t = torch.tensor(-100 if ignored else 2)
    w = torch.tensor([.5, 1., 2.]) if weighted else None
    expected = torch.ops.aten.nll_loss_forward.default(x, t, w, 0, -100)
    actual = torch.ops.aten.nll_loss_forward.default(x.to("vk:0"), t.to("vk:0"),
               None if w is None else w.to("vk:0"), 0, -100)
    pytorch_vulkan._C.synchronize()
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), e)


@pytest.mark.parametrize("alias", ["input", "input_exact_view", "input_partial_view", "same", "partial", "internal"])
def test_cpu_alias_witness(alias):
    # CPU accepts these aliases (including results overwritten by the second output).
    # Vulkan deliberately rejects them rather than claiming equivalent alias semantics.
    x, t = _inputs("cpu")
    output = torch.full((2,), 17.)
    total = torch.empty(0)
    if alias == "input":
        output = x
    elif alias == "input_exact_view":
        output = x.view_as(x)
    elif alias == "input_partial_view":
        output = x[0, :2]
    elif alias == "same":
        total = output
    elif alias == "partial":
        total = output[1:]
    else:
        output = output[:1].expand(2)
    if alias == "input":
        # Resizing the identical TensorImpl also changes self's rank on CPU.
        with pytest.raises(IndexError, match="dimensions"):
            torch.ops.aten.nll_loss_forward.output(x, t, None, 0, -100, output=output, total_weight=total)
    else:
        result = torch.ops.aten.nll_loss_forward.output(x, t, None, 0, -100, output=output, total_weight=total)
        assert result[0] is output and result[1] is total


def test_cpu_rejects_invalid_second_output_dtype():
    x, t = _inputs("cpu")
    with pytest.raises(RuntimeError):
        torch.ops.aten.nll_loss_forward.output(x, t, None, 1, -100,
            output=torch.empty(0), total_weight=torch.empty(0, dtype=torch.float64))


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("rank,reduction,weighted,case", list(itertools.product(
    [1, 2], [0, 1, 2], [False, True], ["normal", "ignored", "empty"]
)))
def test_backward_out_matches_cpu(device, rank, reduction, weighted, case):
    if rank == 1 and case == "empty":
        pytest.skip("rank-one input has a scalar target")
    x, target = _inputs("cpu")
    if rank == 1:
        x, target = x[0], target[0]
    elif case == "empty":
        x, target = x[:0], target[:0]
    if case == "ignored":
        target = torch.full_like(target, -100)
    weight = torch.tensor([.5, 1., 2.]) if weighted else None
    loss, total = torch.ops.aten.nll_loss_forward.default(x, target, weight, reduction, -100)
    grad = torch.full_like(loss, 1.75)
    expected = torch.ops.aten.nll_loss_backward.default(grad, x, target, weight, reduction, -100, total)
    output = torch.empty(0, device=device)
    args = (grad.to(device), x.to(device), target.to(device),
            None if weight is None else weight.to(device), reduction, -100, total.to(device))
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
        pytorch_vulkan._C.reset_execution_counters()
    result = torch.ops.aten.nll_loss_backward.grad_input(*args, grad_input=output)
    assert result is output and result.shape == x.shape
    if device != "cpu":
        if case == "empty":
            assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
        pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(result.cpu(), expected, equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_backward_out_empty_resizes_nonempty_without_work(device, reduction):
    x = torch.empty(0, 3)
    target = torch.empty(0, dtype=torch.int64)
    loss, total = torch.ops.aten.nll_loss_forward.default(x, target, None, reduction, -100)
    grad = torch.full_like(loss, 1.75)
    expected = torch.ops.aten.nll_loss_backward.default(
        grad, x, target, None, reduction, -100, total)
    output = torch.full((2, 3), 91.).to(device)
    args = (grad.to(device), x.to(device), target.to(device), None,
            reduction, -100, total.to(device))
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
        pytorch_vulkan._C.reset_execution_counters()
    result = torch.ops.aten.nll_loss_backward.grad_input(*args, grad_input=output)
    assert result is output
    assert result.shape == expected.shape == (0, 3)
    if device != "cpu":
        assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
        pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("layout", ["transpose", "gapped", "offset", "resize_offset", "reshape"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_backward_out_layout(device, layout, reduction):
    x, t = _inputs("cpu")
    loss, total = torch.ops.aten.nll_loss_forward.default(x, t, None, reduction, -100)
    grad = torch.full_like(loss, 1.5)
    expected = torch.ops.aten.nll_loss_backward.default(grad, x, t, None, reduction, -100, total)
    base = torch.full((20,), 71.).to(device)
    output = {"transpose": base[2:8].view(3, 2).t(),
              "gapped": base[1:13:2].view(2, 3),
              "offset": base[3:9].view(2, 3),
              "resize_offset": base[4:6], "reshape": base[3:9]}[layout]
    stride, offset = output.stride(), output.storage_offset()
    result = torch.ops.aten.nll_loss_backward.grad_input(
        grad.to(device), x.to(device), t.to(device), None, reduction, -100,
        total.to(device), grad_input=output)
    assert result is output
    if layout not in ("resize_offset", "reshape"):
        assert output.stride() == stride and output.storage_offset() == offset
    if layout == "reshape":
        assert output.storage_offset() == offset
    if layout == "resize_offset" and device != "cpu":
        assert output.storage_offset() == 0
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(output.cpu(), expected)
    touched = {"transpose": range(2, 8), "gapped": range(1, 13, 2),
               "offset": range(3, 9), "reshape": range(3, 9), "resize_offset": []}[layout]
    if layout != "resize_offset":
        untouched = [i for i in range(20) if i not in touched]
        torch.testing.assert_close(base.cpu()[untouched], torch.full((len(untouched),), 71.))


@pytest.mark.parametrize("bad", ["cpu", "dtype", "internal", "self", "self_partial", "grad", "grad_partial", "total", "total_partial", "weight", "weight_partial", "target"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_backward_out_preflight(bad, reduction):
    # Noncontiguous reads would dispatch copies if destination checks were delayed.
    x, t = _inputs("vk:0")
    x = x.t().contiguous().t()
    grad_base = torch.tensor([1.5, 17., 2.5, 19.]).to("vk:0")
    grad = grad_base[::2] if reduction == 0 else grad_base[:1]
    total_base = torch.tensor([3., 29.]).to("vk:0")
    total = total_base[:1]
    weight = torch.tensor([.5, 1., 2.]).to("vk:0")
    output = torch.tensor([41., 43., 47.]).to("vk:0")
    output = {"cpu": torch.empty(0), "dtype": torch.empty(0, dtype=torch.bool, device="vk:0"),
              "internal": output[:1].expand(2, 3), "self": x, "self_partial": x[:, :1],
              "grad": grad, "grad_partial": grad_base[1:], "total": total,
              "total_partial": total_base[1:], "weight": weight,
              "weight_partial": weight[1:], "target": t}[bad]
    pytorch_vulkan._C.synchronize()
    before = output.cpu().clone()
    metadata = (output.shape, output.stride(), output.storage_offset())
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match="Vulkan nll_loss"):
        torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, weight, reduction, -100, total, grad_input=output)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert (output.shape, output.stride(), output.storage_offset()) == metadata
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(output.cpu(), before)


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("bad", ["grad_none", "grad_reduced", "grad_reduced_rank", "total"])
def test_backward_out_invalid_operands(device, bad):
    x, t = _inputs(device)
    grad = torch.ones(3 if bad == "grad_none" else 2).to(device)
    if bad == "grad_reduced_rank":
        grad = torch.ones(1, 1).to(device)
    total = torch.ones(2 if bad == "total" else 1).to(device)
    reduction = 1 if bad in ("grad_reduced", "grad_reduced_rank") else 0
    output = torch.tensor([41., 43., 47.]).to(device)
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
        pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError):
        torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, None, reduction, -100, total, grad_input=output)
    if device != "cpu":
        assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
        assert output.shape == (3,)
        pytorch_vulkan._C.synchronize()
        torch.testing.assert_close(output.cpu(), torch.tensor([41., 43., 47.]))


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("operand", ["self", "grad", "weight", "total", "output"])
@pytest.mark.parametrize("enabled", [True, False])
def test_backward_out_autograd(device, operand, enabled):
    x, t = _inputs(device)
    grad = torch.tensor(1.5).to(device)
    weight = torch.tensor([.5, 1., 2.]).to(device)
    total = torch.tensor(2.5).to(device)
    output = torch.empty(0, device=device)
    {"self": x, "grad": grad, "weight": weight, "total": total, "output": output}[operand].requires_grad_()
    with torch.set_grad_enabled(enabled):
        if enabled:
            if device != "cpu":
                pytorch_vulkan._C.synchronize()
                pytorch_vulkan._C.reset_execution_counters()
            with pytest.raises(RuntimeError, match="autograd|automatic differentiation"):
                torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, weight, 1, -100, total, grad_input=output)
            if device != "cpu":
                assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
        else:
            result = torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, weight, 1, -100, total, grad_input=output)
            assert result is output
            if device != "cpu":
                pytorch_vulkan._C.synchronize()
            torch.testing.assert_close(result.cpu(), torch.tensor([[0., 0., -1.2], [-.3, 0., 0.]]))


@pytest.mark.parametrize("alias", ["self", "self_view", "self_partial", "grad", "total", "weight", "internal", "target"])
def test_backward_cpu_alias_witness(alias):
    x, t = _inputs("cpu")
    grad, total, weight = torch.ones(2), torch.tensor(1.), torch.tensor([.5, 1., 2.])
    output = {"self": x, "self_view": x.view_as(x), "self_partial": x[0],
              "grad": grad, "total": total, "weight": weight,
              "internal": torch.ones(1).expand(2, 3), "target": t}[alias]
    if alias in ("grad", "target"):
        with pytest.raises(RuntimeError):
            torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, weight, 0, -100, total, grad_input=output)
    else:
        result = torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, weight, 0, -100, total, grad_input=output)
        assert result is output and result.shape == x.shape


@pytest.mark.parametrize("device", ["cpu", "vk:0"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_backward_out_strided_reads(device, reduction):
    x, t = _inputs("cpu")
    grad = torch.tensor([1.5, 99., 2.5, 99.])[::2] if reduction == 0 else torch.tensor([99., 1.5])[1:]
    weight = torch.tensor([.5, 99., 1., 99., 2., 99.])[::2]
    total = torch.tensor([99., 2.5])[1:]
    expected = torch.ops.aten.nll_loss_backward.default(grad, x, t, weight, reduction, -100, total)
    # Transfer backing tensors, then form device views: .to() may densify a view.
    g = torch.tensor([1.5, 99., 2.5, 99.]).to(device)[::2] if reduction == 0 else torch.tensor([99., 1.5]).to(device)[1:]
    w = torch.tensor([.5, 99., 1., 99., 2., 99.]).to(device)[::2]
    tw = torch.tensor([99., 2.5]).to(device)[1:]
    output = torch.empty(0, device=device)
    torch.ops.aten.nll_loss_backward.grad_input(g, x.to(device), t.to(device), w, reduction, -100, tw, grad_input=output)
    if device != "cpu":
        pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(output.cpu(), expected)


@pytest.mark.parametrize("bad", ["cpu", "dtype", "internal", "self", "grad", "total", "weight"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_backward_out_empty_still_preflights(bad, reduction):
    x = torch.empty(0, 3, device="vk:0")
    t = torch.empty(0, dtype=torch.int64).to("vk:0")
    grad = torch.empty(0, device="vk:0") if reduction == 0 else torch.tensor(1.).to("vk:0")
    total = torch.tensor(0.).to("vk:0")
    weight = torch.tensor([.5, 1., 2.]).to("vk:0")
    output = {"cpu": torch.empty(0), "dtype": torch.empty(0, dtype=torch.bool, device="vk:0"),
              "internal": torch.tensor([71.]).to("vk:0").expand(2, 3),
              "self": x, "grad": grad, "total": total, "weight": weight}[bad]
    pytorch_vulkan._C.synchronize()
    before = output.cpu().clone()
    metadata = (output.shape, output.stride(), output.storage_offset())
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match="Vulkan nll_loss"):
        torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, weight, reduction, -100, total, grad_input=output)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert (output.shape, output.stride(), output.storage_offset()) == metadata
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(output.cpu(), before)


@pytest.mark.parametrize("bad", ["grad_cpu", "total_cpu", "grad_dtype", "total_dtype"])
def test_backward_out_rejects_bad_read_tensor(bad):
    x, t = _inputs("vk:0")
    grad, total = torch.tensor(1.).to("vk:0"), torch.tensor(2.).to("vk:0")
    if bad == "grad_cpu":
        grad = torch.tensor(1.)
    elif bad == "total_cpu":
        total = torch.tensor(2.)
    elif bad == "grad_dtype":
        grad = torch.tensor(True).to("vk:0")
    else:
        total = torch.tensor(True).to("vk:0")
    output = torch.tensor([41., 43., 47.]).to("vk:0")
    pytorch_vulkan._C.synchronize()
    pytorch_vulkan._C.reset_execution_counters()
    with pytest.raises(RuntimeError, match="Vulkan nll_loss"):
        torch.ops.aten.nll_loss_backward.grad_input(grad, x, t, None, 1, -100, total, grad_input=output)
    assert pytorch_vulkan._C.execution_counter_snapshot() == (0, 0, 0, 0)
    assert output.shape == (3,)
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(output.cpu(), torch.tensor([41., 43., 47.]))
