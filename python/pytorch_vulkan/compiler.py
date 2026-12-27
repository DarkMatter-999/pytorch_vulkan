"""Minimal torch.compile backend for the Vulkan operator subset."""

from collections.abc import Mapping
import time

import torch

from .compiler_metadata import validate_compiler_tensor_metadata
from .compiler_metadata import _is_symbolic_dimension
from torch._subclasses.fake_tensor import FakeTensor


class VulkanCompilerError(RuntimeError):
    """Raised when a graph is outside the Vulkan compiler contract."""


# torch.compile inlines modules: the graph holds functional calls, and weights and
# biases arrive as extra placeholders.
_SUPPORTED_FUNCTIONS = {
    torch.nn.functional.linear,
    torch.nn.functional.relu,
    torch.ops.aten.linear.default,
    torch.ops.aten.relu.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,
}
_LAST_STATS = {
    "node_count": 0,
    "setup_time": 0.0,
    "calls": 0,
    "replay_time": 0.0,
    "call_metrics": [],
    "fusion_applied": False,
}


def _counter_snapshot():
    from . import _C

    return {
        "dispatches": _C.compute_dispatch_count(),
        "submissions": _C.compute_submitted_count(),
        "completions": _C.compute_completed_count(),
        "waits": _C.compute_wait_count(),
        "transfers": _C.explicit_transfer_count(),
    }


def _counter_delta(before, after):
    return {name: after[name] - before[name] for name in before}


def _validate_value(value):
    if isinstance(value, torch.Tensor):
        if isinstance(value, FakeTensor):
            if value.device != torch.device("vk:0"):
                raise VulkanCompilerError("Vulkan compiler requires device vk:0")
            if value.dtype != torch.float32 or value.layout != torch.strided:
                raise VulkanCompilerError(
                    "Vulkan compiler requires strided contiguous F32 tensors"
                )
            if any(_is_symbolic_dimension(dim) for dim in value.shape):
                raise VulkanCompilerError(
                    "Vulkan compiler requires static contiguous F32 metadata"
                )
            if not value.is_contiguous():
                raise VulkanCompilerError(
                    "Vulkan compiler requires zero-offset contiguous tensors"
                )
            return
        validate_compiler_tensor_metadata(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            _validate_value(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _validate_value(item)


def _is_batch_flatten(node):
    """Return whether node is x.flatten(1, -1), what nn.Flatten() inlines to."""
    if node.op != "call_method" or node.target != "flatten" or node.kwargs:
        return False
    return tuple(node.args[1:]) == (1, -1)


def _validate_graph(gm):
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        if node.op == "call_function" and node.target in _SUPPORTED_FUNCTIONS:
            continue
        if _is_batch_flatten(node):
            continue
        raise VulkanCompilerError(f"unsupported FX node {node.op} {node.target!r}")


def compiler_stats():
    """Return a snapshot of the most recently lowered graph and replay calls."""
    return {
        **_LAST_STATS,
        "call_metrics": [dict(metrics) for metrics in _LAST_STATS["call_metrics"]],
    }


def _linear_relu_replay(gm, inputs):
    """Run [flatten,] linear, relu, linear with one fused kernel, or return None."""
    values = {}
    calls = []
    output = None
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if len(values) == len(inputs):
                return None
            values[node] = inputs[len(values)]
        elif node.op == "output":
            output = node.args[0]
        else:
            calls.append(node)
    if isinstance(output, (tuple, list)):
        if len(output) != 1:
            return None
        output = output[0]
    flatten = calls.pop(0) if calls and _is_batch_flatten(calls[0]) else None
    if len(calls) != 3 or output is not calls[-1]:
        return None
    first, relu, second = calls
    linear = torch.nn.functional.linear
    if (first.target is not linear or second.target is not linear
            or relu.target is not torch.nn.functional.relu):
        return None
    if (first.kwargs or second.kwargs or len(first.args) != 3 or len(second.args) != 3
            or relu.args != (first,) or second.args[0] is not relu):
        return None
    data = first.args[0] if flatten is None else flatten.args[0]
    if flatten is not None and first.args[0] is not flatten:
        return None
    parameters = (*first.args[1:], *second.args[1:])
    if data not in values or any(node not in values for node in parameters):
        return None
    x = values[data]
    weight, bias, next_weight, next_bias = (values[node] for node in parameters)
    if x.ndim < 2 or weight.ndim != 2 or next_weight.ndim != 2:
        return None
    if flatten is not None:
        x = x.flatten(1, -1)
    if (x.shape[-1] != weight.shape[1]
            or tuple(bias.shape) != (weight.shape[0],)
            or next_weight.shape[1] != weight.shape[0]
            or tuple(next_bias.shape) != (next_weight.shape[0],)):
        return None
    hidden = torch.ops.pytorch_vulkan.linear_relu(x, weight, bias)
    return (linear(hidden, next_weight, next_bias),)


def vulkan_backend(gm, example_inputs):
    """Lower a static FX graph to direct execution of Vulkan-dispatched ATen ops."""
    started = time.perf_counter()
    _validate_graph(gm)
    for parameter in gm.parameters():
        _validate_value(parameter)
    for value in example_inputs:
        if isinstance(value, torch.SymInt):
            raise VulkanCompilerError("dynamic symbolic shapes are unsupported")
        _validate_value(value)

    _LAST_STATS.update(
        node_count=sum(1 for node in gm.graph.nodes if node.op != "output"),
        setup_time=time.perf_counter() - started,
        calls=0,
        replay_time=0.0,
        call_metrics=[],
        fusion_applied=False,
    )

    def replay(*inputs):
        call_started = time.perf_counter()
        for value in inputs:
            _validate_value(value)
        # Keep queued work from earlier calls out of this call's counters.
        from . import _C
        _C.synchronize()
        before = _counter_snapshot()
        result = _linear_relu_replay(gm, inputs)
        if result is not None:
            _LAST_STATS["fusion_applied"] = True
        if result is None:
            result = gm(*inputs)
        _validate_value(result)
        # Submission/completion/wait counters are populated when async batches
        # are flushed, so capture this call's metrics only after synchronizing.
        _C.synchronize()
        after = _counter_snapshot()
        _LAST_STATS["calls"] += 1
        _LAST_STATS["replay_time"] += time.perf_counter() - call_started
        _LAST_STATS["call_metrics"].append(_counter_delta(before, after))
        return result

    return replay
