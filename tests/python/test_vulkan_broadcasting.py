"""Broadcasting two-input operations, compared with the CPU reference."""
import pytest
import torch

import pytorch_vulkan

DEVICE = "vk:0"
SHAPES = [((2, 3, 4), (4,)), ((2, 3, 4), (3, 1)), ((3, 1), (2, 1, 4)),
          ((2, 3, 4), ()), ((), (2, 3, 4))]
INPLACE_SHAPES = [(4,), (3, 1), (), (1, 1, 4)]


def values(shape, seed, low=0.5, high=1.5):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=generator) * (high - low) + low


def evaluate(function, inputs, device, grad):
    moved = [x.clone().to(device).requires_grad_(grad) for x in inputs]
    result = function(*moved)
    gradients = []
    if grad:
        result.backward(torch.ones_like(result))
        gradients = [x.grad for x in moved]
    pytorch_vulkan._C.synchronize()
    return [t.detach().cpu() for t in (result, *gradients)]


def compare(function, inputs, grad=False, rtol=1e-4, atol=1e-5):
    expected = evaluate(function, inputs, "cpu", grad)
    actual = evaluate(function, inputs, DEVICE, grad)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol, equal_nan=True)


def out_form(operation):
    def function(a, b):
        out = torch.empty(0, device=a.device)
        operation(a, b, out=out)
        return out
    return function


BINARY = {
    "add": torch.add,
    "add_alpha": lambda a, b: torch.add(a, b, alpha=2.5),
    "sub": torch.sub,
    "sub_alpha": lambda a, b: torch.sub(a, b, alpha=2.5),
    "rsub": lambda a, b: torch.rsub(a, b, alpha=2.5),
    "mul": torch.mul,
    "lerp": lambda a, b: torch.lerp(a, b, 0.3),
    "lerp_tensor": lambda a, b: torch.lerp(a, b, b),
    "addcmul": lambda a, b: torch.addcmul(a, b, b, value=0.5),
    "addcdiv": lambda a, b: torch.addcdiv(a, b, a, value=0.5),
    "pow": torch.pow,
    "atan2": torch.atan2,
    "hypot": torch.hypot,
    "logaddexp": torch.logaddexp,
    "fmod": torch.fmod,
    "remainder": torch.remainder,
    "clamp_min": lambda a, b: torch.clamp(a, min=b),
    "clamp_max": lambda a, b: torch.clamp(a, max=b),
}


@pytest.mark.parametrize("shapes", SHAPES, ids=str)
@pytest.mark.parametrize("name", BINARY)
def test_binary_broadcasts_like_cpu(name, shapes):
    compare(BINARY[name], [values(shapes[0], 1), values(shapes[1], 2)])


@pytest.mark.parametrize("name", BINARY)
def test_broadcast_gradients_match_cpu(name):
    compare(BINARY[name], [values((2, 3, 4), 1), values((3, 1), 2)], grad=True)


@pytest.mark.parametrize("name", ["copysign", "floor_divide"])
def test_non_differentiable_binary_matches_cpu(name):
    compare(getattr(torch, name),
            [values((2, 3, 4), 1, -5, 5), values((3, 1), 2, -2, 2)])


@pytest.mark.parametrize("name", ["fmod", "remainder", "floor_divide", "atan2",
                                  "hypot", "logaddexp", "copysign", "pow"])
def test_binary_special_values_match_cpu(name):
    special = torch.tensor([0.0, -0.0, 1.0, -1.0, 2.0, -2.5, 7.0, 1e7, -3e-3,
                            float("inf"), float("-inf"), float("nan")])
    compare(getattr(torch, name), [special.reshape(-1, 1), special])


@pytest.mark.parametrize("name", ["fmod", "remainder", "floor_divide"])
def test_modulo_with_large_quotients_matches_cpu(name):
    compare(getattr(torch, name),
            [values((64,), 3, -1e9, 1e9), values((64,), 4, -3, 3)])


@pytest.mark.parametrize("name", ["fmod", "remainder", "floor_divide", "pow"])
def test_python_scalar_operand_matches_cpu(name):
    operation = getattr(torch, name)
    compare(lambda a: operation(a, 0.75), [values((2, 3), 5, -5, 5).abs()])


def test_python_scalar_base_and_dividend_match_cpu():
    compare(lambda a: 2.0 ** a, [values((2, 3), 6)])
    compare(lambda a: 7.5 % a, [values((2, 3), 6)])


@pytest.mark.parametrize("name", ["add", "sub", "mul", "pow"])
def test_out_argument_broadcasts_like_cpu(name):
    compare(out_form(getattr(torch, name)), [values((2, 3), 1), values((3,), 2)])


@pytest.mark.parametrize("shape", INPLACE_SHAPES, ids=str)
@pytest.mark.parametrize("name", ["add_", "sub_", "mul_", "div_"])
def test_inplace_broadcasts_like_cpu(name, shape):
    compare(lambda a, b: getattr(a.clone(), name)(b),
            [values((2, 3, 4), 1), values(shape, 2)])
    compare(lambda a, b: getattr(a.clone(), name)(b),
            [values((2, 3, 4), 1), values(shape, 2)], grad=True)


@pytest.mark.parametrize("name", ["add", "sub", "add_", "atan2"])
def test_incompatible_shapes_are_rejected_like_cpu(name):
    for device in ("cpu", DEVICE):
        a, b = torch.ones(2, 3).to(device), torch.ones(4).to(device)
        with pytest.raises(RuntimeError):
            getattr(a, name)(b)


@pytest.mark.parametrize("mode", [None, "trunc", "floor"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_div_rounding_mode_matches_cpu(mode, dtype):
    a = (values((2, 3, 4), 7, -20, 20)).to(dtype)
    b = torch.tensor([-3.0, 2.0, 5.0]).to(dtype).reshape(3, 1)
    compare(lambda x, y: torch.div(x, y, rounding_mode=mode), [a, b])
    compare(lambda x: torch.div(x, 3, rounding_mode=mode), [a])
