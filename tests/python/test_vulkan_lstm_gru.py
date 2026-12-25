"""LSTM and GRU, compared with the CPU reference."""
import pytest
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import pytorch_vulkan

DEVICE = "vk:0"
OPTIONS = [{}, {"bias": False}, {"num_layers": 2}, {"bidirectional": True},
           {"batch_first": True}]


def flatten(value):
    if isinstance(value, torch.Tensor):
        return [value]
    return [leaf for item in value for leaf in flatten(item)]


def pair(cls, *args, **kwargs):
    torch.manual_seed(0)
    cpu = cls(*args, **kwargs)
    device = cls(*args, **kwargs).to(DEVICE)
    device.load_state_dict(cpu.state_dict())
    return cpu, device


def check(cpu, device, call, inputs):
    """Compare the outputs, and the gradients of every input and parameter."""
    results = []
    for model, where in ((cpu, "cpu"), (device, DEVICE)):
        leaves = [x.clone().to(where).requires_grad_() for x in inputs]
        outputs = flatten(call(model, *leaves))
        seeds = [torch.linspace(-1, 1, o.numel(), device=where).reshape(o.shape)
                 for o in outputs]
        torch.autograd.backward(outputs, seeds)
        values = outputs + [x.grad for x in leaves]
        values += [p.grad for p in model.parameters()]
        pytorch_vulkan._C.synchronize()
        results.append([v.detach().cpu() for v in values])
    assert len(results[0]) == len(results[1])
    for want, got in zip(*results):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def states(cls, *shape):
    count = 2 if cls in (nn.LSTM, nn.LSTMCell) else 1
    return [torch.randn(*shape) for _ in range(count)]


def with_state(model, x, *state):
    if not state:
        return model(x)
    return model(x, state if len(state) == 2 else state[0])


@pytest.mark.parametrize("cls", [nn.LSTMCell, nn.GRUCell])
@pytest.mark.parametrize("bias", [True, False])
def test_cell(cls, bias):
    cpu, device = pair(cls, 4, 6, bias=bias)
    check(cpu, device, with_state, [torch.randn(3, 4)] + states(cls, 3, 6))


@pytest.mark.parametrize("cls", [nn.LSTM, nn.GRU])
@pytest.mark.parametrize("options", OPTIONS)
def test_sequence(cls, options):
    cpu, device = pair(cls, 4, 6, **options)
    directions = 2 if options.get("bidirectional") else 1
    layers = options.get("num_layers", 1) * directions
    x = torch.randn(3, 5, 4) if options.get("batch_first") else torch.randn(5, 3, 4)
    check(cpu, device, with_state, [x] + states(cls, layers, 3, 6))


@pytest.mark.parametrize("cls", [nn.LSTM, nn.GRU])
def test_unbatched_and_default_state(cls):
    cpu, device = pair(cls, 4, 6)
    check(cpu, device, with_state, [torch.randn(5, 4)])


@pytest.mark.parametrize("cls", [nn.LSTM, nn.GRU])
def test_packed_sequence(cls):
    cpu, device = pair(cls, 4, 6, bidirectional=True)

    def call(model, x):
        packed = pack_padded_sequence(x, [5, 3, 2])
        output, state = model(packed)
        return pad_packed_sequence(output)[0], state

    check(cpu, device, call, [torch.randn(5, 3, 4)])


def test_lstm_with_projection():
    cpu, device = pair(nn.LSTM, 4, 6, proj_size=3)
    check(cpu, device, with_state, [torch.randn(5, 3, 4)])


@pytest.mark.parametrize("cls", [nn.LSTM, nn.GRU])
def test_dropout_between_layers_trains(cls):
    torch.manual_seed(0)
    model = cls(4, 16, num_layers=2, dropout=0.2).to(DEVICE)
    head = nn.Linear(16, 1).to(DEVICE)
    x = torch.randn(4, 16, 4, device=DEVICE)
    target = x.sum(dim=(0, 2), keepdim=True).reshape(16, 1) / 4
    optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=0.05)
    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(head(model(x)[0][-1]), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], losses


def test_lstm_cell_loss_from_one_state_only():
    """The other state's gradient arrives undefined."""
    cpu, device = pair(nn.LSTMCell, 4, 6)
    for index in (0, 1):
        cpu.zero_grad()
        device.zero_grad()
        check(cpu, device, lambda model, x: model(x)[index], [torch.randn(3, 4)])
