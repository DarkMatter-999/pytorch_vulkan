import pytest
import torch
import torch.nn.functional as F
from torch import nn

from test_vulkan_losses import DEVICE, compare, values


@pytest.mark.parametrize("options", [
    {}, {"stride": 2, "padding": 1}, {"dilation": 2, "padding": 2},
    {"groups": 2}, {"padding": "same"}])
def test_conv1d(options):
    weight = values(6, 4 // options.get("groups", 1), 3, seed=1)
    compare(lambda x, w, b: F.conv1d(x, w, b, **options),
            [values(2, 4, 9), weight, values(6, seed=2)], grad=(0, 1, 2))


def test_conv1d_unbatched_and_without_bias():
    compare(F.conv1d, [values(4, 9), values(6, 4, 3, seed=1)], grad=(0, 1))


@pytest.mark.parametrize("options", [
    {}, {"stride": 2, "padding": 1, "output_padding": 1},
    {"dilation": 2}, {"groups": 2}, {"dilation": 2, "output_padding": 1}])
def test_conv_transpose1d(options):
    weight = values(4, 6 // options.get("groups", 1), 3, seed=1)
    compare(lambda x, w, b: F.conv_transpose1d(x, w, b, **options),
            [values(2, 4, 7), weight, values(6, seed=2)], grad=(0, 1, 2))


@pytest.mark.parametrize("options", [
    {}, {"stride": 2, "padding": 1}, {"stride": (2, 1, 3), "padding": (1, 0, 2)},
    {"dilation": (2, 1, 1), "padding": 2}, {"groups": 2}, {"padding": "same"}])
def test_conv3d(options):
    weight = values(6, 4 // options.get("groups", 1), 3, 2, 3, seed=1)
    compare(lambda x, w, b: F.conv3d(x, w, b, **options),
            [values(2, 4, 5, 4, 6), weight, values(6, seed=2)], grad=(0, 1, 2))


def test_conv3d_unbatched_and_without_bias():
    compare(F.conv3d, [values(4, 5, 4, 6), values(6, 4, 3, 2, 3, seed=1)], grad=(0, 1))


@pytest.mark.parametrize("options", [
    {}, {"stride": 2, "padding": 1, "output_padding": 1},
    {"dilation": (2, 1, 1)}, {"groups": 2},
    {"dilation": 2, "output_padding": 1}])
def test_conv_transpose3d(options):
    weight = values(4, 6 // options.get("groups", 1), 3, 2, 3, seed=1)
    compare(lambda x, w, b: F.conv_transpose3d(x, w, b, **options),
            [values(2, 4, 3, 4, 3), weight, values(6, seed=2)], grad=(0, 1, 2))


@pytest.mark.parametrize("shape,groups", [
    ((2, 6), 3), ((2, 6, 5), 2), ((2, 6, 4, 5), 3), ((2, 6, 3, 4, 2), 6),
    ((3, 4, 5, 5), 1)])
def test_group_norm(shape, groups):
    channels = shape[1]
    compare(lambda x, w, b: F.group_norm(x, groups, w, b),
            [values(*shape), values(channels, seed=1), values(channels, seed=2)],
            grad=(0, 1, 2))
    compare(lambda x: F.group_norm(x, groups), [values(*shape)])


@pytest.mark.parametrize("layer,shape", [
    (nn.InstanceNorm1d, (2, 3, 7)), (nn.InstanceNorm2d, (2, 3, 4, 5)),
    (nn.InstanceNorm3d, (2, 3, 3, 4, 2))])
@pytest.mark.parametrize("affine,running", [(False, False), (True, True)])
def test_instance_norm(layer, shape, affine, running):
    cpu = layer(3, affine=affine, track_running_stats=running)
    device = layer(3, affine=affine, track_running_stats=running).to(DEVICE)
    device.load_state_dict(cpu.state_dict())
    for seed, training in ((0, True), (1, False)):
        cpu.train(training)
        device.train(training)
        x = values(*shape, seed=seed)
        a = x.clone().requires_grad_()
        b = x.to(DEVICE).requires_grad_()
        expected, actual = cpu(a), device(b)
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
        weights = values(*shape, seed=seed + 5)
        (expected * weights).sum().backward()
        (actual * weights.to(DEVICE)).sum().backward()
        torch.testing.assert_close(b.grad.cpu(), a.grad, rtol=1e-4, atol=1e-5)
    for name, value in cpu.state_dict().items():
        torch.testing.assert_close(device.state_dict()[name].cpu(), value,
                                   rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("conv,norm,shape", [
    (nn.Conv1d, nn.InstanceNorm1d, (8, 3, 10)),
    (nn.Conv3d, nn.InstanceNorm3d, (4, 3, 5, 5, 5))])
def test_conv_and_group_norm_train(conv, norm, shape):
    torch.manual_seed(0)
    cpu = nn.Sequential(conv(3, 8, 3, padding=1), nn.GroupNorm(2, 8), nn.ReLU(),
                        conv(8, 4, 3), norm(4, affine=True), nn.Flatten())
    device = nn.Sequential(conv(3, 8, 3, padding=1), nn.GroupNorm(2, 8), nn.ReLU(),
                           conv(8, 4, 3), norm(4, affine=True), nn.Flatten()).to(DEVICE)
    device.load_state_dict(cpu.state_dict())
    x = values(*shape)
    target = values(*cpu(x).shape, seed=9)
    for model, inputs, goal in ((cpu, x, target),
                                (device, x.to(DEVICE), target.to(DEVICE))):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(3):
            optimizer.zero_grad()
            F.mse_loss(model(inputs), goal).backward()
            optimizer.step()
    for name, value in cpu.state_dict().items():
        torch.testing.assert_close(device.state_dict()[name].cpu(), value,
                                   rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["add_", "sub_", "mul_", "div_"])
def test_in_place_math_on_a_strided_view(name):
    def apply(x, y):
        out = x.clone()
        getattr(out[:, :, 1::2], name)(y)
        return out

    compare(apply, [values(2, 3, 6, 4), values(2, 3, 3, 4, seed=1, low=1, high=2)],
            grad=())
