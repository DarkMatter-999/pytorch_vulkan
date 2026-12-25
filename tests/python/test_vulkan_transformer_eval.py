"""model.eval() + no_grad takes aten::_transformer_encoder_layer_fwd; CPU is the reference."""
import pytest
import pytorch_vulkan as torch


def layer(norm_first, activation):
    torch.manual_seed(0)
    return torch.nn.TransformerEncoderLayer(
        16, 4, 32, dropout=0.0, batch_first=True, activation=activation,
        norm_first=norm_first).eval()


def run(model, device, x, causal=False, pad=None):
    mask = None
    if causal:
        mask = torch.nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=device)
    with torch.no_grad():
        out = model(x.to(device), src_mask=mask, is_causal=causal,
                    src_key_padding_mask=None if pad is None else pad.to(device))
    torch._C.synchronize()
    return out.cpu()


def inputs():
    return torch.randn((2, 6, 16), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("activation", ["relu", "gelu"])
@pytest.mark.parametrize("causal", [False, True])
def test_eval_matches_cpu(norm_first, activation, causal):
    ref = run(layer(norm_first, activation), "cpu", inputs(), causal)
    got = run(layer(norm_first, activation).to("vk:0"), "vk:0", inputs(), causal)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("columns", [slice(4, 6), slice(0, 2)])  # right and left padding
@pytest.mark.parametrize("causal", [False, True])
def test_eval_padding_mask(columns, causal):
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[0, columns] = True
    ref = run(layer(False, "gelu"), "cpu", inputs(), causal, pad)
    got = run(layer(False, "gelu").to("vk:0"), "vk:0", inputs(), causal, pad)
    # Left padding with a causal mask leaves rows with no visible key: NaN on CPU too.
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5, equal_nan=True)


def test_fast_path_is_taken():
    model = layer(False, "gelu").to("vk:0")
    with torch.no_grad():
        with torch.profiler.profile() as profile:
            model(inputs().to("vk:0"))
    assert any(event.name == "aten::_transformer_encoder_layer_fwd" for event in profile.events())


def test_nested_tensor_encoder_path_is_rejected():
    """The default nn.TransformerEncoder converts padded eval input to a nested
    tensor, which Vulkan does not have. It must fail loudly, never silently differ."""
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[0, 4:] = True
    model = torch.nn.TransformerEncoder(layer(False, "gelu"), 2).eval().to("vk:0")
    with torch.no_grad(), pytest.raises(NotImplementedError, match="_nested_tensor_from_mask"):
        model(inputs().to("vk:0"), src_key_padding_mask=pad.to("vk:0"))


def test_stock_encoder_eval_with_padding():
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[0, 4:] = True
    outputs = []
    for device in ("cpu", "vk:0"):
        torch.manual_seed(0)
        model = torch.nn.TransformerEncoder(
            layer(False, "gelu"), 2, enable_nested_tensor=False).eval().to(device)
        with torch.no_grad():
            out = model(inputs().to(device), src_key_padding_mask=pad.to(device))
        torch._C.synchronize()
        outputs.append(out.cpu())
    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("train", [False, True])
def test_encoder_mask_without_is_causal(train):
    """PyTorch then detects causality itself, which needs all()."""
    outputs = []
    for device in ("cpu", "vk:0"):
        model = layer(False, "gelu").train(train).to(device)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(6, device=device)
        encoder = torch.nn.TransformerEncoder(model, 1, enable_nested_tensor=False)
        encoder.train(train)
        with torch.set_grad_enabled(train):
            out = encoder(inputs().to(device), mask=mask)
        torch._C.synchronize()
        outputs.append(out.detach().cpu())
    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-5, rtol=1e-5)
