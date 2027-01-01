"""Stage 1 acceptance: an ordinary Transformer language model trains and evaluates
on vk:0 like it does on CPU."""
import pytest
import torch.nn.functional as F
import pytorch_vulkan as torch
from torch import nn


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(20, 16), nn.Embedding(8, 16)
        layer = nn.TransformerEncoderLayer(16, 4, 32, dropout=0.0, batch_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(16, 20)

    def forward(self, ids, pad=None):
        length = ids.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=ids.device)
        h = self.tok(ids) + self.pos(torch.arange(length, device=ids.device))
        return self.head(self.enc(h, mask=mask, src_key_padding_mask=pad, is_causal=True))


def models():
    torch.manual_seed(0)
    cpu = TinyLM()
    vk = TinyLM()
    vk.load_state_dict(cpu.state_dict())
    return cpu, vk.to("vk:0")


def step(model, optimizer, device, ids, target, pad):
    optimizer.zero_grad()
    logits = model(ids.to(device), None if pad is None else pad.to(device))
    loss = F.cross_entropy(logits.reshape(-1, 20), target.to(device))
    loss.backward()
    torch._C.synchronize()
    return loss.detach().cpu()


def close(got, expected, rtol=1e-5):
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=rtol, equal_nan=True)


def train_and_eval(batches):
    cpu, vk = models()
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (cpu, vk)]
    generator = torch.Generator().manual_seed(1)
    # Some attention-bias elements have a mathematically zero gradient. Both backends
    # compute ~1e-9 of rounding noise with arbitrary sign there, and AdamW turns the
    # sign into a full learning-rate step, so those elements have no reference value.
    informative = [torch.ones(p.shape, dtype=torch.bool) for p in cpu.parameters()]
    for length, pad in batches:
        ids = torch.randint(0, 20, (2, length), generator=generator)
        target = torch.randint(0, 20, (2 * length,), generator=generator)
        expected = step(cpu, optimizers[0], "cpu", ids, target, pad)
        close(step(vk, optimizers[1], "vk:0", ids, target, pad), expected)
        for a, b, mask in zip(cpu.parameters(), vk.parameters(), informative):
            close(b.grad.cpu(), a.grad)
            untouched = (a.grad == 0) & (b.grad.cpu() == 0)  # e.g. unused embeddings
            mask &= (a.grad.abs() > 1e-7) | untouched | a.grad.isnan()
        for optimizer in optimizers:
            optimizer.step()
        torch._C.synchronize()
        for a, b, mask in zip(cpu.parameters(), vk.parameters(), informative):
            close(b.detach().cpu()[mask], a.detach()[mask], rtol=1e-4)
    # The exclusion must stay a corner case.
    total = sum(mask.numel() for mask in informative)
    assert sum(int(mask.sum()) for mask in informative) > 0.9 * total
    cpu.load_state_dict({k: v.cpu() for k, v in vk.state_dict().items()})
    cpu.eval()
    vk.eval()
    ids = torch.randint(0, 20, (2, length), generator=generator)
    with torch.no_grad():
        expected = cpu(ids, pad)
        got = vk(ids.to("vk:0"), None if pad is None else pad.to("vk:0"))
    torch._C.synchronize()
    close(got.cpu(), expected)


def test_trains_and_evaluates_like_cpu():
    train_and_eval([(8, None), (8, None), (5, None)])


@pytest.mark.parametrize("columns", [slice(4, 6), slice(0, 2)])  # right and left padding
def test_padded_batch_matches_cpu(columns):
    # Left padding under a causal mask is NaN on CPU; Vulkan must be NaN there too.
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[0, columns] = True
    train_and_eval([(6, pad)])
