"""CPU parity for GEMM across the shader's tile and K-step boundaries."""
import pytest
import torch

import pytorch_vulkan


@pytest.fixture(scope="module")
def vk():
    if not pytorch_vulkan.is_available():
        pytest.skip("no suitable Vulkan device is available")
    return f"{torch._C._get_privateuse1_backend_name()}:0"


def _close(actual, expected):
    pytorch_vulkan._C.synchronize()
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=1e-4, atol=2e-4, equal_nan=True
    )


@pytest.mark.parametrize(
    "m,k,n",
    [
        (1, 1, 1), (3, 5, 7), (4, 4, 2), (15, 31, 17), (16, 32, 16),
        (17, 33, 15), (31, 3, 33), (32, 64, 32), (33, 65, 31), (63, 63, 65),
        (64, 32, 64), (65, 33, 63), (64, 1, 129), (129, 97, 64), (1, 70, 200),
        (200, 70, 1),
    ],
)
def test_mm_matches_cpu_across_tile_boundaries(vk, m, k, n):
    torch.manual_seed(m * 10007 + k * 101 + n)
    a, b = torch.randn(m, k), torch.randn(k, n)
    _close(torch.mm(a.to(vk), b.to(vk)), torch.mm(a, b))


@pytest.mark.parametrize("m,k,n", [(5, 9, 3), (65, 33, 129), (64, 32, 64)])
def test_addmm_matches_cpu_with_strided_operands_and_epilogue(vk, m, k, n):
    torch.manual_seed(7 + m)
    a, b = torch.randn(k, m), torch.randn(n, k)
    c = torch.randn(m, n)
    va, vb, vc = a.to(vk), b.to(vk), c.to(vk)
    _close(
        torch.addmm(vc, va.t(), vb.t(), alpha=-0.75, beta=0.5),
        torch.addmm(c, a.t(), b.t(), alpha=-0.75, beta=0.5),
    )
    bias = torch.randn(n)
    _close(
        torch.addmm(bias.to(vk), va.t(), vb.t()),
        torch.addmm(bias, a.t(), b.t()),
    )


@pytest.mark.parametrize("batch,m,k,n", [(3, 17, 33, 65), (2, 65, 31, 1)])
def test_bmm_matches_cpu_across_tile_boundaries(vk, batch, m, k, n):
    torch.manual_seed(11 + batch)
    a, b = torch.randn(batch, m, k), torch.randn(batch, k, n)
    _close(torch.bmm(a.to(vk), b.to(vk)), torch.bmm(a, b))


def test_nonfinite_values_reach_only_their_row_and_column(vk):
    torch.manual_seed(3)
    a, b = torch.randn(70, 35), torch.randn(35, 70)
    a[2, 34] = float("inf")
    a[66, 0] = float("nan")
    b[1, 67] = float("-inf")
    _close(torch.mm(a.to(vk), b.to(vk)), torch.mm(a, b))


@pytest.mark.parametrize("alpha", [float("inf"), float("nan")])
def test_nonfinite_alpha_matches_policy_oracle_shape(vk, alpha):
    # Padding zeros must never be multiplied by alpha or by a non-finite value.
    torch.manual_seed(5)
    a, b, c = torch.randn(3, 5).abs(), torch.randn(5, 7).abs(), torch.zeros(3, 7)
    actual = torch.addmm(c.to(vk), a.to(vk), b.to(vk), alpha=alpha)
    _close(actual, torch.full((3, 7), alpha))


@pytest.mark.parametrize("a_transposed", [False, True])
@pytest.mark.parametrize("b_transposed", [False, True])
def test_mm_matches_cpu_for_either_contiguous_axis(vk, a_transposed, b_transposed):
    torch.manual_seed(17 + 2 * a_transposed + b_transposed)
    m, k, n = 67, 38, 70
    a = torch.randn(k, m) if a_transposed else torch.randn(m, k)
    b = torch.randn(n, k) if b_transposed else torch.randn(k, n)
    va, vb = a.to(vk), b.to(vk)
    if a_transposed:
        a, va = a.t(), va.t()
    if b_transposed:
        b, vb = b.t(), vb.t()
    _close(torch.mm(va, vb), torch.mm(a, b))
