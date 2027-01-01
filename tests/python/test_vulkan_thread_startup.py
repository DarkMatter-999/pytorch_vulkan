"""First use of the backend from several threads at once."""

import subprocess
import sys

import pytest
import torch

import pytorch_vulkan

pytestmark = pytest.mark.skipif(
    not pytorch_vulkan.is_available(), reason="no suitable Vulkan device is available"
)

# Runs in a fresh interpreter: only the first use in a process can race.
_FIRST_USE = """
import threading
import torch
import pytorch_vulkan

THREADS = 8
start = threading.Barrier(THREADS)
errors = []

def train():
    try:
        x = torch.tensor([1.0, 2.0]).to("vk").requires_grad_()
        (x * x).sum().backward()
        assert x.grad.cpu().tolist() == [2.0, 4.0]
    except BaseException as error:
        errors.append(repr(error))

def first_use():
    start.wait()
    train()

threads = [threading.Thread(target=first_use) for _ in range(THREADS)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert not errors, errors[0]
assert torch.vk.device_count() == 1
train()
assert not errors, errors[0]
"""


def test_first_use_from_several_threads_keeps_autograd_working():
    result = subprocess.run(
        [sys.executable, "-c", _FIRST_USE], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-2000:]
