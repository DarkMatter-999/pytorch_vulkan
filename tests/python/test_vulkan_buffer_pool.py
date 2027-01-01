"""Freed buffers are reused by size, but never while the GPU may still use them.

Each case runs in a fresh process so the pool's history is known."""
import os
import subprocess
import sys

PREAMBLE = """
import torch as T
import pytorch_vulkan as torch
pool = torch._C.buffer_pool_snapshot   # (hits, buffers held, bytes held)
BYTES = 4 * 7919
"""


def run(body, limit_mb=None):
    env = dict(os.environ)
    if limit_mb is not None:
        env["PYTORCH_VULKAN_BUFFER_POOL_MB"] = str(limit_mb)
    done = subprocess.run([sys.executable, "-c", PREAMBLE + body], env=env,
                          text=True, capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_freed_buffer_is_reused_and_holds_correct_data():
    run("""
first = torch.full((7919,), 3.0, device="vk:0"); torch._C.synchronize()
held = pool()[2]
del first
assert pool()[2] >= held + BYTES
hits, held = pool()[0], pool()[2]
second = torch.zeros(7919, device="vk:0")
assert pool()[0] > hits and pool()[2] <= held - BYTES
torch._C.synchronize()
assert T.equal(second.cpu(), T.zeros(7919))
""")


def test_not_recycled_while_recorded_work_references_it():
    run("""
torch._C.begin_training_step()
first = torch.full((7919,), 3.0, device="vk:0")
kept = first + 1.0                      # recorded, not yet executed
held = pool()[2]
del first
assert pool()[2] < held + BYTES, "recycled before the GPU ran"
other = torch.full((7919,), 9.0, device="vk:0")
torch._C.end_training_step(); torch._C.synchronize()
assert pool()[2] >= BYTES
assert T.equal(kept.cpu(), T.full((7919,), 4.0))
assert T.equal(other.cpu(), T.full((7919,), 9.0))
""")


CHURN = """
for n in (100_000, 100_001, 100_002, 100_003, 100_004):   # about 0.4 MB each
    a = torch.ones(n, device="vk:0"); torch._C.synchronize(); del a
"""


def test_pool_respects_its_limit_and_keeps_the_newest():
    run(CHURN + """
assert pool()[2] <= 1024 * 1024, pool()
hits = pool()[0]
b = torch.full((100_004,), 2.0, device="vk:0"); torch._C.synchronize()
assert pool()[0] > hits
assert T.equal(b.cpu(), T.full((100_004,), 2.0))
""", limit_mb=1)


def test_pool_can_be_disabled():
    run(CHURN + "assert pool() == (0, 0, 0), pool()\n", limit_mb=0)
