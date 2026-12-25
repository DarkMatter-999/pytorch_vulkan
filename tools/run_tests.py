#!/usr/bin/env python3
"""Run the Python suite fast: CPU-only files in parallel, GPU files one at a time.

Every test file runs exactly once. A file is CPU-only when its name says it
checks tooling or evidence and it is not listed in USES_GPU; anything else,
including every new file, runs in the single GPU process.

    PYTHONPATH=.:build .venv/bin/python tools/run_tests.py [pytest options]
"""
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CPU_ONLY = re.compile(
    r"evidence|bootstrap|epoch|qualification|capability_|publication|coverage|"
    r"supervisor|harness|toolchain|shader|mnist|wrapper_tooling|composed_generation|"
    r"ctest_import")
# Each worker can pass 1 GB; one per core swaps a 16 GB machine.
WORKERS = os.environ.get("RUN_TESTS_WORKERS", "4")
USES_GPU = {
    "test_vulkan_capability_generation.py",
    "test_vulkan_capability_manifest.py",
    "test_vulkan_reduction_qualification.py",
}


def main(options):
    files = sorted((ROOT / "tests/python").glob("test_*.py"))
    cpu = [f for f in files if CPU_ONLY.search(f.name) and f.name not in USES_GPU]
    gpu = [f for f in files if f not in cpu]
    base = [sys.executable, str(ROOT / "tools/vulkan_wrapper_pytest.py"), "-q",
            "-p", "no:cacheprovider", *options]
    logs = ROOT / "tmp"
    logs.mkdir(exist_ok=True)
    started = time.monotonic()
    running = {}
    for name, extra, group in (("cpu", ["-n", WORKERS], cpu), ("gpu", [], gpu)):
        log = open(logs / f"run_tests_{name}.log", "w")
        running[name] = (subprocess.Popen(
            [*base, *extra, f"--basetemp={logs / ('pt-' + name)}", *map(str, group)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log, len(group))
    status = 0
    for name, (process, log, count) in running.items():
        code = process.wait()
        log.close()
        status = status or code
        summary = (logs / f"run_tests_{name}.log").read_text().rstrip().splitlines()[-1]
        print(f"{name}: {count} files, exit {code}, {summary}")
    print(f"wall time {time.monotonic() - started:.0f}s; logs in {logs}/run_tests_*.log")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
