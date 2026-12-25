#!/usr/bin/env python3
"""Run the Python tests: backend tests by default, tooling tests with --all.

Tooling and evidence files are recognised by name; anything else, including
every new file, is a backend test. Backend and other GPU files always run in one
process. With --all, the CPU-only tooling files run alongside in parallel.

    PYTHONPATH=.:build .venv/bin/python tools/run_tests.py [--all] [pytest options]

Run --all after changing tools/ or evidence files, and before a release.
"""
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLING = re.compile(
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
    everything = "--all" in options
    options = [option for option in options if option != "--all"]
    files = sorted((ROOT / "tests/python").glob("test_*.py"))
    tooling = [f for f in files if TOOLING.search(f.name)]
    cpu = [f for f in tooling if f.name not in USES_GPU] if everything else []
    gpu = [f for f in files if f not in cpu and (everything or f not in tooling)]
    base = [sys.executable, str(ROOT / "tools/vulkan_wrapper_pytest.py"), "-q",
            "-p", "no:cacheprovider", *options]
    logs = ROOT / "tmp"
    logs.mkdir(exist_ok=True)
    started = time.monotonic()
    running = {}
    for name, extra, group in (("cpu", ["-n", WORKERS], cpu), ("gpu", [], gpu)):
        if not group:
            continue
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
