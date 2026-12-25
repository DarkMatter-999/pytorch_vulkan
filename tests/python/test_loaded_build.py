"""Subprocess tests must exercise the same binary as the parent test run."""
import os
import subprocess
import sys

import pytest

import pytorch_vulkan
from loaded_build import loaded_build_dir


def test_child_on_the_loaded_build_dir_imports_the_same_binary():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [loaded_build_dir(), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    result = subprocess.run(
        [sys.executable, "-c", "import pytorch_vulkan; print(pytorch_vulkan._C.__file__)"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == pytorch_vulkan._C.__file__
