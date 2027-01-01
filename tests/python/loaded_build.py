"""The build directory this test run imported, for subprocess tests."""
from pathlib import Path

import pytorch_vulkan


def loaded_build_dir():
    # Taken from the extension: __init__.py may be a symlink into python/.
    return str(Path(pytorch_vulkan._C.__file__).resolve().parents[1])
