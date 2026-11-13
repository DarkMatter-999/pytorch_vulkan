"""Shared hashing and identity helpers for the evidence lifecycle.

Historical records stay immutable and are authenticated by the evidence ledger
(``tools/vulkan_evidence_ledger.py``). Current qualification lives in an epoch
store (``tools/vulkan_epoch.py``) bound to a receipt-owned build
(``tools/vulkan_build_receipt.py``). This module only provides canonical
serialization, file hashing and the dependency-closure definitions that both
sides share. It imports neither torch nor the Vulkan extension.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Everything that can change the compiled extension or the code it is built from.
BUILD_INPUT_DIRS = ("src", "python", "cmake")
BUILD_INPUT_FILES = (
    "CMakeLists.txt",
    "tools/shader_toolchain.py",
    "tools/vulkan_build_receipt.py",
    "tools/vulkan_evidence_common.py",
)
BUILD_INPUT_GLOBS = ("tools/generate_*_spv.py", "tools/verify_*_spv.py")

# Capture controls: the runner/wrapper that produced the evidence. They are bound
# into every bundle and must match at validation, so a changed runner cannot
# silently vouch for old captures.
GLOBAL_CONTROLS = (
    "tools/capture_vulkan_epoch.py",
    "tools/vulkan_build_receipt.py",
    "tools/vulkan_evidence_common.py",
)

# Family-specific oracle/fixture files. g1/g2/mse records additionally embed their
# own pins, which the strict current validators compare to the live tree.
_G1 = (
    "tests/python/vector_matmul_capability_evidence.py",
    "tests/python/test_vulkan_mul_broadcast.py",
    "tests/python/test_vulkan_vector_matrix.py",
)
_G2 = (
    "tests/python/general_matmul_capability_evidence.py",
    "tests/python/general_matmul_cases.py",
    "tests/python/vector_matmul_capability_evidence.py",
)
_MSE = (
    "tests/python/mse_capability_evidence.py",
    "tests/python/mse_autograd_cases.py",
    "tests/python/composed_evidence_common.py",
    "tests/python/vector_matmul_capability_evidence.py",
    "tools/vulkan_wrapper_pytest.py",
    "tools/capture_vulkan_composed_evidence.py",
)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes(root: Path, rels) -> dict[str, str]:
    root = Path(root)
    return {rel: file_sha(root / rel) for rel in sorted(rels)}


def build_closure(root: Path) -> list[str]:
    """Sorted relative paths of every file that feeds the extension build."""
    root = Path(root)
    found: set[str] = set()
    for directory in BUILD_INPUT_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                found.add(path.relative_to(root).as_posix())
    for rel in BUILD_INPUT_FILES:
        if (root / rel).is_file():
            found.add(rel)
    for pattern in BUILD_INPUT_GLOBS:
        for path in root.glob(pattern):
            if path.is_file():
                found.add(path.relative_to(root).as_posix())
    return sorted(found)


def _harness_modules(root: Path) -> tuple[str, ...]:
    base = Path(root) / "tests/python"
    return tuple(
        sorted(
            p.relative_to(root).as_posix()
            for p in base.glob("*.py")
            if not p.name.startswith("test_")
        )
    )


def family_controls(root: Path, family: str) -> list[str]:
    declarations = ("tools/vulkan_capability_declarations.py",
                    "tools/vulkan_reduction_publication.py")
    if family == "g1":
        extra = _G1
    elif family == "g2":
        extra = _G2
    elif family == "mse":
        extra = _MSE
    elif family in {"conformance", "stock_linear", "reductions"}:
        extra = _harness_modules(root) + declarations
    else:
        raise ValueError(f"unknown evidence family {family!r}")
    return sorted(set(extra) | set(GLOBAL_CONTROLS))
