"""Temporary migration guard for 90461da; no Torch, extension or GPU imports.

Retire explicitly when a separately approved build/epoch supersedes this migration.
Never regenerate the baseline to accept a dependency change.
"""
from __future__ import annotations

import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from tools.vulkan_evidence_common import build_closure, family_controls, hashes

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("g1", "g2", "mse", "conformance", "stock_linear", "reductions")
BASELINE = ROOT / "tests/python/data/vulkan_bootstrap_90461da_controls.json"


def snapshot(root: Path) -> dict[str, dict]:
    return {"build": hashes(root, build_closure(root)),
            "families": {f: hashes(root, family_controls(root, f)) for f in FAMILIES}}


def write_baseline(root: Path, output: Path) -> None:
    """Generate only from the original commit's own closure implementation."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "90461da^{commit}"], cwd=root, text=True).strip()
    archive_bytes = subprocess.check_output(["git", "archive", commit], cwd=root)
    with tempfile.TemporaryDirectory() as directory:
        origin = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
            extract_regular_files(archive, origin)
        spec = importlib.util.spec_from_file_location(
            "_bootstrap_origin_common", origin / "tools/vulkan_evidence_common.py")
        common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(common)
        original = {"build": common.hashes(origin, common.build_closure(origin)),
                    "families": {f: common.hashes(origin, common.family_controls(origin, f))
                                 for f in FAMILIES}}
    document = {"schema_version": 1, "origin_commit": commit, "snapshot": original}
    validate_baseline(document)
    payload = json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with Path(output).open("x") as stream:
        stream.write(payload)


def validate_baseline(document):
    if (type(document) is not dict
            or document.keys() != {"schema_version", "origin_commit", "snapshot"}
            or type(document["schema_version"]) is not int or document["schema_version"] != 1
            or type(document["origin_commit"]) is not str
            or not re.fullmatch(r"[0-9a-f]{40}", document["origin_commit"])):
        raise ValueError("invalid baseline schema/origin")
    maps = document["snapshot"]
    if (type(maps) is not dict or maps.keys() != {"build", "families"}
            or type(maps["families"]) is not dict or maps["families"].keys() != set(FAMILIES)):
        raise ValueError("invalid baseline snapshot/families")
    for mapping in (maps["build"], *maps["families"].values()):
        if type(mapping) is not dict or not mapping:
            raise ValueError("invalid empty baseline map")
        for relative, value in mapping.items():
            if (type(relative) is not str or not relative or "\x00" in relative
                    or any(p in {"", ".", ".."} for p in relative.split("/"))
                    or type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value)):
                raise ValueError("invalid baseline path/hash")


def extract_regular_files(archive, root):
    """Extract checked regular members only, never links or special files."""
    for member in archive:
        name = member.name.rstrip("/") if member.isdir() else member.name
        if (not name or "\x00" in name
                or any(p in {"", ".", ".."} for p in name.split("/"))):
            raise ValueError("unsafe archive member path")
        if not member.isfile():
            continue
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.extractfile(member) as source, target.open("xb") as destination:
            shutil.copyfileobj(source, destination)


class ClosureInvarianceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        referenced = set(build_closure(ROOT))
        for family in FAMILIES:
            referenced.update(family_controls(ROOT, family))
        for relative in referenced:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)

    def test_fixture_matches_real_snapshot(self):
        actual = snapshot(self.root)
        self.assertEqual(set(actual), {"build", "families"})
        self.assertEqual(set(actual["families"]), set(FAMILIES))
        self.assertEqual(actual, snapshot(ROOT))

    def test_non_test_helper_changes_only_harness_families(self):
        before = snapshot(self.root)
        helper = self.root / "tests/python/non_test_helper.py"
        helper.write_text("# owned tempfile harness dependency\n")
        after = snapshot(self.root)
        self.assertNotEqual(before, after)
        self.assertEqual(before["build"], after["build"])
        for family in FAMILIES:
            with self.subTest(family=family):
                if family in {"conformance", "stock_linear", "reductions"}:
                    self.assertEqual(set(after["families"][family]) - set(before["families"][family]),
                                     {"tests/python/non_test_helper.py"})
                    self.assertNotEqual(before["families"][family], after["families"][family])
                else:
                    self.assertEqual(before["families"][family], after["families"][family])
        helper.unlink()  # Only our tempfile file; never delete a checkout input.
        for relative in ("tools/vulkan_bootstrap_integrity.py",
                         "tests/python/test_vulkan_bootstrap_closure.py",
                         "tests/python/data/vulkan_bootstrap_90461da_controls.json"):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("test-only addition\n")
        self.assertEqual(before, snapshot(self.root))

    def test_build_mutation_fails_equality(self):
        before = snapshot(self.root)
        source = self.root / "src/vulkan_compute.cpp"
        source.write_bytes(source.read_bytes() + b"\n// owned tempfile mutation\n")
        with self.assertRaises(AssertionError):
            self.assertEqual(before, snapshot(self.root))


class BaselineWriterTests(unittest.TestCase):
    def test_writes_origin_snapshot_exclusively(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "baseline.json"
            write_baseline(ROOT, output)
            self.assertTrue(output.is_file(), "baseline writer must create the output")
            document = json.loads(output.read_text())
            self.assertEqual(set(document), {"schema_version", "origin_commit", "snapshot"})
            self.assertEqual(document["schema_version"], 1)
            self.assertEqual(document["origin_commit"], "90461da4ee8a6e2b097bfa1bb7ac0770563a737a")
            self.assertEqual(document["snapshot"], snapshot(ROOT))
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                write_baseline(ROOT, output)
            self.assertEqual(output.read_bytes(), before)
            second = Path(directory) / "second.json"
            write_baseline(ROOT, second)
            self.assertEqual(second.read_bytes(), before)

    def test_writer_uses_archived_common_not_live_definitions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "baseline.json"
            with patch(__name__ + ".build_closure", side_effect=AssertionError("live closure used")):
                write_baseline(ROOT, output)
            self.assertTrue(output.is_file(), "archived definitions must produce the baseline")

    def test_schema_rejects_malformed_baselines(self):
        valid = {"schema_version": 1, "origin_commit": "a" * 40,
                 "snapshot": {"build": {"src/file.cpp": "b" * 64},
                              "families": {f: {"tools/control.py": "c" * 64} for f in FAMILIES}}}
        self.assertIsNone(validate_baseline(valid))
        mutations = [lambda d: d.update(schema_version=True),
                     lambda d: d.update(origin_commit="90461da"),
                     lambda d: d.update(extra=0),
                     lambda d: d["snapshot"]["families"].pop("g1"),
                     lambda d: d["snapshot"]["build"].update({"../escape": "b" * 64}),
                     lambda d: d["snapshot"]["build"].update({"src/file.cpp": "invalid"})]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                bad = copy.deepcopy(valid)
                mutate(bad)
                with self.assertRaises(ValueError):
                    validate_baseline(bad)

    def test_archive_extraction_rejects_escape_and_ignores_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("../escape", "/escape", "nested/../../escape", "nested/./file"):
                payload = io.BytesIO()
                with tarfile.open(fileobj=payload, mode="w") as archive:
                    archive.addfile(tarfile.TarInfo(name), io.BytesIO())
                with self.subTest(name=name), self.assertRaises(ValueError):
                    with tarfile.open(fileobj=io.BytesIO(payload.getvalue())) as archive:
                        extract_regular_files(archive, root)
            payload = io.BytesIO()
            with tarfile.open(fileobj=payload, mode="w") as archive:
                link = tarfile.TarInfo("link")
                link.type, link.linkname = tarfile.SYMTYPE, "/outside"
                archive.addfile(link)
                regular = tarfile.TarInfo("nested/file")
                regular.size = 4
                archive.addfile(regular, io.BytesIO(b"data"))
            with tarfile.open(fileobj=io.BytesIO(payload.getvalue())) as archive:
                extract_regular_files(archive, root)
            self.assertFalse((root / "link").exists())
            self.assertFalse((root / "link").is_symlink())
            self.assertTrue((root / "nested/file").is_file(), "regular file must be extracted")
            self.assertEqual((root / "nested/file").read_bytes(), b"data")


class MigrationBaselineTests(unittest.TestCase):
    def test_live_closure_matches_reviewed_origin_baseline(self):
        self.assertTrue(BASELINE.is_file(), "generate the original baseline once for review")
        document = json.loads(BASELINE.read_text())
        validate_baseline(document)
        self.assertEqual(document["origin_commit"], "90461da4ee8a6e2b097bfa1bb7ac0770563a737a")
        self.assertEqual(snapshot(ROOT), document["snapshot"])

    def test_current_epoch_build_and_all_bundle_controls_match(self):
        current = json.loads((ROOT / "docs/vulkan_current_qualification.json").read_text())
        actual = snapshot(ROOT)
        self.assertEqual(actual["build"], current["build_receipt"]["inputs"])
        observed = set()
        for mode, bundle in current["modes"].items():
            for family, data in bundle["families"].items():
                control_family = "conformance" if family == "graph_modes" else family
                with self.subTest(mode=mode, family=family):
                    self.assertEqual(actual["families"][control_family], data["controls"])
                observed.add(control_family)
        self.assertEqual(observed, set(FAMILIES))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-baseline":
        write_baseline(ROOT, Path(sys.argv[2]))
    else:
        unittest.main()
