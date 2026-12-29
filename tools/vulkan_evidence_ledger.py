#!/usr/bin/env python3
"""Authenticate immutable historical evidence records.

The ledger (``docs/vulkan_evidence_ledger.json``) records, for every record in the
three historical coverage files, its canonical payload digest and where it came
from. Pinned families (g1, g2, MSE) carry their capture-time source identity; the
ledger stores a verified ``source_snapshot_commit`` (a git commit whose files hash
to exactly those pins) and ``capture_head`` only as informational provenance,
because the recorded checkout HEAD is not necessarily a matching source tree.

Historical semantic replay never compares old pins to the live tree. It exports
the verified snapshot and runs the snapshot's *own* validator against the
unmodified records in an isolated interpreter, so the old oracle sees exactly the
sources it originally pinned. A historical record can never make a capability
current; only the epoch store can (``tools/vulkan_epoch.py``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.vulkan_evidence_common import canonical, digest, file_sha  # noqa: E402

LEDGER = "docs/vulkan_evidence_ledger.json"
HISTORICAL_FILES = {
    "coverage": "docs/vulkan_coverage.json",
    "g2sync": "docs/vulkan_general_matmul_sync_coverage.json",
    "msesync": "docs/vulkan_mse_sync_coverage.json",
}
PIN_KEYS = {
    "g1": "vector_matmul_evidence",
    "g2": "general_matmul_evidence",
    "mse": "mse_autograd_evidence",
}
FAMILY_PREFIX = {"g1": "g1.", "g2": "g2.", "mse": "mse-ad."}


def _git(root: Path, *args: str, check: bool = True) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          check=check).stdout


def stock_linear_names(root: Path) -> set[str]:
    sys.path.insert(0, str(root))
    from tools.vulkan_capability_declarations import STOCK_LINEAR_ROUTE_CASES

    return {case["name"] for case in STOCK_LINEAR_ROUTE_CASES}


def classify(filekey: str, name: str, stock: set[str]) -> tuple[str, str]:
    """Return (family, mode) for a historical record."""
    if filekey == "g2sync":
        return "g2", "sync"
    if filekey == "msesync":
        return ("mse", "sync") if name.startswith("mse-ad.") else ("other_sync_mse", "sync")
    for family, prefix in FAMILY_PREFIX.items():
        if name.startswith(prefix):
            return family, "async"
    if name.startswith("reductions-expansion."):
        return "reductions", "async"
    return ("stock_linear" if name in stock else "conformance"), "async"


def load_history(root: Path) -> dict[str, dict]:
    return {key: json.loads((Path(root) / rel).read_text()) for key, rel in HISTORICAL_FILES.items()}


def history_groups(root: Path) -> dict[str, dict]:
    """group id -> {file, family, mode, records: {name: payload}} from the live files."""
    stock = stock_linear_names(root)
    groups: dict[str, dict] = {}
    for filekey, records in load_history(root).items():
        for name, payload in records.items():
            family, mode = classify(filekey, name, stock)
            gid = f"{family}@{filekey}"
            group = groups.setdefault(gid, {"file": HISTORICAL_FILES[filekey], "family": family,
                                            "mode": mode, "records": {}})
            group["records"][name] = payload
    return groups


def _pin_identity(family: str, payload: dict) -> tuple[dict, dict]:
    evidence = payload[PIN_KEYS[family]]
    return evidence["source_identity"], evidence["runtime_identity"]


def _blob_matches(root: Path, commit: str, pins: dict[str, str], cache: dict) -> bool:
    for rel, expected in pins.items():
        key = (commit, rel)
        if key not in cache:
            result = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{rel}"],
                                    capture_output=True)
            cache[key] = hashlib.sha256(result.stdout).hexdigest() if result.returncode == 0 else None
        if cache[key] != expected:
            return False
    return True


def run_frozen(root: Path, commit: str, family: str, coverage_file: Path,
               scratch: Path | None = None) -> str:
    """Run the snapshot's own validator on the records; return its one-line verdict."""
    with tempfile.TemporaryDirectory(dir=scratch) as export:
        archive = subprocess.Popen(["git", "-C", str(root), "archive", commit], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", export], stdin=archive.stdout, check=True)
        archive.wait()
        code = f"""
import json, sys
from pathlib import Path
export = {export!r}
sys.path[:0] = [export, export + "/tests/python"]
family, prefix = {family!r}, {FAMILY_PREFIX[family]!r}
records = {{k: v for k, v in json.load(open({str(coverage_file)!r})).items() if k.startswith(prefix)}}
root = Path(export)
if family == "g1":
    import tools.validate_vulkan_capabilities as v
    v.validate_vector_matmul_evidence(records, root, require_complete=True)
elif family == "g2":
    from general_matmul_capability_evidence import validate_general_matmul_evidence as f
    f(records, root, require_complete=True)
else:
    from mse_capability_evidence import validate_mse_evidence as f
    f(records, root, require_complete=True)
print("FROZEN PASS", family, len(records))
"""
        result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                                cwd=export)
        if result.returncode != 0 or "FROZEN PASS" not in result.stdout:
            tail = (result.stdout + result.stderr).strip().splitlines()[-1:]
            raise ValueError(f"frozen {family} validation at {commit[:8]} failed: {tail}")
        return result.stdout.strip()


def _first_parent_commits(root: Path) -> list[str]:
    return _git(root, "rev-list", "--first-parent", "--reverse", "HEAD").decode().split()


def _origin_commits(root: Path, rel: str, digests: dict[str, str]) -> dict[str, str]:
    """First first-parent commit at which each record carries exactly its ledger digest."""
    origin: dict[str, str] = {}
    log = _git(root, "log", "--first-parent", "--reverse", "--format=%H", "--", rel).decode().split()
    for commit in log:
        result = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{rel}"],
                                capture_output=True)
        if result.returncode != 0:
            continue
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            continue
        for name, want in digests.items():
            if name not in origin and name in data and digest(data[name]) == want:
                origin[name] = commit
        if len(origin) == len(digests):
            break
    return origin


def build_ledger(root: Path = ROOT, *, scratch: Path | None = None) -> dict:
    import torch

    root = Path(root)
    groups = history_groups(root)
    commits = _first_parent_commits(root)
    blob_cache: dict = {}
    out_groups = {}
    for gid in sorted(groups):
        group = groups[gid]
        records = {name: digest(payload) for name, payload in sorted(group["records"].items())}
        entry = {"file": group["file"], "family": group["family"], "mode": group["mode"],
                 "records": records}
        if group["family"] in PIN_KEYS:
            identities = {canonical(_pin_identity(group["family"], p)[0]) for p in group["records"].values()}
            heads = {_pin_identity(group["family"], p)[1]["checkout_head"] for p in group["records"].values()}
            modes = {_pin_identity(group["family"], p)[1]["execution_mode"] for p in group["records"].values()}
            if len(identities) != 1 or modes != {group["mode"]}:
                raise ValueError(f"{gid}: records do not share one pin map and mode")
            pins = json.loads(identities.pop())
            matches = [c for c in commits if _blob_matches(root, c, pins, blob_cache)]
            snapshot = None
            for commit in matches:
                try:
                    run_frozen(root, commit, group["family"], root / group["file"], scratch)
                except ValueError:
                    continue
                snapshot = commit
                break
            if snapshot is None:
                raise ValueError(f"{gid}: no all-pins snapshot with a working frozen validator")
            entry.update({
                "identity_state": "pinned", "capture_head": sorted(heads)[0],
                "source_snapshot_commit": snapshot,
                "snapshot_pins_matched": f"{len(pins)}/{len(pins)}",
                "snapshot_candidates": len(matches),
                "pins_sha256": digest(pins),
            })
        else:
            entry["identity_state"] = "absent"
            origin = _origin_commits(root, group["file"], records)
            if len(origin) != len(records):
                raise ValueError(f"{gid}: records without a git origin commit")
            entry["payload_origin_commit"] = dict(sorted(origin.items()))
        out_groups[gid] = entry
    return {
        "schema_version": 1,
        "reference_environment": {"torch_version": torch.__version__,
                                  "torch_git_revision": str(torch.version.git_version)},
        "files": {rel: {"sha256": file_sha(root / rel), "records": len(json.loads((root / rel).read_text()))}
                  for rel in HISTORICAL_FILES.values()},
        "groups": out_groups,
    }


def load_ledger(root: Path = ROOT) -> dict:
    try:
        return json.loads((Path(root) / LEDGER).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("evidence ledger is unavailable") from error


# Recorded in history, but the PyTorch feature they exercise no longer exists, so
# no new evidence can contain them. The ledger itself keeps their records.
RETIRED_CASES = {
    "reductions-expansion.prod-named": "PyTorch 2.16 removed named tensors",
    "reductions-expansion.prod-named-out": "PyTorch 2.16 removed named tensors",
}


def family_names(ledger: dict, family: str, mode: str, *,
                 include_retired: bool = False) -> list[str]:
    """Authenticated case-name inventory for a family and mode.

    Replays of historical epochs pass ``include_retired``: those epochs hold them."""
    names: set[str] = set()
    for group in ledger["groups"].values():
        if group["family"] == family and group["mode"] == mode:
            names |= set(group["records"])
    return sorted(names if include_retired else names - set(RETIRED_CASES))


def verify_ledger(root: Path = ROOT, ledger: dict | None = None, *, frozen: bool = True,
                  scratch: Path | None = None) -> dict:
    """Fail closed on any tampered, missing, extra or unauthenticated historical record."""
    import torch

    root = Path(root)
    ledger = ledger if ledger is not None else load_ledger(root)
    if set(ledger) != {"schema_version", "reference_environment", "files", "groups"} or ledger["schema_version"] != 1:
        raise ValueError("evidence ledger has an unsupported shape")
    for rel, expected in ledger["files"].items():
        if file_sha(root / rel) != expected["sha256"]:
            raise ValueError(f"{rel}: historical evidence file differs from the ledger")
    live = history_groups(root)
    if set(live) != set(ledger["groups"]):
        raise ValueError("historical record groups differ from the ledger")
    commits_seen = 0
    cache: dict = {}
    for gid, group in ledger["groups"].items():
        records = live[gid]["records"]
        if set(records) != set(group["records"]):
            added = sorted(set(records) - set(group["records"]))[:3]
            removed = sorted(set(group["records"]) - set(records))[:3]
            raise ValueError(f"{gid}: record set differs from ledger (added {added}, removed {removed})")
        for name, want in group["records"].items():
            if digest(records[name]) != want:
                raise ValueError(f"{gid}: {name}: payload differs from the ledger digest")
        if group["identity_state"] == "pinned":
            family = group["family"]
            pins = {_pin_identity(family, p)[0] and json.dumps(_pin_identity(family, p)[0], sort_keys=True)
                    for p in records.values()}
            if len(pins) != 1:
                raise ValueError(f"{gid}: records no longer share one pin map")
            pin_map = json.loads(pins.pop())
            if digest(pin_map) != group["pins_sha256"]:
                raise ValueError(f"{gid}: embedded pins differ from the ledger")
            commit = group["source_snapshot_commit"]
            if _git(root, "cat-file", "-t", commit, check=False).strip() != b"commit":
                raise ValueError(f"{gid}: snapshot commit {commit[:8]} is unavailable; failing closed")
            if not _blob_matches(root, commit, pin_map, cache):
                raise ValueError(f"{gid}: snapshot {commit[:8]} does not match the embedded pins")
            if frozen:
                if ledger["reference_environment"] != {"torch_version": torch.__version__,
                                                       "torch_git_revision": str(torch.version.git_version)}:
                    raise ValueError(f"{gid}: semantic replay needs the recorded PyTorch reference; "
                                     "history is authenticated as bytes only in this environment")
                run_frozen(root, commit, family, root / group["file"], scratch)
                commits_seen += 1
        else:
            for name, commit in group["payload_origin_commit"].items():
                if _git(root, "cat-file", "-t", commit, check=False).strip() != b"commit":
                    raise ValueError(f"{gid}: {name}: origin commit unavailable; failing closed")
    return {"groups": len(ledger["groups"]), "records": sum(len(g["records"]) for g in ledger["groups"].values()),
            "frozen_runs": commits_seen}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    verify = sub.add_parser("verify")
    verify.add_argument("--no-frozen", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            target = ROOT / LEDGER
            if target.exists():
                print("ledger already exists; the ledger is append-only history and is not regenerated")
                return 1
            ledger = build_ledger(ROOT)
            target.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
            print(f"wrote {LEDGER}: {sum(len(g['records']) for g in ledger['groups'].values())} records, "
                  f"{len(ledger['groups'])} groups")
            return 0
        summary = verify_ledger(ROOT, frozen=not args.no_frozen)
        print("historical evidence authenticated:", json.dumps(summary, sort_keys=True))
        return 0
    except (ValueError, subprocess.CalledProcessError) as error:
        print(f"historical evidence verification failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
