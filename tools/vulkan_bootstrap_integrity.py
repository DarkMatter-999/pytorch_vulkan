"""Pure bootstrap provenance integrity, NOT semantic or live qualification.

Administrative only: measured capture must never import this module. Historical
git facts and present artifact/content bindings do not establish numerical truth.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from tools.vulkan_evidence_common import canonical, digest, family_controls, hashes
from tools.vulkan_build_receipt import RECEIPT_KEYS, validate_receipt
from tools.vulkan_epoch import (
    EPOCH_KEYS, BUNDLE_KEYS, FAMILY_KEYS, ENVIRONMENT_KEYS, RUNTIME_INFORMATIONAL,
    MODE_FAMILIES, GRAPH_MODE_CASES, compute_epoch_id, controls_family,
)
from tools.vulkan_evidence_ledger import PIN_KEYS, family_names

JSONDoc = dict[str, Any]
MODES = ("async", "sync")
SIDECAR = "docs/vulkan_bootstrap_provenance.json"
EPOCH_PATH = "docs/vulkan_current_qualification.json"
# This migration's independently git-authenticated version-1 case-name authority;
# not a freshness pin on the live ledger's serialization or checker implementation.
INVENTORY_ORIGIN_V1 = "90461da4ee8a6e2b097bfa1bb7ac0770563a737a"
RUNTIME_KEYS_V1 = frozenset(ENVIRONMENT_KEYS) | RUNTIME_INFORMATIONAL | {
    "extension_sha256", "execution_mode",
}
# Version-1 historical wire inventory, not a current semantic validator.
HISTORICAL_CONTROLS = (
    "tools/vulkan_wrapper_pytest.py", "tools/capture_vulkan_composed_evidence.py",
    "python/pytorch_vulkan/__init__.py", "CMakeLists.txt",
    "tools/run_vulkan_qualification.py", "tools/validate_vulkan_bootstrap_provenance.py",
)
HISTORICAL_OUTPUTS = (
    "docs/vulkan_coverage.json", "docs/vulkan_mse_sync_coverage.json",
    "docs/vulkan_composed_matmul_coverage.json", "docs/vulkan_capabilities.json",
    "docs/vulkan_general_matmul_sync_coverage.json", "docs/vulkan_workload_coverage.json",
)
MODEL_INVENTORY_V1 = tuple("g3." + name for name in (
    "mixed-down-up", "mixed-input-shared", "mse-parameter-hvp", "mutation-down",
    "mutation-input", "mutation-shared", "output-first", "sgd-none", "sgd-zero"))
MSE_INVENTORY_V1 = tuple(sorted(
    f"mse-ad.{kind}-{reduction}-{selection}.{api}"
    for kind in ("scalar", "ordinary", "broadcast", "expanded-upstream", "empty")
    for reduction in ("none", "mean", "sum")
    for selection in ("input", "target", "both") for api in ("functional", "module")))
# Exact pure version-1 measured model contract. Task 3 owns sampling/execution
# and must not import this administrative module. Original model source pins
# are additional required keys. Epoch controls remain independently mandatory
# in _epoch_integrity, NOT redundantly pinned as unrelated model dependencies.
MODEL_EXECUTION_PATHS_V1 = frozenset({
    "tools/capture_vulkan_model_evidence.py", "tools/vulkan_model_capture.py",
    # Direct measured hashing/serialization and receipt-owned loaded enforcement.
    "tools/vulkan_build_receipt.py", "tools/vulkan_evidence_common.py",
})
ADMINISTRATIVE_PATHS = frozenset({
    "tools/vulkan_bootstrap_integrity.py", "tools/vulkan_model_qualification.py",
    "tools/vulkan_bootstrap_replace.py", "tools/run_vulkan_qualification.py",
    "tools/validate_vulkan_bootstrap_provenance.py",
    "tools/vulkan_epoch.py", "tools/vulkan_evidence_ledger.py", "tools/validate_vulkan_capabilities.py",
})


def _fields(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"{label}: wrong fields")


def _version(value, version, label):
    if type(value) is not int or value != version:
        raise ValueError(f"{label}: unsupported schema version")


def _hex(value, length=64):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{%d}" % length, value) is None:
        raise ValueError("malformed hash/object identity")


def _raw_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise ValueError(f"required input/artifact unavailable: {path}") from error


def _absolute(value):
    if (type(value) is not str or not value.startswith("/") or "\x00" in value
            or any(p in {"", ".", ".."} for p in value.split("/")[1:])):
        raise ValueError("unsafe/noncanonical absolute path")
    return Path(value)


def _relative(value):
    if (type(value) is not str or not value or "\x00" in value
            or any(p in {"", ".", ".."} for p in value.split("/"))):
        raise ValueError("unsafe/noncanonical relative path")
    return value


def _identity(identity, label):
    _fields(identity, {"path", "sha256"}, label)
    _absolute(identity["path"])
    _hex(identity["sha256"])


def _models(mode):
    return [name + "." + mode for name in MODEL_INVENTORY_V1]


def _old_command(command, mode):
    if (type(command) is not list or len(command) != 8
            or any(type(x) is not str or not x for x in command)
            or command[2:7] != ["--mode", mode, "--device", "vk:0", "--output"]):
        raise ValueError("historical capture command mismatch")
    _absolute(command[0])
    _absolute(command[-1])
    script = command[1]
    if script != "tools/capture_vulkan_composed_evidence.py" and (
            not script.startswith("/") or not script.endswith("/tools/capture_vulkan_composed_evidence.py")):
        raise ValueError("historical capture entrypoint mismatch")


def _old_runtime(record, mode, extension, *, mse=False):
    try:
        runtime = record["mse_autograd_evidence"]["runtime_identity"] if mse else record["runtime_identity"]
        if (runtime["execution_mode"] != mode or runtime["extension_path"] != extension["path"]
                or runtime["extension_sha256"] != extension["sha256"]):
            raise ValueError("historical record runtime mismatch")
    except (KeyError, TypeError) as error:
        raise ValueError("historical record runtime missing") from error


def _transition(sidecar):
    """Preserve the two existing narrow schema-1 transition contracts, never widen."""
    names = set(sidecar) & {"artifact_transition", "baseline_migration"}
    if len(names) > 1:
        raise ValueError("mutually exclusive historical transitions")
    if not names:
        return None
    name = names.pop()
    value = sidecar[name]
    shared = {"schema_version", "kind", "new_extension", "source_delta",
              "receipt_sha256", "capture_source_identity"}
    if name == "artifact_transition":
        _fields(value, shared | {"baseline_manifest_sha256", "old_extension_sha256"}, name)
        if value["kind"] != "contiguous-bool-transfer":
            raise ValueError("wrong artifact transition kind")
        _hex(value["baseline_manifest_sha256"])
        _hex(value["old_extension_sha256"])
        if value["old_extension_sha256"] == value["new_extension"]["sha256"]:
            raise ValueError("artifact transition must change artifact")
        paths = {"src/vulkan_transfer.cpp"}
    else:
        _fields(value, shared | {"measurement_policy", "predecessor", "control_delta"}, name)
        if (value["kind"] != "fresh-baseline-epoch"
                or value["measurement_policy"] != "not-preserved-new-epoch"):
            raise ValueError("wrong baseline migration kind/policy")
        old = value["predecessor"]
        _fields(old, {"sidecar_sha256", "manifest_sha256", "extension_sha256", "source_identity", "outputs"}, name)
        for key in ("sidecar_sha256", "manifest_sha256", "extension_sha256"):
            _hex(old[key])
        for key, keys in (("source_identity", HISTORICAL_CONTROLS), ("outputs", HISTORICAL_OUTPUTS)):
            _fields(old[key], keys, name)
            for sha in old[key].values():
                _hex(sha)
        if old["extension_sha256"] == value["new_extension"]["sha256"]:
            raise ValueError("baseline migration must change artifact")
        paths = {"src/vulkan_compute.cpp", "src/vulkan_compute.h", "src/vulkan/shaders/glsl/broadcast.comp",
                 "src/vulkan/shaders/generated/reduction_indexing_spv.h",
                 "src/vulkan/shaders/generated/reduction_indexing_spv.sha256", "src/vulkan_transfer.cpp"}
        _fields(value["control_delta"], {"tools/run_vulkan_qualification.py",
                                         "tools/validate_vulkan_bootstrap_provenance.py"}, name)
        _deltas(value["control_delta"], changed=True)
    _version(value["schema_version"], 1, name)
    _fields(value["source_delta"], paths, name)
    _deltas(value["source_delta"], changed=True)
    _identity(value["new_extension"], name)
    _fields(value["receipt_sha256"], MODES, name)
    for sha in value["receipt_sha256"].values():
        _hex(sha)
    if (value["new_extension"] != sidecar["extension"]
            or value["capture_source_identity"] != sidecar["source_identity"]):
        raise ValueError("transition differs from historical provenance")
    return value


def _deltas(mapping, *, changed=False):
    for delta in mapping.values():
        _fields(delta, {"before", "after"}, "divergence")
        for sha in delta.values():
            _hex(sha)
        if changed and delta["before"] == delta["after"]:
            raise ValueError("transition must change inputs")


def _git(root, *arguments):
    guidance = ("git history unavailable; fetch required 44d2e83 predecessor and 90461da "
                "inventory history or deepen an affected shallow clone")
    try:
        result = subprocess.run(["git", *arguments], cwd=root, capture_output=True)
    except OSError as error:
        raise ValueError(guidance) from error
    if result.returncode:
        raise ValueError(guidance + ": " + result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def _git_id(root, expression):
    value = _git(root, "rev-parse", "--verify", expression).decode("ascii").strip()
    _hex(value, 40)
    return value


def authenticate_predecessor(root: Path, raw: bytes, *, origin_commit: str,
                             attempts: dict[str, Path] | None = None) -> JSONDoc:
    """Authenticate original git bytes, optionally rereading recovery-copy attempts.

    ``attempts`` names input locations; descriptor paths come from authenticated
    original commands, not those recovery locations. None makes NO raw-file claim.
    """
    _hex(origin_commit, 40)
    sidecar = strict_json(raw)
    keys = {"schema_version", "entry_point", "source_identity", "extension", "outputs", "captures"}
    keys |= set(sidecar) & {"artifact_transition", "baseline_migration"}
    _fields(sidecar, keys, "historical provenance")
    _version(sidecar["schema_version"], 1, "historical provenance")
    if sidecar["entry_point"] != "wrapper-first":
        raise ValueError("historical entrypoint mismatch")
    _fields(sidecar["source_identity"], HISTORICAL_CONTROLS, "historical controls")
    _fields(sidecar["outputs"], HISTORICAL_OUTPUTS, "historical outputs")
    _identity(sidecar["extension"], "historical extension")
    _fields(sidecar["captures"], MODES, "historical captures")
    for mode, capture in sidecar["captures"].items():
        _fields(capture, {"command", "mse_record_ids", "model_record_ids"}, "historical capture")
        _old_command(capture["command"], mode)
        if capture["mse_record_ids"] != list(MSE_INVENTORY_V1) or capture["model_record_ids"] != _models(mode):
            raise ValueError("historical capture inventory mismatch")
    transition = _transition(sidecar)
    receipts = {}
    if attempts is not None:
        _fields(attempts, MODES, "retained attempts")
        for mode, path in attempts.items():
            receipt_raw = _read(Path(path) / "receipt.json")
            receipt = strict_json(receipt_raw)
            # First link is deliberately checked BEFORE comparing the sidecar to git.
            if receipt.get("source_identity") != sidecar["source_identity"]:
                raise ValueError(f"{mode}: receipt-to-sidecar mismatch")
            receipts[mode] = (receipt_raw, receipt)
    expected = _git_id(root, "44d2e83^{commit}")
    supplied = _git_id(root, origin_commit + "^{commit}")
    if supplied != origin_commit or origin_commit != expected:
        raise ValueError("predecessor authentication mismatch: wrong original commit")
    tree = _git_id(root, origin_commit + "^{tree}")
    maps = {}
    for group, key in (("controls", "source_identity"), ("outputs", "outputs")):
        maps[group] = {}
        for path, sha in sidecar[key].items():
            _hex(sha)
            blob = _git_id(root, origin_commit + ":" + path)
            payload = _git(root, "cat-file", "blob", blob)
            if _raw_sha(payload) != sha:
                raise ValueError(f"sidecar-to-git mismatch: {path}")
            maps[group][path] = {"sha256": sha, "git_blob": blob}
    blob = _git_id(root, origin_commit + ":" + SIDECAR)
    if _git(root, "cat-file", "blob", blob) != raw:
        raise ValueError("predecessor authentication mismatch: raw sidecar differs from original git blob")
    # Actual historical selected payloads, not just their declarations.
    historical = {path: strict_json(_git(root, "cat-file", "blob", maps["outputs"][path]["git_blob"]))
                  for path in HISTORICAL_OUTPUTS[:3]}
    all_models = historical[HISTORICAL_OUTPUTS[2]]
    _fields(all_models, {"schema_version", "records"}, "historical models")
    _version(all_models["schema_version"], 1, "historical models")
    if sorted(all_models["records"]) != sorted(_models("async") + _models("sync")):
        raise ValueError("historical model inventory mismatch")
    for mode, coverage_path in zip(MODES, HISTORICAL_OUTPUTS[:2]):
        coverage = historical[coverage_path]
        if sorted(key for key in coverage if key.startswith("mse-ad.")) != list(MSE_INVENTORY_V1):
            raise ValueError("historical MSE inventory mismatch")
        for key in MSE_INVENTORY_V1:
            _old_runtime(coverage[key], mode, sidecar["extension"], mse=True)
        for key in _models(mode):
            _old_runtime(all_models["records"][key], mode, sidecar["extension"])
    facts = {}
    for mode, (receipt_raw, receipt) in receipts.items():
        _fields(receipt, {"schema_version", "entry_point", "mode", "command", "source_identity",
                          "extension", "outputs", "mse_record_ids", "model_record_ids"}, "historical receipt")
        _version(receipt["schema_version"], 1, "historical receipt")
        if (receipt["entry_point"] != "wrapper-first" or receipt["mode"] != mode
                or receipt["extension"] != sidecar["extension"]
                or any(receipt[k] != v for k, v in sidecar["captures"][mode].items())):
            raise ValueError("historical attempt differs from original capture")
        _fields(receipt["outputs"], {"mse.json", "models.json"}, "historical outputs")
        payloads = {name: _read(Path(attempts[mode]) / name) for name in receipt["outputs"]}
        output_hashes = {name: _raw_sha(payload) for name, payload in payloads.items()}
        if output_hashes != receipt["outputs"]:
            raise ValueError("historical attempt output hash mismatch")
        mse, models = (strict_json(payloads[n]) for n in ("mse.json", "models.json"))
        _fields(models, {"schema_version", "records"}, "historical attempt models")
        _version(models["schema_version"], 1, "historical attempt models")
        if sorted(mse) != list(MSE_INVENTORY_V1) or sorted(models["records"]) != _models(mode):
            raise ValueError("historical attempt inventory mismatch")
        historical_mse = historical[HISTORICAL_OUTPUTS[0 if mode == "async" else 1]]
        # Canonical JSON comparison preserves decoded numeric/bool types, unlike
        # Python equality (1 == 1.0 == True). Raw descriptor hashes above remain
        # SHA256 of the exact supplied bytes, independent of this payload check.
        if (canonical(mse) != canonical({key: historical_mse[key] for key in MSE_INVENTORY_V1})
                or canonical(models["records"]) != canonical({key: all_models["records"][key] for key in _models(mode)})):
            raise ValueError("historical attempt payload differs from git-authenticated original records")
        for key, record in mse.items():
            _old_runtime(record, mode, receipt["extension"], mse=True)
        for record in models["records"].values():
            _old_runtime(record, mode, receipt["extension"])
        if transition and _raw_sha(receipt_raw) != transition["receipt_sha256"][mode]:
            raise ValueError("historical transition receipt binding mismatch")
        facts[mode] = {"path": receipt["command"][-1], "receipt_sha256": _raw_sha(receipt_raw),
                       "outputs": output_hashes}
    sha = _raw_sha(raw)
    return {"path": f"docs/vulkan_bootstrap_archive/{sha}.json", "sha256": sha, "size": len(raw),
            "origin_commit": origin_commit, "origin_tree": tree, "sidecar_blob": blob,
            **maps, "attempts": facts}


@dataclass(frozen=True)
class BootstrapCandidate:
    pointer: JSONDoc
    predecessor: bytes
    envelope: JSONDoc


def strict_json(data: bytes) -> JSONDoc:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    try:
        result = json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                            parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid UTF-8 JSON") from error
    if type(result) is not dict:
        raise ValueError("JSON document must be an object")
    # Also rejects finite-syntax numbers which overflow Python's float.
    json.dumps(result, allow_nan=False)
    return result


def encode_document(document: JSONDoc) -> bytes:
    if type(document) is not dict:
        raise ValueError("JSON document must be an object")
    return (json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True,
                       allow_nan=False) + "\n").encode("utf-8")


def content_id(document: JSONDoc, field: str) -> str:
    body = {key: value for key, value in document.items() if key != field}
    json.dumps(body, allow_nan=False)
    return hashlib.sha256(canonical(body)).hexdigest()


def _safe_input(root, relative):
    """Canonical authority files cannot be redirected through symlink aliases."""
    _relative(relative)
    current = Path(root)
    for part in relative.split("/"):
        current = current / part
        if current.is_symlink():
            raise ValueError(f"unsafe symlink input: {relative}")
    return current


def _epoch_ref(value):
    _fields(value, {"path", "sha256", "epoch_id"}, "epoch binding")
    if value["path"] != EPOCH_PATH:
        raise ValueError("noncanonical epoch path")
    _hex(value["sha256"])
    _hex(value["epoch_id"])


def _model_ref(value):
    _fields(value, {"path", "sha256", "content_id"}, "model binding")
    _hex(value["sha256"])
    _hex(value["content_id"])
    if value["path"] != f"docs/vulkan_model_qualification/{value['content_id']}.json":
        raise ValueError("noncanonical content-addressed model path")


def _pointer_shape(pointer):
    _fields(pointer, {"schema_version", "migration", "current", "selections", "publication_observations"}, "pointer")
    _version(pointer["schema_version"], 2, "pointer")
    _fields(pointer["current"], {"epoch", "build_receipt_digest", "model", "controls"}, "current")
    _epoch_ref(pointer["current"]["epoch"])
    _model_ref(pointer["current"]["model"])
    _hex(pointer["current"]["build_receipt_digest"])


def load_candidate(root: Path, provenance: Path | None = None) -> BootstrapCandidate:
    root = Path(root).resolve()
    path = Path(provenance) if provenance is not None else Path(SIDECAR)
    if not path.is_absolute():
        path = _safe_input(root, path.as_posix())
    elif path.is_symlink():
        raise ValueError("unsafe symlink provenance")
    pointer = strict_json(_read(path))
    _pointer_shape(pointer)
    migration = pointer["migration"]
    _fields(migration, {"schema_version", "kind", "predecessor", "divergence"}, "migration")
    predecessor = migration["predecessor"]
    _fields(predecessor, {"path", "sha256", "size", "origin_commit", "origin_tree", "sidecar_blob",
                          "controls", "outputs", "attempts"}, "predecessor")
    _hex(predecessor["sha256"])
    if predecessor["path"] != f"docs/vulkan_bootstrap_archive/{predecessor['sha256']}.json":
        raise ValueError("noncanonical predecessor archive path")
    raw = _read(_safe_input(root, predecessor["path"]))
    if _raw_sha(raw) != predecessor["sha256"]:
        raise ValueError("predecessor archive raw digest mismatch")
    model = pointer["current"]["model"]
    model_raw = _read(_safe_input(root, model["path"]))
    if _raw_sha(model_raw) != model["sha256"]:
        raise ValueError("model raw digest mismatch")
    return BootstrapCandidate(pointer, raw, strict_json(model_raw))


def _hash_map(value, root, label, *, expected=None):
    if type(value) is not dict or not value:
        raise ValueError(f"{label}: empty/malformed dependency map")
    if expected is not None and set(value) != set(expected):
        raise ValueError(f"{label}: dependency inventory mismatch")
    for path, sha in value.items():
        _relative(path)
        _hex(sha)
        if _raw_sha(_read(_safe_input(root, path))) != sha:
            raise ValueError(f"{label}: dependency changed: {path}")


def _environment(environment, label):
    _fields(environment, ENVIRONMENT_KEYS, label)
    if any(type(value) is not str or not value.strip() for value in environment.values()):
        raise ValueError(f"{label}: expected nonempty string values")
    if environment["device"] != "vk:0":
        raise ValueError(f"{label}: wrong device")
    _hex(environment["pytorch_git_revision"], 40)


def _runtime_shape(runtime, label):
    """Production runtime v1 structure only: no installed-Torch/hardware probe.

    Matches vector_matmul_capability_evidence.runtime_identity's field set and
    composed_evidence_common.validate_runtime's structural portion. The latter
    remains a strict semantic/reference authority in Task 4, never imported here.
    Informational fields are exempt from equality, NOT from presence/shape checks.
    """
    _fields(runtime, RUNTIME_KEYS_V1, label + " runtime")
    if any(type(value) is not str or not value.strip() for value in runtime.values()):
        raise ValueError(f"{label}: expected nonempty runtime strings")
    _environment({key: runtime[key] for key in ENVIRONMENT_KEYS}, label + " runtime environment")
    if runtime["execution_mode"] not in MODES:
        raise ValueError(f"{label}: wrong runtime mode")
    _hex(runtime["extension_sha256"])
    _hex(runtime["checkout_head"], 40)
    _absolute(runtime["extension_path"])


def _runtime(runtime, expected, label):
    _runtime_shape(runtime, label)
    _runtime_shape(expected, label + " authority")
    keys = RUNTIME_KEYS_V1 - RUNTIME_INFORMATIONAL
    if any(runtime[key] != expected[key] for key in keys):
        raise ValueError(f"{label}: runtime identity mismatch")


def _standing_predecessor(root, candidate):
    migration = candidate.pointer["migration"]
    _fields(migration, {"schema_version", "kind", "predecessor", "divergence"}, "migration")
    _version(migration["schema_version"], 1, "migration")
    if migration["kind"] != "authenticated-bootstrap-model-envelope":
        raise ValueError("unsupported migration kind")
    declared = migration["predecessor"]
    _fields(declared, {"path", "sha256", "size", "origin_commit", "origin_tree", "sidecar_blob",
                       "controls", "outputs", "attempts"}, "predecessor")
    actual = authenticate_predecessor(root, candidate.predecessor, origin_commit=declared.get("origin_commit"))
    _fields(declared, actual, "predecessor")
    if type(declared["size"]) is not int:
        raise ValueError("malformed predecessor size")
    for key, value in actual.items():
        if key != "attempts" and declared[key] != value:
            raise ValueError(f"predecessor authentication mismatch: {key}")
    _fields(declared["attempts"], MODES, "committed historical attempts")
    sidecar = strict_json(candidate.predecessor)
    transition = _transition(sidecar)
    for mode, facts in declared["attempts"].items():
        _fields(facts, {"path", "receipt_sha256", "outputs"}, "committed attempt")
        if facts["path"] != sidecar["captures"][mode]["command"][-1]:
            raise ValueError("committed attempt path differs from original capture")
        _hex(facts["receipt_sha256"])
        _fields(facts["outputs"], {"mse.json", "models.json"}, "committed attempt outputs")
        for sha in facts["outputs"].values():
            _hex(sha)
        if transition and facts["receipt_sha256"] != transition["receipt_sha256"][mode]:
            raise ValueError("committed historical transition receipt binding mismatch")
    divergence = migration["divergence"]
    _fields(divergence, {"controls", "outputs"}, "divergence")
    for group in ("controls", "outputs"):
        _fields(divergence[group], actual[group], "divergence " + group)
        _deltas(divergence[group])
        for path, delta in divergence[group].items():
            if delta["before"] != actual[group][path]["sha256"]:
                raise ValueError("divergence before differs from authenticated history")
            # 'after' is a publication observation, NEVER a standing freshness pin.
    return actual


def _receipt_integrity(root, receipt):
    _fields(receipt, RECEIPT_KEYS, "build receipt")
    _version(receipt["schema_version"], 1, "build receipt")
    if receipt["source_root"] != str(root):
        raise ValueError("build receipt source root differs from current root")
    build = _absolute(receipt["build_dir"])
    if not build.is_dir():
        raise ValueError("receipt-owned build directory unavailable")
    package = receipt["package_source"]
    _fields(package, {"path", "sha256", "tree_sha256"}, "receipt package")
    _absolute(package["path"])
    if package["path"] != str((build / "pytorch_vulkan/__init__.py").resolve()):
        raise ValueError("recorded package path is not the receipt-owned package")
    if _raw_sha(_read(package["path"])) != package["sha256"]:
        raise ValueError("recorded package bytes differ from receipt")
    extension = receipt["extension"]
    _fields(extension, {"path", "sha256", "size", "dynamic_dependencies"}, "receipt extension")
    artifact = _absolute(extension["path"])
    if (artifact.parent != build / "pytorch_vulkan" or not artifact.name.startswith("_C.")
            or not artifact.name.endswith(".so")):
        raise ValueError("recorded extension is not the receipt-owned output")
    if type(extension["size"]) is not int or extension["size"] < 0:
        raise ValueError("malformed extension size")
    # Reuse the unchanged API with its honest narrow flags. No toolchain, Torch,
    # dependency-loader probe or CPU replay is performed by this invocation.
    try:
        status = validate_receipt(receipt, root, release=True, check_torch=False, check_external=False)
    except OSError as error:
        raise ValueError("required build receipt input/artifact unavailable") from error
    if artifact.stat().st_size != extension["size"] or status["artifact"] != "verified":
        raise ValueError("extension artifact size/verification mismatch")
    return status


def _epoch_inventories_v1(root):
    commit = _git_id(root, "90461da^{commit}")
    if commit != INVENTORY_ORIGIN_V1:
        raise ValueError("version-1 epoch inventory origin mismatch")
    blob = _git_id(root, commit + ":docs/vulkan_evidence_ledger.json")
    ledger = strict_json(_git(root, "cat-file", "blob", blob))
    _fields(ledger, {"schema_version", "reference_environment", "files", "groups"}, "version-1 inventory ledger")
    _version(ledger["schema_version"], 1, "version-1 inventory ledger")
    inventories = {
        mode: {family: (sorted(GRAPH_MODE_CASES) if family == "graph_modes" else
                        family_names(ledger, family, "async" if family == "reductions" else mode,
                                     include_retired=True))
               for family in MODE_FAMILIES[mode]}
        for mode in MODES
    }
    for families in inventories.values():
        for names in families.values():
            if not names or any(type(name) is not str or not name for name in names):
                raise ValueError("version-1 authenticated inventory is malformed/empty")
    return inventories


def _epoch_integrity(root, reference):
    raw = _read(_safe_input(root, EPOCH_PATH))
    if _raw_sha(raw) != reference["sha256"]:
        raise ValueError("current epoch raw digest mismatch")
    epoch = strict_json(raw)
    _fields(epoch, EPOCH_KEYS, "epoch")
    _version(epoch["schema_version"], 1, "epoch")
    _fields(epoch["modes"], MODES, "epoch modes")
    _environment(epoch["environment"], "epoch environment")
    receipt = epoch["build_receipt"]
    status = _receipt_integrity(root, receipt)
    inventories = _epoch_inventories_v1(root)
    controls = {}
    for mode, bundle in epoch["modes"].items():
        _fields(bundle, BUNDLE_KEYS, "epoch bundle")
        _version(bundle["schema_version"], 1, "epoch bundle")
        _environment(bundle["environment"], "epoch bundle environment")
        if (bundle["mode"] != mode or bundle["receipt_digest"] != receipt["digest"]
                or bundle["environment"] != epoch["environment"]
                or bundle["digest"] != content_id(bundle, "digest")):
            raise ValueError("epoch bundle mode/receipt/environment/digest mismatch")
        runtime = bundle["runtime_identity"]
        _runtime_shape(runtime, "epoch bundle")
        if (runtime.get("execution_mode") != mode
                or runtime.get("extension_sha256") != receipt["extension"]["sha256"]
                or {key: runtime.get(key) for key in ENVIRONMENT_KEYS} != epoch["environment"]
                or runtime.get("pytorch_version") != receipt["torch"]["version"]
                or runtime.get("pytorch_git_revision") != receipt["torch"]["git_revision"]):
            raise ValueError("epoch runtime identity mismatch")
        _fields(bundle["families"], MODE_FAMILIES[mode], "epoch families")
        controls[mode] = {}
        for family, body in bundle["families"].items():
            _fields(body, FAMILY_KEYS, "epoch family")
            _hash_map(body["controls"], root, "epoch family controls",
                      expected=family_controls(root, controls_family(family)))
            controls[mode][family] = body["controls"]
            records = body["records"]
            expected_names = inventories[mode][family]
            if (type(records) is not dict or sorted(records) != expected_names
                    or type(body["inventory"]) is not list or body["inventory"] != expected_names):
                raise ValueError("epoch family actual record inventory mismatch")
            if family == "mse" and body["inventory"] != list(MSE_INVENTORY_V1):
                raise ValueError("epoch MSE inventory mismatch")
            if family == "graph_modes" and body["inventory"] != sorted(GRAPH_MODE_CASES):
                raise ValueError("epoch graph-mode inventory mismatch")
            if body["record_digests"] != {key: digest(rec) for key, rec in records.items()}:
                raise ValueError("epoch actual record digest mismatch")
            for key, rec in records.items():
                if type(rec) is not dict:
                    raise ValueError("epoch record must be an object")
                pin = PIN_KEYS.get(family)
                if pin:
                    evidence = rec.get(pin)
                    if type(evidence) is not dict:
                        raise ValueError("epoch record evidence missing")
                    _runtime(evidence.get("runtime_identity"), runtime, f"{mode}:{family}:{key}")
                    _hash_map(evidence.get("source_identity"), root, "epoch embedded source pins")
    expected_id = compute_epoch_id(epoch["environment"], receipt["digest"], controls)
    if epoch["epoch_id"] != expected_id or reference["epoch_id"] != expected_id:
        raise ValueError("epoch ID/preimage mismatch")
    return epoch, status


def _historical_source_paths(root, predecessor):
    blob = predecessor["outputs"]["docs/vulkan_composed_matmul_coverage.json"]["git_blob"]
    records = strict_json(_git(root, "cat-file", "blob", blob))["records"]
    inventories = [set(record["source_identity"]) for record in records.values()]
    if not inventories or any(paths != inventories[0] for paths in inventories):
        raise ValueError("historical version-1 model source inventory conflicts")
    return inventories[0]


def _model_integrity(root, candidate, epoch, source_paths):
    pointer, envelope = candidate.pointer, candidate.envelope
    _fields(envelope, {"schema_version", "content_id", "inventory", "epoch", "build_receipt_digest",
                       "captures", "document"}, "envelope")
    _version(envelope["schema_version"], 1, "envelope")
    inventory = envelope["inventory"]
    _fields(inventory, {"schema_version", "scenario_ids"}, "model inventory")
    _version(inventory["schema_version"], 1, "model inventory")
    if inventory["scenario_ids"] != list(MODEL_INVENTORY_V1):
        raise ValueError("model scenario inventory mismatch")
    reference = pointer["current"]["model"]
    if (envelope["content_id"] != content_id(envelope, "content_id")
            or reference["content_id"] != envelope["content_id"]
            or reference["sha256"] != _raw_sha(encode_document(envelope))):
        raise ValueError("model raw/content binding mismatch")
    if (envelope["epoch"] != pointer["current"]["epoch"]
            or envelope["build_receipt_digest"] != epoch["build_receipt"]["digest"]
            or pointer["current"]["build_receipt_digest"] != envelope["build_receipt_digest"]):
        raise ValueError("model epoch/build receipt binding mismatch")
    document = envelope["document"]
    _fields(document, {"schema_version", "records"}, "model document")
    _version(document["schema_version"], 1, "model document")
    records = document["records"]
    _fields(records, _models("async") + _models("sync"), "model actual records")
    dependencies = pointer["current"]["controls"]
    _hash_map(dependencies, root, "model execution dependencies")
    required = set(source_paths) | MODEL_EXECUTION_PATHS_V1
    if set(dependencies) != required or set(dependencies) & ADMINISTRATIVE_PATHS:
        raise ValueError("model execution dependency inventory differs from version 1 or pins administrative code")
    _fields(envelope["captures"], MODES, "model captures")
    output_paths = []
    for mode, capture in envelope["captures"].items():
        _fields(capture, {"schema_version", "entry_point", "mode", "device", "argv", "cwd", "interpreter",
                          "requested_async_execution", "epoch", "build_receipt_digest", "package", "extension",
                          "environment", "runtime_identity", "dependencies_before", "dependencies_after",
                          "outputs", "record_digests"}, "model capture receipt")
        _version(capture["schema_version"], 1, "model capture receipt")
        _environment(capture["environment"], "model capture environment")
        if (capture["entry_point"] != "wrapper-first" or capture["mode"] != mode or capture["device"] != "vk:0"
                or capture["requested_async_execution"] != ("1" if mode == "async" else "0")
                or capture["cwd"] != str(root)):
            raise ValueError("model capture entrypoint/mode/device/cwd mismatch")
        interpreter = str(_absolute(capture["interpreter"]))
        argv = capture["argv"]
        if type(argv) is not list or len(argv) != 10:
            raise ValueError("model capture argv mismatch")
        output = str(_absolute(argv[-1]))
        expected = [interpreter, str(root / "tools/capture_vulkan_model_evidence.py"),
                    "--epoch", str(root / EPOCH_PATH), "--mode", mode, "--device", "vk:0", "--output", output]
        if argv != expected or not Path(output).is_relative_to(root / ".superpowers"):
            raise ValueError("model capture argv/output mismatch")
        output_paths.append(output)
        if (capture["epoch"] != envelope["epoch"] or capture["build_receipt_digest"] != envelope["build_receipt_digest"]
                or capture["environment"] != epoch["environment"]
                or capture["dependencies_before"] != dependencies or capture["dependencies_after"] != dependencies):
            raise ValueError("model capture epoch/environment/dependencies mismatch")
        for key, receipt_key in (("package", "package_source"), ("extension", "extension")):
            _identity(capture[key], "capture " + key)
            identity = {k: epoch["build_receipt"][receipt_key][k] for k in ("path", "sha256")}
            if capture[key] != identity:
                raise ValueError("model capture package/extension identity mismatch")
        runtime = epoch["modes"][mode]["runtime_identity"]
        _runtime(capture["runtime_identity"], runtime, "model capture")
        selected = {key: records[key] for key in _models(mode)}
        expected_digests = {key: digest(rec) for key, rec in selected.items()}
        if capture["record_digests"] != expected_digests:
            raise ValueError("model capture actual record digest mismatch")
        _fields(capture["outputs"], {"models.json"}, "model capture outputs")
        expected_raw = _raw_sha(encode_document({"schema_version": 1, "records": selected}))
        if capture["outputs"]["models.json"] != expected_raw:
            raise ValueError("model capture serialized output digest mismatch")
        for key, record in selected.items():
            if (type(record) is not dict or type(record.get("scenario")) is not dict
                    or record["scenario"].get("id") != key.rsplit(".", 1)[0]):
                raise ValueError("model record scenario/key mismatch")
            _runtime(record.get("runtime_identity"), runtime, "model record")
            _hash_map(record.get("source_identity"), root, "model embedded source pins", expected=source_paths)
    if len(set(output_paths)) != 2:
        raise ValueError("model captures must be distinct mode attempts")


def validate_integrity(root: Path, candidate: BootstrapCandidate) -> JSONDoc:
    """Standing structure/content/artifact check. NEVER numerical qualification.

    Raw retained attempts are intentionally not read; publication must call
    authenticate_predecessor with those inputs and separately qualify semantics.
    """
    root = Path(root).resolve()
    # Apply the strict JSON value contract to in-memory inputs too.
    strict_json(encode_document(candidate.pointer))
    strict_json(encode_document(candidate.envelope))
    _pointer_shape(candidate.pointer)
    predecessor = _standing_predecessor(root, candidate)
    observations = candidate.pointer["publication_observations"]
    _fields(observations, {"schema_version", "ledger", "manifest"}, "publication observations")
    _version(observations["schema_version"], 1, "publication observations")
    for key, path in (("ledger", "docs/vulkan_evidence_ledger.json"), ("manifest", "docs/vulkan_capabilities.json")):
        _fields(observations[key], {"path", "sha256"}, "publication observation")
        if observations[key]["path"] != path:
            raise ValueError("noncanonical publication observation path")
        _hex(observations[key]["sha256"])
    epoch, status = _epoch_integrity(root, candidate.pointer["current"]["epoch"])
    _model_integrity(root, candidate, epoch, _historical_source_paths(root, predecessor))
    selections = candidate.pointer["selections"]
    _fields(selections, MODES, "selections")
    for mode, selection in selections.items():
        _fields(selection, {"mse", "models"}, "mode selections")
        mse = epoch["modes"][mode]["families"]["mse"]["records"]
        models = candidate.envelope["document"]["records"]
        if (selection["mse"] != {key: digest(mse[key]) for key in MSE_INVENTORY_V1}
                or selection["models"] != {key: digest(models[key]) for key in _models(mode)}):
            raise ValueError("selected actual record digests mismatch")
    return {"level": "integrity", "epoch_id": epoch["epoch_id"],
            "model_content_id": candidate.envelope["content_id"], "artifact": status["artifact"],
            "historical_attempts": "committed-facts-only; raw files not reread",
            "not_checked": ["installed_torch", "toolchain", "dynamic_dependencies", "cpu_replay", "live_mode"]}


def resolve_active_model(root: Path, *, provenance: Path | None = None) -> JSONDoc:
    candidate = load_candidate(root, provenance)
    validate_integrity(root, candidate)
    return candidate.envelope["document"]
