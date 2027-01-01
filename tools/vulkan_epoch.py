#!/usr/bin/env python3
"""Current qualification epoch: assemble, validate, and select eligible evidence.

``docs/vulkan_current_qualification.json`` holds ONE epoch: a receipt-owned build,
the shared environment, and per-mode bundles of recaptured records. Records keep
their original formats and case names; binding lives in the envelope. A record is
*eligible* for publication only if the whole epoch validates: the build receipt
matches the live dependency closure, external identities and (in release mode) the
artifact; every bundle's environment and every record's runtime agree with the
receipted build and the bundle's mode; capture controls match; every family's case
names equal the ledger-authenticated inventory exactly; the strict current
validators accept the records against the live tree; execution facts are valid; and
the immutable semantic fields equal the historical record's.

Historical records never enter this path. If any dependency changes, validation
fails with the stale paths and the recapture instructions; nothing is demoted
silently. Without an epoch, publication fails closed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/python"))

from tools.vulkan_evidence_common import (  # noqa: E402
    build_closure, digest, family_controls, file_sha, hashes,
)
from tools.vulkan_reduction_publication import record_is_publishable  # noqa: E402

EPOCH = "docs/vulkan_current_qualification.json"
FAMILY_MODES = {
    "g1": ("async",),
    "g2": ("async", "sync"),
    "mse": ("async", "sync"),
    "conformance": ("async",),
    "stock_linear": ("async",),
    "reductions": ("async",),
    # Sync runtime observations that complete the two published matrix graph records;
    # merged into their canonical two-mode form, never published on their own.
    "graph_modes": ("sync",),
}
GRAPH_MODE_CASES = ("matrix.graph.bmm.generated", "matrix.graph.mm.generated")
MODE_FAMILIES = {
    mode: tuple(f for f, modes in FAMILY_MODES.items() if mode in modes)
    for mode in ("async", "sync")
}
SEMANTIC_KEYS = ("schema", "input_dtypes", "input_ranks", "input_shapes", "operands",
                 "output_dtype", "output_rank", "gradients", "parity", "primary_input",
                 "reverse_autograd")
ENVIRONMENT_KEYS = ("hardware", "driver", "device", "vulkan_api_version",
                    "vulkan_instance_version", "pytorch_version", "pytorch_git_revision")
RUNTIME_INFORMATIONAL = frozenset({"checkout_head", "extension_path"})
EXECUTION_COUNTERS = frozenset({"compute_dispatches", "explicit_transfers", "fallbacks",
                                "vulkan_copies"})
EPOCH_KEYS = {"schema_version", "epoch_id", "environment", "build_receipt", "modes"}
BUNDLE_KEYS = {"schema_version", "mode", "receipt_digest", "environment", "runtime_identity",
               "command", "families", "digest"}
FAMILY_KEYS = {"controls", "inventory", "record_digests", "records"}
_MISSING = object()
_VALIDATED: dict = {}


class EpochError(ValueError):
    pass


def epoch_path(root: Path) -> Path:
    return Path(root) / EPOCH


def load_epoch(root: Path) -> dict | None:
    path = epoch_path(root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise EpochError("current qualification epoch is unreadable") from error


def controls_family(family: str) -> str:
    return "conformance" if family == "graph_modes" else family


def compute_epoch_id(environment: dict, receipt_digest: str, controls: dict) -> str:
    return digest({"environment": environment, "receipt": receipt_digest, "controls": controls})


def _controls_summary(modes: dict) -> dict:
    return {mode: {family: body["controls"] for family, body in bundle["families"].items()}
            for mode, bundle in modes.items()}


def assemble(receipt: dict, bundles: dict[str, dict]) -> dict:
    """Combine a receipt and both mode bundles into an epoch document (unvalidated)."""
    modes = {mode: bundles[mode] for mode in sorted(bundles)}
    environment = bundles["async"]["environment"]
    return {
        "schema_version": 1,
        "epoch_id": compute_epoch_id(environment, receipt["digest"], _controls_summary(modes)),
        "environment": environment,
        "build_receipt": receipt,
        "modes": modes,
    }


def _stale_help(error: Exception) -> str:
    return (f"{error}. Recapture with: tools/vulkan_build_receipt.py (fresh receipt-owned build), "
            "then tools/capture_vulkan_epoch.py once per mode, then "
            "tools/vulkan_epoch.py assemble; historical records cannot substitute.")


def _import_validators(root: Path):
    sys.path.insert(0, str(Path(root) / "tests/python"))
    import tools.validate_vulkan_capabilities as validator
    from general_matmul_capability_evidence import validate_general_matmul_evidence
    from mse_capability_evidence import validate_mse_evidence

    return validator, validate_general_matmul_evidence, validate_mse_evidence


def validate_epoch(root: Path = ROOT, epoch: dict | None = None, *, release: bool = False,
                   ledger: dict | None = None, history: bool = True,
                   check_external: bool = True) -> dict:
    """Offline validation. Raises EpochError with an actionable message; returns a summary."""
    from tools import vulkan_build_receipt as receipts
    from tools.vulkan_evidence_ledger import (
        PIN_KEYS, family_names, history_groups, load_ledger, verify_ledger,
    )

    root = Path(root)
    epoch = epoch if epoch is not None else load_epoch(root)
    if epoch is None:
        raise EpochError("no current qualification epoch exists")
    if not isinstance(epoch, dict) or set(epoch) != EPOCH_KEYS or epoch["schema_version"] != 1:
        raise EpochError("epoch has an unsupported shape")
    receipt = epoch["build_receipt"]
    try:
        receipt_status = receipts.validate_receipt(receipt, root, release=release,
                                                   check_external=check_external)
    except ValueError as error:
        raise EpochError(_stale_help(error)) from error
    ledger = ledger if ledger is not None else load_ledger(root)
    if history:
        try:
            verify_ledger(root, ledger, frozen=False)
        except ValueError as error:
            raise EpochError(f"historical evidence is not authentic: {error}") from error
    if set(epoch["modes"]) != {"async", "sync"}:
        raise EpochError("epoch must carry exactly the async and sync mode bundles")
    environment = epoch["environment"]
    for mode, bundle in epoch["modes"].items():
        if set(bundle) != BUNDLE_KEYS or bundle["schema_version"] != 1 or bundle["mode"] != mode:
            raise EpochError(f"{mode}: malformed mode bundle")
        if bundle["digest"] != digest({k: v for k, v in bundle.items() if k != "digest"}):
            raise EpochError(f"{mode}: bundle digest does not match its content")
        if bundle["receipt_digest"] != receipt["digest"]:
            raise EpochError(f"{mode}: bundle is not bound to the epoch build receipt")
        if bundle["environment"] != environment:
            raise EpochError(f"{mode}: environment differs between modes; environments are not interchangeable")
        runtime = bundle["runtime_identity"]
        if (runtime.get("extension_sha256") != receipt["extension"]["sha256"]
                or runtime.get("execution_mode") != mode):
            raise EpochError(f"{mode}: runtime identity is not the receipted build in this mode")
        if environment != {key: runtime.get(key) for key in ENVIRONMENT_KEYS}:
            raise EpochError(f"{mode}: environment does not match the bundle's measured runtime identity")
        if (runtime.get("pytorch_version") != receipt["torch"]["version"]
                or runtime.get("pytorch_git_revision") != receipt["torch"]["git_revision"]):
            raise EpochError(f"{mode}: runtime Torch identity differs from the build receipt")
        if set(bundle["families"]) != set(MODE_FAMILIES[mode]):
            raise EpochError(f"{mode}: families {sorted(bundle['families'])} differ from the required "
                             f"{sorted(MODE_FAMILIES[mode])}")
    if epoch["epoch_id"] != compute_epoch_id(environment, receipt["digest"], _controls_summary(epoch["modes"])):
        raise EpochError("epoch id does not match its preimage")

    validator, validate_g2, validate_mse = _import_validators(root)
    historical = history_groups(root)
    counts = {}
    for mode, bundle in sorted(epoch["modes"].items()):
        for family, body in sorted(bundle["families"].items()):
            label = f"{mode}:{family}"
            if not isinstance(body, dict) or set(body) != FAMILY_KEYS:
                raise EpochError(f"{label}: malformed family bundle")
            if family == "graph_modes":
                authenticated = sorted(GRAPH_MODE_CASES)
            else:
                authenticated = family_names(ledger, family, "async" if family == "reductions" else mode)
            records = body["records"]
            if body["inventory"] != authenticated or sorted(records) != authenticated:
                missing = sorted(set(authenticated) - set(records))[:5]
                unexpected = sorted(set(records) - set(authenticated))[:5]
                raise EpochError(f"{label}: case names differ from the authenticated inventory "
                                 f"(missing {missing}, unexpected {unexpected})")
            if set(body["record_digests"]) != set(records) or any(
                    digest(records[n]) != d for n, d in body["record_digests"].items()):
                raise EpochError(f"{label}: record digest mismatch")
            if hashes(root, family_controls(root, controls_family(family))) != body["controls"]:
                raise EpochError(_stale_help(EpochError(f"{label}: capture controls changed")))
            if family == "graph_modes":
                _validate_graph_modes(records, epoch, root)
            else:
                _validate_family(family, mode, records, root, validator, validate_g2, validate_mse)
                _bind_record_runtime(label, family, records, bundle["runtime_identity"], PIN_KEYS)
                _validate_execution(label, records)
                _check_semantic_parity(label, family, mode, records, historical)
            counts[label] = len(records)
    _validate_graph_records(epoch, root)
    return {"epoch_id": epoch["epoch_id"], "records": counts, "artifact": receipt_status["artifact"]}


def _validate_family(family, mode, records, root, validator, validate_g2, validate_mse):
    try:
        if family == "g1":
            validator.validate_vector_matmul_evidence(records, root, require_complete=True)
        elif family == "g2":
            validate_g2(records, root, require_complete=True)
        elif family == "mse":
            validate_mse(records, root, require_complete=True)
        elif family == "stock_linear":
            validator.validate_stock_linear_route_evidence(records)
        elif family == "reductions":
            from reduction_capability_evidence import validate_reduction_evidence

            validate_reduction_evidence(records, scope="family")
        elif family == "conformance":
            # The same strict domain contracts the generator applies to these witnesses.
            validator.validate_convolution_evidence(records, require_complete=True)
            validator.validate_tensor_list_evidence(records, require_complete=True)
    except ValueError as error:
        raise EpochError(_stale_help(EpochError(f"{mode}:{family}: {error}"))) from error
    for name, record in records.items():
        if not isinstance(record, dict) or record.get("parity") is not True:
            raise EpochError(f"{mode}:{family}:{name}: not an executed parity witness")


def _bind_record_runtime(label, family, records, runtime, pin_keys) -> None:
    """Every record that carries a runtime identity must be the bundle's build, device and mode.

    Capture HEAD and extension path stay informational. A record from another mode
    or build cannot ride in this bundle even with refreshed digests.
    """
    key = pin_keys.get(family)
    if key is None:
        return
    keys = (set(runtime) - RUNTIME_INFORMATIONAL)
    for name, record in records.items():
        recorded = record[key]["runtime_identity"]
        for field in sorted(keys):
            if str(recorded.get(field)) != str(runtime[field]):
                raise EpochError(f"{label}:{name}: record runtime {field!r} differs from the bundle's "
                                 "measured build/device/mode; records from another mode or build "
                                 "cannot be published here")


def _validate_execution(label, records) -> None:
    """Execution facts must be well-formed; no silent CPU fallback is ever valid."""
    for name, record in records.items():
        execution = record.get("execution") if isinstance(record, dict) else None
        if execution is None:
            continue
        if not isinstance(execution, dict) or not EXECUTION_COUNTERS <= set(execution):
            raise EpochError(f"{label}:{name}: malformed execution counters")
        for field, value in execution.items():
            if field == "mode":
                continue
            if type(value) is not int or value < 0:
                raise EpochError(f"{label}:{name}: execution counter {field!r} is not a non-negative integer")
        if execution["fallbacks"] != 0:
            raise EpochError(f"{label}:{name}: execution recorded a CPU fallback")
        readback = record.get("control_readback")
        if readback is not None:
            _validate_control_readback(label, name, execution, readback)


def _validate_control_readback(label, name, execution, readback) -> None:
    """Control-only readback accounting: every explicit transfer is a declared scalar read.

    Mirrors the capture-time accounting (one 8-byte Long sizing count and/or one Bool NaN
    control per read), so legitimate control readbacks stay valid while an unaccounted
    transfer does not.
    """
    fields = {"bool_scalars", "sizing_long_scalars", "sizing_bytes", "bool_bytes",
              "synchronized_before_read"}
    if not isinstance(readback, dict) or set(readback) != fields:
        raise EpochError(f"{label}:{name}: malformed control readback accounting")
    counts = [readback["bool_scalars"], readback["sizing_long_scalars"]]
    if (any(type(v) is not int or v < 0 for v in counts)
            or readback["sizing_bytes"] != 8 * readback["sizing_long_scalars"]
            or readback["bool_bytes"] != readback["bool_scalars"]
            or readback["synchronized_before_read"] is not True):
        raise EpochError(f"{label}:{name}: inconsistent control readback accounting")
    if execution["explicit_transfers"] != sum(counts):
        raise EpochError(f"{label}:{name}: explicit transfers {execution['explicit_transfers']} are not "
                         f"accounted by control readbacks {sum(counts)}")


def _check_execution_against_history(label, name, record, old) -> None:
    """Execution payload presence, shape and device-work positivity are immutable facts.

    Counter values may legitimately change; but an execution payload cannot disappear or
    appear, change its field set, or turn a device-work witness into a zero-work one.
    """
    now, then = record.get("execution", _MISSING), old.get("execution", _MISSING)
    if (now is _MISSING) != (then is _MISSING) or (now is None) != (then is None):
        raise EpochError(f"{label}:{name}: execution payload presence differs from history")
    if now in (_MISSING, None):
        return
    if set(now) != set(then):
        raise EpochError(f"{label}:{name}: execution fields differ from history")
    # Route kind is immutable: compute routes keep positive dispatches, copy-only routes keep
    # zero dispatches and positive copies. Exact counts may differ; no substitution either way.
    if (now["compute_dispatches"] > 0) != (then["compute_dispatches"] > 0):
        raise EpochError(f"{label}:{name}: device-work witness changed between work and no work "
                         "relative to history (compute dispatch route differs)")
    if then["compute_dispatches"] == 0 and then["vulkan_copies"] > 0 and now["vulkan_copies"] <= 0:
        raise EpochError(f"{label}:{name}: device-work witness changed between work and no work "
                         "relative to history (copy route lost its copy work)")
    for key in ("control_readback",):
        if (key in record) != (key in old):
            raise EpochError(f"{label}:{name}: {key} presence differs from history")


def controls_hash_sample(root: Path, family: str) -> dict:
    return hashes(root, family_controls(root, controls_family(family)))


def _validate_graph_modes(records: dict, epoch: dict, root: Path) -> None:
    async_records = epoch["modes"]["async"]["families"]["conformance"]["records"]
    for name, record in records.items():
        observation = record.get("execution_mode_observation") if set(record) == {"execution_mode_observation"} else None
        if (not isinstance(observation, dict) or set(observation) != {"execution_mode", "execution"}
                or observation["execution_mode"] != "sync"):
            raise EpochError(f"sync:graph_modes:{name}: malformed sync runtime observation")
        raw = async_records[name]["graph_autograd"].get("execution_mode_observation")
        if not raw or raw.get("execution_mode") != "async":
            raise EpochError(f"{name}: async runtime observation is missing from the conformance record")


def _validate_graph_records(epoch: dict, root: Path) -> None:
    """Strict graph-autograd contract on the canonical (merged) graph records."""
    try:
        import vulkan_conformance as vc
    except ImportError as error:
        raise EpochError("graph evidence cannot be validated without the backend test package") from error
    records = merge_graph_modes(epoch, epoch["modes"]["async"]["families"]["conformance"]["records"])
    for name in sorted(vc.GRAPH_AUTOGRAD_REQUIRED_CASES):
        try:
            vc.validate_graph_autograd_record(name, records[name])
        except (ValueError, KeyError) as error:
            raise EpochError(f"{name}: graph evidence is not valid: {error}") from error


def merge_graph_modes(epoch: dict, records: dict) -> dict:
    """Canonical two-mode form of the matrix graph records: async+sync observations bound."""
    sync = epoch["modes"]["sync"]["families"]["graph_modes"]["records"]
    merged = dict(records)
    for name in GRAPH_MODE_CASES:
        record = json.loads(json.dumps(records[name]))
        payload = record["graph_autograd"]
        observation = payload.pop("execution_mode_observation")
        payload["execution_modes"] = [
            {"execution_mode": "async", "execution": observation["execution"]},
            {"execution_mode": "sync", "execution": sync[name]["execution_mode_observation"]["execution"]},
        ]
        merged[name] = record
    return merged


def _check_semantic_parity(label, family, mode, records, historical):
    group_mode = "async" if family == "reductions" else mode
    previous = {}
    for group in historical.values():
        if group["family"] == family and group["mode"] == group_mode:
            previous.update(group["records"])
    for name, record in records.items():
        old = previous[name]
        _check_execution_against_history(label, name, record, old)
        for key in SEMANTIC_KEYS:
            if record.get(key, _MISSING) != old.get(key, _MISSING):
                raise EpochError(f"{label}:{name}: immutable semantic field {key!r} differs from history; "
                                 "a recapture may not narrow or change operand, dtype, rank or AD scope")


def _stat_signature(paths) -> list:
    signature = []
    for path in paths:
        try:
            stat = Path(path).stat()
            signature.append((str(path), stat.st_size, stat.st_mtime_ns))
        except OSError:
            signature.append((str(path), None, None))
    return signature


def _fingerprint(root: Path, epoch: dict, release: bool) -> str:
    """Live inputs the cached RECORD replay reads; receipt/external identities are never cached."""
    from tools.vulkan_evidence_ledger import HISTORICAL_FILES, LEDGER

    root = Path(root)
    controls = sorted({p for family in epoch["modes"]["async"]["families"]
                       for p in family_controls(root, controls_family(family))}
                      | {p for family in epoch["modes"]["sync"]["families"]
                         for p in family_controls(root, controls_family(family))})
    history = {rel: file_sha(root / rel) for rel in (*HISTORICAL_FILES.values(), LEDGER)}
    artifact = Path(epoch["build_receipt"]["extension"]["path"])
    torch_lib = Path(__import__("torch").__file__).resolve().parent / "lib"
    return digest({
        "root": str(root.resolve()), "release": release, "epoch": file_sha(epoch_path(root)),
        "closure": hashes(root, build_closure(root)), "controls": hashes(root, controls),
        "history": history,
        "artifact": file_sha(artifact) if artifact.is_file() else None,
        "torch_libs": _stat_signature(sorted(torch_lib.glob("lib*.so*"))),
    })


def eligible_records(root: Path, *, mode: str = "async", include_pending: bool = False,
                     release: bool = False, required: bool = False) -> dict | None:
    """Selection boundary: records the manifest may cite. None when no epoch exists
    (raises when ``required``: publication fails closed without current receipts).
    ``include_pending`` exposes diagnostic records, not publication authorization.
    """
    epoch = load_epoch(root)
    if epoch is None:
        if required:
            raise EpochError("no current qualification epoch exists; publication fails closed "
                             "(historical records cannot be published as current)")
        return None
    # The receipt, its configuration and EVERY external identity (compiler, Python, shader
    # tools, Torch libraries and headers, dynamic dependencies, the artifact) are re-checked
    # on every call, never cached. Only the expensive record replay below is cached, keyed by
    # the live inputs it actually reads (tree, controls, history, epoch file, artifact).
    from tools import vulkan_build_receipt as receipts

    try:
        receipts.validate_receipt(epoch["build_receipt"], root, release=release)
    except ValueError as error:
        raise EpochError(_stale_help(error)) from error
    key = _fingerprint(root, epoch, release)
    if _VALIDATED.get(str(Path(root).resolve())) != key:
        validate_epoch(root, epoch, release=release)
        _VALIDATED[str(Path(root).resolve())] = key
    merged: dict = {}
    for family, body in epoch["modes"][mode]["families"].items():
        merged.update({name: record for name, record in body["records"].items()
                       if (include_pending and family != "graph_modes")
                       or record_is_publishable(family, name, record)})
    if mode == "async":
        merged.pop("graph_modes", None)
        return merge_graph_modes(epoch, merged)
    return merged


def release_requested() -> bool:
    return os.environ.get("VULKAN_EVIDENCE_RELEASE") == "1"


def current_coverage(root: Path, *, required: bool = False) -> dict | None:
    """Async eligible coverage in the shape the generator/validator already consume."""
    return eligible_records(root, mode="async", release=release_requested(), required=required)


def sync_records(root: Path, family: str, *, required: bool = False) -> dict | None:
    epoch = load_epoch(root)
    if epoch is None:
        if required:
            raise EpochError("no current qualification epoch exists; publication fails closed")
        return None
    eligible_records(root, release=release_requested())  # validates the whole epoch first
    return dict(epoch["modes"]["sync"]["families"][family]["records"])


def evidence_basis(root: Path, case_names) -> tuple[list[dict], list[str]]:
    """Per-entry basis grouped by family AND identical mode set, plus the common modes.

    A case's modes are exactly the modes in which a bundle holds its record (the two
    matrix graph cases also hold their sync observation); cases with different mode
    sets are never merged into one item, so no case is credited with a mode it lacks.
    """
    epoch = load_epoch(root)
    if epoch is None:
        return [], []
    eligible_records(root, required=True, release=release_requested())
    groups: dict[tuple, list[str]] = {}
    common: set[str] | None = None
    for name in sorted(case_names):
        found = [(mode, family) for mode, bundle in epoch["modes"].items()
                 for family, body in bundle["families"].items()
                 if name in body["records"]
                 and record_is_publishable(family, name, body["records"][name])
                 and family != "graph_modes"]
        if name in GRAPH_MODE_CASES:
            found.append(("sync", "conformance"))  # the sync observation completes the record
        if not found:
            raise EpochError(f"{name}: witness case has no eligible epoch record")
        families = {f for _, f in found}
        if len(families) != 1:
            raise EpochError(f"{name}: case appears in several families")
        modes = tuple(sorted({m for m, _ in found}))
        common = set(modes) if common is None else common & set(modes)
        groups.setdefault((next(iter(families)), modes), []).append(name)
    basis = [{"epoch": epoch["epoch_id"], "family": family, "modes": list(modes), "cases": cases}
             for (family, modes), cases in sorted(groups.items())]
    return basis, sorted(common or [])


def live_qualify(root: Path, mode: str, *, loaded=None, runtime=None) -> dict:
    """Per-mode live qualification, run in its OWN process on the device.

    The process must have been started with the receipt-owned build first on
    PYTHONPATH and the matching execution mode. It checks the loaded artifact against
    the receipt and compares the measured runtime to that mode's bundle (everything
    except checkout HEAD and extension path). One process can only vouch for its own
    mode; run once per mode.
    """
    from tools import vulkan_build_receipt as receipts

    epoch = load_epoch(root)
    if epoch is None:
        raise EpochError("no current qualification epoch exists")
    validate_epoch(root, epoch, release=True)
    if loaded is None:
        import pytorch_vulkan

        loaded = (pytorch_vulkan._C.__file__, pytorch_vulkan.__file__, pytorch_vulkan._C.execution_mode())
    extension, package, process_mode = loaded
    try:
        receipts.verify_loaded(epoch["build_receipt"], extension, package)
    except ValueError as error:
        raise EpochError(str(error)) from error
    if process_mode != mode:
        raise EpochError(f"this process runs in {process_mode} mode; live qualification of {mode} "
                         "needs its own process")
    if runtime is None:
        from vector_matmul_capability_evidence import runtime_identity

        runtime = runtime_identity(root)
    recorded = epoch["modes"][mode]["runtime_identity"]
    for field in sorted(set(recorded) - RUNTIME_INFORMATIONAL):
        if str(runtime.get(field)) != str(recorded[field]):
            raise EpochError(f"live {field!r} differs from the {mode} bundle's captured identity")
    return {"mode": mode, "epoch_id": epoch["epoch_id"], "live": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    assemble_cmd = sub.add_parser("assemble")
    assemble_cmd.add_argument("--receipt", type=Path, required=True)
    assemble_cmd.add_argument("--async-bundle", type=Path, required=True)
    assemble_cmd.add_argument("--sync-bundle", type=Path, required=True)
    validate_cmd = sub.add_parser("validate")
    validate_cmd.add_argument("--release", action="store_true")
    validate_cmd.add_argument("--live-mode", choices=("async", "sync"))
    args = parser.parse_args()
    try:
        if args.command == "assemble":
            target = epoch_path(ROOT)
            if target.exists():
                print("an epoch already exists; replacing it requires an explicit archive step")
                return 1
            receipt = json.loads(args.receipt.read_text())
            bundles = {"async": json.loads(args.async_bundle.read_text()),
                       "sync": json.loads(args.sync_bundle.read_text())}
            epoch = assemble(receipt, bundles)
            summary = validate_epoch(ROOT, epoch, release=True)
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(epoch, indent=1, sort_keys=True) + "\n")
            os.replace(temporary, target)
            print("epoch published:", json.dumps(summary, sort_keys=True))
            return 0
        if args.live_mode:
            print("live qualification:", json.dumps(live_qualify(ROOT, args.live_mode), sort_keys=True))
            return 0
        summary = validate_epoch(ROOT, release=args.release)
        print("epoch valid:", json.dumps(summary, sort_keys=True))
        return 0
    except (EpochError, ValueError) as error:
        print(f"epoch validation failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
