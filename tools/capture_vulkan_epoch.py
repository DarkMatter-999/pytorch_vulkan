#!/usr/bin/env python3
"""Capture one execution mode of the current qualification epoch.

Run in a FRESH process, after a receipt-owned build, with the receipt-owned build
directory first on PYTHONPATH and the matching ``PYTORCH_VULKAN_ASYNC_EXECUTION``:

    PYTORCH_VULKAN_ASYNC_EXECUTION=1 PYTHONPATH=<builddir>:<root>:<root>/tests/python \
        python tools/capture_vulkan_epoch.py --mode async --receipt R.json --out A.json

The runner rejects any imported extension that is not exactly the receipted
output, refuses to run a case set whose names differ from the authenticated
ledger inventory, samples every family's capture controls BEFORE any family code
is imported or run and re-checks them after each family and at the end, executes
the declared gradient checks before recording a gradient claim, and writes a
bundle. It never touches published docs; ``tools/vulkan_epoch.py assemble``
validates bundles and publishes the epoch store.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/python"))

MODE_FAMILIES = {
    "async": ("g1", "g2", "mse", "conformance", "stock_linear", "reductions"),
    "sync": ("g2", "mse", "graph_modes"),
}
# Same constant the generation test's recapture recipe uses.
MATRIX_GRAPH_GRADIENT_CASES = frozenset({
    "matrix.graph.mm.generated", "matrix.graph.addmm.generated", "matrix.graph.bmm.generated",
})
ENVIRONMENT_KEYS = ("hardware", "driver", "device", "vulkan_api_version",
                    "vulkan_instance_version", "pytorch_version", "pytorch_git_revision")


def controls_family(family: str) -> str:
    return "conformance" if family == "graph_modes" else family


def _normalize(records: dict) -> dict:
    return json.loads(json.dumps(records, sort_keys=True))


def _record_conformance(expected: set[str]) -> dict:
    """Existing recapture recipe (generation test ``_run_all_supported_cases``), restricted
    to the authenticated conformance inventory with an exact one-to-one gate, plus the
    declared gradient checks the acceptance suite runs separately."""
    import vulkan_conformance as vc

    cases = [case for case in vc.SUPPORTED_CASES if case.name in expected]
    counts = Counter(case.name for case in cases)
    duplicated = sorted(name for name, count in counts.items() if count != 1)
    if duplicated or set(counts) != expected:
        raise ValueError(
            "conformance case inventory is not one-to-one with the ledger: "
            f"missing {sorted(expected - set(counts))[:5]}, duplicated {duplicated[:5]}")
    reverse_names = {
        "arithmetic.autograd.add-tensor", "arithmetic.autograd.add-scalar",
        "arithmetic.autograd.mul-tensor", "arithmetic.autograd.mul-scalar",
        "arithmetic.autograd.sum-default", "arithmetic.autograd.sum-dim",
        "view.view.trainable-seed", "view.reshape.copy.trainable-seed",
        "view.reshape.offset-copy.second-order",
        "cat.rank4.native-seed", "cat.offset.trainable-seed",
    }
    with vc.coverage_recording():
        for case in cases:
            convolution_context = {} if case.convolution_direction is not None else None
            graph_context = {} if case.graph_autograd_case is not None else None
            result, reference, inputs = vc.run_and_compare(
                case, return_inputs=True, convolution_context_out=convolution_context,
                graph_autograd_context_out=graph_context)
            vc.assert_result_parity(result, reference, case)
            reverse = (vc.assert_reverse_second_order(case, inputs)
                       if case.name in reverse_names else None)
            if case.check_gradients:
                # A gradient claim is recorded only after the CPU-compared backward ran.
                vc.assert_gradients(case)
            vc.mark_executed(case.name)
            vc.record_coverage(
                case, inputs, result,
                gradients=bool(case.check_gradients) or case.name in MATRIX_GRAPH_GRADIENT_CASES,
                parity=True, reverse_autograd=reverse,
                convolution_context=convolution_context,
                graph_autograd=(graph_context or {}).get("graph_autograd"))
        return vc.coverage_snapshot()


def _record_reductions() -> dict:
    import vulkan_conformance as vc

    with vc.coverage_recording():
        for case in vc.REDUCTION_QUALIFICATION_CASES:
            vc.run_reduction_qualification_case(case)
        return vc.coverage_snapshot()


def _record_graph_modes(names: list[str]) -> dict:
    """Sync runtime observations for the two matrix graph records published in both modes."""
    import vulkan_conformance as vc

    if set(names) != set(vc.MATRIX_GRAPH_MODE_OBSERVATION_CASES):
        raise ValueError("graph mode case set differs from the conformance constant")
    snapshot = _record_conformance(set(names))
    out = {}
    for name in names:
        observation = snapshot[name]["graph_autograd"].get("execution_mode_observation")
        if not observation:
            raise ValueError(f"{name}: no runtime mode observation was recorded")
        out[name] = {"execution_mode_observation": observation}
    return out


def capture_family(family: str, names: list[str], device: str) -> dict:
    if family == "g1":
        from vector_matmul_capability_evidence import capture_all_vector_matmul_cases as capture
        records = capture(device, ROOT)
    elif family == "g2":
        from general_matmul_capability_evidence import capture_all_general_matmul_cases as capture
        records = capture(device, ROOT)
    elif family == "mse":
        from mse_capability_evidence import capture_all_mse_cases as capture
        records = capture(device, ROOT)
    elif family == "stock_linear":
        from stock_linear_route_evidence import capture_all_stock_linear_routes as capture
        records = capture(device)
    elif family == "conformance":
        records = _record_conformance(set(names))
    elif family == "reductions":
        records = _record_reductions()
    elif family == "graph_modes":
        records = _record_graph_modes(names)
    else:
        raise ValueError(f"unknown family {family}")
    records = _normalize(records)
    if set(records) != set(names):
        raise ValueError(
            f"{family}: captured names differ from the ledger inventory: "
            f"missing {sorted(set(names) - set(records))[:5]}, "
            f"unexpected {sorted(set(records) - set(names))[:5]}")
    return records


def run_families(families, *, names_for, capture, sample_controls, closure_unchanged, digest):
    """Capture families with controls bound before execution and rechecked after.

    ``sample_controls(families) -> {family: {path: sha}}`` is called BEFORE any family
    code runs; the recorded controls are those pre-execution hashes, and any later
    difference (after a family, or at the end) aborts the capture.
    """
    before = sample_controls(families)
    out = {}
    for family in families:
        names = names_for(family)
        records = capture(family, names)
        if sample_controls([family])[family] != before[family]:
            raise ValueError(f"{family}: capture controls changed during capture")
        out[family] = {
            "controls": before[family],
            "inventory": names,
            "record_digests": {name: digest(records[name]) for name in names},
            "records": records,
        }
        print(f"{family}: {len(records)} records", flush=True)
    if not closure_unchanged():
        raise ValueError("source closure changed during capture")
    if sample_controls(families) != before:
        raise ValueError("capture controls changed during capture")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=sorted(MODE_FAMILIES), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="vk:0")
    args = parser.parse_args()

    from tools import vulkan_build_receipt as receipts
    from tools.vulkan_evidence_common import build_closure, digest, family_controls, hashes
    from tools.vulkan_evidence_ledger import family_names, load_ledger
    from tools.vulkan_epoch import GRAPH_MODE_CASES

    receipt = json.loads(args.receipt.read_text())
    receipts.validate_receipt(receipt, ROOT, release=True)
    families = MODE_FAMILIES[args.mode]

    def sample_controls(selected):
        return {f: hashes(ROOT, family_controls(ROOT, controls_family(f))) for f in selected}

    # Controls are sampled before the backend or any family code is imported.
    pre_import_controls = sample_controls(families)
    # Wrapper-first: the backend must import before any autograd execution.
    import pytorch_vulkan

    try:
        receipts.verify_loaded(receipt, pytorch_vulkan._C.__file__, pytorch_vulkan.__file__)
    except ValueError as error:
        raise SystemExit(str(error))
    if pytorch_vulkan._C.execution_mode() != args.mode:
        raise SystemExit(f"process execution mode is {pytorch_vulkan._C.execution_mode()}, "
                         f"requested {args.mode}")

    from vector_matmul_capability_evidence import runtime_identity

    ledger = load_ledger(ROOT)
    runtime = runtime_identity(ROOT)
    if runtime["extension_sha256"] != receipt["extension"]["sha256"] or runtime["execution_mode"] != args.mode:
        raise SystemExit("runtime identity does not match the receipted build and mode")

    def names_for(family):
        if family == "graph_modes":
            return sorted(GRAPH_MODE_CASES)
        return family_names(ledger, family, "async" if family == "reductions" else args.mode)

    def sample_with_baseline(selected):
        current = sample_controls(selected)
        if any(current[f] != pre_import_controls[f] for f in selected):
            raise ValueError("capture controls changed after the pre-import sample")
        return current

    started = time.time()
    try:
        body = run_families(
            families, names_for=names_for,
            capture=lambda family, names: capture_family(family, names, args.device),
            sample_controls=sample_with_baseline,
            closure_unchanged=lambda: hashes(ROOT, build_closure(ROOT)) == receipt["inputs"],
            digest=digest)
    except ValueError as error:
        raise SystemExit(str(error))
    bundle = {
        "schema_version": 1,
        "mode": args.mode,
        "receipt_digest": receipt["digest"],
        "environment": {key: runtime[key] for key in ENVIRONMENT_KEYS},
        "runtime_identity": runtime,
        "command": f"{' '.join(sys.argv)}",
        "families": body,
    }
    bundle["digest"] = digest({k: v for k, v in bundle.items() if k != "digest"})
    args.out.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n")
    print(f"bundle {bundle['digest']} written in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
