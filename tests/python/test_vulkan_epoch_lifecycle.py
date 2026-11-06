"""Epoch store, eligibility and manifest-basis regression tests (CPU only).

These use the real published epoch and mutate deep copies in memory. Heavy family
validators only run for the positive case; tamper cases fail at the earlier
integrity layer they target.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import vulkan_epoch  # noqa: E402
from tools import vulkan_evidence_ledger as ledger_tool  # noqa: E402
from tools.vulkan_evidence_common import digest  # noqa: E402
import tools.validate_vulkan_capabilities as validator  # noqa: E402

BASELINE = "ca08d8c97279d994a0624f86f6f22e5e00bd6535"
EXPECTED_COUNTS = {
    "async:g1": 15, "async:g2": 218, "async:mse": 90, "async:conformance": 331,
    "async:stock_linear": 84, "async:reductions": 94, "sync:g2": 218, "sync:mse": 90,
    "sync:graph_modes": 2,
}


@pytest.fixture(scope="module")
def epoch():
    loaded = vulkan_epoch.load_epoch(ROOT)
    assert loaded is not None, "no current qualification epoch has been published"
    return loaded


@pytest.fixture(scope="module")
def ledger():
    return ledger_tool.load_ledger(ROOT)


def _refresh(candidate, mode=None):
    """Recompute digests so a tamper case reaches the layer it targets."""
    for name in ([mode] if mode else list(candidate["modes"])):
        bundle = candidate["modes"][name]
        for body in bundle["families"].values():
            body["record_digests"] = {n: digest(r) for n, r in body["records"].items()}
        bundle["digest"] = digest({k: v for k, v in bundle.items() if k != "digest"})
    candidate["epoch_id"] = vulkan_epoch.compute_epoch_id(
        candidate["environment"], candidate["build_receipt"]["digest"],
        vulkan_epoch._controls_summary(candidate["modes"]))
    return candidate


def _fails(candidate, match):
    with pytest.raises(vulkan_epoch.EpochError, match=match):
        vulkan_epoch.validate_epoch(ROOT, candidate, history=False)


def test_published_epoch_is_valid_and_complete(epoch):
    summary = vulkan_epoch.validate_epoch(ROOT, epoch)
    assert summary["artifact"] == "verified"  # offline success reports its artifact status
    assert summary["records"] == EXPECTED_COUNTS
    # 1140 approved case/mode captures plus the two sync graph observations that complete
    # the published two-mode matrix graph records.
    assert sum(summary["records"].values()) == 1142


def test_case_inventory_is_exactly_the_authenticated_ledger(epoch, ledger):
    for mode, bundle in epoch["modes"].items():
        for family, body in bundle["families"].items():
            if family == "graph_modes":  # code-defined, not ledger history
                assert sorted(body["records"]) == sorted(vulkan_epoch.GRAPH_MODE_CASES)
                continue
            expected = ledger_tool.family_names(ledger, family, "async" if family == "reductions" else mode)
            assert sorted(body["records"]) == expected == body["inventory"]


def test_historical_records_cannot_be_current():
    """The pre-epoch failure is preserved: old pins do not match the changed source."""
    history = ledger_tool.load_history(ROOT)["coverage"]
    g1 = {k: v for k, v in history.items() if k.startswith("g1.")}
    with pytest.raises(ValueError, match="source identity differs"):
        validator.validate_vector_matmul_evidence(g1, ROOT, require_complete=True)


def test_pending_reduction_records_are_not_eligible_for_publication(epoch):
    eligible = vulkan_epoch.eligible_records(ROOT)
    assert not any(name.startswith("reductions-expansion.") for name in eligible)
    pending = vulkan_epoch.eligible_records(ROOT, include_pending=True)
    assert sum(name.startswith("reductions-expansion.") for name in pending) == 94


def test_stale_dependency_names_the_path_and_recapture_command(epoch):
    candidate = copy.deepcopy(epoch)
    path = "src/vulkan/operators/add.cpp"
    candidate["build_receipt"]["inputs"][path] = "0" * 64
    candidate["build_receipt"]["digest"] = digest(
        {k: v for k, v in candidate["build_receipt"].items() if k != "digest"})
    _fails(candidate, "stale: source closure changed: src/vulkan/operators/add.cpp")
    _fails(candidate, "Recapture with")


def test_tampered_record_digest_bundle_digest_or_receipt_binding(epoch):
    candidate = copy.deepcopy(epoch)
    candidate["modes"]["async"]["families"]["conformance"]["records"]["linear.forward"]["parity"] = False
    _fails(candidate, "digest does not match its content|record digest mismatch")
    candidate = copy.deepcopy(epoch)
    candidate["modes"]["sync"]["receipt_digest"] = "0" * 64
    candidate["modes"]["sync"]["digest"] = digest(
        {k: v for k, v in candidate["modes"]["sync"].items() if k != "digest"})
    _fails(candidate, "not bound to the epoch build receipt")


def test_missing_or_unexpected_case_name_is_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    body = candidate["modes"]["async"]["families"]["conformance"]
    name = sorted(body["records"])[0]
    del body["records"][name]
    _refresh(candidate)
    _fails(candidate, "differ from the authenticated inventory")
    candidate = copy.deepcopy(epoch)
    body = candidate["modes"]["async"]["families"]["conformance"]
    body["records"]["conformance.fabricated"] = copy.deepcopy(body["records"][sorted(body["records"])[0]])
    _refresh(candidate)
    _fails(candidate, "differ from the authenticated inventory")


def test_missing_mode_or_family_is_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    del candidate["modes"]["sync"]
    _fails(candidate, "exactly the async and sync")
    candidate = copy.deepcopy(epoch)
    del candidate["modes"]["async"]["families"]["g1"]
    _refresh(candidate)
    _fails(candidate, "differ from the required")


def test_environment_mismatch_between_modes_is_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    candidate["modes"]["sync"]["environment"] = {**candidate["modes"]["sync"]["environment"],
                                                  "driver": "another driver"}
    _refresh(candidate)
    _fails(candidate, "environment differs between modes")


def test_wrong_mode_or_extension_in_runtime_identity_is_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    candidate["modes"]["sync"]["runtime_identity"]["execution_mode"] = "async"
    _refresh(candidate)
    _fails(candidate, "not the receipted build in this mode")
    candidate = copy.deepcopy(epoch)
    candidate["modes"]["async"]["runtime_identity"]["extension_sha256"] = "0" * 64
    _refresh(candidate)
    _fails(candidate, "not the receipted build in this mode")


def test_changed_capture_controls_are_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    controls = candidate["modes"]["async"]["families"]["conformance"]["controls"]
    controls[sorted(controls)[0]] = "0" * 64
    _refresh(candidate)
    _fails(candidate, "capture controls changed")


def test_historical_records_copied_into_the_epoch_are_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    history = ledger_tool.load_history(ROOT)["coverage"]
    body = candidate["modes"]["async"]["families"]["g1"]
    body["records"] = {name: history[name] for name in body["inventory"]}
    _refresh(candidate)
    _fails(candidate, "source identity differs")


def test_recapture_cannot_narrow_or_change_semantic_scope(epoch):
    for key, value in (("input_ranks", [99]), ("output_rank", 7), ("gradients", True)):
        candidate = copy.deepcopy(epoch)
        record = candidate["modes"]["async"]["families"]["conformance"]["records"]["linear.forward"]
        record[key] = value if record.get(key) != value else "changed"
        _refresh(candidate)
        _fails(candidate, "immutable semantic field")


def _conformance_record(candidate, convolution=False):
    """First conformance record with an execution payload (convolution or not)."""
    records = candidate["modes"]["async"]["families"]["conformance"]["records"]
    return next(r for n, r in records.items() if isinstance(r.get("execution"), dict)
                and n.startswith("convolution.") == convolution
                and (convolution or "mode" in r["execution"]))  # the generic (non-convolution) ones


def _reduction(candidate, name="reductions-expansion.count.rank0"):
    return candidate["modes"]["async"]["families"]["reductions"]["records"][name]


def test_valid_execution_counter_differences_are_accepted(epoch):
    """Counters may legitimately differ from history when the strict contracts still hold."""
    candidate = copy.deepcopy(epoch)
    _reduction(candidate)["execution"]["vulkan_copies"] += 2      # copies are not control reads
    _reduction(candidate)["execution"]["compute_dispatches"] += 2  # still real device work
    _refresh(candidate)
    vulkan_epoch.validate_epoch(ROOT, candidate, history=False, check_external=False)


def test_strict_convolution_contract_rejects_a_copy_the_old_test_wrongly_allowed(epoch):
    """Convolution backward witnesses forbid any device copy; the epoch boundary applies that."""
    candidate = copy.deepcopy(epoch)
    _conformance_record(candidate, convolution=True)["execution"]["vulkan_copies"] += 3
    _refresh(candidate)
    _fails(candidate, "convolution|copies|copy")


@pytest.mark.parametrize("mutate,match", [
    (lambda e: e.__setitem__("vulkan_copies", -1), "not a non-negative integer"),
    (lambda e: e.__setitem__("compute_dispatches", "1"), "not a non-negative integer"),
    (lambda e: e.__setitem__("fallbacks", 1), "CPU fallback"),
    (lambda e: e.pop("explicit_transfers"), "malformed execution counters"),
], ids=["negative", "string", "fallback", "missing-counter"])
def test_invalid_execution_facts_are_rejected_at_the_epoch_boundary(epoch, mutate, match):
    candidate = copy.deepcopy(epoch)
    mutate(_conformance_record(candidate)["execution"])
    _refresh(candidate)
    _fails(candidate, match)
    candidate = copy.deepcopy(epoch)
    mutate(_reduction(candidate)["execution"])
    _refresh(candidate)
    _fails(candidate, match)


def test_missing_execution_payload_is_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    del _conformance_record(candidate)["execution"]
    _refresh(candidate)
    _fails(candidate, "execution payload presence differs from history")
    candidate = copy.deepcopy(epoch)
    del _reduction(candidate)["execution"]
    _refresh(candidate)
    _fails(candidate, "execution payload presence differs from history")
    candidate = copy.deepcopy(epoch)
    _reduction(candidate)["execution"] = None
    _refresh(candidate)
    _fails(candidate, "malformed execution counters|presence differs")
    candidate = copy.deepcopy(epoch)
    del _reduction(candidate)["control_readback"]
    _refresh(candidate)
    _fails(candidate, "control_readback presence differs from history")


def test_unaccounted_transfer_or_zero_work_is_rejected_for_a_nonempty_witness(epoch):
    candidate = copy.deepcopy(epoch)
    _reduction(candidate)["execution"]["explicit_transfers"] += 1
    _refresh(candidate)
    _fails(candidate, "not accounted by control readbacks")
    candidate = copy.deepcopy(epoch)
    _reduction(candidate)["execution"]["compute_dispatches"] = 0
    _refresh(candidate)
    _fails(candidate, "changed between work and no work")


def test_control_readback_accounting_must_be_self_consistent(epoch):
    for field, value in (("sizing_bytes", 7), ("bool_bytes", 3), ("synchronized_before_read", False),
                         ("bool_scalars", -1)):
        candidate = copy.deepcopy(epoch)
        _reduction(candidate)["control_readback"][field] = value
        _refresh(candidate)
        _fails(candidate, "inconsistent control readback|not accounted")


def test_legitimate_control_readbacks_are_not_forbidden(epoch):
    """Extrema backward and nonzero sizing read one scalar control; those stay valid."""
    records = epoch["modes"]["async"]["families"]["reductions"]["records"]
    reads = [n for n, r in records.items() if r["execution"]["explicit_transfers"] == 1]
    assert reads, "expected control-readback witnesses"
    vulkan_epoch.validate_epoch(ROOT, epoch, history=False, check_external=False)


def test_malformed_sync_graph_execution_is_rejected(epoch):
    for execution in ({}, {"compute_dispatches": -1}):
        candidate = copy.deepcopy(epoch)
        observation = candidate["modes"]["sync"]["families"]["graph_modes"]["records"][
            "matrix.graph.mm.generated"]["execution_mode_observation"]
        observation["execution"] = execution
        _refresh(candidate)
        _fails(candidate, "graph evidence is not valid")


def test_conformance_graph_execution_counter_corruption_is_rejected(epoch):
    candidate = copy.deepcopy(epoch)
    payload = candidate["modes"]["async"]["families"]["conformance"]["records"][
        "matrix.graph.bmm.generated"]["graph_autograd"]
    payload["execution"]["first_backward"]["compute_dispatches"] = -5
    _refresh(candidate)
    _fails(candidate, "graph evidence is not valid|digest")


# ------------------------------------------------- identity binding (R4)

def test_async_g2_records_cannot_be_published_as_sync_evidence(epoch):
    candidate = copy.deepcopy(epoch)
    candidate["modes"]["sync"]["families"]["g2"]["records"] = copy.deepcopy(
        epoch["modes"]["async"]["families"]["g2"]["records"])
    _refresh(candidate)
    _fails(candidate, "records from another mode or build")


def test_environment_must_equal_the_measured_runtime(epoch):
    candidate = copy.deepcopy(epoch)
    candidate["environment"] = {**candidate["environment"], "driver": "forged driver"}
    for bundle in candidate["modes"].values():
        bundle["environment"] = dict(candidate["environment"])
    _refresh(candidate)
    _fails(candidate, "environment does not match the bundle's measured runtime")


def test_record_runtime_must_equal_the_bundle_runtime(epoch):
    candidate = copy.deepcopy(epoch)
    # All records of the family agree with each other (the family validator already rejects a
    # lone outlier) but not with the bundle's measured hardware.
    for record in candidate["modes"]["async"]["families"]["g1"]["records"].values():
        record["vector_matmul_evidence"]["runtime_identity"]["hardware"] = "different GPU"
    _refresh(candidate)
    _fails(candidate, "differs from the bundle's measured build/device/mode")
    candidate = copy.deepcopy(epoch)
    for record in candidate["modes"]["async"]["families"]["mse"]["records"].values():
        record["mse_autograd_evidence"]["runtime_identity"]["extension_sha256"] = "0" * 64
    _refresh(candidate)
    _fails(candidate, "differs from the bundle's measured build/device/mode")


def test_runtime_torch_must_match_the_build_receipt(epoch):
    candidate = copy.deepcopy(epoch)
    for bundle in candidate["modes"].values():
        bundle["runtime_identity"]["pytorch_git_revision"] = "0" * 40
        bundle["environment"]["pytorch_git_revision"] = "0" * 40
    candidate["environment"] = dict(candidate["modes"]["async"]["environment"])
    _refresh(candidate)
    _fails(candidate, "Torch identity differs from the build receipt")


# ------------------------------------------------ cache invalidation (R5)

def test_eligibility_cache_never_survives_a_changed_live_input(epoch, monkeypatch):
    vulkan_epoch.eligible_records(ROOT)  # validated and cached
    real_hashes = vulkan_epoch.hashes

    def drifted(root, rels):
        result = real_hashes(root, rels)
        if "tools/capture_vulkan_epoch.py" in result:
            result["tools/capture_vulkan_epoch.py"] = "0" * 64  # a control changed in-process
        return result

    monkeypatch.setattr(vulkan_epoch, "hashes", drifted)
    with pytest.raises(vulkan_epoch.EpochError, match="capture controls changed"):
        vulkan_epoch.eligible_records(ROOT)


def test_eligibility_cache_never_survives_changed_history(epoch, monkeypatch):
    vulkan_epoch.eligible_records(ROOT)
    real = ledger_tool.file_sha

    def tampered(path):
        return "0" * 64 if Path(path).name == "vulkan_coverage.json" else real(path)

    monkeypatch.setattr(ledger_tool, "file_sha", tampered)
    monkeypatch.setattr(vulkan_epoch, "file_sha", tampered)
    with pytest.raises(vulkan_epoch.EpochError, match="historical evidence is not authentic"):
        vulkan_epoch.eligible_records(ROOT)


def test_eligibility_cache_never_survives_a_changed_artifact(epoch, monkeypatch):
    vulkan_epoch.eligible_records(ROOT)
    artifact = Path(epoch["build_receipt"]["extension"]["path"])
    from tools import vulkan_build_receipt as receipts

    real_receipt_sha = receipts.file_sha
    monkeypatch.setattr(receipts, "file_sha",
                        lambda path: "0" * 64 if Path(path) == artifact else real_receipt_sha(path))
    with pytest.raises(vulkan_epoch.EpochError, match="extension artifact differs"):
        vulkan_epoch.eligible_records(ROOT)


def _drift(monkeypatch, target):
    from tools import vulkan_build_receipt as receipts

    real = receipts.file_sha
    monkeypatch.setattr(receipts, "file_sha",
                        lambda path: "0" * 64 if Path(path).resolve() == Path(target).resolve() else real(path))


def test_eligibility_never_survives_changed_torch_headers(epoch, monkeypatch):
    """The reviewer's reproduction: prime eligibility, then drift a real Torch header."""
    from tools import vulkan_build_receipt as receipts

    assert len(vulkan_epoch.eligible_records(ROOT)) > 700
    _drift(monkeypatch, receipts._torch_package() / "include/torch/extension.h")
    with pytest.raises(vulkan_epoch.EpochError, match="external torch identity differs"):
        vulkan_epoch.eligible_records(ROOT)


def test_eligibility_never_survives_changed_toolchain_or_shader_binaries(epoch, monkeypatch):
    vulkan_epoch.eligible_records(ROOT)
    receipt = epoch["build_receipt"]
    for target in (receipt["toolchain"]["cxx"]["path"], receipt["toolchain"]["python"]["path"],
                   receipt["toolchain"]["shader_tools"]["glslc"]["path"]):
        with monkeypatch.context() as patch:
            _drift(patch, target)
            with pytest.raises(vulkan_epoch.EpochError, match="external toolchain identity differs"):
                vulkan_epoch.eligible_records(ROOT)


def test_eligibility_never_survives_a_changed_dynamic_dependency(epoch, monkeypatch):
    vulkan_epoch.eligible_records(ROOT)
    from tools import vulkan_build_receipt as receipts

    torch_dir = str(receipts._torch_package())
    dependency = next(path for path in epoch["build_receipt"]["extension"]["dynamic_dependencies"]
                      if not path.startswith(torch_dir))  # not covered by the Torch library hashes
    _drift(monkeypatch, dependency)
    with pytest.raises(vulkan_epoch.EpochError, match="dynamic dependencies differ"):
        vulkan_epoch.eligible_records(ROOT)


def test_eligibility_never_survives_a_changed_torch_library(epoch, monkeypatch):
    vulkan_epoch.eligible_records(ROOT)
    from tools import vulkan_build_receipt as receipts

    library = receipts._torch_package() / "lib" / next(iter(epoch["build_receipt"]["torch"]["libs"]))
    _drift(monkeypatch, library)
    with pytest.raises(vulkan_epoch.EpochError, match="external torch identity differs"):
        vulkan_epoch.eligible_records(ROOT)


# -------------------------------------------- per-case modes in the basis (R8)

def _case_modes(epoch, name):
    modes = {m for m, b in epoch["modes"].items()
             for f, body in b["families"].items()
             if name in body["records"] and f not in ("graph_modes", "reductions")}
    if name in vulkan_epoch.GRAPH_MODE_CASES:
        modes.add("sync")
    return sorted(modes)


def test_basis_never_credits_a_case_with_a_mode_it_lacks(manifest, epoch):
    for entry in manifest["entries"]:
        seen = set()
        for item in entry.get("evidence_basis", []):
            for name in item["cases"]:
                assert _case_modes(epoch, name) == item["modes"], (entry["schema"], name)
                seen.add(name)
        assert seen == set(entry["witnesses"].get("cases", []))


def test_mm_basis_separates_the_two_mode_graph_case_from_async_only_cases(manifest):
    entry = next(e for e in manifest["entries"] if e["schema"] == "aten::mm.default")
    by_modes = {tuple(i["modes"]): i["cases"] for i in entry["evidence_basis"] if i["family"] == "conformance"}
    assert "matrix.graph.mm.generated" in by_modes[("async", "sync")]
    assert "mm.forward" in by_modes[("async",)]
    assert "mm.forward" not in by_modes[("async", "sync")]
    bmm = next(e for e in manifest["entries"] if e["schema"] == "aten::bmm.default")
    assert any("matrix.graph.bmm.generated" in i["cases"] and i["modes"] == ["async", "sync"]
               for i in bmm["evidence_basis"])
    assert mm_modes_ok(entry)


def mm_modes_ok(entry):
    return entry["evidence_modes"] == ["async"]


def test_forged_basis_modes_are_rejected(manifest):
    entries = copy.deepcopy(manifest["entries"])
    entry = next(e for e in entries if e["schema"] == "aten::mm.default")
    async_item = next(i for i in entry["evidence_basis"] if i["modes"] == ["async"] and i["family"] == "conformance")
    async_item["modes"] = ["async", "sync"]
    with pytest.raises(ValueError, match="differ from the eligible epoch records"):
        validator.validate_evidence_basis(manifest, entries, ROOT)


# ------------------------------------------------ fail closed without an epoch (R9)

def test_publication_fails_closed_without_an_epoch(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/vulkan_coverage.json").write_text(json.dumps({"x.case": {"parity": True}}))
    with pytest.raises(vulkan_epoch.EpochError, match="fails closed"):
        vulkan_epoch.current_coverage(tmp_path, required=True)
    with pytest.raises(ValueError, match="fails closed"):
        validator.load_coverage_evidence(tmp_path)
    with pytest.raises(ValueError, match="fails closed"):
        validator.validate_evidence_basis({"version": 1, "entries": []}, [], tmp_path)
    with pytest.raises(vulkan_epoch.EpochError, match="fails closed"):
        vulkan_epoch.sync_records(tmp_path, "mse", required=True)
    from tools import generate_vulkan_capabilities as generator

    monkeypatch.setattr(generator, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="fails closed"):
        generator.load_coverage_record()
    with pytest.raises(ValueError, match="fails closed"):
        generator._attach_evidence_basis({"entries": []})


def test_release_mode_does_not_reopen_the_historical_fallback(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/vulkan_coverage.json").write_text(json.dumps({"x.case": {"parity": True}}))
    monkeypatch.setenv("VULKAN_EVIDENCE_RELEASE", "1")
    with pytest.raises(ValueError, match="fails closed"):
        validator.load_coverage_evidence(tmp_path)
    with pytest.raises(ValueError, match="fails closed"):
        validator.validate_manifest_data({"version": 1, "entries": []}, tmp_path)


def test_legacy_evidence_is_an_explicit_separate_opt_in(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/vulkan_coverage.json").write_text(json.dumps({"x.case": {"parity": True}}))
    assert validator.load_coverage_evidence(tmp_path, legacy=True) == {"x.case": {"parity": True}}
    with pytest.raises(ValueError, match="does not exist"):
        validator.validate_evidence_basis({"version": 1, "evidence_epoch": {}, "entries": []}, [], tmp_path,
                                          legacy=True)


# ---------------------------------------------------------- live qualification

def _loaded(epoch, mode):
    receipt = epoch["build_receipt"]
    return (receipt["extension"]["path"], receipt["package_source"]["path"], mode)


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_live_qualification_passes_for_the_matching_mode_only(epoch, mode):
    runtime = dict(epoch["modes"][mode]["runtime_identity"])
    runtime["checkout_head"] = "informational"
    runtime["extension_path"] = "/elsewhere"
    result = vulkan_epoch.live_qualify(ROOT, mode, loaded=_loaded(epoch, mode), runtime=runtime)
    assert result["live"] is True and result["mode"] == mode
    other = "sync" if mode == "async" else "async"
    with pytest.raises(vulkan_epoch.EpochError, match="needs its own process"):
        vulkan_epoch.live_qualify(ROOT, other, loaded=_loaded(epoch, mode), runtime=runtime)


def test_live_qualification_rejects_a_different_device_or_extension(epoch):
    runtime = dict(epoch["modes"]["async"]["runtime_identity"])
    runtime["hardware"] = "other GPU"
    with pytest.raises(vulkan_epoch.EpochError, match="'hardware' differs"):
        vulkan_epoch.live_qualify(ROOT, "async", loaded=_loaded(epoch, "async"), runtime=runtime)
    wrong = ("/tmp/other_C.so", epoch["build_receipt"]["package_source"]["path"], "async")
    with pytest.raises(vulkan_epoch.EpochError, match="not the receipted output"):
        vulkan_epoch.live_qualify(ROOT, "async", loaded=wrong,
                                  runtime=dict(epoch["modes"]["async"]["runtime_identity"]))


def test_pinned_oracle_and_control_files_are_untouched_by_this_work():
    """Every non-src pin recorded in history still equals the live file."""
    from tools.vulkan_evidence_common import file_sha

    groups = ledger_tool.history_groups(ROOT)
    for gid in ("g1@coverage", "g2@coverage", "mse@coverage"):
        family = groups[gid]["family"]
        record = next(iter(groups[gid]["records"].values()))
        for path, pin in ledger_tool._pin_identity(family, record)[0].items():
            if not path.startswith("src/"):
                assert file_sha(ROOT / path) == pin, f"{path} oracle/control file drifted"


# ------------------------------------------------------------------------ manifest

@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "docs/vulkan_capabilities.json").read_text())


def test_manifest_cites_the_current_epoch(manifest, epoch):
    assert manifest["evidence_epoch"]["epoch_id"] == epoch["epoch_id"]
    assert manifest["evidence_epoch"]["modes"] == ["async", "sync"]


def test_entry_modes_derive_only_from_each_entrys_own_basis(manifest, epoch):
    """g2/MSE have sync bundles; that must not widen async-only entries."""
    async_only = {n for f, b in epoch["modes"]["async"]["families"].items() for n in b["records"]
                  if f not in ("g2", "mse")}
    sync_capable = {f: set(b["records"]) for f, b in epoch["modes"]["sync"]["families"].items()}
    saw_async_only = saw_sync = False
    for entry in manifest["entries"]:
        cases = entry["witnesses"].get("cases", [])
        if not cases:
            continue
        if any(name in async_only for name in cases):
            assert entry["evidence_modes"] == ["async"], entry["schema"]
            saw_async_only = True
        if all(any(name in names for names in sync_capable.values()) for name in cases):
            assert entry["evidence_modes"] == ["async", "sync"], entry["schema"]
            saw_sync = True
    assert saw_async_only
    matmul = next(e for e in manifest["entries"] if e["schema"] == "aten::matmul.default")
    assert matmul["evidence_modes"] == ["async"]  # g1 cases are async-only


def test_inflated_modes_or_foreign_basis_are_rejected(manifest):
    entries = copy.deepcopy(manifest["entries"])
    target = next(e for e in entries if e["witnesses"].get("cases") and e["evidence_modes"] == ["async"])
    target["evidence_modes"] = ["async", "sync"]
    with pytest.raises(ValueError, match="differ from the eligible epoch records"):
        validator.validate_evidence_basis(manifest, entries, ROOT)
    entries = copy.deepcopy(manifest["entries"])
    victim = next(e for e in entries if e["witnesses"].get("cases"))
    victim["evidence_basis"][0]["cases"].append("not.a.real.case")
    with pytest.raises(ValueError):
        validator.validate_evidence_basis(manifest, entries, ROOT)
    forged = {**manifest, "evidence_epoch": {**manifest["evidence_epoch"], "epoch_id": "0" * 64}}
    with pytest.raises(ValueError, match="evidence_epoch does not match"):
        validator.validate_evidence_basis(forged, manifest["entries"], ROOT)


def test_every_published_witness_resolves_to_an_eligible_epoch_record(manifest):
    eligible = vulkan_epoch.eligible_records(ROOT)
    for entry in manifest["entries"]:
        for name in entry["witnesses"].get("cases", []):
            assert name in eligible, f"{entry['schema']} cites ineligible record {name}"


def test_every_preexisting_capability_contract_is_unchanged_from_the_baseline(manifest):
    """No promotions: every pre-existing entry (supported, deferred, rejected) equals the
    baseline apart from the itemized provenance fields."""
    baseline = json.loads(subprocess.check_output(
        ["git", "show", f"{BASELINE}:docs/vulkan_capabilities.json"], cwd=ROOT))
    current = {e["schema"]: e for e in manifest["entries"]}
    provenance = {"evidence_basis", "evidence_modes"}
    assert len(baseline["entries"]) == 207
    for old in baseline["entries"]:
        new = {k: v for k, v in current[old["schema"]].items() if k not in provenance}
        assert new == old, f"{old['schema']}: contract changed"
    assert sum(e["status"] == "supported" for e in manifest["entries"]) == 123
    added = set(current) - {e["schema"] for e in baseline["entries"]}
    assert len(added) == 9 and all(current[s]["status"] == "deferred" for s in added)


@pytest.mark.parametrize("name", ["view.reshape.copy.trainable-seed",
                                  "view.reshape.offset-copy.second-order"])
def test_copy_only_witness_cannot_lose_all_device_work(epoch, name):
    candidate = copy.deepcopy(epoch)
    record = candidate["modes"]["async"]["families"]["conformance"]["records"][name]
    assert record["execution"]["compute_dispatches"] == 0 and record["execution"]["vulkan_copies"] > 0
    record["execution"]["vulkan_copies"] = 0
    _refresh(candidate)
    _fails(candidate, "copy route lost its copy work")


@pytest.mark.parametrize("name", ["view.reshape.copy.trainable-seed",
                                  "view.reshape.offset-copy.second-order"])
def test_copy_route_cannot_be_replaced_by_compute_work(epoch, name):
    candidate = copy.deepcopy(epoch)
    ex = candidate["modes"]["async"]["families"]["conformance"]["records"][name]["execution"]
    ex["compute_dispatches"], ex["vulkan_copies"] = 3, 0
    _refresh(candidate)
    _fails(candidate, "compute dispatch route differs")


def test_compute_route_cannot_be_replaced_by_copy_work(epoch):
    candidate = copy.deepcopy(epoch)
    name, ex = next((n, r["execution"]) for n, r in
                    candidate["modes"]["async"]["families"]["conformance"]["records"].items()
                    if isinstance(r.get("execution"), dict) and r["execution"].get("compute_dispatches", 0) > 0)
    ex["compute_dispatches"], ex["vulkan_copies"] = 0, 4
    _refresh(candidate)
    _fails(candidate, "device-work witness|copies|copy|dispatch")


def test_route_work_counts_may_change_without_changing_route(epoch):
    candidate = copy.deepcopy(epoch)
    r = candidate["modes"]["async"]["families"]["conformance"]["records"]
    r["view.reshape.copy.trainable-seed"]["execution"]["vulkan_copies"] += 4
    _refresh(candidate)
    vulkan_epoch.validate_epoch(ROOT, candidate, history=False, check_external=False)
