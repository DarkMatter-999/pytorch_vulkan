"""CPU regression tests for the historical ledger and receipt-owned build contract.

No GPU, no real build: the receipt wrapper takes an injectable command runner and
probe. Historical tamper cases mutate the in-memory ledger/history, never files.
"""

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import vulkan_build_receipt as receipts  # noqa: E402
from tools import vulkan_evidence_ledger as ledger_tool  # noqa: E402
from tools.vulkan_evidence_common import digest  # noqa: E402


# --------------------------------------------------------------------------- ledger

@pytest.fixture(scope="module")
def ledger():
    return ledger_tool.load_ledger(ROOT)


def test_ledger_authenticates_every_historical_record(ledger):
    summary = ledger_tool.verify_ledger(ROOT, ledger, frozen=False)
    assert summary["records"] == 1144 and summary["groups"] == 9
    sizes = {gid: len(g["records"]) for gid, g in ledger["groups"].items()}
    assert sizes["conformance@coverage"] == 331 and sizes["stock_linear@coverage"] == 84
    assert sizes["reductions@coverage"] == 94 and sizes["other_sync_mse@msesync"] == 4


def test_frozen_snapshot_validators_pass_for_all_pinned_groups():
    summary = ledger_tool.verify_ledger(ROOT, frozen=True)
    assert summary["frozen_runs"] == 5


def test_capture_head_is_not_used_as_the_source_snapshot(ledger):
    group = ledger["groups"]["mse@coverage"]
    assert group["capture_head"].startswith("eba81ba8")
    assert group["source_snapshot_commit"] != group["capture_head"]


def test_tampered_historical_payload_is_rejected(ledger, monkeypatch):
    history = ledger_tool.load_history(ROOT)
    history["coverage"]["g1.dot.rank1.forward"]["parity"] = False
    monkeypatch.setattr(ledger_tool, "load_history", lambda root: history)
    with pytest.raises(ValueError, match="payload differs"):
        ledger_tool.verify_ledger(ROOT, ledger, frozen=False)


def test_added_or_removed_historical_record_is_rejected(ledger, monkeypatch):
    for mutate in (lambda h: h["coverage"].pop("g1.dot.rank1.forward"),
                   lambda h: h["coverage"].__setitem__("g1.extra.record", {"parity": True})):
        history = ledger_tool.load_history(ROOT)
        mutate(history)
        monkeypatch.setattr(ledger_tool, "load_history", lambda root, h=history: h)
        with pytest.raises(ValueError, match="differs from ledger"):
            ledger_tool.verify_ledger(ROOT, ledger, frozen=False)


def test_historical_file_hash_mismatch_is_rejected(ledger):
    tampered = copy.deepcopy(ledger)
    tampered["files"]["docs/vulkan_coverage.json"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from the ledger"):
        ledger_tool.verify_ledger(ROOT, tampered, frozen=False)


def test_missing_ledger_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unavailable"):
        ledger_tool.load_ledger(tmp_path)


def test_pin_rewritten_to_live_hash_is_rejected_by_ledger_and_snapshot(ledger, monkeypatch):
    """The 'rebind to the live tree' attack: change a pin to the current source hash."""
    live = ledger_tool.file_sha(ROOT / "src/vulkan/operators/add.cpp")
    history = ledger_tool.load_history(ROOT)
    for record in history["coverage"].values():
        if "vector_matmul_evidence" in record:
            record["vector_matmul_evidence"]["source_identity"]["src/vulkan/operators/add.cpp"] = live
    monkeypatch.setattr(ledger_tool, "load_history", lambda root: history)
    rewritten = copy.deepcopy(ledger)
    group = rewritten["groups"]["g1@coverage"]
    for name in group["records"]:
        group["records"][name] = digest(history["coverage"][name])
    with pytest.raises(ValueError, match="embedded pins differ"):
        ledger_tool.verify_ledger(ROOT, rewritten, frozen=False)
    pins = json.loads(json.dumps(history["coverage"]["g1.dot.rank1.forward"]
                                  ["vector_matmul_evidence"]["source_identity"]))
    group["pins_sha256"] = digest(pins)
    with pytest.raises(ValueError, match="does not match the embedded pins"):
        ledger_tool.verify_ledger(ROOT, rewritten, frozen=False)


def test_unavailable_snapshot_commit_fails_closed(ledger):
    tampered = copy.deepcopy(ledger)
    tampered["groups"]["g1@coverage"]["source_snapshot_commit"] = "1" * 40
    with pytest.raises(ValueError, match="unavailable; failing closed"):
        ledger_tool.verify_ledger(ROOT, tampered, frozen=False)


def test_frozen_validator_rejects_a_modified_record(ledger, tmp_path):
    records = json.loads((ROOT / "docs/vulkan_coverage.json").read_text())
    records["g1.dot.rank1.forward"]["vector_matmul_evidence"]["output_max_abs_error"] = 5.0
    altered = tmp_path / "coverage.json"
    altered.write_text(json.dumps(records))
    commit = ledger["groups"]["g1@coverage"]["source_snapshot_commit"]
    with pytest.raises(ValueError, match="frozen g1 validation"):
        ledger_tool.run_frozen(ROOT, commit, "g1", altered)


def test_unauthenticated_pinned_group_has_no_live_hash_waiver():
    """Old pins are never compared with the live tree: add.cpp has drifted, history still passes."""
    live = ledger_tool.file_sha(ROOT / "src/vulkan/operators/add.cpp")
    pins = ledger_tool.history_groups(ROOT)["g1@coverage"]["records"]["g1.dot.rank1.forward"][
        "vector_matmul_evidence"]["source_identity"]
    assert pins["src/vulkan/operators/add.cpp"] != live


# ----------------------------------------------------------------------- receipt/build

def _torch_cache_entries():
    import torch

    package = Path(torch.__file__).resolve().parent
    return {"CMAKE_CXX_FLAGS": f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "Torch_DIR": str(package / "share/cmake/Torch"),
            "CMAKE_PREFIX_PATH": str(package / "share/cmake")}


def _tree(root: Path) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "python/pytorch_vulkan").mkdir(parents=True)
    (root / "CMakeLists.txt").write_text("project(x)\n")
    (root / "src/a.cpp").write_text("int a;\n")
    (root / "python/pytorch_vulkan/__init__.py").write_text("")
    return root


class FakeExternal:
    """Injectable stand-in for the real toolchain/Torch probe; ``state`` can be mutated."""

    def __init__(self):
        import torch

        self.state = {
            "toolchain": {"cxx": {"path": "/usr/bin/c++", "sha256": "1" * 64, "version": "x"},
                          "cmake_version": "cmake", "python": {"path": "p", "version": "3", "sha256": "2" * 64},
                          "shader_tools": {"glslc": {"path": "/profile/glslc", "sha256": "4" * 64},
                                           "glslangValidator": {"path": "/profile/glslangValidator",
                                                                "sha256": "5" * 64}}},
            "torch": {"version": torch.__version__, "git_revision": str(torch.version.git_version),
                      "libs": {"libtorch_cpu.so": "6" * 64}, "include_digest": "3" * 64},
        }
        self.calls = 0
        self.mutate_on_call = None

    def __call__(self, cache, env):
        self.calls += 1
        if self.mutate_on_call == self.calls:
            self.state["torch"]["libs"]["libtorch_cpu.so"] = "9" * 64
        return json.loads(json.dumps(self.state))


def _deps(extension, env):
    return {"/lib/libc.so": "7" * 64}


class FakeBuild:
    def __init__(self, root: Path, *, home=None, outputs=1, mutate=None, build_type="Release",
                 cache_extra=None, glslc="/profile/glslc"):
        self.root, self.home, self.outputs = root, home, outputs
        self.mutate, self.build_type = mutate, build_type
        self.cache_extra = {**_torch_cache_entries(), **(cache_extra or {})}
        self.glslc = glslc

    def __call__(self, command, *, cwd, env):
        build_dir = Path(command[command.index("-B") + 1]) if "-B" in command else None
        if "-S" in command:
            build_dir.mkdir(parents=True)
            lines = [f"CMAKE_HOME_DIRECTORY:INTERNAL={self.home or self.root}",
                     f"CMAKE_BUILD_TYPE:STRING={self.build_type}", "BUILD_PYTHON_EXTENSION:BOOL=ON",
                     "CMAKE_CXX_COMPILER:STRING=/usr/bin/c++",
                     f"Vulkan_GLSLC_EXECUTABLE:FILEPATH={self.glslc}",
                     "Vulkan_GLSLANG_VALIDATOR_EXECUTABLE:FILEPATH=/profile/glslangValidator"]
            lines += [f"{key}:STRING={value}" for key, value in self.cache_extra.items()]
            (build_dir / "CMakeCache.txt").write_text("\n".join(lines) + "\n")
            return
        directory = Path(command[command.index("--build") + 1])
        package = directory / "pytorch_vulkan"
        package.mkdir()
        os.symlink(self.root / "python/pytorch_vulkan/__init__.py", package / "__init__.py")
        for index in range(self.outputs):
            (package / f"_C.cpython-3{index}-x.so").write_bytes(b"binary" + bytes([index]))
        if self.mutate:
            self.mutate()


def _receipt(tmp_path, *, external=None, **kwargs):
    root = _tree(tmp_path / "src_root")
    mutate = kwargs.pop("mutate", None)
    fake = FakeBuild(root, mutate=(lambda: mutate(root)) if mutate else None, **kwargs)
    external = external or FakeExternal()
    receipt = receipts.create_receipt(root, parent=tmp_path / "builds", runner=fake, probe=external,
                                      deps_probe=_deps, options=["-DCMAKE_BUILD_TYPE=Release"], env={})
    return root, receipt, external


def _validate(receipt, root, external, **kwargs):
    return receipts.validate_receipt(receipt, root, probe=external, deps_probe=_deps, env={}, **kwargs)


def _redigest(receipt):
    receipt["digest"] = digest({k: v for k, v in receipt.items() if k != "digest"})
    return receipt


def test_receipt_round_trip_and_release_validation(tmp_path):
    root, receipt, external = _receipt(tmp_path)
    assert _validate(receipt, root, external, release=True) == {"artifact": "verified"}
    receipts.verify_loaded(receipt, receipt["extension"]["path"],
                           root / "python/pytorch_vulkan/__init__.py")


def test_existing_build_directory_never_earns_a_receipt(tmp_path, monkeypatch):
    root = _tree(tmp_path / "src_root")
    monkeypatch.setattr(receipts.time, "strftime", lambda fmt: "fixed")
    existing = tmp_path / "builds" / f"fixed-{os.getpid()}"
    existing.mkdir(parents=True)
    (existing / "stale.so").write_bytes(b"old")
    with pytest.raises(ValueError, match="already exists"):
        receipts.create_receipt(root, parent=tmp_path / "builds", runner=FakeBuild(root),
                                probe=FakeExternal(), deps_probe=_deps, options=[], env={})


def test_noop_build_without_output_is_refused(tmp_path):
    with pytest.raises(ValueError, match="exactly one extension output"):
        _receipt(tmp_path, outputs=0)


def test_duplicate_output_is_refused(tmp_path):
    with pytest.raises(ValueError, match="exactly one extension output"):
        _receipt(tmp_path, outputs=2)


def test_wrong_source_root_is_refused(tmp_path):
    with pytest.raises(ValueError, match="intended source root"):
        _receipt(tmp_path, home=tmp_path / "elsewhere")


def test_source_mutation_during_build_is_refused(tmp_path):
    def mutate(root):
        (root / "src/a.cpp").write_text("int b;\n")
    with pytest.raises(ValueError, match="closure changed during the build"):
        _receipt(tmp_path, mutate=mutate)


def test_external_identity_changed_during_the_build_is_refused(tmp_path):
    """A Torch library swapped while the build runs must not earn a receipt (pre/post sample)."""
    external = FakeExternal()
    external.mutate_on_call = 2  # first sample before the build, second after
    with pytest.raises(ValueError, match="changed during the build"):
        _receipt(tmp_path, external=external)


def test_dependency_change_with_old_extension_retained_is_stale(tmp_path):
    root, receipt, external = _receipt(tmp_path)
    (root / "src/a.cpp").write_text("int changed;\n")
    with pytest.raises(ValueError, match="stale: source closure changed: src/a.cpp"):
        _validate(receipt, root, external, release=True)


def test_changed_artifact_or_missing_artifact_fails_and_is_reported_unverified(tmp_path):
    root, receipt, external = _receipt(tmp_path)
    Path(receipt["extension"]["path"]).write_bytes(b"different")
    with pytest.raises(ValueError, match="artifact differs"):
        _validate(receipt, root, external)
    Path(receipt["extension"]["path"]).unlink()
    status = _validate(receipt, root, external)
    assert status == {"artifact": "artifact_unverified"}  # tolerated offline, never reported as checked
    with pytest.raises(ValueError, match="fails closed"):
        _validate(receipt, root, external, release=True)


def test_wrong_configuration_is_rejected(tmp_path):
    root, receipt, external = _receipt(tmp_path)
    altered = _redigest(copy.deepcopy(receipt))
    altered["cache"]["CMAKE_BUILD_TYPE"] = "Debug"
    with pytest.raises(ValueError, match="digest does not match"):
        _validate(altered, root, external)
    with pytest.raises(ValueError, match="configuration does not match"):
        _validate(_redigest(altered), root, external)


def test_abi_flag_mismatch_is_rejected(tmp_path):
    root, receipt, external = _receipt(tmp_path, cache_extra={"CMAKE_CXX_FLAGS": "-D_GLIBCXX_USE_CXX11_ABI=7"})
    with pytest.raises(ValueError, match="ABI flag"):
        _validate(receipt, root, external)


def test_configuring_a_different_torch_is_rejected(tmp_path):
    root, receipt, external = _receipt(
        tmp_path, cache_extra={"Torch_DIR": "/elsewhere/torch/share/cmake/Torch",
                               "CMAKE_PREFIX_PATH": "/elsewhere/torch/share/cmake"})
    with pytest.raises(ValueError, match="different Torch"):
        _validate(receipt, root, external)


def test_wrong_torch_identity_is_rejected(tmp_path):
    root, receipt, external = _receipt(tmp_path)
    altered = copy.deepcopy(receipt)
    altered["torch"]["git_revision"] = "0" * 40
    with pytest.raises(ValueError, match="Torch identity"):
        _validate(_redigest(altered), root, external)


@pytest.mark.parametrize("mutate", [
    lambda s: s["torch"]["libs"].update({"libtorch_cpu.so": "8" * 64}),
    lambda s: s["torch"].update({"include_digest": "8" * 64}),
    lambda s: s["toolchain"]["cxx"].update({"sha256": "8" * 64}),
    lambda s: s["toolchain"]["python"].update({"sha256": "8" * 64}),
    lambda s: s["toolchain"]["shader_tools"]["glslc"].update({"sha256": "8" * 64}),
], ids=["torch-library", "torch-headers", "compiler", "python", "shader-tool"])
def test_changed_external_identity_with_unchanged_version_is_rejected(tmp_path, mutate):
    """Same Torch version/revision, different bytes: accepted before, rejected now."""
    root, receipt, external = _receipt(tmp_path)
    mutate(external.state)
    with pytest.raises(ValueError, match="differs from the live system"):
        _validate(receipt, root, external)


def test_changed_dynamic_dependency_is_rejected(tmp_path):
    root, receipt, external = _receipt(tmp_path)
    with pytest.raises(ValueError, match="dynamic dependencies differ"):
        receipts.validate_receipt(receipt, root, probe=external, env={},
                                  deps_probe=lambda extension, env: {"/lib/libc.so": "0" * 64})


def test_shader_tools_are_the_configured_ones_not_a_second_path(tmp_path):
    """The receipt must name the tools the cache configured (the shader profile), not PATH matches."""
    root, receipt, external = _receipt(tmp_path)
    assert receipt["toolchain"]["shader_tools"]["glslc"]["path"] == "/profile/glslc"
    altered = copy.deepcopy(receipt)
    altered["toolchain"]["shader_tools"]["glslc"] = {"path": "/usr/bin/glslc", "sha256": "4" * 64}
    external.state["toolchain"]["shader_tools"]["glslc"] = {"path": "/usr/bin/glslc", "sha256": "4" * 64}
    with pytest.raises(ValueError, match="is not the configured"):
        _validate(_redigest(altered), root, external)


def test_real_probe_resolves_cache_shader_tools_over_path(tmp_path, monkeypatch):
    configured = tmp_path / "profile"
    configured.mkdir()
    glslc = configured / "glslc"
    glslc.write_bytes(b"configured glslc")
    other = tmp_path / "other"
    other.mkdir()
    (other / "glslc").write_bytes(b"path glslc")
    monkeypatch.setattr(receipts, "_version", lambda command, env: "stub")
    monkeypatch.setattr(receipts, "_torch_package", lambda: tmp_path / "torch")
    (tmp_path / "torch/lib").mkdir(parents=True)
    (tmp_path / "torch/include").mkdir()
    cxx = tmp_path / "cxx"
    cxx.write_bytes(b"cxx")
    cache = {"CMAKE_CXX_COMPILER": str(cxx), "Vulkan_GLSLC_EXECUTABLE": str(glslc)}
    identity = receipts.external_identity(cache, {"PATH": str(other)})
    assert identity["toolchain"]["shader_tools"]["glslc"]["path"] == str(glslc.resolve())
    assert identity["toolchain"]["shader_tools"]["glslc"]["sha256"] == receipts.file_sha(glslc)


def test_wrong_loaded_extension_is_rejected(tmp_path):
    root, receipt, _ = _receipt(tmp_path)
    package = root / "python/pytorch_vulkan/__init__.py"
    other = tmp_path / "other_C.so"
    other.write_bytes(b"binary\x00")
    with pytest.raises(ValueError, match="not the receipted output"):
        receipts.verify_loaded(receipt, other, package)
    Path(receipt["extension"]["path"]).write_bytes(b"swapped")
    with pytest.raises(ValueError, match="hash differs"):
        receipts.verify_loaded(receipt, receipt["extension"]["path"], package)
    root2 = tmp_path / "second"
    root2.mkdir()
    (root2 / "__init__.py").write_text("")
    _, good, _ = _receipt(tmp_path / "again")
    with pytest.raises(ValueError, match="package source"):
        receipts.verify_loaded(good, good["extension"]["path"], root2 / "__init__.py")


def test_the_capture_runner_rejects_a_stale_receipt_before_any_import():
    """The shipped runner validates the receipt first and fails closed on a mismatch."""
    source = (ROOT / "tools/capture_vulkan_epoch.py").read_text()
    assert source.index("validate_receipt(receipt, ROOT, release=True)") < source.index("import pytorch_vulkan")
    assert "verify_loaded" in source and "execution_mode" in source


# ----------------------------------------------------------------- capture runner

class _FakeCase:
    def __init__(self, name, check_gradients):
        self.name, self.check_gradients = name, check_gradients
        self.convolution_direction = None
        self.graph_autograd_case = None


def _fake_conformance(monkeypatch, cases, events):
    import types

    fake = types.ModuleType("vulkan_conformance")
    fake.SUPPORTED_CASES = tuple(cases)
    fake.MATRIX_GRAPH_GRADIENT_CASES = frozenset()
    fake.run_and_compare = lambda case, **kw: (events.append(("forward", case.name)) or ("r", "r", ()))
    fake.assert_result_parity = lambda *a, **k: events.append(("parity", a[2].name))
    fake.assert_reverse_second_order = lambda *a, **k: None
    fake.assert_gradients = lambda case, *a, **k: events.append(("gradients", case.name))
    fake.mark_executed = lambda name: events.append(("executed", name))
    fake.record_coverage = lambda case, inputs, result, **kw: events.append(("record", case.name, kw["gradients"]))
    fake.coverage_snapshot = lambda: {}
    from contextlib import contextmanager

    @contextmanager
    def recording():
        yield

    fake.coverage_recording = recording
    monkeypatch.setitem(sys.modules, "vulkan_conformance", fake)


def test_gradient_claims_are_recorded_only_after_gradient_checks_ran(monkeypatch):
    from tools import capture_vulkan_epoch as runner

    events = []
    _fake_conformance(monkeypatch, [_FakeCase("needs.grad", True), _FakeCase("forward.only", False)], events)
    runner._record_conformance({"needs.grad", "forward.only"})
    assert ("gradients", "needs.grad") in events
    assert events.index(("gradients", "needs.grad")) < events.index(("record", "needs.grad", True))
    assert ("record", "forward.only", False) in events
    assert ("gradients", "forward.only") not in events


def test_a_failing_gradient_check_prevents_recording(monkeypatch):
    from tools import capture_vulkan_epoch as runner

    events = []
    _fake_conformance(monkeypatch, [_FakeCase("needs.grad", True)], events)
    sys.modules["vulkan_conformance"].assert_gradients = lambda case, *a, **k: (_ for _ in ()).throw(
        AssertionError("gradient mismatch"))
    with pytest.raises(AssertionError, match="gradient mismatch"):
        runner._record_conformance({"needs.grad"})
    assert not any(event[0] == "record" for event in events)


def _run(controls_calls, tmp_state):
    from tools import capture_vulkan_epoch as runner

    def sample(selected):
        controls_calls.append(list(selected))
        return {f: dict(tmp_state["controls"][f]) for f in selected}

    return runner.run_families(
        ["g1", "g2"], names_for=lambda f: ["a"],
        capture=lambda f, names: tmp_state["capture"](f, names),
        sample_controls=sample, closure_unchanged=lambda: True, digest=digest)


def test_controls_are_sampled_before_family_execution_and_recorded_from_that_sample():
    calls, state = [], {"controls": {"g1": {"x": "1"}, "g2": {"x": "2"}}}

    first_seen = []

    def capture(family, names):
        first_seen.append(list(calls))
        return {"a": {"v": family}}

    state["capture"] = capture
    out = _run(calls, state)
    assert first_seen[0] == [["g1", "g2"]], "all controls are sampled before the first family runs"
    assert out["g1"]["controls"] == {"x": "1"} and out["g2"]["controls"] == {"x": "2"}


def test_oracle_changed_during_its_own_execution_is_rejected_even_if_left_changed():
    calls, state = [], {"controls": {"g1": {"x": "1"}, "g2": {"x": "2"}}}

    def capture(family, names):
        state["controls"]["g1"]["x"] = "changed"  # changed by the family's own execution
        return {"a": {"v": family}}

    state["capture"] = capture
    with pytest.raises(ValueError, match="g1: capture controls changed during capture"):
        _run(calls, state)


def test_a_control_changed_after_its_family_finished_is_rejected_at_the_end():
    calls, state = [], {"controls": {"g1": {"x": "1"}, "g2": {"x": "2"}}}

    def capture(family, names):
        if family == "g2":
            state["controls"]["g1"]["x"] = "late"
        return {"a": {"v": family}}

    state["capture"] = capture
    with pytest.raises(ValueError, match="capture controls changed during capture"):
        _run(calls, state)
