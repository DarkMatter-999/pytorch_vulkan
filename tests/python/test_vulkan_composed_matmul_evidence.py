"""CPU replay rejects coordinated numerical and execution-record forgeries."""
import copy
import json
import subprocess
from pathlib import Path

import pytest

from composed_matmul_evidence import validate_composed_evidence, SOURCE_IDENTITY_PATHS
from composed_evidence_common import source_identity
from tools.vulkan_bootstrap_integrity import resolve_active_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def document():
    """The ACTIVE schema-2 current model document; no historical fallback exists.

    Fails at setup until the schema-2 pointer and its immutable envelope are
    published (the interim-red set recorded by the Task 6 ledger).
    """
    return resolve_active_model(ROOT)


def document_with(document, record):
    result = copy.deepcopy(document)
    result["records"][record["scenario"]["id"] + "." + record["runtime_identity"]["execution_mode"]] = record
    return result


def source_current_fixture(document):
    """SYNTHETIC forgery-test fixture ONLY: not evidence, never acceptance.

    Rebinds a copied record set to the current source identity so that coordinated
    forgery attacks reach the semantic check they target. It must never back an
    acceptance, publication or current-evidence success assertion.
    """
    result = copy.deepcopy(document)
    current = source_identity(SOURCE_IDENTITY_PATHS, ROOT)
    for record in result["records"].values():
        record["source_identity"] = current.copy()
    return result


def test_complete_offline(document, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("offline probe"))
    validate_composed_evidence(document, ROOT)


@pytest.mark.parametrize("field", ["first", "second", "fd", "fixture", "history", "forward-cpu", "first-cpu", "second-cpu", "first-vk", "second-vk", "cross-copy", "counter", "reset", "state"])
def test_forgery(document, field):
    document = source_current_fixture(document)
    record = copy.deepcopy(document["records"]["g3.mse-parameter-hvp.async"])
    if field in ("first", "second"):
        for side in ("cpu", "vulkan"):
            record[side][field]["shared"]["values"][0] += .25
    elif field == "fd":
        record["fd"][0]["fd"] += .25
    elif field == "fixture":
        record["fixture"]["bases"]["shared"]["values"][0] += .25
    elif field == "history":
        record["vulkan"]["first"]["shared"]["history"] = None
    elif field.endswith("-cpu") or field.endswith("-vk"):
        phase, side = field.split("-")
        record["phases"][phase]["cpu_ops" if side == "cpu" else "vulkan_ops"] = []
    elif field == "cross-copy":
        record["phases"]["forward"]["vulkan_ops"] = [x for x in record["phases"]["forward"]["vulkan_ops"] if x not in ("aten::clone", "aten::copy_")]
        record["counters"][1] = 0
    elif field == "counter":
        record["counters"][0] = True
    else:
        record = copy.deepcopy(document["records"]["g3.sgd-zero.async"])
        for side in ("cpu", "vulkan"):
            tensor = record[side]["steps"][1]["reset"]["shared"] if field == "reset" else record[side]["steps"][1]["state"]["shared"]["momentum_buffer"]
            tensor["values"][0] += .25
    with pytest.raises(ValueError):
        validate_composed_evidence(document_with(document, record), ROOT)


@pytest.mark.parametrize("value", [True, "0", float("nan"), float("inf")])
def test_invalid_numbers(document, value):
    document = source_current_fixture(document)
    record = copy.deepcopy(document["records"]["g3.output-first.async"])
    for side in ("cpu", "vulkan"):
        record[side]["first"]["shared"]["values"][0] = value
    with pytest.raises(ValueError):
        validate_composed_evidence(document_with(document, record), ROOT)


def test_relocation(document, tmp_path, monkeypatch):
    for path in SOURCE_IDENTITY_PATHS:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes())
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("offline probe"))
    validate_composed_evidence(source_current_fixture(document), tmp_path)


def test_missing_and_conflicting_ids(document):
    document = source_current_fixture(document)
    for mutate in (lambda d: d["records"].pop("g3.output-first.sync"),
                   lambda d: d["records"]["g3.output-first.async"]["scenario"].update(kind="hvp")):
        bad = copy.deepcopy(document)
        mutate(bad)
        with pytest.raises(ValueError):
            validate_composed_evidence(bad, ROOT)


@pytest.mark.parametrize("field", ["stride", "offset", "history_nodes", "shape", "dtype", "device", "requires_grad", "leaves", "second-copy", "options"])
def test_strict_metadata(document, field):
    document = source_current_fixture(document)
    record = copy.deepcopy(document["records"]["g3.mse-parameter-hvp.async"])
    tensor = record["vulkan"]["first"]["shared"]
    if field == "leaves":
        record["phases"]["second"]["vulkan_leaves"][0]["inputs"][0][0] = True
    elif field == "second-copy":
        # Scalar first upstream now legitimately has no materialization. The
        # nontrivial second-gradient layout copies remain a required closure.
        record["phases"]["second"]["vulkan_ops"] = [op for op in record["phases"]["second"]["vulkan_ops"] if op not in ("aten::clone", "aten::copy_")]
    elif field == "options":
        record = copy.deepcopy(document["records"]["g3.sgd-zero.async"])
        record["vulkan"]["optimizer_options"]["lr"] += .0001
    else:
        tensor[field] = {"stride": [1, 1], "offset": 1, "history_nodes": [], "shape": [True, 3],
                         "dtype": "torch.float64", "device": "cpu", "requires_grad": False}[field]
    with pytest.raises(ValueError):
        validate_composed_evidence(document_with(document, record), ROOT)


@pytest.mark.parametrize("name,count", [
    ("g3.output-first.async", 1), ("g3.output-first.async", 3),
    ("g3.mse-parameter-hvp.async", 3),
    ("g3.sgd-none.async", 11), ("g3.sgd-zero.sync", 11),
    ("g3.mutation-shared.async", 3), ("g3.mutation-input.sync", 3),
])
def test_counter_only_model_materialization_forgery(document, name, count):
    document = source_current_fixture(document)
    record = copy.deepcopy(document["records"][name])
    phases = copy.deepcopy(record["phases"])
    record["counters"][1] = count
    assert record["phases"] == phases
    with pytest.raises(ValueError, match="materialization minimum"):
        validate_composed_evidence(document_with(document, record), ROOT)


def test_source_geometry_model_minima_include_each_executed_forward():
    from composed_matmul_evidence import REQUIRED_SCENARIOS, model_materialization_minima
    for scenario in REQUIRED_SCENARIOS.values():
        minima = model_materialization_minima(scenario)
        forwards = {k: v for k, v in minima.items() if k.endswith("forward")}
        assert list(forwards.values()) == ([4, 4, 4] if scenario["kind"] == "training" else [4])
        expected = 12 if scenario["kind"] == "training" else 4
        assert sum(minima.values()) == expected
        if scenario["kind"] == "mutation":
            assert minima["backward"] == 0 and "second" not in minima


# ---------------------------------------------------------------------------
# CPU selection tests for the composed CLI and the active-model resolver.
# The fixtures below are SYNTHETIC candidate roots with stubbed semantic leaves:
# they isolate selection/ordering and are NOT current evidence. Their success
# never substitutes for the real canonical pointer/envelope checks.
# ---------------------------------------------------------------------------
import builtins
import importlib
import importlib.abc
import io
import os
import sys
import ast

from test_vulkan_bootstrap_integrity import (  # noqa: F401  (fixtures registered by name)
    strict_boundary, built_candidate, candidate_fixture, origin_fixture, original_objects, encoded,
)
from tools import vulkan_bootstrap_integrity as integrity

SIDECAR = "docs/vulkan_bootstrap_provenance.json"
HISTORICAL_MODELS = "docs/vulkan_composed_matmul_coverage.json"


@pytest.fixture
def cli(monkeypatch):
    module = importlib.import_module("tools.validate_vulkan_composed_matmul")
    monkeypatch.setattr(sys, "path", list(sys.path))  # insertions are test-local
    return module


@pytest.fixture
def selected(strict_boundary, cli, monkeypatch):
    """The CLI pointed at the synthetic root, with every historical open recorded."""
    monkeypatch.setattr(cli, "ROOT", strict_boundary.root)
    opened = []
    real_open = io.open

    def spy(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened.append(os.fspath(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    monkeypatch.setattr(builtins, "open", spy)
    strict_boundary.cli, strict_boundary.opened = cli, opened
    return strict_boundary


def historical_opened(p):
    return [path for path in p.opened if path.endswith(HISTORICAL_MODELS)]


def test_default_cli_selects_active_pointer_models_not_the_historical_document(selected, capsys, original_objects):
    p = selected
    historical = json.loads(original_objects["blobs"][HISTORICAL_MODELS])
    assert p.candidate.envelope["document"] != historical  # synthetic payload differs
    assert p.cli.main([]) == 0
    out = capsys.readouterr().out
    assert "18 records validated (current schema 2; integrity=ok cpu_semantic=ok live=not-run" in out
    assert "HISTORICAL" not in out
    # The strict leaf received the ACTIVE envelope document (asserted by the double).
    assert p.events == ["receipt", "wrapper", "loaded", "epoch", "manifest-file", "models"]
    assert historical_opened(p) == []


@pytest.mark.parametrize("leaf", ["epoch", "manifest-file", "models"])
def test_default_cli_strict_leaf_failures_propagate(selected, capsys, leaf):
    p = selected
    p.state["fail"] = leaf
    assert p.cli.main([]) == 1
    assert "composed model validation failed: cpu forgery" in capsys.readouterr().err
    assert historical_opened(p) == []


def test_default_cli_stale_receipt_fails_before_wrapper_registration(selected, capsys):
    p = selected
    p.state["receipt_error"] = True
    assert p.cli.main([]) == 1
    assert "external identity forgery" in capsys.readouterr().err
    assert p.events == ["receipt"]
    assert historical_opened(p) == []


@pytest.mark.parametrize("fault", ["missing-pointer", "missing-envelope", "malformed-schema", "valid-schema-1"])
def test_default_cli_current_selection_failures_never_fall_back_to_history(selected, capsys, fault):
    p = selected
    model = p.root / p.candidate.pointer["current"]["model"]["path"]
    if fault == "missing-pointer":
        (p.root / SIDECAR).unlink()
    elif fault == "missing-envelope":
        model.unlink()
    elif fault == "malformed-schema":
        (p.root / SIDECAR).write_bytes(encoded({**p.candidate.pointer, "schema_version": 3}))
    else:
        # The authentic, valid historical schema-1 sidecar is not current evidence.
        (p.root / SIDECAR).write_bytes(p.candidate.predecessor)
    assert p.cli.main([]) == 1
    assert "composed model validation failed" in capsys.readouterr().err
    assert p.events == []  # failed in pure selection, before any wrapper/semantic work
    assert historical_opened(p) == []


@pytest.mark.parametrize("argv", [["--live", "--mode", "async"], ["--live", "--mode", "sync"]])
@pytest.mark.parametrize("fault", ["missing-pointer", "missing-envelope", "valid-schema-1"])
def test_live_cli_requires_current_schema_2_and_never_falls_back(selected, capsys, argv, fault):
    p = selected
    if fault == "missing-pointer":
        (p.root / SIDECAR).unlink()
    elif fault == "missing-envelope":
        (p.root / p.candidate.pointer["current"]["model"]["path"]).unlink()
    else:
        (p.root / SIDECAR).write_bytes(p.candidate.predecessor)
    assert p.cli.main(argv) == 1
    assert "composed model validation failed" in capsys.readouterr().err
    assert p.events == []
    assert historical_opened(p) == []


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_live_cli_qualifies_the_current_envelope_for_its_own_mode(selected, monkeypatch, capsys, mode):
    p = selected
    p.state["mode"] = mode
    monkeypatch.setenv("PYTORCH_VULKAN_ASYNC_EXECUTION", "1" if mode == "async" else "0")
    assert p.cli.main(["--live", "--mode", mode]) == 0
    assert f"live={mode}-ok" in capsys.readouterr().out
    assert p.events.index("loaded") < p.events.index("epoch")
    assert p.events[-2:] == ["epoch-live", "models-live"]
    assert historical_opened(p) == []


def test_live_cli_wrong_process_mode_and_leaf_failures_fail(selected, monkeypatch, capsys):
    p = selected
    monkeypatch.setenv("PYTORCH_VULKAN_ASYNC_EXECUTION", "0")
    assert p.cli.main(["--live", "--mode", "async"]) == 1
    assert "execution" in capsys.readouterr().err
    monkeypatch.setenv("PYTORCH_VULKAN_ASYNC_EXECUTION", "1")
    p.state["fail"] = "epoch-live"
    assert p.cli.main(["--live", "--mode", "async"]) == 1
    assert "cpu forgery" in capsys.readouterr().err


def test_explicit_provenance_view_selects_that_candidate_pointer(selected, capsys):
    p = selected
    view = p.root / "candidate-view.json"
    view.write_bytes((p.root / SIDECAR).read_bytes())
    (p.root / SIDECAR).unlink()  # the canonical pointer must not be consulted
    assert p.cli.main(["--provenance", str(view)]) == 0
    assert "18 records validated (current schema 2" in capsys.readouterr().out
    assert p.cli.main([]) == 1  # without the explicit view there is no current pointer


def test_explicit_coverage_is_labeled_historical_wrapper_first_and_not_current(selected, capsys):
    p = selected
    historical = p.root / "explicit-historical-models.json"
    historical.write_bytes(encoded({"schema_version": 1, "records": {"x": {}, "y": {}}}))
    # No active pointer is needed or consulted for an explicit historical replay.
    (p.root / SIDECAR).unlink()
    p.model_module.validate_composed_evidence = lambda document, root: (
        p.events.append("models"), None)[1]
    assert p.cli.main(["--coverage", str(historical)]) == 0
    out = capsys.readouterr().out
    assert "HISTORICAL schema-1 CPU replay only; NOT current-release evidence" in out
    assert "integrity=not-checked" in out and "live=not-run" in out
    assert p.events == ["receipt", "wrapper", "loaded", "models"]  # wrapper-first
    # It never selects current evidence: no envelope/epoch/manifest validation ran.
    assert "epoch" not in p.events and "manifest-file" not in p.events


def test_explicit_coverage_requires_wrapper_identity_before_replay(selected, capsys):
    p = selected
    historical = p.root / "explicit-historical-models.json"
    historical.write_bytes(encoded({"schema_version": 1, "records": {}}))
    p.state["receipt_error"] = True
    assert p.cli.main(["--coverage", str(historical)]) == 1
    assert p.events == ["receipt"]


@pytest.mark.parametrize("argv", [
    ["--coverage", "a.json", "--provenance", "b.json"],
    ["--live", "--mode", "async", "--coverage", "a.json"],
    ["--live"],
    ["--mode", "async"],
    ["--live", "--mode", "other"],
])
def test_cli_option_contract_rejects_ambiguous_selection(cli, argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2
    assert capsys.readouterr().err


def test_cli_help_is_backend_and_semantic_helper_independent():
    program = r'''
import importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root in {"torch", "pytorch_vulkan", "composed_matmul_evidence"} or name in {
                "tools.vulkan_model_qualification", "tools.vulkan_bootstrap_integrity",
                "tools.validate_vulkan_bootstrap_provenance"}:
            raise ImportError("blocked before argument parsing: " + name)
sys.meta_path.insert(0, Block())
sys.argv = ["validator", "--help"]
try:
    runpy.run_path(sys.argv_script, run_name="__main__")
except SystemExit as stop:
    raise SystemExit(stop.code)
'''.replace("sys.argv_script", repr(str(ROOT / "tools/validate_vulkan_composed_matmul.py")))
    result = subprocess.run([sys.executable, "-I", "-c", program], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--coverage" in result.stdout and "--live" in result.stdout and "--provenance" in result.stdout


class PoisonedModule:
    def __init__(self, name):
        self.name = name

    def __getattr__(self, attribute):
        pytest.fail(f"{self.name}.{attribute} used by the pure resolver")


def test_pure_resolver_never_invokes_cli_or_strict_model_validators(candidate_fixture, monkeypatch):
    root, candidate = candidate_fixture
    forbidden = ("tools.validate_vulkan_composed_matmul", "tools.validate_vulkan_bootstrap_provenance",
                 "tools.vulkan_model_qualification", "composed_matmul_evidence", "pytorch_vulkan")

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name in forbidden:
                pytest.fail(f"resolver imported {name}")

    tools_package = importlib.import_module("tools")
    for name in forbidden:
        monkeypatch.setitem(sys.modules, name, PoisonedModule(name))
        monkeypatch.delattr(tools_package, name.rpartition(".")[2], raising=False)
    monkeypatch.setattr(sys, "meta_path", [Block(), *sys.meta_path])
    assert integrity.resolve_active_model(root) == candidate.envelope["document"]
    # Static boundary: no import path from the pure module to any strict validator.
    tree = ast.parse(Path(integrity.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "") for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {f"{node.module}.{alias.name}" for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert not imported & set(forbidden)
    assert "importlib" not in imported


def test_strict_model_validator_never_resolves_pointers(strict_boundary, monkeypatch):
    p = strict_boundary

    def refuse(*args, **kwargs):
        pytest.fail("strict validator resolved a pointer")

    monkeypatch.setattr(integrity, "resolve_active_model", refuse)
    monkeypatch.setattr(integrity, "load_candidate", refuse)
    for name in ("resolve_active_model", "load_candidate"):
        if hasattr(p.qualification, name):
            monkeypatch.setattr(p.qualification, name, refuse)
    assert p.qualification.validate_offline(p.root, p.candidate)["level"] == "offline"
    assert p.qualification.qualify_live(p.root, p.candidate, "async")["level"] == "live"
    tree = ast.parse(Path(p.qualification.__file__).read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {"resolve_active_model", "load_candidate", "SIDECAR"}
