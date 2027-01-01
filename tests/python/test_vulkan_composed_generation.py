"""Fresh composed generation compares captures; published history stays immutable."""
import ast
from pathlib import Path

from composed_matmul_evidence import capture_composed_evidence, validate_composed_evidence
from mse_capability_evidence import capture_all_mse_cases, qualify_mse_current_runtime
from tools.vulkan_bootstrap_integrity import resolve_active_model

ROOT = Path(__file__).resolve().parents[2]


def test_fresh_composed_manifest_and_model_generation():
    import pytorch_vulkan
    import vulkan_conformance as vc
    from tools import generate_vulkan_capabilities as generator
    mode = pytorch_vulkan._C.execution_mode()
    from tools import vulkan_epoch
    historical = vulkan_epoch.current_coverage(ROOT)
    expected_mode = historical if mode == "async" else vulkan_epoch.sync_records(ROOT, "mse")
    fresh = capture_all_mse_cases()
    qualify_mse_current_runtime(fresh, ROOT)
    for name, record in fresh.items():
        expected = expected_mode[name]
        # HEAD and path are provenance, never execution identity requirements.
        for key in ("checkout_head", "extension_path"):
            record["mse_autograd_evidence"]["runtime_identity"][key] = expected["mse_autograd_evidence"]["runtime_identity"][key]
        assert record == expected
    with vc.coverage_recording():
        for case in vc.ALL_CASES:
            if case.name.startswith("scalar-division.") or case.name == "loss.mse.rank1":
                result, expected, inputs = vc.run_and_compare(case, return_inputs=True)
                vc.assert_result_parity(result, expected, case)
                if case.check_gradients:
                    vc.assert_gradients(case)
                vc.record_coverage(case, inputs, result, gradients=case.check_gradients, parity=True)
        fresh.update(vc.coverage_snapshot())
    candidate = {**historical, **fresh}
    assert all(candidate[k] == v for k, v in historical.items() if k not in fresh)
    manifest = generator.build_coverage_manifest(candidate)
    generator._attach_evidence_basis(manifest)
    assert (ROOT / "docs/vulkan_capabilities.json").read_text() == generator.render(manifest)
    # The ACTIVE schema-2 current model document: the historical schema-1 model
    # file is lineage only and is never an expected-payload fallback.
    published = resolve_active_model(ROOT)
    validate_composed_evidence(published, ROOT)
    for name, record in capture_composed_evidence()["records"].items():
        expected = published["records"][name]
        for key in ("checkout_head", "extension_path"):
            record["runtime_identity"][key] = expected["runtime_identity"][key]
        assert record == expected


def test_generation_gate_uses_active_model_and_retains_every_comparison():
    """CPU source audit of the separately authorized GPU gate above (never executes it)."""
    source = Path(__file__).read_text()
    tree = ast.parse(source)
    gate = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "test_fresh_composed_manifest_and_model_generation")
    body = ast.get_source_segment(source, gate)
    calls = [n.func.id for n in ast.walk(gate) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    # Model selection is the ACTIVE schema-2 pointer; history is never read here.
    assert calls.count("resolve_active_model") == 1
    assert "vulkan_composed_matmul_coverage.json" not in body and "json.loads" not in body
    # Every original fresh-generation comparison remains.
    for required in ("capture_all_mse_cases", "qualify_mse_current_runtime", "capture_composed_evidence",
                     "validate_composed_evidence", "build_coverage_manifest", "_attach_evidence_basis",
                     "vulkan_epoch.current_coverage", "vulkan_epoch.sync_records"):
        assert required in body, required
    assert body.count("assert record == expected") == 2
    assert "assert all(candidate[k] == v for k, v in historical.items() if k not in fresh)" in body
    assert 'assert (ROOT / "docs/vulkan_capabilities.json").read_text() == generator.render(manifest)' in body
    # Only the existing informational runtime fields are normalized.
    assert body.count('("checkout_head", "extension_path")') == 2
    assert 'record["mse_autograd_evidence"]["runtime_identity"][key] = expected' in body
    assert 'record["runtime_identity"][key] = expected["runtime_identity"][key]' in body
