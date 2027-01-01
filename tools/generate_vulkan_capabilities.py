"""Generate docs/vulkan_capabilities.json.

Derived fields come from the C++ registrations and the conformance registry.
Declared fields come from tools.vulkan_capability_declarations. Output is
deterministic so a drift test can byte-compare it against the committed file.
"""

from __future__ import annotations

import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/python"))

from tools.validate_vulkan_capabilities import (  # noqa: E402
    REQUIRED_ENTRY_KEYS,
    _source_registration_inventory,
    load_coverage_evidence,
    validate_stock_composite_routes,
    validate_overrideable_backward_evidence,
    validate_vector_matmul_evidence,
)  # noqa: E402
from tools.vulkan_capability_declarations import (  # noqa: E402
    DECLARATIONS,
    STOCK_COMPOSITE_ROUTES,
    STOCK_LINEAR_ROUTE_CASES,
    UNQUALIFIED_PORTED_SCHEMAS,
)
import vulkan_conformance as vc  # noqa: E402

MANIFEST = ROOT / "docs/vulkan_capabilities.json"
COVERAGE_RECORD = ROOT / "docs/vulkan_coverage.json"

ENTRY_ORDER = (
    'aten::bmm.default',
    'aten::_adaptive_avg_pool2d.default',
    'aten::_adaptive_avg_pool2d_backward.default',
    'aten::_copy_from.default',
    'aten::_log_softmax.default',
    'aten::_log_softmax.out',
    'aten::_log_softmax_backward_data.out',
    'aten::_reshape_alias.default',
    'aten::_softmax.default',
    'aten::_softmax.out',
    'aten::_softmax_backward_data.out',
    'aten::_to_copy.default',
    'aten::abs.default',
    'aten::add.Scalar',
    'aten::add.Scalar_out',
    'aten::add.Tensor',
    'aten::add.out',
    'aten::add_.Tensor',
    'aten::addcdiv_.default',
    'aten::addcmul_.default',
    'aten::addmm.default',
    'aten::addmm.out',
    'aten::amax.default',
    'aten::amax.out',
    'aten::amin.default',
    'aten::amin.out',
    'aten::argmax.default',
    'aten::as_strided.default',
    'aten::convolution.default',
    'aten::convolution_backward.default',
    'aten::copy_.default',
    'aten::div.Tensor',
    'aten::div_.Scalar',
    'aten::empty.memory_format',
    'aten::empty_strided.default',
    'aten::gelu.default',
    'aten::gelu_backward.grad_input',
    'aten::lerp.Scalar_out',
    'aten::lerp_.Scalar',
    'aten::linear.default',
    'aten::masked_select.default',
    'aten::mean.dim',
    'aten::mm.default',
    'aten::matmul.default',
    'aten::mse_loss.default',
    'aten::mse_loss_backward.default',
    'aten::mul.Scalar',
    'aten::mul.Scalar_out',
    'aten::mul.Tensor',
    'aten::mul.out',
    'aten::mul_.Scalar',
    'aten::native_batch_norm.default',
    'aten::native_batch_norm_backward.default',
    'aten::neg.default',
    'aten::nll_loss_backward.default',
    'aten::nll_loss_backward.grad_input',
    'aten::nll_loss_forward.default',
    'aten::nll_loss_forward.output',
    'aten::prod.dim_int',
    'aten::prod.int_out',
    'aten::relu.default',
    'aten::reshape.default',
    'aten::rsub.Scalar',
    'aten::rsub.Scalar_out',
    'aten::sigmoid.default',
    'aten::sigmoid_backward.grad_input',
    'aten::sqrt.out',
    'aten::sub.Scalar',
    'aten::sub.Scalar_out',
    'aten::sub.Tensor',
    'aten::sub.out',
    'aten::sum.dim_IntList',
    'aten::tanh.default',
    'aten::tanh_backward.grad_input',
    'aten::view.default',
    'aten::zero_.default',
    'aten::concat.default',
    'aten::_copy_from_and_resize.default',
    'aten::_local_scalar_dense.default',
    'aten::_native_multi_head_attention.default',
    'aten::_native_multi_head_attention.out',
    'aten::_transform_bias_rescale_qkv.default',
    'aten::_upsample_nearest_exact2d.out',
    'aten::_upsample_nearest_exact2d_backward.grad_input',
    'aten::abs.out',
    'aten::add_.Scalar',
    'aten::addcdiv.out',
    'aten::addcmul.out',
    'aten::arange.start_out',
    'aten::argmax.out',
    'aten::atan.out',
    'aten::avg_pool2d.out',
    'aten::avg_pool2d_backward.grad_input',
    'aten::bernoulli_.float',
    'aten::binary_cross_entropy.default',
    'aten::binary_cross_entropy_backward.default',
    'aten::binary_cross_entropy_backward.grad_input',
    'aten::bitwise_and.Tensor_out',
    'aten::bitwise_not.out',
    'aten::bitwise_or.Tensor_out',
    'aten::bitwise_xor.Tensor_out',
    'aten::bmm.out',
    'aten::cat.out',
    'aten::cat.default',
    'aten::ceil.default',
    'aten::ceil.out',
    'aten::clamp.out',
    'aten::clamp_min.out',
    'aten::convolution_backward_overrideable.default',
    'aten::convolution_overrideable.default',
    'aten::div.out',
    'aten::dot.default',
    'aten::mv.default',
    'aten::eq.Scalar_out',
    'aten::eq.Tensor_out',
    'aten::exp.out',
    'aten::fill_.Scalar',
    'aten::ge.Scalar_out',
    'aten::ge.Tensor_out',
    'aten::gelu.out',
    'aten::gt.Scalar',
    'aten::gt.Scalar_out',
    'aten::gt.Tensor_out',
    'aten::hardsigmoid.out',
    'aten::hardsigmoid_backward.grad_input',
    'aten::hardswish_.default',
    'aten::hardswish_backward.default',
    'aten::hardtanh.default',
    'aten::hardtanh_.default',
    'aten::hardtanh_backward.default',
    'aten::isfinite.out',
    'aten::isfinite.default',
    'aten::le.Scalar_out',
    'aten::le.Tensor_out',
    'aten::leaky_relu.out',
    'aten::leaky_relu_backward.grad_input',
    'aten::log.out',
    'aten::log_sigmoid_backward.default',
    'aten::log_sigmoid_backward.grad_input',
    'aten::log_sigmoid_forward.default',
    'aten::log_sigmoid_forward.output',
    'aten::logit.default',
    'aten::logit.out',
    'aten::lt.Scalar',
    'aten::lt.Scalar_out',
    'aten::lt.Tensor_out',
    'aten::max.default',
    'aten::max_pool2d_with_indices.default',
    'aten::maximum.out',
    'aten::mean.default',
    'aten::mean.out',
    'aten::min.default',
    'aten::minimum.out',
    'aten::mm.out',
    'aten::mul_.Tensor',
    'aten::native_dropout.default',
    'aten::native_dropout_backward.default',
    'aten::native_layer_norm.default',
    'aten::native_layer_norm_backward.default',
    'aten::ne.Scalar_out',
    'aten::ne.Tensor',
    'aten::ne.Tensor_out',
    'aten::neg.out',
    'aten::normal_.default',
    'aten::pow.Tensor_Scalar_out',
    'aten::reciprocal.out',
    'aten::relu.out',
    'aten::resize_.default',
    'aten::round.out',
    'aten::set_.source_Storage',
    'aten::set_.source_Storage_storage_offset',
    'aten::set_.default',
    'aten::set_.source_Tensor',
    'aten::sgn.out',
    'aten::sigmoid.out',
    'aten::silu.out',
    'aten::silu_backward.grad_input',
    'aten::sub_.Scalar',
    'aten::sub_.Tensor',
    'aten::sum.IntList_out',
    'aten::sum.default',
    'aten::tanh.out',
    'aten::tanh_.default',
    'aten::threshold_backward.grad_input',
    'aten::uniform_.default',
    'aten::upsample_bilinear2d.out',
    'aten::upsample_bilinear2d_backward.grad_input',
    'aten::upsample_nearest2d.out',
    'aten::upsample_nearest2d_backward.grad_input',
    'aten::abs_.default',
    'aten::relu_.default',
    'aten::ceil_.default',
    'aten::gelu_.default',
    'aten::avg_pool2d.default',
    'aten::avg_pool2d_backward.default',
    'aten::max_pool2d_with_indices_backward.default',
    'aten::upsample_nearest2d.default',
    'aten::upsample_nearest2d_backward.default',
    'aten::_upsample_nearest_exact2d.default',
    'aten::_upsample_nearest_exact2d_backward.default',
    'aten::upsample_bilinear2d.default',
    'aten::upsample_bilinear2d_backward.default',
    'aten::stack.default',
    'aten::_pin_memory.default',
    'aten::is_pinned.default',
)
ENTRY_ORDER += UNQUALIFIED_PORTED_SCHEMAS

# Include deliberate pending declarations, without adding them to supported
# stock-composite routes or changing any historical validation gate.
from tools.vulkan_capability_declarations import REDUCTION_PENDING_PUBLICATION
ENTRY_ORDER += tuple(schema for schema in REDUCTION_PENDING_PUBLICATION if schema not in ENTRY_ORDER)
from tools.vulkan_capability_declarations import RETIRED_SCHEMAS
ENTRY_ORDER += tuple(schema for schema in RETIRED_SCHEMAS if schema not in ENTRY_ORDER)


def _case_index() -> dict[str, dict[str, object]]:
    """Schema -> the declaration fields its supported cases contribute."""
    from vulkan_conformance import ALL_CASES

    index: dict[str, dict[str, object]] = {}
    for schema in DECLARATIONS:
        index[schema] = {
            "test_cases": [],
            "tests": {"tests/python/test_vulkan_operator_capabilities.py"},
            "shapes": set(),
        }
    for case in ALL_CASES:
        entry = index.setdefault(
            case.declaration_id,
            {
                "test_cases": [],
                "tests": {"tests/python/test_vulkan_operator_capabilities.py"},
                "shapes": set(),
            },
        )
        entry["test_cases"].append(
            {"name": case.name, "supported": case.supported}
        )
        if not case.supported:
            continue
        entry["tests"].add("tests/python/test_vulkan_conformance.py")
        for shape in case.declared_shapes:
            entry["shapes"].add(shape)
    # Publication projection is separate from the authenticated capture inventory.
    for case in vc.REDUCTION_PUBLICATION_CASES:
        entry = index[case.declaration_id]
        entry["test_cases"].append({"name": case.name, "supported": True})
        entry["tests"].update({
            "tests/python/test_vulkan_reduction_qualification.py",
            "tests/python/test_vulkan_reduction_capability_evidence.py",
            ("tests/python/test_vulkan_global_prod.py" if case.declaration_id == "aten::prod.default"
             else "tests/python/test_vulkan_global_extrema.py"),
        })
        for tensor in case.inputs():
            if isinstance(tensor, torch.Tensor) and tensor.ndim:
                entry["shapes"].add("x".join(map(str, tensor.shape)))
    for schema in (
        "aten::avg_pool2d_backward.grad_input",
        "aten::upsample_bilinear2d_backward.grad_input",
        "aten::upsample_nearest2d_backward.grad_input",
        "aten::_upsample_nearest_exact2d_backward.grad_input",
    ):
        index[schema]["tests"].add(
            "tests/python/test_vulkan_pooling_out.py"
            if schema == "aten::avg_pool2d_backward.grad_input"
            else "tests/python/test_vulkan_interpolation_out.py"
        )
    for schema in ("aten::nll_loss_forward.output", "aten::nll_loss_backward.grad_input"):
        index[schema]["tests"].add("tests/python/test_vulkan_nll_loss_out.py")
    case_names_by_schema = {
        schema: {case["name"] for case in entry["test_cases"]}
        for schema, entry in index.items()
    }
    from vector_matmul_capability_evidence import VECTOR_MATMUL_CASES

    for case in VECTOR_MATMUL_CASES:
        entry = index[case["schema"]]
        if case["name"] not in case_names_by_schema[case["schema"]]:
            entry["test_cases"].append({"name": case["name"], "supported": True})
            case_names_by_schema[case["schema"]].add(case["name"])
        entry["tests"].add("tests/python/test_vulkan_vector_matmul_capability_evidence.py")
        for shape in case["shapes"]:
            if shape:
                entry["shapes"].add("x".join(map(str, shape)))
    from general_matmul_cases import GENERAL_MATMUL_CASES
    from general_matmul_capability_evidence import validate_general_matmul_conformance_case
    entry = index["aten::matmul.default"]
    for case in GENERAL_MATMUL_CASES:
        coincident = [c for c in ALL_CASES if c.name == case["id"]]
        if len(coincident) != 1 or coincident[0].declaration_id != "aten::matmul.default" or coincident[0].expected_shape != case["output_shape"]:
            raise ValueError(f"{case['id']}: conflicting conformance/evidence fixture")
        expected_shapes = tuple("x".join(map(str, s)) for s in case["base_shapes"])
        if coincident[0].declared_shapes != expected_shapes:
            raise ValueError(f"{case['id']}: conflicting conformance/evidence shapes")
        validate_general_matmul_conformance_case(coincident[0], case)
        entry["tests"].update({"tests/python/test_vulkan_general_matmul.py",
                               "tests/python/test_vulkan_general_matmul_capability_evidence.py"})
    for pin_schema in ("aten::_pin_memory.default", "aten::is_pinned.default"):
        index[pin_schema]["tests"].add("tests/python/test_vulkan_copy_contracts.py")
    linear_entry = index["aten::linear.default"]
    linear_entry["tests"].add("tests/python/test_vulkan_linear.py")
    for route_case in STOCK_LINEAR_ROUTE_CASES:
        linear_entry["test_cases"].append({"name": route_case["name"], "supported": True})
    from mse_capability_evidence import REQUIRED_CASES as MSE_CASES, validate_mse_conformance_case
    for name, fixture in MSE_CASES.items():
        coincident = [c for c in ALL_CASES if c.name == name]
        if len(coincident) != 1:
            raise ValueError(name + ": conflicting conformance/evidence IDs")
        validate_mse_conformance_case(coincident[0], fixture)
    index["aten::mse_loss.default"]["tests"].update({
        "tests/python/test_vulkan_mse_autograd.py", "tests/python/test_vulkan_mse_capability_evidence.py"})
    return index


def _build_manifest() -> dict:
    schemas = set(DECLARATIONS)
    cases = _case_index()
    entries = []
    for schema in ENTRY_ORDER:
        if schema not in schemas:
            continue
        declared = DECLARATIONS[schema]
        entry = deepcopy(declared)
        entry["schema"] = schema
        case = cases.get(schema, {"test_cases": [], "tests": set(), "shapes": set()})
        entry["test_cases"] = list(case["test_cases"])
        entry["tests"] = sorted(case["tests"])
        entry["shape_constraints"] = sorted(case["shapes"]) or ["unwitnessed"]
        entries.append(entry)
    return {"entries": entries, "version": 1}


def load_coverage_record() -> dict[str, dict]:
    """Eligible current evidence from the epoch; generation fails closed without one."""
    return load_coverage_evidence(ROOT)


def build_manifest() -> dict:
    manifest = build_coverage_manifest(load_coverage_record())
    _attach_evidence_basis(manifest)
    return manifest


def _witnesses_by_schema(coverage: dict[str, dict]) -> dict[str, dict[str, list]]:
    witnesses: dict[str, dict[str, set]] = {}
    for name, record in coverage.items():
        if not record.get("parity"):
            continue
        bucket = witnesses.setdefault(
            record["schema"],
            {"dtypes": set(), "ranks": set(), "pairs": set(), "cases": set(), "reverse_second_order_cases": set(), "reverse_first_order_graph_cases": set(), "reverse_selected_third_order_cases": set()},
        )
        primary = record.get("primary_input")
        if primary is not None:
            bucket["dtypes"].add(primary["dtype"])
            bucket["ranks"].add(primary["rank"])
            bucket["pairs"].add((primary["dtype"], primary["rank"]))
        bucket["cases"].add(name)
        if record.get("reverse_autograd") == {"order": 2, "graph_preserved": True}:
            bucket["reverse_second_order_cases"].add(name)
        graph = record.get("graph_autograd")
        if graph is not None:
            if "first_reverse" in graph["directions"]:
                bucket["reverse_first_order_graph_cases"].add(name)
            if "selected_third_d_g_d_x_d_w" in graph["directions"]:
                bucket["reverse_selected_third_order_cases"].add(name)
            if any(direction.startswith("second_reverse") for direction in graph["directions"]):
                bucket["reverse_second_order_cases"].add(name)
        vector_graph = record.get("vector_matmul_evidence", {}).get("graph")
        general = record.get("general_matmul_evidence")
        mse = record.get("mse_autograd_evidence")
        if mse is not None:
            bucket["reverse_first_order_graph_cases"].add(name)
        if general is not None:
            if general["first"]:
                bucket["reverse_first_order_graph_cases"].add(name)
            if general["mixed"]:
                bucket["reverse_second_order_cases"].add(name)
        if vector_graph is not None:
            if ("first_reverse" in vector_graph.get("directions", [])
                    and DECLARATIONS[record["schema"]]["autograd"] in {
                        "reverse_first_order_graph_witnessed",
                        "reverse_finite_second_order_witnessed",
                        "reverse_selected_third_order_witnessed",
                    }):
                bucket["reverse_first_order_graph_cases"].add(name)
            if "selected_mixed_reverse" in vector_graph.get("directions", []):
                bucket["reverse_second_order_cases"].add(name)
    return {
        schema: {
            key: [list(pair) for pair in sorted(value)] if key == "pairs" else sorted(value)
            for key, value in bucket.items()
            if key == "cases" or value
        }
        for schema, bucket in witnesses.items()
    }


def build_coverage_manifest(coverage: dict[str, dict]) -> dict:
    from tools.validate_vulkan_capabilities import (
        validate_convolution_evidence,
        validate_tensor_list_evidence,
    )

    validate_tensor_list_evidence(coverage, require_complete=True)
    validate_convolution_evidence(coverage, require_complete=True)
    validate_vector_matmul_evidence(coverage, ROOT, require_complete=True)
    from general_matmul_capability_evidence import validate_general_matmul_evidence
    validate_general_matmul_evidence(coverage, ROOT, require_complete=True)
    from mse_capability_evidence import validate_mse_evidence
    validate_mse_evidence(coverage, ROOT, require_complete=True)
    vc.validate_graph_autograd_evidence(coverage, _build_manifest()["entries"])
    manifest = _build_manifest()
    source, rejected = _source_registration_inventory(ROOT / "src")
    validate_stock_composite_routes(
        STOCK_COMPOSITE_ROUTES, manifest["entries"], coverage, source, rejected
    )
    by_schema = _witnesses_by_schema(coverage)
    for entry in manifest["entries"]:
        entry["witnesses"] = by_schema.get(
            entry["schema"], {"dtypes": [], "ranks": [], "pairs": [], "cases": []}
        )
        if entry["autograd"] == "reverse_second_order_witnessed":
            reverse_cases = entry["witnesses"].get("reverse_second_order_cases", [])
            if not reverse_cases:
                raise ValueError(f"{entry['schema']}: reverse second-order declaration has no executed evidence")
        observed = sorted(
            {
                shape
                for name in entry["witnesses"]["cases"]
                for shape in coverage[name]["input_shapes"]
            }
        )
        declared = [shape for shape in entry["shape_constraints"] if shape != "unwitnessed"]
        if set(declared) - set(observed):
            raise ValueError(
                f"{entry['schema']}: declared shapes {sorted(set(declared) - set(observed))} "
                f"were not exercised; observed {observed}"
            )
    validate_overrideable_backward_evidence(manifest["entries"], coverage)
    from reduction_capability_evidence import validate_reduction_evidence, validate_reduction_entries
    from tools.vulkan_reduction_publication import expected_publication_schemas
    selected = {name: coverage[name] for name in expected_publication_schemas() if name in coverage}
    validate_reduction_evidence(selected, scope="publication")
    validate_reduction_entries(manifest["entries"], coverage)
    return manifest


def _attach_evidence_basis(manifest: dict) -> None:
    """Cite the eligible current epoch per entry; modes come only from each entry's own basis."""
    from tools import vulkan_epoch
    from tools.vulkan_evidence_common import file_sha
    from tools.vulkan_evidence_ledger import LEDGER

    epoch = vulkan_epoch.load_epoch(ROOT)
    if epoch is None:
        raise ValueError("no current qualification epoch exists; generation fails closed")
    manifest["evidence_epoch"] = {
        "epoch_id": epoch["epoch_id"], "environment": epoch["environment"],
        "ledger_sha256": file_sha(ROOT / LEDGER),
        "build_receipt_digest": epoch["build_receipt"]["digest"],
        "modes": sorted(epoch["modes"]),
    }
    for entry in manifest["entries"]:
        cases = entry["witnesses"].get("cases", [])
        if cases:
            entry["evidence_basis"], entry["evidence_modes"] = vulkan_epoch.evidence_basis(ROOT, cases)


def render(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def manifest_matches(committed_text: str, generated_manifest: dict) -> bool:
    """Whether committed bytes exactly match deterministic generated output."""
    return committed_text == render(generated_manifest)


def write_manifest() -> None:
    """Write atomically, so a failure never leaves a half-written manifest."""
    text = render(build_manifest())
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(text)
    os.replace(temporary, MANIFEST)


def _validate_declarations() -> None:
    """Reject registrations that are missing declarations."""
    registrations, _ = _source_registration_inventory(ROOT / "src")
    missing = sorted(registrations - set(DECLARATIONS))
    if missing:
        raise SystemExit(
            "vulkan_capability_declarations.py is missing declarations for: "
            + ", ".join(missing)
        )
    required = set(REQUIRED_ENTRY_KEYS) - {
        "schema",
        "test_cases",
        "tests",
        "shape_constraints",
        "witnesses",
    }
    for schema, declaration in sorted(DECLARATIONS.items()):
        keys = set(declaration)
        if keys != required:
            raise SystemExit(
                f"{schema}: declaration keys must be exactly {sorted(required)}, "
                f"got {sorted(keys)}"
            )


def _roadmap_schemas() -> set[str]:
    """Return declared schemas that are not implemented registrations yet."""
    registrations, rejected = _source_registration_inventory(ROOT / "src")
    validate_stock_composite_routes(
        STOCK_COMPOSITE_ROUTES,
        _build_manifest()["entries"],
        load_coverage_evidence(ROOT, legacy=True),
        registrations,
        rejected,
    )
    return set(DECLARATIONS) - registrations - set(STOCK_COMPOSITE_ROUTES)


if __name__ == "__main__":
    _validate_declarations()
    write_manifest()
