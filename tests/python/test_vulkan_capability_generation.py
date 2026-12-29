import json
from pathlib import Path

import pytest
import pytorch_vulkan
import torch
import vulkan_conformance as vc

from tools import generate_vulkan_capabilities as generator
from tools import validate_vulkan_capabilities as capability_validator
from tools.validate_vulkan_capabilities import (
    TRANSPOSED_CONVOLUTION_REQUIRED_CASES,
    TRANSPOSED_DEVICE,
    load_manifest,
    schema_exists,
    validate_tensor_list_evidence,
)

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = ROOT / "docs/vulkan_capabilities.json"
COVERAGE_COMMITTED = ROOT / "docs/vulkan_coverage.json"  # historical lineage only


def _current_coverage():
    """Eligible current-epoch coverage; historical records are lineage and cannot be current."""
    from tools import vulkan_epoch

    return vulkan_epoch.current_coverage(ROOT)


DERIVED_FIELDS = frozenset({"schema", "test_cases", "tests", "witnesses"})
STAGE_F_NEW_CASES = {"convolution.parameters.output-padding.ignored",
                     "convolution.backward-overrideable.bias-present.mask-111",
                     *vc.GRAPH_AUTOGRAD_REQUIRED_CASES}
MATRIX_GRAPH_GRADIENT_CASES = frozenset({
    "matrix.graph.mm.generated",
    "matrix.graph.addmm.generated",
    "matrix.graph.bmm.generated",
})


def _transposed_validator_fixture():
    import itertools

    def operand(shape):
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return {"defined": True, "dtype": "float32", "rank": len(shape),
                "shape": shape, "strides": strides, "storage_offset": 0,
                "format": "contiguous"}

    def warm(present, device):
        return ({"defined": True, "dtype": "float32", "rank": 1, "shape": [6],
                 "strides": [1], "storage_offset": 0, "device": device}
                if present else {"defined": False, "dtype": None, "rank": None,
                                 "shape": None, "strides": None,
                                 "storage_offset": None, "device": device})

    x, weight, grad, bias = [2, 4, 3, 4], [4, 3, 2, 3], [2, 6, 8, 6], [6]
    output = {}
    for state in ("present", "absent"):
        present = state == "present"
        names = [f"convolution.transposed.forward.bias-{state}"]
        for bits in itertools.product("01", repeat=3):
            names.append(f"convolution.transposed.backward.bias-{state}.mask-{''.join(bits)}")
        for name in names:
            forward = ".forward." in name
            context = {"device": TRANSPOSED_DEVICE,
                       "cpu_oracle": "torch.nn.functional.conv_transpose2d" if forward else "aten::convolution_backward.default",
                       "forward_bias_present": present, "direction": "forward" if forward else "backward",
                       "warm_forward_bias": {"cpu": warm(present, "cpu"), "vulkan": warm(present, TRANSPOSED_DEVICE)},
                       "expected_numerical_operations": [1] if forward else [],
                       "expected_result_slots": [0] if forward else [],
                       "mapping_id": "transposed-convolution-stage-e-v1"}
            if forward:
                output[name] = {"schema": "aten::convolution.default", "parity": True,
                    "convolution_context": context,
                    "convolution_operands": {"input": operand(x), "weight": operand(weight),
                        "bias": operand(bias) if present else {"defined": False}},
                    "schema_args": {"stride": [2, 1], "padding": [1, 1], "dilation": [3, 2],
                        "transposed": True, "output_padding": [2, 0], "groups": 2},
                    "output_dtype": "float32", "output_rank": 4, "output_shape": grad,
                    "primary_input": {"dtype": "float32", "rank": 4}, "input_dtypes": ["float32"],
                    "input_ranks": [1, 4] if present else [4],
                    "input_shapes": sorted(["2x4x3x4", "4x3x2x3"] + (["6"] if present else [])),
                    "execution": {"compute_dispatches": 1, "vulkan_copies": 0,
                        "explicit_transfers": 0, "fallbacks": 0,
                        "buffer_creations_delta": 0, "live_allocations_delta": 1}}
                continue
            mask = [bit == "1" for bit in name.rsplit("mask-", 1)[1]]
            operations = [op for op, bit in zip((0, 2, 3), mask) if bit]
            slots = [i for i, bit in enumerate(mask) if bit]
            context["expected_numerical_operations"] = operations
            context["expected_result_slots"] = slots
            context["output_mask"] = mask
            slot_records = []
            for i, requested in enumerate(mask):
                slot = {"index": i, "defined": requested}
                if requested:
                    shape = (x, weight, bias)[i]
                    slot.update(dtype="float32", rank=4 if i < 2 else 1, shape=shape)
                slot_records.append(slot)
            output[name] = {"schema": "aten::convolution_backward.default", "parity": True,
                "convolution_context": context,
                "convolution_operands": {"grad_output": operand(grad), "input": operand(x), "weight": operand(weight)},
                "schema_args": {"bias_sizes": [6], "stride": [2, 1], "padding": [1, 1],
                    "dilation": [3, 2], "transposed": True, "output_padding": [2, 0],
                    "groups": 2, "output_mask": mask},
                "output_slots": slot_records, "primary_input": {"dtype": "float32", "rank": 4},
                "input_dtypes": ["float32"], "input_ranks": [4],
                "input_shapes": ["2x4x3x4", "2x6x8x6", "4x3x2x3"],
                "execution": {"compute_dispatches": sum(mask), "vulkan_copies": 0,
                    "explicit_transfers": 0, "fallbacks": 0,
                    "buffer_creations_delta": 0, "live_allocations_delta": 0}}
    return output


def _complete_convolution_fixture():
    return {**generator.load_coverage_record(), **_transposed_validator_fixture()}


def test_every_declared_schema_exists_in_pytorch_dispatcher():
    """Supported and deferred claims must name real dispatcher schemas."""
    manifest = load_manifest(Path("docs/vulkan_capabilities.json"))
    missing = [
        entry["schema"]
        for entry in manifest["entries"]
        if entry["status"] != "rejected" and not schema_exists(entry["schema"])
    ]
    assert missing == [], f"manifest names schemas absent from torch.ops.aten: {missing}"


def test_transposed_complete_synthetic_fixture_passes_before_tamper_cases():
    manifest = generator.build_coverage_manifest(_complete_convolution_fixture())
    convolution = {entry["schema"]: entry for entry in manifest["entries"]
                   if entry["schema"] in {"aten::convolution.default", "aten::convolution_backward.default"}}
    observed = {name for entry in convolution.values() for name in entry["witnesses"]["cases"]}
    assert TRANSPOSED_CONVOLUTION_REQUIRED_CASES <= observed


def test_transposed_required_set_cannot_be_removed_from_coverage():
    coverage = _complete_convolution_fixture()
    for name in TRANSPOSED_CONVOLUTION_REQUIRED_CASES:
        coverage.pop(name)
    with pytest.raises(ValueError, match="required executed convolution witness"):
        generator.build_coverage_manifest(coverage)


@pytest.mark.parametrize("field,value,match", [
    ("direction", "forward", "direction"),
    ("expected_numerical_operations", [1], "operation"),
    ("expected_result_slots", [1], "slot"),
    ("warm_bias_dtype", "float64", "warm bias"),
    ("warm_bias_rank", 2, "warm bias"),
    ("warm_bias_device", "cpu", "warm bias"),
    ("warm_bias_defined", False, "warm bias"),
    ("warm_bias_missing", None, "warm bias"),
    ("forward_bias_state", False, "forward_bias_present"),
    ("weight_dtype", "float64", "operand metadata"),
    ("output_dtype", "float64", "output slot"),
    ("mask_identity", [False, False, False], "output_mask"),
    ("dispatch_count", 0, "dispatch"),
    ("mask000_allocation", 1, "mask 000"),
])
def test_transposed_end_to_end_coverage_tampering_is_rejected(field, value, match):
    coverage = _complete_convolution_fixture()
    name = ("convolution.transposed.backward.bias-present.mask-000"
            if field == "mask000_allocation"
            else "convolution.transposed.backward.bias-present.mask-100")
    record = coverage[name]
    context = record["convolution_context"]
    if field == "direction":
        context["direction"] = value
    elif field in {"expected_numerical_operations", "expected_result_slots"}:
        context[field] = value
    elif field == "warm_bias_dtype":
        context["warm_forward_bias"]["vulkan"]["dtype"] = value
    elif field == "warm_bias_device":
        context["warm_forward_bias"]["vulkan"]["device"] = value
    elif field == "warm_bias_rank":
        context["warm_forward_bias"]["vulkan"]["rank"] = value
    elif field == "warm_bias_defined":
        context["warm_forward_bias"]["vulkan"]["defined"] = value
    elif field == "warm_bias_missing":
        context.pop("warm_forward_bias")
    elif field == "forward_bias_state":
        context["forward_bias_present"] = value
    elif field == "weight_dtype":
        record["convolution_operands"]["weight"]["dtype"] = value
        record["input_dtypes"] = ["float32", "float64"]
    elif field == "output_dtype":
        record["output_slots"][0]["dtype"] = value
    elif field == "mask_identity":
        context["output_mask"] = value
        record["schema_args"]["output_mask"] = value
    elif field == "dispatch_count":
        record["execution"]["compute_dispatches"] = value
    elif field == "mask000_allocation":
        record["execution"]["buffer_creations_delta"] = value
    with pytest.raises(ValueError, match=match):
        generator.build_coverage_manifest(coverage)


def test_transposed_case_direction_cannot_be_rewritten_jointly():
    coverage = _complete_convolution_fixture()
    record = coverage["convolution.transposed.backward.bias-present.mask-100"]
    record["convolution_context"].update(
        direction="forward", expected_numerical_operations=[1], expected_result_slots=[0]
    )
    record["schema"] = "aten::convolution.default"
    with pytest.raises(ValueError, match="identity|direction|schema"):
        generator.build_coverage_manifest(coverage)


def test_schema_exists_helper_rejects_phantoms():
    """The helper itself must discriminate: real schemas yes, phantoms no."""
    assert schema_exists("aten::relu.out")
    assert schema_exists("aten::abs.default")
    assert schema_exists("aten::convolution.default")
    assert not schema_exists("aten::isfinite.out")
    assert not schema_exists("aten::_cat.default")


def _committed_entries() -> dict[str, dict]:
    data = json.loads(COMMITTED.read_text())
    return {entry["schema"]: entry for entry in data["entries"]}


def test_generated_entries_do_not_alias_nested_declarations(monkeypatch):
    import copy

    schema = "aten::convolution.default"
    original = copy.deepcopy(generator.DECLARATIONS[schema])
    monkeypatch.setitem(generator.DECLARATIONS, schema, copy.deepcopy(original))

    entry = next(
        item for item in generator._build_manifest()["entries"]
        if item["schema"] == schema
    )
    entry["dtypes"]["inputs"].append("mutation-probe")
    entry["ranks"]["min"] = -1

    assert generator.DECLARATIONS[schema] == original


def test_generated_manifest_reproduces_every_derived_field():
    committed = _committed_entries()
    generated = {
        entry["schema"]: entry for entry in generator.build_manifest()["entries"]
    }
    assert set(generated) == set(committed)
    for schema, entry in committed.items():
        for field in DERIVED_FIELDS:
            assert generated[schema][field] == entry[field], f"{schema}.{field}"


def test_generated_manifest_reproduces_every_declared_field():
    committed = _committed_entries()
    generated = {
        entry["schema"]: entry for entry in generator.build_manifest()["entries"]
    }
    for schema, entry in committed.items():
        for field in set(entry) - DERIVED_FIELDS:
            assert generated[schema][field] == entry[field], f"{schema}.{field}"


def test_generator_is_deterministic():
    assert generator.render(generator.build_manifest()) == generator.render(
        generator.build_manifest()
    )


def test_render_ends_with_exactly_one_newline():
    text = generator.render(generator.build_manifest())
    assert text.endswith("\n")
    assert not text.endswith("\n\n")


def test_render_has_no_schema_specific_formatting():
    manifest = {
        "entries": [
            {
                "schema": "aten::unregistered.default",
                "shape_constraints": ["example_shape"],
                "test_cases": [{"name": "example", "supported": True}],
            }
        ],
        "version": 1,
    }
    assert generator.render(manifest) == json.dumps(
        manifest, indent=2, sort_keys=True
    ) + "\n"


def test_manifest_drift_comparison_detects_tampered_text():
    committed_text = COMMITTED.read_text()
    generated = generator.build_manifest()
    tampered_text = committed_text.replace('"version": 1', '"version": 2', 1)
    assert generator.manifest_matches(committed_text, generated)
    assert not generator.manifest_matches(tampered_text, generated)


def test_missing_declaration_names_the_registered_schema(monkeypatch):
    monkeypatch.setattr(
        generator,
        "_source_registration_inventory",
        lambda _root, **_legacy: (set(generator.DECLARATIONS) | {"aten::nonexistent.default"}, set()),
    )
    with pytest.raises(SystemExit, match="missing declarations for: aten::nonexistent"):
        generator._validate_declarations()


def test_declaration_with_a_typoed_key_is_rejected(monkeypatch):
    monkeypatch.setattr(
        generator,
        "_source_registration_inventory",
        lambda _root, **_legacy: (set(generator.DECLARATIONS), set()),
    )
    broken = dict(generator.DECLARATIONS["aten::nll_loss_forward.default"])
    broken["rank"] = broken.pop("ranks")
    monkeypatch.setitem(generator.DECLARATIONS, "aten::nll_loss_forward.default", broken)
    with pytest.raises(SystemExit, match="declaration keys must be exactly"):
        generator._validate_declarations()


def test_unregistered_declarations_are_roadmap_not_errors():
    roadmap = generator._roadmap_schemas()
    # 84 until the 2026-10-22 storage-rebinding work registered (but kept deferred)
    # _copy_from_and_resize, resize_, set_.source_Storage and
    # set_.source_Storage_storage_offset; they are no longer unregistered roadmap.
    # ... and 80 -> 75 when ceil.out, sigmoid.out and tanh.out gained registrations and
    # sigmoid_ and tanh_ gained explicit reject_* registrations (now rejected, not roadmap).
    # ... and 75 -> 74 when gelu.out gained its registration.
    # ... and 74 -> 72 when native_layer_norm and native_layer_norm_backward gained registrations.
    # ... and 72 -> 68 when the four pooling/interpolation backward out schemas
    # gained supported Vulkan routes.
    # ... and 68 -> 66 when both NLL out schemas gained supported Vulkan routes.
    # ... and 66 -> 68 when the reductions expansion declared its stock-composite product
    # schemas (prod.out, prod.dim_Dimname, prod.Dimname_out) as deferred, unregistered entries.
    assert len(roadmap) == 68
    assert {"aten::prod.out", "aten::prod.dim_Dimname", "aten::prod.Dimname_out"} <= roadmap
    assert not {"aten::nll_loss_forward.output", "aten::nll_loss_backward.grad_input"} & roadmap
    assert "aten::concat.default" in roadmap
    assert "aten::reshape.default" not in roadmap
    assert not {"aten::dot.default", "aten::mv.default", "aten::matmul.default"} & roadmap
    adapter_schema = "aten::convolution_backward_overrideable.default"
    adapter_case = "convolution.backward-overrideable.bias-present.mask-111"
    assert adapter_schema not in roadmap
    committed = _committed_entries()
    assert committed[adapter_schema]["status"] == "supported"
    assert committed[adapter_schema]["autograd"] == "backward_kernel"
    assert committed[adapter_schema]["witnesses"]["cases"] == [adapter_case]


def test_roadmap_declarations_have_no_implementation_witnesses():
    committed = _committed_entries()
    for schema in generator._roadmap_schemas():
        if schema not in committed:
            continue
        declaration = generator.DECLARATIONS[schema]
        if declaration["status"] == "rejected":
            continue
        assert declaration["status"] == "deferred"
        assert declaration["reason"] == "deferred_contract"
        assert committed[schema]["test_cases"] == []


def test_every_supported_schema_has_a_conformance_case():
    supported = {
        schema
        for schema, declaration in generator.DECLARATIONS.items()
        if declaration["status"] == "supported"
    }
    witnessed = {
        schema
        for schema, case in generator._case_index().items()
        if any(item["supported"] for item in case["test_cases"])
    }
    assert supported == witnessed


def test_matrix_graph_runtime_recapture_marks_derivative_gradients_present():
    import vulkan_conformance as vc

    names = MATRIX_GRAPH_GRADIENT_CASES
    cases = tuple(case for case in vc.SUPPORTED_CASES if case.name in names)
    fresh = _run_all_supported_cases(cases=cases)
    assert set(fresh) == names
    assert all(fresh[name]["gradients"] is True for name in names)


def test_matrix_graph_gradient_flag_exception_preserves_convolution_provenance():
    by_name = {case.name: case for case in vc.SUPPORTED_CASES}
    assert all(not by_name[name].check_gradients for name in MATRIX_GRAPH_GRADIENT_CASES)
    convolution_graph_cases = [case for case in vc.SUPPORTED_CASES
                               if case.name.startswith("convolution.graph.")]
    assert all(not case.check_gradients for case in convolution_graph_cases)
    committed = _current_coverage()
    assert all(committed[name]["gradients"] is True for name in MATRIX_GRAPH_GRADIENT_CASES)
    assert all(committed[case.name]["gradients"] is False for case in convolution_graph_cases)


def test_witnesses_field_is_derived_from_executed_coverage():
    committed = _committed_entries()
    generated = {
        entry["schema"]: entry
        for entry in generator.build_manifest()["entries"]
    }
    for schema, entry in committed.items():
        assert "witnesses" in entry, f"{schema} has no witnesses field"
        assert generated[schema]["witnesses"] == entry["witnesses"], f"{schema}.witnesses"


def test_supported_entries_only_declare_what_witnesses_exercise():
    committed = _committed_entries()
    for schema, entry in committed.items():
        if entry["status"] != "supported":
            continue
        witnesses = entry["witnesses"]
        assert witnesses["dtypes"], f"{schema} is supported with no dtype witness"
        unproven_dtypes = set(entry["dtypes"]["inputs"]) - set(witnesses["dtypes"])
        assert not unproven_dtypes, (
            f"{schema} declares input dtypes {sorted(unproven_dtypes)} that no case exercised"
        )
        proven = set(witnesses["ranks"])
        assert proven, f"{schema} is supported with no rank witness"
        for rank in range(entry["ranks"]["min"], entry["ranks"]["max"] + 1):
            if schema == "aten::linear.default":
                assert any(
                    route_case["rank"] == rank
                    for route_case in generator.STOCK_LINEAR_ROUTE_CASES
                ), f"{schema} has no named route witness for rank {rank}"
                continue
            assert rank in proven, (
                f"{schema} declares ranks {entry['ranks']['min']}-{entry['ranks']['max']} "
                f"but rank {rank} was never exercised"
            )


def test_auxiliary_and_output_ranks_do_not_witness_primary_input_rank():
    coverage = {
        "synthetic.convolution": {
            "schema": "aten::convolution.default",
            "primary_input": {"dtype": "float32", "rank": 4},
            "operands": [
                {"role": "primary_input", "dtype": "float32", "rank": 4},
                {"role": "operand", "dtype": "float32", "rank": 4},
                {"role": "operand", "dtype": "float32", "rank": 1},
            ],
            "input_dtypes": ["float32"],
            "input_ranks": [1, 4],
            "output_dtype": "float32",
            "output_rank": 1,
            "parity": True,
        }
    }
    witness = generator._witnesses_by_schema(coverage)["aten::convolution.default"]
    assert witness["ranks"] == [4]
    assert witness["dtypes"] == ["float32"]


def test_reverse_second_order_witness_requires_executed_metadata_not_gradient_flag():
    name = "arithmetic.autograd.add-tensor"
    schema = "aten::add.Tensor"
    base = {
        "schema": schema,
        "primary_input": {"dtype": "float32", "rank": 1},
        "parity": True,
        "gradients": True,
    }
    assert "reverse_second_order_cases" not in generator._witnesses_by_schema({name: base})[schema]
    witnessed = dict(base, reverse_autograd={"order": 2, "graph_preserved": True})
    assert generator._witnesses_by_schema({name: witnessed})[schema]["reverse_second_order_cases"] == [name]


def test_graph_autograd_witness_links_are_sorted_and_nested():
    name = "convolution.graph.grouped.ggI-ggW-ggb"
    record = {
        "schema": "aten::convolution.default", "parity": True,
        "primary_input": {"dtype": "float32", "rank": 4},
        "input_dtypes": ["float32"], "input_ranks": [1, 4], "input_shapes": ["1x4x6x7"],
        "graph_autograd": {"directions": ["first_reverse", "second_reverse_ggI"]},
    }
    witness = generator._witnesses_by_schema({name: record})["aten::convolution.default"]
    assert witness["reverse_first_order_graph_cases"] == [name]
    assert witness["reverse_second_order_cases"] == [name]
    assert "reverse_selected_third_order_cases" not in witness


@pytest.mark.parametrize("field,value", [("parity", False), ("output_dtype", "float64"), ("output_rank", 2)])
def test_graph_autograd_outer_contract_rejects_source_metadata_mutations(field, value, monkeypatch):
    import copy
    import vulkan_conformance as vc

    name = "convolution.graph.overrideable.first"
    coverage = _current_coverage()
    record = coverage[name]
    record[field] = value

    with pytest.raises(ValueError, match="outer|parity|output"):
        vc.validate_graph_autograd_record(name, record)
    with pytest.raises(ValueError, match="outer|parity|output"):
        generator.build_coverage_manifest(coverage)

    manifest = copy.deepcopy(load_manifest(COMMITTED))
    entry = next(item for item in manifest["entries"]
                 if item["schema"] == "aten::convolution_overrideable.default")
    if field == "output_dtype":
        entry["dtypes"]["outputs"] = [value]
    monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
    with pytest.raises(ValueError, match="outer|parity|output"):
        capability_validator.validate_manifest_data(manifest, ROOT)


@pytest.mark.parametrize("mutation", ["dtype", "rank", "shapes"])
def test_overrideable_backward_witness_is_bound_to_its_fixed_source_contract(mutation, monkeypatch):
    import copy

    name = "convolution.backward-overrideable.bias-present.mask-111"
    coverage = _current_coverage()
    record = coverage[name]
    if mutation == "dtype":
        record["input_dtypes"] = ["float64"]
        record["primary_input"]["dtype"] = "float64"
        for operand in record["operands"]:
            operand["dtype"] = "float64"
    elif mutation == "rank":
        record["input_ranks"] = [2]
        record["primary_input"]["rank"] = 2
        for operand in record["operands"]:
            operand["rank"] = 2
    else:
        record["input_shapes"] = ["1x99x1x1", "99x99x1x1"]

    with pytest.raises(ValueError, match="overrideable backward"):
        generator.build_coverage_manifest(coverage)

    manifest = copy.deepcopy(load_manifest(COMMITTED))
    entry = next(item for item in manifest["entries"]
                 if item["schema"] == "aten::convolution_backward_overrideable.default")
    if mutation == "dtype":
        entry["dtypes"]["inputs"] = ["float64"]
        entry["dtypes"]["outputs"] = ["float64"]
        entry["witnesses"]["dtypes"] = ["float64"]
        entry["witnesses"]["pairs"] = [["float64", 4]]
    elif mutation == "rank":
        entry["ranks"] = {"min": 2, "max": 2}
        entry["witnesses"]["ranks"] = [2]
        entry["witnesses"]["pairs"] = [["float32", 2]]
    monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
    with pytest.raises(ValueError, match="overrideable backward"):
        capability_validator.validate_manifest_data(manifest, ROOT)


def test_graph_autograd_required_completeness_is_source_owned_after_joint_deletion():
    import vulkan_conformance as vc
    coverage = _current_coverage()
    for name in vc.GRAPH_AUTOGRAD_REQUIRED_CASES:
        coverage.pop(name, None)
    with pytest.raises(ValueError, match="required graph autograd witness"):
        vc.validate_graph_autograd_evidence(coverage, [])


def test_graph_autograd_generation_rejects_missing_source_required_records():
    coverage = _current_coverage()
    for name in vc.GRAPH_AUTOGRAD_REQUIRED_CASES:
        coverage.pop(name, None)
    with pytest.raises(ValueError, match="required graph autograd witness"):
        generator.build_coverage_manifest(coverage)


def test_reverse_second_order_witness_reproduction_uses_case_specific_coverage():
    coverage = _current_coverage()
    witnessed = {
        name: record for name, record in coverage.items()
        if record.get("reverse_autograd") == {"order": 2, "graph_preserved": True}
    }
    legacy = {name: record for name, record in witnessed.items() if not name.startswith(("g1.", "g2.", "mse-ad."))}
    assert len(legacy) == 11
    for name, record in legacy.items():
        assert name.startswith(("arithmetic.autograd.", "view.", "cat."))
        assert record["schema"] in {
            "aten::add.Tensor", "aten::add.Scalar", "aten::mul.Tensor",
            "aten::mul.Scalar", "aten::sum.default", "aten::sum.dim_IntList",
            "aten::view.default", "aten::reshape.default", "aten::cat.default",
        }
    from vector_matmul_capability_evidence import REQUIRED_CASES
    finite_vector_mixed = {
        name for name, case in REQUIRED_CASES.items() if case["mixed"] is not None
    }
    from general_matmul_cases import GENERAL_MATMUL_CASES
    finite_general_mixed = {case["id"] for case in GENERAL_MATMUL_CASES if case["mixed"]}
    from mse_capability_evidence import REQUIRED_CASES as MSE_CASES, validate_mse_evidence
    validate_mse_evidence(coverage, ROOT, require_complete=True)
    assert len(MSE_CASES) == 90
    assert set(witnessed) == set(legacy) | finite_vector_mixed | finite_general_mixed | set(MSE_CASES)


def test_cat_tensor_list_evidence_validator_binds_aggregates_to_members():
    coverage = _current_coverage()
    record = coverage["cat.rank2.forward"]
    validate_tensor_list_evidence({"cat.rank2.forward": record})
    changed = json.loads(json.dumps(record))
    changed["tensor_lists"][0]["tensors"].reverse()
    with pytest.raises(ValueError, match="malformed tensor-list member|aggregate coverage metadata"):
        validate_tensor_list_evidence({"cat.rank2.forward": changed})
    changed = json.loads(json.dumps(record))
    changed["primary_input"]["rank"] = 4
    with pytest.raises(ValueError, match="aggregate coverage metadata"):
        validate_tensor_list_evidence({"cat.rank2.forward": changed})


def test_cat_tensor_list_validator_requires_exact_named_witnesses():
    coverage = _current_coverage()
    for name in list(coverage):
        if name.startswith("cat."):
            coverage[name].pop("tensor_lists", None)
    with pytest.raises(ValueError, match="required executed cat.default TensorList witness"):
        validate_tensor_list_evidence(coverage, require_complete=True)

    coverage = _current_coverage()
    coverage["cat.rank4.native-seed"] = json.loads(json.dumps(coverage["cat.rank2.forward"]))
    with pytest.raises(ValueError, match="named witness"):
        validate_tensor_list_evidence(coverage, require_complete=True)


def test_cat_generation_refuses_missing_named_witness():
    coverage = _current_coverage()
    del coverage["cat.rank1.forward"]
    with pytest.raises(ValueError, match="required executed cat.default TensorList witness"):
        generator.build_coverage_manifest(coverage)


@pytest.mark.parametrize("mutation", ["secondary_dtype", "output_dtype", "all_float64"])
def test_cat_float32_tensorlist_identity_is_mandatory_for_validation_and_generation(
    mutation, monkeypatch
):
    coverage = _current_coverage()
    record = coverage["cat.rank4.native-seed"]
    tensors = record["tensor_lists"][0]["tensors"]
    if mutation == "secondary_dtype":
        tensors[1]["dtype"] = "float64"
        record["operands"][1]["dtype"] = "float64"
        record["input_dtypes"] = ["float32", "float64"]
    elif mutation == "output_dtype":
        record["output_dtype"] = "float64"
    else:
        for tensor, operand in zip(tensors, record["operands"]):
            tensor["dtype"] = "float64"
            operand["dtype"] = "float64"
        record["input_dtypes"] = ["float64"]
        record["primary_input"]["dtype"] = "float64"

    with pytest.raises(ValueError, match="float32"):
        validate_tensor_list_evidence(coverage, require_complete=True)
    with pytest.raises(ValueError, match="float32"):
        generator.build_coverage_manifest(coverage)
    monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
    with pytest.raises(ValueError, match="float32"):
        capability_validator.validate_manifest_data(load_manifest(COMMITTED), ROOT)


def _convolution_record(mask, bias_present):
    name = "convolution.backward.bias-present.mask-" if bias_present else "convolution.backward.bias-absent.mask-"
    name += "".join("1" if bit else "0" for bit in mask)
    shapes = {
        "input": [1, 4, 5, 6],
        "weight": [4, 2, 2, 2],
        "bias": [4],
        "grad_output": [1, 4, 4, 5],
    }
    operands = {}
    for role, shape in shapes.items():
        if role == "bias" and not bias_present:
            operands[role] = {"defined": False}
            continue
        strides = [shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1] if len(shape) == 4 else [1]
        operands[role] = {
            "defined": True, "dtype": "float32", "rank": len(shape),
            "shape": shape, "strides": strides, "storage_offset": 0,
            "format": "contiguous",
        }
    return name, {
        "schema": "aten::convolution_backward.default",
        "primary_input": {"dtype": "float32", "rank": 4},
        "input_dtypes": ["float32"], "input_ranks": [4],
        "input_shapes": ["1x4x4x5", "1x4x5x6", "4x2x2x2"],
        "operands": [{"role": "primary_input", "dtype": "float32", "rank": 4}],
        "output_slots": [
            {"index": index, "defined": bit, **({"dtype": "float32", "rank": len(shapes[role]), "shape": shapes[role]} if bit else {})}
            for index, (bit, role) in enumerate(zip(mask, ("input", "weight", "bias")))
        ],
        "convolution_context": {
            "device": "vk:0", "cpu_oracle": "aten::convolution_backward.default",
            "forward_bias_present": bias_present, "output_mask": mask,
        },
        "convolution_operands": operands,
        "schema_args": {
            "bias_sizes": [4], "stride": [1, 1], "padding": [0, 0],
            "dilation": [1, 1], "transposed": False,
            "output_padding": [0, 0], "groups": 2, "output_mask": mask,
        },
        "execution": {
            "compute_dispatches": sum(mask), "vulkan_copies": 0,
            "explicit_transfers": 0, "fallbacks": 0,
            "buffer_creations_delta": sum(mask), "live_allocations_delta": sum(mask),
        },
        "gradients": False, "parity": True,
    }


def test_convolution_evidence_validator_binds_case_identity_to_actual_metadata():
    from tools.validate_vulkan_capabilities import validate_convolution_evidence

    name = "convolution.backward.bias-absent.mask-000"
    coverage = _current_coverage()
    validate_convolution_evidence(coverage, require_complete=True)
    generator.build_coverage_manifest(coverage)
    record = coverage[name]

    changed = json.loads(json.dumps(record))
    changed["convolution_context"]["output_mask"] = [True, False, False]
    changed["output_slots"][0] = {"index": 0, "defined": True, "dtype": "float32", "rank": 4, "shape": [1, 4, 5, 6]}
    changed["schema_args"]["output_mask"] = [True, False, False]
    changed["execution"]["compute_dispatches"] = 1
    coverage[name] = changed
    with pytest.raises(ValueError, match="case identity"):
        validate_convolution_evidence(coverage)
    with pytest.raises(ValueError, match="case identity"):
        generator.build_coverage_manifest(coverage)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing", "dtype", "slot", "slot_dtype", "defined", "counter",
        "negative_counter", "mask000_copy", "mask000_resource", "metadata",
        "device", "oracle", "parity",
    ],
)
def test_convolution_evidence_rejects_consistent_looking_tampering(mutation, monkeypatch):
    from tools.validate_vulkan_capabilities import validate_convolution_evidence

    name = (
        "convolution.backward.bias-absent.mask-001"
        if mutation == "slot_dtype" else
        "convolution.backward.bias-absent.mask-000"
    )
    coverage = _current_coverage()
    record = coverage[name]
    if mutation == "missing":
        del coverage[name]
        with pytest.raises(ValueError, match="required executed convolution witness"):
            validate_convolution_evidence(coverage, require_complete=True)
        with pytest.raises(ValueError, match="required executed convolution witness"):
            generator.build_coverage_manifest(coverage)
        monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
        with pytest.raises(ValueError, match="required executed convolution witness"):
            capability_validator.validate_manifest_data(load_manifest(COMMITTED), ROOT)
        return
    if mutation == "dtype":
        def rewrite_dtype(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key == "dtype" and child == "float32":
                        value[key] = "float64"
                    else:
                        rewrite_dtype(child)
            elif isinstance(value, list):
                for child in value:
                    rewrite_dtype(child)
        rewrite_dtype(record)
        record["input_dtypes"] = ["float64"]
    elif mutation == "slot":
        record["output_slots"][0]["shape"] = [9, 9, 9, 9]
    elif mutation == "slot_dtype":
        record["output_slots"][2]["dtype"] = "float64"
    elif mutation == "defined":
        record["output_slots"][2] = {"index": 2, "defined": True, "dtype": "float32", "rank": 1, "shape": [4]}
    elif mutation == "counter":
        record["execution"]["compute_dispatches"] = 1
    elif mutation == "negative_counter":
        record["execution"]["fallbacks"] = -1
    elif mutation == "mask000_copy":
        record["execution"]["vulkan_copies"] = 1
    elif mutation == "mask000_resource":
        record["execution"]["buffer_creations_delta"] = 1
    elif mutation == "metadata":
        record["convolution_operands"]["weight"]["strides"] = [1, 1, 1, 1]
    elif mutation == "device":
        record["convolution_context"]["device"] = "vk:1"
    elif mutation == "oracle":
        record["convolution_context"]["cpu_oracle"] = "torch.nn.functional.conv2d"
    else:
        record["parity"] = False
    with pytest.raises(ValueError):
        validate_convolution_evidence(coverage)
    with pytest.raises(ValueError):
        generator.build_coverage_manifest(coverage)
    monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
    with pytest.raises(ValueError):
        capability_validator.validate_manifest_data(load_manifest(COMMITTED), ROOT)


@pytest.mark.parametrize(
    ("schema", "case", "mutation"),
    [
        ("aten::convolution.default", "convolution.forward.bias-absent", "input_dtype"),
        ("aten::convolution.default", "convolution.forward.bias-present", "output_dtype"),
        ("aten::convolution.default", "convolution.forward.bias-absent", "rank_pair"),
        ("aten::convolution.default", "convolution.forward.bias-present", "case_link"),
        ("aten::convolution.default", "convolution.forward.bias-absent", "unsupported_case"),
        ("aten::convolution_backward.default", "convolution.backward.bias-absent.mask-000", "input_dtype"),
        ("aten::convolution_backward.default", "convolution.backward.bias-present.mask-111", "output_dtype"),
        ("aten::convolution_backward.default", "convolution.backward.bias-absent.mask-000", "rank_pair"),
        ("aten::convolution_backward.default", "convolution.backward.bias-absent.mask-000", "case_link"),
        ("aten::convolution_backward.default", "convolution.backward.bias-present.mask-000", "unsupported_case"),
    ],
)
def test_convolution_manifest_claims_are_bound_to_coverage(schema, case, mutation, monkeypatch):
    coverage = _current_coverage()
    manifest = load_manifest(COMMITTED)
    entry = next(item for item in manifest["entries"] if item["schema"] == schema)
    if mutation == "input_dtype":
        entry["dtypes"]["inputs"] = ["float64"]
        entry["witnesses"]["dtypes"] = ["float64"]
        entry["witnesses"]["pairs"] = [["float64", 4]]
    elif mutation == "output_dtype":
        entry["dtypes"]["outputs"] = ["float64"]
    elif mutation == "rank_pair":
        entry["ranks"] = {"min": 3, "max": 3}
        entry["witnesses"]["ranks"] = [3]
        entry["witnesses"]["pairs"] = [["float32", 3]]
    elif mutation == "case_link":
        entry["witnesses"]["cases"].remove(case)
        entry["test_cases"] = [item for item in entry["test_cases"] if item["name"] != case]
    else:
        next(item for item in entry["test_cases"] if item["name"] == case)["supported"] = False

    monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
    with pytest.raises(ValueError, match="convolution"):
        capability_validator.validate_manifest_data(manifest, ROOT)


def test_convolution_manifest_cannot_erase_the_complete_forward_witness_set(monkeypatch):
    coverage = _current_coverage()
    manifest = load_manifest(COMMITTED)
    entry = next(
        item for item in manifest["entries"]
        if item["schema"] == "aten::convolution.default"
    )
    required = {"convolution.forward.bias-present", "convolution.forward.bias-absent"}
    for name in required:
        del coverage[name]
    entry["witnesses"]["cases"] = [
        name for name in entry["witnesses"]["cases"] if name not in required
    ]
    entry["test_cases"] = [
        case for case in entry["test_cases"] if case["name"] not in required
    ]

    monkeypatch.setattr(capability_validator, "load_coverage_evidence", lambda _root, **_legacy: coverage)
    with pytest.raises(ValueError, match="required executed convolution witness"):
        capability_validator.validate_manifest_data(manifest, ROOT)


def test_declared_shapes_were_actually_exercised():
    import vulkan_conformance as vc

    coverage = _run_all_supported_cases()
    for case in vc.SUPPORTED_CASES:
        if not case.declared_shapes:
            continue
        exercised = set(coverage[case.name]["input_shapes"])
        for shape in case.declared_shapes:
            assert shape in exercised, (
                f"{case.name} declares shape {shape} but only exercised {sorted(exercised)}"
            )


def test_supported_entries_report_their_witness_count():
    committed = _committed_entries()
    thin = [
        schema
        for schema, entry in committed.items()
        if entry["status"] == "supported" and len(entry["witnesses"]["cases"]) == 1
    ]
    assert thin, "expected some entries to rest on a single witness"


def _assert_general_matmul_generation_matches(fresh_coverage, historical_coverage, root):
    """Historical semantic reproduction and strict current qualification are distinct."""
    from copy import deepcopy
    from general_matmul_capability_evidence import (
        qualify_general_matmul_current_runtime, validate_general_matmul_evidence,
    )

    # Validate unmodified history before qualifying the unmodified fresh collection.
    validate_general_matmul_evidence(historical_coverage, root, require_complete=True)
    qualify_general_matmul_current_runtime(fresh_coverage, root)
    names = {name for name in fresh_coverage if name.startswith("g2.")}
    assert names == {name for name in historical_coverage if name.startswith("g2.")}
    for name in sorted(names):
        fresh = deepcopy(fresh_coverage[name])
        historical = deepcopy(historical_coverage[name])
        for record in (fresh, historical):
            runtime = record["general_matmul_evidence"]["runtime_identity"]
            # These are capture provenance, not cross-generation semantic facts.
            # Fresh binary/driver/instance already matched the actual current
            # probe; HEAD/path retain their existing provenance exemptions.
            for key in ("checkout_head", "extension_path", "extension_sha256",
                        "driver", "vulkan_instance_version"):
                runtime.pop(key)
        assert fresh == historical, f"{name}: general matmul semantic drift"


def test_committed_manifest_matches_regenerated_output():
    if not _vulkan_device_available():
        pytest.skip("no Vulkan device: coverage cannot be recorded without executing cases")
    coverage = _run_all_supported_cases()
    from stock_linear_route_evidence import capture_all_stock_linear_routes
    from vector_matmul_capability_evidence import capture_all_vector_matmul_cases
    from general_matmul_capability_evidence import (
        capture_all_general_matmul_cases,
        validate_general_matmul_evidence,
    )

    coverage.update(capture_all_stock_linear_routes("vk:0"))
    coverage.update(capture_all_vector_matmul_cases("vk:0"))
    coverage.update(capture_all_general_matmul_cases("vk:0"))
    with vc.coverage_recording():
        for case in vc.REDUCTION_PUBLICATION_CASES:
            vc.run_reduction_qualification_case(case)
        coverage.update(vc.coverage_snapshot())
    # Fresh captures qualify the live build/mode explicitly. Historical records
    # retain the original HEAD/path/artifact/mode as provenance after a human
    # commit, rebuild, or relocation; offline validation never probes the GPU.
    capability_validator.qualify_vector_matmul_current_runtime(coverage, ROOT)
    committed_coverage = _current_coverage()
    capability_validator.validate_vector_matmul_evidence(
        committed_coverage, ROOT, require_complete=True
    )
    comparison_coverage = json.loads(json.dumps(coverage))
    validate_general_matmul_evidence(committed_coverage, ROOT, require_complete=True)
    mode = pytorch_vulkan._C.execution_mode()
    mode_coverage = (committed_coverage if mode == "async" else __import__("tools.vulkan_epoch", fromlist=["x"]).sync_records(ROOT, "g2"))
    _assert_general_matmul_generation_matches(coverage, mode_coverage, ROOT)
    for name in coverage:
        if name.startswith("g2."):
            comparison_coverage[name] = committed_coverage[name]
    from mse_capability_evidence import qualify_mse_current_runtime, validate_mse_evidence
    qualify_mse_current_runtime(coverage, ROOT)
    mode_mse = committed_coverage if mode == "async" else __import__("tools.vulkan_epoch", fromlist=["x"]).sync_records(ROOT, "mse")
    validate_mse_evidence(mode_mse, ROOT, require_complete=True)
    for name in coverage:
        if name.startswith("mse-ad."):
            fresh = json.loads(json.dumps(coverage[name]))
            expected = mode_mse[name]
            for key in ("checkout_head", "extension_path"):
                fresh["mse_autograd_evidence"]["runtime_identity"][key] = expected["mse_autograd_evidence"]["runtime_identity"][key]
            assert fresh == expected
            comparison_coverage[name] = committed_coverage[name]
    for name in coverage:
        if name.startswith("g1."):
            comparison_coverage[name]["vector_matmul_evidence"]["runtime_identity"] = (
                committed_coverage[name]["vector_matmul_evidence"]["runtime_identity"]
            )
    for name in vc.MATRIX_GRAPH_MODE_OBSERVATION_CASES:
        fresh_payload = coverage[name]["graph_autograd"]
        committed_payload = committed_coverage[name]["graph_autograd"]
        capture = fresh_payload.pop("execution_mode_observation", None)
        assert capture is not None
        mode = pytorch_vulkan._C.execution_mode()
        assert capture["execution_mode"] == mode
        expected = next(
            observation
            for observation in committed_payload["execution_modes"]
            if observation["execution_mode"] == mode
        )
        assert capture["execution"] == expected["execution"]
        fresh_payload["execution"] = committed_payload["execution"]
        fresh_payload["execution_modes"] = committed_payload["execution_modes"]
        comparison_coverage[name]["graph_autograd"] = fresh_payload
    assert comparison_coverage == committed_coverage, _coverage_drift_message(
        committed_coverage, comparison_coverage
    )
    regenerated = generator.build_coverage_manifest(coverage)
    generator._attach_evidence_basis(regenerated)
    assert COMMITTED.read_text() == generator.render(regenerated)


@pytest.mark.parametrize(
    "mutation", [
        "missing_mode", "duplicate_mode", "wrong_mode", "bad_phase",
        "no_history", "transfer", "fallback", "wrong_count", "counter_type",
    ]
)
def test_matrix_graph_runtime_mode_observations_are_source_bound(mutation):
    from copy import deepcopy

    name = "matrix.graph.mm.generated"
    record = deepcopy(_current_coverage()[name])
    payload = record["graph_autograd"]
    payload["execution_modes"] = [
        {"execution_mode": "async", "execution": deepcopy(payload["execution"])},
        {"execution_mode": "sync", "execution": deepcopy(payload["execution"])},
    ]
    payload["execution_modes"][1]["execution"]["higher_order"][
        "buffer_creations_delta"
    ] = 54

    if mutation == "missing_mode":
        payload["execution_modes"].pop()
    elif mutation == "duplicate_mode":
        payload["execution_modes"][1]["execution_mode"] = "async"
    elif mutation == "wrong_mode":
        payload["execution_modes"][1]["execution_mode"] = "deferred"
    elif mutation == "bad_phase":
        payload["execution_modes"][1]["execution"].pop("higher_order")
    elif mutation == "no_history":
        payload["execution_modes"][1].pop("execution")
    elif mutation == "transfer":
        payload["execution_modes"][1]["execution"]["higher_order"][
            "explicit_transfers"
        ] = 1
    elif mutation == "fallback":
        payload["execution_modes"][1]["execution"]["higher_order"][
            "fallbacks"
        ] = 1
    elif mutation == "wrong_count":
        payload["execution_modes"][1]["execution"]["higher_order"][
            "buffer_creations_delta"
        ] = 55
    else:
        payload["execution_modes"][1]["execution"]["higher_order"][
            "buffer_creations_delta"
        ] = True

    with pytest.raises(ValueError):
        vc.validate_graph_autograd_record(name, record)


@pytest.mark.parametrize(
    "name", ["matrix.graph.mm.generated", "matrix.graph.bmm.generated"]
)
def test_matrix_graph_runtime_mode_observations_match_exact_measurements(name):
    record = _current_coverage()[name]
    assert vc.validate_graph_autograd_record(name, record)


def _coverage_drift_message(committed: dict, observed: dict) -> str:
    for case in sorted(set(committed) | set(observed)):
        if committed.get(case) != observed.get(case):
            return (
                f"coverage drift for {case}: committed={committed.get(case)!r}, "
                f"observed={observed.get(case)!r}"
            )
    return "coverage record differs"


def _probe_vk_device():
    try:
        torch.ones(1).to("vk:0")
        pytorch_vulkan._C.synchronize()
        return True
    except Exception:
        return False


def _vulkan_device_available() -> bool:
    try:
        return _probe_vk_device()
    except Exception:
        return False


def _run_all_supported_cases(cases=None):
    import vulkan_conformance as vc

    with vc.coverage_recording():
        for case in vc.SUPPORTED_CASES if cases is None else tuple(cases):
            convolution_context = {} if case.convolution_direction is not None else None
            graph_context = {} if case.graph_autograd_case is not None else None
            result, expected, inputs = vc.run_and_compare(
                case, return_inputs=True,
                convolution_context_out=convolution_context,
                graph_autograd_context_out=graph_context,
            )
            vc.assert_result_parity(result, expected, case)
            reverse_names = {
                "arithmetic.autograd.add-tensor", "arithmetic.autograd.add-scalar",
                "arithmetic.autograd.mul-tensor", "arithmetic.autograd.mul-scalar",
                "arithmetic.autograd.sum-default", "arithmetic.autograd.sum-dim",
                "view.view.trainable-seed", "view.reshape.copy.trainable-seed",
                "view.reshape.offset-copy.second-order",
                "cat.rank4.native-seed", "cat.offset.trainable-seed",
            }
            reverse_autograd = vc.assert_reverse_second_order(case, inputs) if case.name in reverse_names else None
            vc.mark_executed(case.name)
            vc.record_coverage(
                case,
                inputs,
                result,
                gradients=case.check_gradients or case.name in MATRIX_GRAPH_GRADIENT_CASES,
                parity=True,
                reverse_autograd=reverse_autograd,
                convolution_context=convolution_context,
                graph_autograd=(graph_context or {}).get("graph_autograd"),
            )
        return vc.coverage_snapshot()


def test_nll_schema_declares_real_shapes():
    committed = _committed_entries()
    for schema in ("aten::nll_loss_forward.default", "aten::nll_loss_backward.default"):
        shapes = committed[schema]["shape_constraints"]
        assert shapes == sorted(shapes)
        assert "unwitnessed" not in shapes
        expected = ["1", "2x3", "8", "8x5"]
        if schema == "aten::nll_loss_forward.default":
            expected = ["2x3", "5", "512x5", "8x5"]
        assert shapes == sorted(expected)


@pytest.fixture
def g2_generation_pair(monkeypatch):
    """One complete real CPU-replay recipe; the runtime probe alone is mocked."""
    import copy
    import general_matmul_capability_evidence as helper

    name = next(name for name, case in helper.REQUIRED_CASES.items() if case["mixed"])
    monkeypatch.setattr(helper, "REQUIRED_CASES", {name: helper.REQUIRED_CASES[name]})
    historical = {name: _current_coverage()[name]}
    fresh = copy.deepcopy(historical)
    runtime = fresh[name]["general_matmul_evidence"]["runtime_identity"]
    runtime.update(driver="radv Mesa 26.2.4-arch1.1", vulkan_instance_version="1.4.363",
                   extension_sha256="b" * 64, checkout_head="a" * 40,
                   extension_path="/CPU-only/current-extension.so")
    current = copy.deepcopy(runtime)
    monkeypatch.setattr(helper, "runtime_identity", lambda root: copy.deepcopy(current))
    return name, historical, fresh, current


def _g2_generation_assertion():
    assertion = globals().get("_assert_general_matmul_generation_matches")
    assert callable(assertion), "missing guarded G2 semantic/live comparison"
    return assertion


def test_g2_generation_driver_evolution_preserves_both_inputs(g2_generation_pair):
    _, historical, fresh, _ = g2_generation_pair
    before = json.dumps([historical, fresh], sort_keys=True)
    _g2_generation_assertion()(fresh, historical, ROOT)
    assert json.dumps([historical, fresh], sort_keys=True) == before


@pytest.mark.parametrize("field", [
    "output", "first", "mixed", "fd", "route", "counter", "fixture", "source",
    "capture_recipe", "gradients", "missing_case",
])
def test_g2_generation_semantic_drift_is_not_provenance(g2_generation_pair, field):
    name, historical, fresh, _ = g2_generation_pair
    record = fresh[name]
    evidence = record["general_matmul_evidence"]
    if field in {"output", "first", "mixed"}:
        pair = evidence["output"] if field == "output" else evidence[field][0]
        pair["cpu"][0] += 1
        pair["vulkan"][0] += 1
    elif field == "fd":
        evidence["mixed"][0]["fd"] += 1
    elif field == "route":
        evidence["forward"]["vulkan_ops"] = ["aten::dot"]
    elif field == "counter":
        evidence["forward"]["counters"][3] = 1
    elif field == "fixture":
        evidence["fixture"]["seed"] += 1
    elif field == "source":
        evidence["source_identity"][next(iter(evidence["source_identity"]))] = "0" * 64
    elif field == "capture_recipe":
        evidence["capture_command"] = "false recipe"
    elif field == "gradients":
        record["gradients"] = not record["gradients"]
    else:
        fresh.pop(name)
    before = json.dumps([historical, fresh], sort_keys=True)
    with pytest.raises((ValueError, AssertionError)):
        _g2_generation_assertion()(fresh, historical, ROOT)
    assert json.dumps([historical, fresh], sort_keys=True) == before


@pytest.mark.parametrize("field,value", [
    ("driver", "radv Mesa 26.2.5"), ("vulkan_instance_version", "1.4.364"),
    ("extension_sha256", "c" * 64), ("hardware", "different GPU"),
    ("vulkan_api_version", "1.4.355"), ("device", "vk:1"),
    ("pytorch_version", "2.5.0+cpu"), ("pytorch_git_revision", "c" * 40),
    ("execution_mode", "sync"), ("unknown", "invented"), ("missing_driver", None),
])
def test_g2_generation_fresh_identity_must_match_actual_probe(g2_generation_pair, field, value):
    name, historical, fresh, _ = g2_generation_pair
    runtime = fresh[name]["general_matmul_evidence"]["runtime_identity"]
    if field == "missing_driver":
        runtime.pop("driver")
    else:
        runtime[field] = value
    with pytest.raises(ValueError):
        _g2_generation_assertion()(fresh, historical, ROOT)


@pytest.mark.parametrize("field,value", [
    ("hardware", "different GPU"), ("vulkan_api_version", "1.4.355"),
    ("execution_mode", "sync"),
])
def test_g2_generation_live_valid_identity_still_has_narrow_history_contract(
        g2_generation_pair, field, value):
    name, historical, fresh, current = g2_generation_pair
    fresh[name]["general_matmul_evidence"]["runtime_identity"][field] = value
    current[field] = value
    with pytest.raises(AssertionError, match="semantic"):
        _g2_generation_assertion()(fresh, historical, ROOT)


def test_g2_generation_historical_driver_cannot_qualify_as_current(g2_generation_pair):
    _, historical, _, _ = g2_generation_pair
    with pytest.raises(ValueError, match="current build/device/mode"):
        _g2_generation_assertion()(historical, historical, ROOT)


def test_g2_generation_same_runtime_positive(g2_generation_pair):
    _, _, fresh, _ = g2_generation_pair
    _g2_generation_assertion()(fresh, fresh, ROOT)


def test_g2_generation_even_parity_valid_numeric_drift_is_exact(g2_generation_pair):
    name, historical, fresh, _ = g2_generation_pair
    pair = fresh[name]["general_matmul_evidence"]["output"]
    pair["vulkan"][0] += .000001
    pair["max_abs_error"] = max(abs(a - b) for a, b in zip(pair["cpu"], pair["vulkan"]))
    with pytest.raises(AssertionError, match="semantic drift"):
        _g2_generation_assertion()(fresh, historical, ROOT)


def test_g2_generation_malformed_history_is_not_projected_away(g2_generation_pair):
    name, historical, fresh, _ = g2_generation_pair
    historical[name]["general_matmul_evidence"]["runtime_identity"]["driver"] = ""
    with pytest.raises(ValueError, match="runtime identity"):
        _g2_generation_assertion()(fresh, historical, ROOT)
