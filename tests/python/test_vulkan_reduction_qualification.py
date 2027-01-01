"""Current runtime evidence, deliberately separate from blocked publication."""
import json
import re
import subprocess
from pathlib import Path

import pytest
import pytorch_vulkan
import torch
import vulkan_conformance as vc
from tools import vulkan_capability_declarations as declarations
from tools.vulkan_reduction_publication import PUBLISHED_REDUCTION_SCHEMAS


def test_pending_declarations_do_not_promote_unchecked_support():
    pending = {schema: route for schema, route in declarations.REDUCTION_PENDING_PUBLICATION.items()
               if schema not in PUBLISHED_REDUCTION_SCHEMAS}
    assert {"aten::prod.out", "aten::nonzero.default"} <= set(pending)
    for schema, route in pending.items():
        assert declarations.DECLARATIONS[schema]["status"] == "deferred"
        name, overload = schema.rsplit(".", 1)
        actual = str(torch._C._dispatch_find_schema_or_throw(
            name, "" if overload == "default" else overload).schema())
        assert route["schema_signature"] == actual
    assert pending["aten::prod.out"]["dispatch"].startswith("Composite")
    assert not torch._C._dispatch_has_kernel_for_dispatch_key("aten::prod.out", "PrivateUse1")


def test_removed_named_product_overloads_are_listed_as_retired():
    for schema in declarations.RETIRED_SCHEMAS:
        name, overload = schema.rsplit(".", 1)
        with pytest.raises(RuntimeError, match="Could not find schema"):
            torch._C._dispatch_find_schema_or_throw(name, overload)
        assert schema not in declarations.REDUCTION_PENDING_PUBLICATION
        declaration = declarations.DECLARATIONS[schema]
        assert declaration["status"] == "rejected"
        assert declaration["reason"] == "schema_absent_from_pytorch_dispatcher"


def test_current_qualification_registry_is_not_published_support():
    cases = vc.REDUCTION_QUALIFICATION_CASES
    assert cases and len({c.name for c in cases}) == len(cases)
    assert not {c.name for c in cases} & {c.name for c in vc.ALL_CASES}
    assert len(cases) == 92
    assert len(vc.REDUCTION_PUBLICATION_CASES) == 48
    assert {c.name for c in cases if c.declaration_id not in PUBLISHED_REDUCTION_SCHEMAS}.isdisjoint(
        vc.PUBLICATION_MANIFEST_CASE_NAMES)
    for schema in ("aten::max.default", "aten::min.default", "aten::prod.default"):
        assert {c.inputs()[0].ndim for c in cases if c.declaration_id == schema} == set(range(9))


def test_pending_runtime_registrations_are_not_benchmark_promotions():
    from tools.vulkan_operator_benchmark_cases import load_operator_cases
    catalog = {e['schema']: e for e in load_operator_cases(Path('.'))['entries']}
    manifest = json.loads(Path('docs/vulkan_capabilities.json').read_text())
    published = {e['schema']: e for e in manifest['entries']}
    for schema in ('aten::prod.default', 'aten::isnan.default', 'aten::nonzero.default',
                   'aten::masked_fill_.Tensor', 'aten::cumprod.default', 'aten::flip.default'):
        assert catalog[schema]['status'] == 'non_comparable'
        entry = published[schema]
        expected = ("no standalone benchmark adapter for this registered overload"
                    if entry['status'] == 'supported'
                    else f"registration contract is {entry['execution_contract']}")
        assert catalog[schema]['reason'] == expected
        if schema != 'aten::prod.default':
            assert entry['status'] == declarations.DECLARATIONS[schema]['status'] == 'deferred'


def test_new_qualification_requires_recording():
    with pytest.raises(RuntimeError, match="coverage_recording"):
        vc.run_reduction_qualification_case(vc.REDUCTION_QUALIFICATION_CASES[0])


def test_current_reduction_qualification_and_immutable_history():
    old_text = subprocess.check_output([
        "git", "show", "87e4bb5fb2d8b0d9c3831248f2ff35b1baee418c:docs/vulkan_coverage.json"]).decode()
    old = json.loads(old_text)
    with vc.coverage_recording():
        for case in vc.REDUCTION_QUALIFICATION_CASES:
            vc.run_reduction_qualification_case(case)
        records = vc.coverage_snapshot()
    assert set(records) == {c.name for c in vc.REDUCTION_QUALIFICATION_CASES}
    assert all(r["parity"] and r["publication"] == "pending_source_pin_validation" for r in records.values())
    assert all(r["execution"]["fallbacks"] == 0 for r in records.values())
    out = records['reductions-expansion.prod-out.rank0']
    assert out['primary_input'] == {'dtype': 'float32', 'rank': 0}
    assert out['operands'][1] == {'role': 'operand', 'dtype': 'float32', 'rank': 1}
    assert out['operand_geometry_before'][1]['shape'] == [0]
    assert out['output_rank'] == 0
    current_text = Path("docs/vulkan_coverage.json").read_text()
    current = json.loads(current_text)
    assert all(current[k] == old[k] for k in old)
    def member_bytes(text):
        decoder = json.JSONDecoder()
        members = {}
        for match in re.finditer(r'^  "([^"\n]+)":\s*', text, re.MULTILINE):
            _, end = decoder.raw_decode(text, match.end())
            members[match[1]] = text[match.end():end].encode()
        return members
    before, after = member_bytes(old_text), member_bytes(current_text)
    assert len(before) == len(old)
    assert all(after[k] == before[k] for k in old)
    # The historic records name the PyTorch they were made against; live ones
    # name the current reference. Everything else must still agree.
    for name, record in records.items():
        historic = json.loads(json.dumps(current[name]))
        if "stock_composite_route" in record:
            assert historic["stock_composite_route"]["reference"].startswith("PyTorch 2.4.0 ")
            assert record["stock_composite_route"]["reference"].startswith("PyTorch 2.16.0 ")
            historic["stock_composite_route"]["reference"] = record["stock_composite_route"]["reference"]
        assert historic == record, name


@pytest.mark.parametrize("reduction", [torch.max, torch.min, torch.prod])
def test_ordinary_module_backward(reduction):
    class ReductionModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([[1., 2.], [3., 4.]]))

        def forward(self, x):
            return reduction(self.weight * x)

    cpu, vk = ReductionModule(), ReductionModule().to("vk:0")
    x = torch.tensor([[2., 1.], [1., 2.]])
    xv = x.to("vk:0")
    expected, actual = cpu(x), vk(xv)
    expected.backward()
    actual.backward()
    pytorch_vulkan._C.synchronize()
    assert actual.device.type == torch._C._get_privateuse1_backend_name()
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(vk.weight.grad.cpu(), cpu.weight.grad)


def test_retired_cases_stay_in_history_but_not_in_new_evidence():
    from tools import vulkan_evidence_ledger as ledger_tool
    ledger = ledger_tool.load_ledger()
    history = set(ledger["groups"]["reductions@coverage"]["records"])
    retired = set(ledger_tool.RETIRED_CASES)
    assert retired == {"reductions-expansion.prod-named", "reductions-expansion.prod-named-out"}
    assert retired <= history
    inventory = set(ledger_tool.family_names(ledger, "reductions", "async"))
    assert inventory == history - retired
    assert inventory == {case.name for case in vc.REDUCTION_QUALIFICATION_CASES}
