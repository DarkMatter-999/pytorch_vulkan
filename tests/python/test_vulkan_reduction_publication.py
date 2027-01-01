"""CPU-only checks for the schema-scoped reduction publication boundary."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import vulkan_conformance as vc

from tools import vulkan_epoch
from tools.vulkan_evidence_common import digest, family_controls, hashes
from tools.vulkan_reduction_publication import (
    expected_publication_schemas,
    publication_cases,
    record_is_publishable,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def selection_epoch(monkeypatch):
    """Non-evidence selection unit: bypass freshness, never certify this checkout."""
    from tools import vulkan_build_receipt as receipts

    epoch = copy.deepcopy(vulkan_epoch.load_epoch(ROOT))
    monkeypatch.setattr(vulkan_epoch, "load_epoch", lambda root: epoch)
    monkeypatch.setattr(vulkan_epoch, "_fingerprint", lambda *args: "selection-unit-only")
    monkeypatch.setattr(vulkan_epoch, "_VALIDATED", {str(ROOT.resolve()): "selection-unit-only"})
    monkeypatch.setattr(receipts, "validate_receipt", lambda *args, **kwargs: {"artifact": "verified"})
    return epoch


def test_epoch_selection_and_basis_share_policy(selection_epoch):
    original = copy.deepcopy(selection_epoch)
    reductions = selection_epoch["modes"]["async"]["families"]["reductions"]["records"]
    expected = set(expected_publication_schemas())
    ordinary = {name for family, body in selection_epoch["modes"]["async"]["families"].items()
                if family != "reductions" for name in body["records"]}
    previous_names = None
    for _ in range(2):
        eligible = vulkan_epoch.eligible_records(ROOT, required=True)
        diagnostic = vulkan_epoch.eligible_records(ROOT, include_pending=True, required=True)
        assert set(eligible) & set(reductions) == expected
        assert set(eligible) - set(reductions) == ordinary
        names = (list(eligible), list(diagnostic))
        assert previous_names is None or names == previous_names
        previous_names = names
        assert len(set(eligible) & set(reductions)) == 48
        assert set(diagnostic) & set(reductions) == set(reductions)
        assert len(set(diagnostic) & set(reductions)) == 92
        assert not set(reductions) & set(vulkan_epoch.eligible_records(ROOT, mode="sync"))
        for name in sorted(expected):
            basis, modes = vulkan_epoch.evidence_basis(ROOT, [name])
            assert modes == ["async"]
            assert basis == [{"epoch": selection_epoch["epoch_id"], "family": "reductions",
                              "modes": ["async"], "cases": [name]}]
        basis, modes = vulkan_epoch.evidence_basis(
            ROOT, ["matrix.graph.mm.generated", "mm.forward"])
        assert modes == ["async"]
        assert basis == [
            {"epoch": selection_epoch["epoch_id"], "family": "conformance",
             "modes": ["async"], "cases": ["mm.forward"]},
            {"epoch": selection_epoch["epoch_id"], "family": "conformance",
             "modes": ["async", "sync"], "cases": ["matrix.graph.mm.generated"]},
        ]
    assert selection_epoch == original


def test_pending_basis_citation_is_rejected(selection_epoch):
    with pytest.raises(vulkan_epoch.EpochError, match="reductions-expansion.prod-out.rank0"):
        vulkan_epoch.evidence_basis(ROOT, ["reductions-expansion.prod-out.rank0"])
    reductions = selection_epoch["modes"]["async"]["families"]["reductions"]["records"]
    pending = set(reductions) - set(expected_publication_schemas())
    assert len(pending) == 44
    for name in sorted(pending):
        with pytest.raises(vulkan_epoch.EpochError, match=name):
            vulkan_epoch.evidence_basis(ROOT, [name])


def _refresh_selection_epoch(epoch):
    """Refresh integrity of synthetic in-memory test candidates, never saved evidence."""
    for bundle in epoch["modes"].values():
        bundle["digest"] = digest({k: v for k, v in bundle.items() if k != "digest"})
    epoch["epoch_id"] = vulkan_epoch.compute_epoch_id(
        epoch["environment"], epoch["build_receipt"]["digest"],
        vulkan_epoch._controls_summary(epoch["modes"]))


@pytest.fixture
def current_controls_epoch(selection_epoch):
    # Non-evidence unit baseline, not a recapture or current-qualification claim.
    for bundle in selection_epoch["modes"].values():
        for family, body in bundle["families"].items():
            body["controls"] = hashes(ROOT, family_controls(ROOT, vulkan_epoch.controls_family(family)))
    _refresh_selection_epoch(selection_epoch)
    return selection_epoch


@pytest.mark.parametrize("controls_current", [False, True], ids=["saved-controls", "current-controls"])
def test_basis_requires_whole_epoch_validation(selection_epoch, monkeypatch, controls_current,
                                               request):
    if controls_current:
        request.getfixturevalue("current_controls_epoch")
    family = sorted(selection_epoch["modes"]["async"]["families"])[0]
    controls = selection_epoch["modes"]["async"]["families"][family]["controls"]
    controls[sorted(controls)[0]] = "0" * 64
    _refresh_selection_epoch(selection_epoch)
    # Only receipt validation remains isolated; real epoch validation must reject our fault.
    monkeypatch.setattr(vulkan_epoch, "_VALIDATED", {})
    with pytest.raises(vulkan_epoch.EpochError, match=f"async:{family}: capture controls changed"):
        vulkan_epoch.evidence_basis(ROOT, ["reductions-expansion.max.rank0"])


def test_basis_accepts_consistent_unit_epoch(current_controls_epoch, monkeypatch):
    """Healthy unit control baseline exercises real epoch replay, not build authenticity."""
    monkeypatch.setattr(vulkan_epoch, "_VALIDATED", {})
    basis, modes = vulkan_epoch.evidence_basis(ROOT, ["reductions-expansion.max.rank0"])
    assert modes == ["async"]
    assert basis == [{"epoch": current_controls_epoch["epoch_id"], "family": "reductions",
                      "modes": ["async"], "cases": ["reductions-expansion.max.rank0"]}]


def test_projection_is_exact_and_disjoint():
    selected = publication_cases(vc.REDUCTION_QUALIFICATION_CASES)
    assert len(vc.REDUCTION_QUALIFICATION_CASES) == 92
    assert len(selected) == 48
    assert {c.name for c in selected} == set(expected_publication_schemas())
    assert not {c.name for c in selected} & {c.name for c in vc.ALL_CASES}


def test_pending_record_cannot_cross_publication_boundary():
    for case in vc.REDUCTION_QUALIFICATION_CASES:
        record = {"schema": case.declaration_id}
        allowed = case.name in expected_publication_schemas()
        assert record_is_publishable("reductions", case.name, record) is allowed
        if not allowed:
            record["schema"] = "aten::prod.default"
            assert not record_is_publishable("reductions", case.name, record)


def test_duplicate_and_reclassified_registry_reject():
    cases = vc.REDUCTION_QUALIFICATION_CASES
    with pytest.raises(ValueError, match="duplicate"):
        publication_cases(cases + (cases[0],))
    bad = tuple(replace(c, declaration_id="aten::prod.out")
                if c.name == "reductions-expansion.max.rank0" else c for c in cases)
    with pytest.raises(ValueError, match="misclassified"):
        publication_cases(bad)


def test_three_declarations_and_case_index_are_exact():
    from tools import generate_vulkan_capabilities as generator
    from tools.vulkan_capability_declarations import DECLARATIONS, REDUCTION_PENDING_PUBLICATION
    from tools.vulkan_reduction_publication import PUBLISHED_REDUCTION_SCHEMAS

    index = generator._case_index()
    expected = expected_publication_schemas()
    committed = json.loads((ROOT / 'docs/vulkan_capabilities.json').read_text())
    baseline = {e['schema']: e for e in committed['entries']}
    assert [e['schema'] for e in generator._build_manifest()['entries']] == list(baseline)
    for schema, declaration in DECLARATIONS.items():
        if schema not in PUBLISHED_REDUCTION_SCHEMAS:
            assert declaration == {key: baseline[schema][key] for key in declaration}
    # Snapshot the ordinary registry independently of its publication projection.
    ordinary = {(c.declaration_id, c.name, c.supported) for c in vc.ALL_CASES}
    indexed_ordinary = {(schema, c['name'], c['supported'])
                        for schema, entry in index.items() for c in entry['test_cases']
                        if c['name'] in {case.name for case in vc.ALL_CASES}}
    assert indexed_ordinary == ordinary
    assert len(vc.ALL_CASES) == 692
    assert hashlib.sha256(json.dumps(sorted(ordinary)).encode()).hexdigest() == (
        'a0cbd6f5fa3120435cd1184b78e8864f7d7e5ae03382c25644f914881a17b61d')
    for schema in REDUCTION_PENDING_PUBLICATION:
        assert DECLARATIONS[schema]['status'] == (
            'supported' if schema in PUBLISHED_REDUCTION_SCHEMAS else 'deferred')
    projected = {c['name']: schema for schema, entry in index.items()
                 for c in entry['test_cases'] if c['name'].startswith('reductions-expansion.')}
    assert projected == expected
    for schema in PUBLISHED_REDUCTION_SCHEMAS:
        entry = DECLARATIONS[schema]
        assert entry['ranks'] == {'min': 0, 'max': 8}
        assert entry['dtypes'] == {'inputs': ['float32'], 'outputs': ['float32']}
        assert entry['autograd'] == 'first_order_or_none'
        assert entry['out'] == entry['inplace'] == 'not_applicable'
        assert entry['empty'] == ('reduction_identity_or_nan' if schema == 'aten::prod.default'
                                  else 'empty_rejected')
        assert {
            'tests/python/test_vulkan_reduction_qualification.py',
            'tests/python/test_vulkan_reduction_capability_evidence.py',
            ('tests/python/test_vulkan_global_prod.py' if schema == 'aten::prod.default'
             else 'tests/python/test_vulkan_global_extrema.py'),
        } <= index[schema]['tests']
        assert index[schema]['shapes'] == {
            'x'.join(map(str, tensor.shape)) for case in vc.REDUCTION_PUBLICATION_CASES
            if case.declaration_id == schema for tensor in case.inputs() if tensor.ndim}


def test_entry_contract_and_pending_links_reject():
    from tools import generate_vulkan_capabilities as generator
    from tools.vulkan_reduction_publication import PUBLISHED_REDUCTION_SCHEMAS
    from reduction_capability_evidence import validate_reduction_entries
    from test_vulkan_reduction_capability_evidence import fake_record

    # Fabricated metadata tests binding only: not publication evidence.
    coverage = {name: fake_record(name) for name in expected_publication_schemas()}
    witnesses = generator._witnesses_by_schema(coverage)
    entries = [e for e in generator._build_manifest()['entries']
               if e['schema'] in PUBLISHED_REDUCTION_SCHEMAS]
    for entry in entries:
        entry['witnesses'] = witnesses[entry['schema']]
    validate_reduction_entries(entries, coverage)
    for mutation in ('rank', 'dtype', 'autograd', 'missing_witness', 'pending_witness',
                     'pending_test', 'empty'):
        candidate = copy.deepcopy(entries)
        prod = next(e for e in candidate if e['schema'] == 'aten::prod.default')
        if mutation == 'rank':
            prod['ranks']['max'] = 9
        elif mutation == 'dtype':
            prod['dtypes']['inputs'] = ['float64']
        elif mutation == 'autograd':
            prod['autograd'] = 'reverse_second_order_witnessed'
        elif mutation == 'missing_witness':
            prod['witnesses']['cases'].remove('reductions-expansion.prod.rank4')
        elif mutation == 'pending_witness':
            prod['witnesses']['cases'].append('reductions-expansion.prod-out.rank0')
        elif mutation == 'pending_test':
            prod['test_cases'].append({'name': 'reductions-expansion.prod-out.rank0', 'supported': True})
        else:
            prod['empty'] = 'empty_rejected'
        with pytest.raises(ValueError):
            validate_reduction_entries(candidate, coverage)


def test_in_memory_generator_checks_reduction_metadata():
    from tools import generate_vulkan_capabilities as generator
    from test_vulkan_reduction_capability_evidence import fake_record

    # Synthetic lower-level integration fixture, NOT authenticated publication evidence.
    epoch = vulkan_epoch.load_epoch(ROOT)
    coverage = {name: copy.deepcopy(record)
                for family, body in epoch['modes']['async']['families'].items()
                for name, record in body['records'].items()
                if record_is_publishable(family, name, record)}
    coverage.update({name: fake_record(name) for name in expected_publication_schemas()})
    first = generator.build_coverage_manifest(coverage)
    assert generator.build_coverage_manifest(coverage) == first
    assert len(first['entries']) == 216
    assert sum(e['status'] == 'supported' for e in first['entries']) == 126
    assert sum(e['status'] == 'deferred' for e in first['entries']) == 82
    assert sum(e['status'] == 'rejected' for e in first['entries']) == 8
    name = 'reductions-expansion.prod.graph.onezero'
    coverage[name]['first_gradient_graph_preserved'] = False
    with pytest.raises(ValueError, match=name):
        generator.build_coverage_manifest(coverage)
