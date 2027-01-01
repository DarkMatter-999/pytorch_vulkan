"""CPU-only recipe checks; fabricated parity is never publication evidence."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import vulkan_conformance as vc

from reduction_capability_evidence import (
    replay_reduction_case, validate_reduction_record, validate_reduction_evidence,
    validate_reduction_entries,
)

ROOT = Path(__file__).resolve().parents[2]
CASES = {c.name: c for c in vc.REDUCTION_PUBLICATION_CASES}


def fake_record(name):
    oracle = replay_reduction_case(CASES[name])
    record = copy.deepcopy(oracle.metadata)
    record['execution'] = {
        'compute_dispatches': int(oracle.execution_kind == 'compute'),
        'vulkan_copies': int(oracle.execution_kind == 'copy'),
        'explicit_transfers': sum(record['control_readback'][k]
                                  for k in ('bool_scalars', 'sizing_long_scalars')),
        'fallbacks': 0,
    }
    return record


def test_all_cpu_recipes_validate_fabricated_metadata():
    validate_reduction_evidence({n: fake_record(n) for n in CASES},
                                scope='publication', cases=vc.REDUCTION_QUALIFICATION_CASES)


@pytest.mark.parametrize('field,value', [
    ('primary_input', {'dtype': 'float32', 'rank': 1}),
    ('input_dtypes', ['float32', 'int64']), ('input_ranks', [True]),
    ('input_shapes', ['1']), ('operands', []), ('operand_geometry_before', []),
    ('output_dtype', 'float64'), ('output_rank', True), ('output_names', ['N']),
    ('schema', 'aten::prod.out'), ('gradients', True), ('parity', 1),
])
def test_metadata_mutations_are_rejected(field, value):
    name = 'reductions-expansion.prod.rank0'
    record = fake_record(name)
    record[field] = value
    with pytest.raises(ValueError, match=name):
        validate_reduction_record(name, record, CASES[name])


@pytest.mark.parametrize('field,value', [
    ('first_gradient_graph_preserved', False), ('first_gradient_graph_preserved', None),
    ('gradients', False), ('reverse_autograd', {'order': 2, 'graph_preserved': True}),
    ('graph_autograd', {'directions': ['second_reverse']}),
    ('stock_composite_route', {'dispatch': 'CompositeExplicitAutograd'}),
])
def test_graph_mutations_are_rejected(field, value):
    name = 'reductions-expansion.prod.graph.onezero'
    record = fake_record(name)
    if value is None:
        record.pop(field)
    else:
        record[field] = value
    with pytest.raises(ValueError, match=name):
        validate_reduction_record(name, record, CASES[name])


@pytest.mark.parametrize('suffix,section,field,value', [
    ('max.backward.nan', 'control_readback', 'bool_scalars', 0),
    ('max.backward.nan', 'control_readback', 'bool_bytes', 8),
    ('max.backward.nan', 'control_readback', 'synchronized_before_read', False),
    ('prod.graph.onezero', 'control_readback', 'sizing_bytes', 1),
    ('prod.graph.onezero', 'execution', 'explicit_transfers', 2),
    ('prod.graph.onezero', 'execution', 'fallbacks', 1),
    ('prod.graph.onezero', 'execution', 'compute_dispatches', -1),
    ('prod.graph.onezero', 'execution', 'compute_dispatches', True),
    ('prod.rank0', 'execution', 'vulkan_copies', 0),
    ('prod.rank0', 'execution', 'compute_dispatches', 1),
    ('prod.rank1', 'execution', 'compute_dispatches', 0),
    ('prod.empty', 'execution', 'compute_dispatches', 1),
])
def test_execution_mutations_are_rejected(suffix, section, field, value):
    name = 'reductions-expansion.' + suffix
    record = fake_record(name)
    record[section][field] = value
    with pytest.raises(ValueError, match=name):
        validate_reduction_record(name, record, CASES[name])


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'duplicate', 'input',
                                    'operation', 'reference', 'gradients'])
def test_inventory_and_recipe_mutations_reject(mutation):
    records = {n: fake_record(n) for n in CASES}
    cases = vc.REDUCTION_QUALIFICATION_CASES
    name = 'reductions-expansion.prod.rank1'
    def wrong_input(*, requires_grad=False):
        return (torch.tensor([99., 100.], requires_grad=requires_grad),)
    if mutation == 'missing':
        del records['reductions-expansion.prod.rank4']
    elif mutation == 'extra':
        records['unexpected'] = fake_record(name)
    elif mutation == 'duplicate':
        cases += (CASES[name],)
    else:
        changes = {'input': {'input_factory': wrong_input},
                   'operation': {'operation': torch.sum},
                   'reference': {'cpu_reference': torch.sum},
                   'gradients': {'check_gradients': True}}[mutation]
        cases = tuple(replace(c, **changes) if c.name == name else c for c in cases)
    with pytest.raises(ValueError):
        validate_reduction_evidence(records, scope='publication', cases=cases)


def recorded_records():
    # Payload replay only: no epoch validation, runtime identity or freshness claim.
    epoch = json.loads((ROOT / 'docs/vulkan_current_qualification.json').read_text())
    return epoch['modes']['async']['families']['reductions']['records']


def test_recorded_reduction_payloads_pass_strict_cpu_replay():
    records = recorded_records()
    assert len(records) == 92
    validate_reduction_evidence(records, scope='family', cases=vc.REDUCTION_QUALIFICATION_CASES)


@pytest.mark.parametrize('field', ['first_gradient_graph_preserved', 'execution',
                                 'control_readback', 'primary_input', 'operands',
                                 'output_dtype', 'output_rank', 'output_names',
                                 'input_shapes', 'input_ranks', 'input_dtypes',
                                 'operand_geometry_before', 'schema', 'parity', 'gradients'])
def test_recorded_field_deletions_reject(field):
    name = 'reductions-expansion.prod.graph.onezero'
    records = copy.deepcopy(recorded_records())
    del records[name][field]
    with pytest.raises(ValueError, match=name):
        validate_reduction_evidence(records, scope='family', cases=vc.REDUCTION_QUALIFICATION_CASES)


@pytest.mark.parametrize('field', ['execution', 'control_readback'])
def test_required_sections(field):
    name = 'reductions-expansion.prod.rank0'
    record = fake_record(name)
    del record[field]
    with pytest.raises(ValueError, match=name):
        validate_reduction_record(name, record, CASES[name])


def entries_and_coverage():
    coverage = {n: fake_record(n) for n in CASES}
    entries = []
    for op in ('max', 'min', 'prod'):
        schema = f'aten::{op}.default'
        names = sorted(n for n, r in coverage.items() if r['schema'] == schema)
        entries.append(dict(schema=schema, status='supported', reason='supported_contract',
            execution_contract='vulkan_compute', aliasing='no_overlap', out='not_applicable',
            inplace='not_applicable', empty='reduction_identity_or_nan' if op == 'prod' else 'empty_rejected',
            autograd='first_order_or_none', device={'index': 0, 'type': 'PrivateUse1'},
            dtypes={'inputs': ['float32'], 'outputs': ['float32']}, ranks={'min': 0, 'max': 8},
            layouts=['strided', 'non-overlapping'], scalar_constraints=['none'],
            required_vulkan_features=[], test_cases=[{'name': n, 'supported': True} for n in names],
            witnesses={'cases': names, 'dtypes': ['float32'], 'ranks': list(range(9)),
                       'pairs': [['float32', rank] for rank in range(9)]},
            shape_constraints=sorted({s for n in names for s in coverage[n]['input_shapes']})))
    return entries, coverage


def test_entries_validate_without_promoting_pending_helpers():
    entries, coverage = entries_and_coverage()
    entries.append({'schema': 'aten::sum.default', 'test_cases': [{'name': 'ordinary.sum', 'supported': True}],
                    'witnesses': {'cases': ['ordinary.sum']}})
    validate_reduction_entries(entries, coverage)


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'status', 'empty', 'autograd',
    'dtype', 'rank', 'layout', 'device', 'aliasing', 'execution', 'test_cases', 'cases',
    'pairs', 'shapes', 'graph', 'pending_test', 'pending_witness', 'missing_record'])
def test_entry_mutations_reject(mutation):
    entries, coverage = entries_and_coverage()
    entry = entries[0]
    if mutation == 'missing':
        entries.pop()
    elif mutation == 'duplicate':
        entries.append(copy.deepcopy(entry))
    elif mutation in ('status', 'empty', 'autograd', 'aliasing'):
        entry[mutation] = 'unsupported'
    elif mutation == 'dtype':
        entry['dtypes']['inputs'].append('float64')
    elif mutation == 'rank':
        entry['ranks']['max'] = 9
    elif mutation == 'layout':
        entry['layouts'].append('arbitrary')
    elif mutation == 'device':
        entry['device']['index'] = True
    elif mutation == 'execution':
        entry['execution_contract'] = 'vulkan_copy'
    elif mutation == 'test_cases':
        entry['test_cases'].pop()
    elif mutation == 'cases':
        entry['witnesses']['cases'].pop()
    elif mutation == 'pairs':
        entry['witnesses']['pairs'][0][1] = True
    elif mutation == 'shapes':
        entry['shape_constraints'].append('99')
    elif mutation == 'graph':
        entry['witnesses']['reverse_first_order_graph_cases'] = [entry['test_cases'][0]['name']]
    elif mutation.startswith('pending_'):
        entries.append({'schema': 'aten::sum.default', 'test_cases': [],
                        'witnesses': {'cases': []}})
        if mutation == 'pending_test':
            entries[-1]['test_cases'].append({'name': 'reductions-expansion.count.rank0', 'supported': True})
        else:
            entries[-1]['witnesses']['cases'].append('reductions-expansion.count.rank0')
    else:
        del coverage[entry['test_cases'][0]['name']]
    with pytest.raises(ValueError):
        validate_reduction_entries(entries, coverage)


@pytest.mark.parametrize('field,value', [('test_cases', None), ('test_cases', [True]),
                                       ('witnesses', None)])
def test_malformed_entry_fields_reject(field, value):
    entries, coverage = entries_and_coverage()
    entries[0][field] = value
    with pytest.raises(ValueError, match='aten::max.default'):
        validate_reduction_entries(entries, coverage)


def test_pending_links_in_other_witness_categories_reject():
    entries, coverage = entries_and_coverage()
    entries.append({'schema': 'aten::sum.default', 'test_cases': [{'name': 'ordinary.sum', 'supported': True}],
                    'witnesses': {'cases': ['ordinary.sum'],
                                  'reverse_second_order_cases': ['reductions-expansion.count.rank0']}})
    with pytest.raises(ValueError, match='aten::sum.default'):
        validate_reduction_entries(entries, coverage)


def test_entry_validation_accepts_production_manifest_rows_and_witnesses():
    from tools import generate_vulkan_capabilities as generator

    # Real in-memory generation: no CLI, current_coverage(), or freshness check.
    manifest = generator._build_manifest()
    coverage = {n: r for n, r in recorded_records().items() if n in CASES}
    witnesses = generator._witnesses_by_schema(coverage)
    schemas = {case.declaration_id for case in CASES.values()}
    entries = [copy.deepcopy(e) for e in manifest['entries'] if e['schema'] in schemas]
    assert len(entries) == 3
    for entry in entries:
        entry['witnesses'] = witnesses[entry['schema']]
    # Include a real supported helper, whose unrelated test/witness links must
    # remain valid. No generator row or declaration is replaced by a test mock.
    helper = copy.deepcopy(next(e for e in manifest['entries'] if e['schema'] == 'aten::sum.default'))
    assert helper['test_cases']
    assert all(set(c) == {'name', 'supported'} for c in helper['test_cases'])
    entries.append(helper)
    validate_reduction_entries(entries, coverage)


@pytest.mark.parametrize('mutation', ['string', 'unsupported', 'numeric_supported',
    'missing_name', 'missing_supported', 'extra_field', 'nonstring_name',
    'duplicate', 'pending', 'wrong_schema'])
def test_production_test_case_row_mutations_reject(mutation):
    entries, coverage = entries_and_coverage()
    entry = entries[0]
    row = entry['test_cases'][0]
    if mutation == 'string':
        entry['test_cases'][0] = row['name']
    elif mutation == 'unsupported':
        row['supported'] = False
    elif mutation == 'numeric_supported':
        row['supported'] = 1
    elif mutation == 'missing_name':
        del row['name']
    elif mutation == 'missing_supported':
        del row['supported']
    elif mutation == 'extra_field':
        row['unexpected'] = True
    elif mutation == 'nonstring_name':
        row['name'] = True
    elif mutation == 'duplicate':
        entry['test_cases'].append(copy.deepcopy(row))
    elif mutation == 'pending':
        row['name'] = 'reductions-expansion.count.rank0'
    else:
        row['name'] = 'reductions-expansion.min.rank0'
    with pytest.raises(ValueError, match='aten::max.default'):
        validate_reduction_entries(entries, coverage)


@pytest.mark.parametrize('section,field,value', [
    ('execution', 'compute_dispatches', True), ('execution', 'fallbacks', 1),
    ('execution', 'explicit_transfers', -1), ('execution', 'vulkan_copies', 1.5),
    ('control_readback', 'bool_scalars', True), ('control_readback', 'sizing_bytes', 1),
    ('control_readback', 'synchronized_before_read', 1),
    ('control_readback', 'bool_bytes', 99),
])
def test_pending_generic_integrity_rejects(section, field, value):
    records = copy.deepcopy(recorded_records())
    name = 'reductions-expansion.isnan.rank1'
    records[name][section][field] = value
    with pytest.raises(ValueError, match=name):
        validate_reduction_evidence(records, scope='family', cases=vc.REDUCTION_QUALIFICATION_CASES)


@pytest.mark.parametrize('changes', [
    {'declaration_id': 'aten::sum.default'}, {'supported': False}, {'args': (1,)},
    {'kwargs': {'dtype': torch.float64}}, {'requires_grad_inputs': True},
    {'setup_inputs': lambda inputs, device: inputs}, {'execution_mode': 'copy'},
    {'input_factory': lambda **kwargs: ([torch.tensor([2., 3.])],)},
    {'input_factory': lambda **kwargs: (torch.tensor([2., 3.], dtype=torch.float64),)},
    {'input_factory': lambda **kwargs: (torch.tensor([9., 2., 3.])[1:],)},
])
def test_recipe_contract_rejects(changes):
    name = 'reductions-expansion.prod.rank1'
    with pytest.raises(ValueError, match=name):
        replay_reduction_case(replace(CASES[name], **changes))


def test_execution_allows_variable_positive_work_counts():
    for suffix in ('prod.rank0', 'prod.rank1'):
        name = 'reductions-expansion.' + suffix
        record = fake_record(name)
        record['execution']['vulkan_copies'] = 17
        if suffix == 'prod.rank1':
            record['execution']['compute_dispatches'] = 19
        validate_reduction_record(name, record, CASES[name])
