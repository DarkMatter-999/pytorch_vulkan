"""Strict CPU replay of reduction recipes and recorded metadata, not GPU proof.

This module neither authenticates an epoch nor establishes evidence freshness.
Publication still requires independently qualified, receipt-bound device records.
"""

from dataclasses import dataclass
import json
from typing import Literal

import torch

from tools.vulkan_reduction_publication import expected_publication_schemas


@dataclass(frozen=True)
class ReductionOracle:
    metadata: dict
    execution_kind: Literal['compute', 'copy', 'none']


def _fail(name, field, detail='invalid'):
    raise ValueError(f'{name}: {field}: {detail}')


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _equal(name, field, actual, expected):
    try:
        equal = _json(actual) == _json(expected)
    except (TypeError, ValueError):
        equal = False
    if not equal:
        _fail(name, field, 'does not match CPU recipe contract')


def _canonical_input(name):
    suffix = name.removeprefix('reductions-expansion.').split('.', 1)[1]
    if suffix.startswith('rank'):
        rank = int(suffix[4:])
        return (torch.tensor(2.) if rank == 0 else
                torch.tensor([2., 3.]).reshape((2,) + (1,) * (rank - 1)))
    values = {
        'scalar': 2., 'ties': [[2., 2.], [2., 2.]],
        'nozero': [2., -3., 4.], 'onezero': [2., 0., -3.],
        'multizero': [[0., 2.], [0., -3.]],
        'nan': [float('nan'), 1., float('nan')],
    }
    if suffix == 'empty':
        return torch.empty(0)
    if suffix.startswith('graph.'):
        key = suffix.split('.')[1]
        return torch.tensor([0., 2., 0.] if key == 'multizero' else values[key])
    return torch.tensor(values[suffix.removeprefix('backward.')])


def _geometry(tensor):
    return {'role': 'primary_input', 'dtype': str(tensor.dtype).removeprefix('torch.'),
            'rank': tensor.ndim, 'shape': list(tensor.shape), 'stride': list(tensor.stride()),
            'storage_offset': tensor.storage_offset(), 'names': list(getattr(tensor, 'names', (None,) * tensor.ndim))}


def replay_reduction_case(case) -> ReductionOracle:
    """Check the actual registry recipe against independent fixed CPU fixtures."""
    name = case.name
    schema = expected_publication_schemas().get(name)
    if schema is None:
        _fail(name, 'name', 'not an approved reduction recipe')
    backward = '.backward.' in name or '.graph.' in name or name.endswith('.empty')
    graph = '.graph.' in name
    for field, expected in (
        ('declaration_id', schema), ('family', 'reductions-expansion'),
        ('supported', True), ('check_gradients', backward), ('requires_grad_inputs', False),
        ('autograd_supported', True), ('setup_inputs', None), ('args', ()),
        ('execution_mode', 'compute'), ('graph_autograd_case', None),
    ):
        actual = getattr(case, field)
        if field == 'args':
            if actual != ():
                _fail(name, field)
        else:
            matches = (actual is expected if isinstance(expected, bool) or expected is None
                       else actual == expected)
            if not matches:
                _fail(name, field)
    if case.kwargs not in (None, {}):
        _fail(name, 'kwargs')
    try:
        canonical = _canonical_input(name)
        inputs = case.inputs()
        if not isinstance(inputs, tuple) or len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            _fail(name, 'inputs', 'expected one CPU tensor')
        tensor = inputs[0]
        if tensor.device.type != 'cpu' or tensor.dtype != torch.float32:
            _fail(name, 'inputs', 'expected CPU float32')
        _equal(name, 'input_geometry', _geometry(tensor), _geometry(canonical))
        if tensor.requires_grad is not backward:
            _fail(name, 'inputs.requires_grad')
        torch.testing.assert_close(tensor, canonical, rtol=0, atol=0, equal_nan=True)
        op_name = schema.split('::')[1].split('.')[0]
        operation = {'max': torch.max, 'min': torch.min, 'prod': torch.prod}[op_name]

        def evaluate(op, source):
            value = source.detach().clone().requires_grad_(backward)
            result = op(value)
            if not isinstance(result, torch.Tensor) or result.device.type != 'cpu':
                _fail(name, 'output', 'expected CPU tensor')
            if result.dtype != torch.float32 or result.ndim != 0 or getattr(result, 'names', ()) != ():
                _fail(name, 'output', 'expected unnamed scalar float32')
            gradient = None
            if backward:
                expected_node = {'max': 'MaxBackward1', 'min': 'MinBackward1', 'prod': 'ProdBackward0'}[op_name]
                if type(result.grad_fn).__name__ != expected_node:
                    _fail(name, 'output.grad_fn', f'expected {expected_node}')
                gradient = torch.autograd.grad(result, value, torch.tensor(2.), create_graph=graph)[0]
                if graph and (not gradient.requires_grad or gradient.grad_fn is None):
                    _fail(name, 'first_gradient_graph_preserved')
            return result, gradient

        expected, expected_grad = evaluate(operation, canonical)
        for field, op in (('cpu_reference', case.cpu_reference), ('operation', case.operation)):
            actual, gradient = evaluate(op, tensor)
            try:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                if backward:
                    torch.testing.assert_close(gradient, expected_grad, rtol=0, atol=0, equal_nan=True)
            except AssertionError as exc:
                _fail(name, field, str(exc))
    except (AssertionError, RuntimeError, TypeError, IndexError, KeyError) as exc:
        raise ValueError(f'{name}: CPU replay: {exc}') from exc

    geometry = _geometry(tensor)
    boolean = int(backward and op_name in ('max', 'min'))
    sizing = int(backward and op_name == 'prod' and tensor.ndim > 0 and tensor.numel() > 0)
    metadata = {
        'schema': schema, 'parity': True, 'gradients': backward,
        'primary_input': {'dtype': 'float32', 'rank': tensor.ndim},
        'operands': [{k: geometry[k] for k in ('role', 'dtype', 'rank')}],
        'input_dtypes': ['float32'], 'input_ranks': [tensor.ndim],
        'input_shapes': ['x'.join(map(str, tensor.shape))] if tensor.ndim else [],
        'operand_geometry_before': [geometry], 'output_dtype': 'float32',
        'output_rank': 0, 'output_names': [],
        'control_readback': {'bool_scalars': boolean, 'sizing_long_scalars': sizing,
                             'bool_bytes': boolean, 'sizing_bytes': sizing * 8,
                             'synchronized_before_read': True},
        'publication': 'pending_source_pin_validation',
    }
    if graph:
        metadata['first_gradient_graph_preserved'] = True
    kind = ('none' if op_name == 'prod' and tensor.numel() == 0 else
            'copy' if tensor.ndim == 0 and (not backward or op_name == 'prod') else 'compute')
    return ReductionOracle(metadata, kind)


_EXECUTION_KEYS = {'compute_dispatches', 'vulkan_copies', 'explicit_transfers', 'fallbacks'}
_CONTROL_KEYS = {'bool_scalars', 'sizing_long_scalars', 'bool_bytes', 'sizing_bytes',
                 'synchronized_before_read'}


def _validate_generic(name, record):
    if not isinstance(record, dict) or record.get('parity') is not True:
        _fail(name, 'parity')
    for section, keys in (('execution', _EXECUTION_KEYS), ('control_readback', _CONTROL_KEYS)):
        values = record.get(section)
        if not isinstance(values, dict) or set(values) != keys:
            _fail(name, section, 'missing or unexpected fields')
        for key in keys - {'synchronized_before_read'}:
            if type(values[key]) is not int or values[key] < 0:
                _fail(name, f'{section}.{key}', 'expected non-negative integer')
    execution, control = record['execution'], record['control_readback']
    for field, actual, expected in (
        ('execution.fallbacks', execution['fallbacks'], 0),
        ('control_readback.bool_bytes', control['bool_bytes'], control['bool_scalars']),
        ('control_readback.sizing_bytes', control['sizing_bytes'], control['sizing_long_scalars'] * 8),
        ('control_readback.synchronized_before_read', control['synchronized_before_read'], True),
        ('execution.explicit_transfers', execution['explicit_transfers'],
         control['bool_scalars'] + control['sizing_long_scalars']),
    ):
        _equal(name, field, actual, expected)


def validate_reduction_record(name: str, record: dict, case) -> None:
    if name != case.name:
        _fail(name, 'name', 'registry case mismatch')
    oracle = replay_reduction_case(case)
    if not isinstance(record, dict):
        _fail(name, 'record', 'expected dictionary')
    expected_keys = set(oracle.metadata) | {'execution'}
    if set(record) != expected_keys:
        missing = sorted(expected_keys - set(record))
        unexpected = sorted(map(repr, set(record) - expected_keys))
        _fail(name, 'record.keys', f'missing {missing}; unexpected {unexpected}')
    for field, expected in oracle.metadata.items():
        _equal(name, field, record[field], expected)
    _validate_generic(name, record)
    execution = record['execution']
    dispatches, copies = execution['compute_dispatches'], execution['vulkan_copies']
    if oracle.execution_kind == 'compute' and dispatches <= 0:
        _fail(name, 'execution.compute_dispatches', 'compute route requires device work')
    if oracle.execution_kind == 'copy' and (dispatches != 0 or copies <= 0):
        _fail(name, 'execution', 'copy route requires zero dispatches and positive copies')
    if oracle.execution_kind == 'none' and (dispatches != 0 or copies != 0):
        _fail(name, 'execution', 'empty product requires no work')


def validate_reduction_evidence(records: dict[str, dict], *,
                                scope: Literal['family', 'publication'],
                                cases: tuple | None = None) -> None:
    if cases is None:
        import vulkan_conformance as vc
        cases = vc.REDUCTION_QUALIFICATION_CASES
    names = [case.name for case in cases]
    if len(names) != len(set(names)):
        _fail('reductions', 'registry', 'duplicate case names')
    registry = {case.name: case for case in cases}
    policy = expected_publication_schemas()
    for name, schema in policy.items():
        if name not in registry or registry[name].declaration_id != schema:
            _fail(name, 'registry', 'missing or misclassified recipe')
    if scope not in ('family', 'publication'):
        _fail('reductions', 'scope')
    if scope == 'family' and len(registry) != 92:
        _fail('reductions', 'registry', 'expected 92 family recipes')
    required = set(registry) if scope == 'family' else set(policy)
    if not isinstance(records, dict) or set(records) != required:
        actual = set(records) if isinstance(records, dict) else set()
        _fail('reductions', 'inventory', f'missing {sorted(required - actual)}; unexpected {sorted(actual - required)}')
    for name, record in records.items():
        _validate_generic(name, record)
        _equal(name, 'schema', record.get('schema'), registry[name].declaration_id)
        if name in policy:
            validate_reduction_record(name, record, registry[name])


def validate_reduction_entries(entries: list[dict], coverage: dict[str, dict]) -> None:
    """Validate real manifest rows against literal contracts, never declarations.

    ``test_cases`` contains {name, supported} records; witness case lists contain
    names. Promoted reduction rows must all be supported. Other schemas retain
    their ordinary supported and rejection test rows, but cannot cite pending
    reduction-family evidence.
    """
    policy = expected_publication_schemas()
    schemas = set(policy.values())
    by_schema = {}
    test_names_by_schema = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('schema'), str):
            _fail('reductions', 'entry.schema')
        schema = entry['schema']
        if schema in schemas:
            if schema in by_schema:
                _fail(schema, 'entry', 'duplicate')
            by_schema[schema] = entry
        witnesses = entry.get('witnesses', {})
        if not isinstance(witnesses, dict):
            _fail(schema, 'witnesses', 'expected dictionary')
        rows = entry.get('test_cases', [])
        if not isinstance(rows, list):
            _fail(schema, 'test_cases', 'expected list of {name, supported} records')
        test_names = []
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'name', 'supported'}
                    or not isinstance(row['name'], str) or type(row['supported']) is not bool):
                _fail(schema, 'test_cases', 'expected exact {name: str, supported: bool} record')
            if schema in schemas and row['supported'] is not True:
                _fail(schema, 'test_cases', f"unsupported reduction {row['name']}")
            test_names.append(row['name'])
        if len(test_names) != len(set(test_names)):
            _fail(schema, 'test_cases', 'duplicate case names')
        test_names_by_schema[schema] = test_names
        links = [('test_cases', test_names)]
        links.extend((f'witnesses.{key}', value) for key, value in witnesses.items()
                     if key == 'cases' or key.endswith('_cases'))
        for field, names in links:
            if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
                _fail(schema, field, 'expected list of case names')
            for name in names:
                if name.startswith('reductions-expansion.') and (name not in policy or policy[name] != schema):
                    _fail(schema, field, f'pending or misclassified reduction {name}')
    if set(by_schema) != schemas:
        _fail('reductions', 'entries', f'missing {sorted(schemas - set(by_schema))}')
    for schema, entry in by_schema.items():
        contract = {
            'status': 'supported', 'reason': 'supported_contract',
            'execution_contract': 'vulkan_compute', 'aliasing': 'no_overlap',
            'out': 'not_applicable', 'inplace': 'not_applicable',
            'empty': 'reduction_identity_or_nan' if schema == 'aten::prod.default' else 'empty_rejected',
            'autograd': 'first_order_or_none', 'device': {'type': 'PrivateUse1', 'index': 0},
            'dtypes': {'inputs': ['float32'], 'outputs': ['float32']},
            'ranks': {'min': 0, 'max': 8}, 'layouts': ['strided', 'non-overlapping'],
            'scalar_constraints': ['none'], 'required_vulkan_features': [],
        }
        for field, expected in contract.items():
            _equal(schema, field, entry.get(field), expected)
        names = sorted(name for name, expected in policy.items() if expected == schema)
        _equal(schema, 'test_cases', sorted(test_names_by_schema[schema]), names)
        witnesses = entry.get('witnesses')
        if not isinstance(witnesses, dict) or set(witnesses) != {'cases', 'dtypes', 'ranks', 'pairs'}:
            _fail(schema, 'witnesses', 'expected only cases, dtypes, ranks and pairs; no graph claims')
        _equal(schema, 'witnesses.cases', sorted(witnesses['cases']), names)
        pairs, shapes = set(), set()
        for name in names:
            record = coverage.get(name)
            if not isinstance(record, dict) or record.get('schema') != schema or record.get('parity') is not True:
                _fail(name, 'coverage', 'missing or inconsistent record')
            primary = record.get('primary_input')
            if not isinstance(primary, dict) or primary.get('dtype') != 'float32' or type(primary.get('rank')) is not int or not 0 <= primary['rank'] <= 8:
                _fail(name, 'primary_input')
            pairs.add((primary['dtype'], primary['rank']))
            input_shapes = record.get('input_shapes')
            if not isinstance(input_shapes, list) or any(not isinstance(s, str) for s in input_shapes):
                _fail(name, 'input_shapes')
            shapes.update(input_shapes)
        expected_pairs = [['float32', rank] for rank in range(9)]
        _equal(schema, 'coverage.pairs', [list(p) for p in sorted(pairs)], expected_pairs)
        _equal(schema, 'witnesses.pairs', witnesses['pairs'], expected_pairs)
        _equal(schema, 'witnesses.dtypes', witnesses['dtypes'], ['float32'])
        _equal(schema, 'witnesses.ranks', witnesses['ranks'], list(range(9)))
        _equal(schema, 'shape_constraints', entry.get('shape_constraints'), sorted(shapes))
