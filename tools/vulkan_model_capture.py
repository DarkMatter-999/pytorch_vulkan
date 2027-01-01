"""Receipt-owned model-only execution. Importing this module does no replay.

The explicit v1 source inventory is sampled before importing backend/semantic
helpers, then crosschecked against the unchanged helper after wrapper bootstrap.
Administrative validators are not model freshness pins; their epoch controls and
receipt closure are independently checked, before and after measured execution.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from tools.vulkan_evidence_common import build_closure, digest, family_controls, hashes
import tools.vulkan_build_receipt as receipts
import tools.vulkan_epoch as epochs
from tools.vulkan_epoch import (
    EPOCH_KEYS, BUNDLE_KEYS, FAMILY_KEYS, ENVIRONMENT_KEYS, RUNTIME_INFORMATIONAL,
    MODE_FAMILIES, compute_epoch_id,
)

MODEL_INVENTORY_V1 = tuple('g3.' + name for name in (
    'mixed-down-up', 'mixed-input-shared', 'mse-parameter-hvp', 'mutation-down',
    'mutation-input', 'mutation-shared', 'output-first', 'sgd-none', 'sgd-zero'))
MODEL_SOURCE_PATHS_V1 = (
    'tools/vulkan_wrapper_pytest.py', 'tools/capture_vulkan_composed_evidence.py',
    'tests/python/composed_evidence_common.py',
    'tests/python/vector_matmul_capability_evidence.py',
    'python/pytorch_vulkan/__init__.py',
    'src/vulkan_compute.cpp', 'src/vulkan_compute.h',
    'src/vulkan_layout.cpp', 'src/vulkan_layout.h', 'src/vulkan_tensor_layout.h',
    'src/vulkan_platform.cpp', 'src/vulkan_platform.h',
    'src/vulkan_execution.cpp', 'src/vulkan_execution.h',
    'src/vulkan_transfer.cpp', 'src/vulkan_transfer.h',
    'src/vulkan_allocator.cpp', 'src/vulkan_allocator.h',
    'src/vulkan_buffer.cpp', 'src/vulkan_buffer.h', 'src/python_module.cpp',
    'src/vulkan/shader_registry.cpp', 'src/vulkan/shader_registry.h',
    *(f'src/vulkan/operators/{name}' for name in (
        'add.cpp', 'linear.cpp', 'linear.h', 'out.cpp', 'out.h', 'mul.cpp',
        'sub.cpp', 'binary.h', 'unary.cpp', 'unary.h', 'reduction.cpp', 'reduction.h',
        'view.cpp', 'view.h', 'loss.cpp', 'loss.h', 'scalar_division.cpp',
        'optimizer.cpp', 'optimizer.h', 'autograd.cpp', 'autograd.h')),
    *(f'src/vulkan/shaders/{folder}/{name}' for folder, names in (
        ('glsl', ('loss.comp', 'pointwise.comp', 'gemm.comp', 'model.comp',
                  'broadcast.comp', 'reduction.comp', 'reduction_backward.comp')),
        ('generated', ('loss_spv.h', 'loss_spv.sha256', 'pointwise_spv.h',
                       'pointwise_spv.sha256', 'gemm_spv.h', 'gemm_spv.sha256',
                       'model_spv.h', 'model_spv.sha256', 'operator_spv.h',
                       'operator_spv.sha256', 'reduction_indexing_spv.h',
                       'reduction_indexing_spv.sha256'))) for name in names),
    'tests/python/composed_matmul_cases.py', 'tests/python/composed_matmul_evidence.py',
)
CAPTURE_PATHS_V1 = tuple(sorted(set(MODEL_SOURCE_PATHS_V1) | {
    'tools/capture_vulkan_model_evidence.py', 'tools/vulkan_model_capture.py',
    'tools/vulkan_evidence_common.py', 'tools/vulkan_build_receipt.py',
}))
TOOL_IMPORT_CLASSIFICATION = {
    'tools.vulkan_model_capture': ('measured', 'Owns measured orchestration and receipt generation.'),
    'tools.vulkan_evidence_common': ('measured', 'Canonical record hashes and file dependency sampling.'),
    'tools.vulkan_build_receipt': ('measured', 'Receipt validation and actual loaded artifact enforcement.'),
    'tools.vulkan_epoch': ('administrative', 'Full preflight/history acceptance; epoch raw bytes and family controls remain hardbound independently.'),
    'tools.vulkan_evidence_ledger': ('administrative', 'Transitive full-epoch history authentication, not measured model orchestration.'),
    'tools.validate_vulkan_capabilities': ('administrative', 'Transitive epoch semantic validators, independently enforced by unchanged full preflight.'),
    'tools.vulkan_capability_declarations': ('administrative', 'Transitive preflight inventories, already enforced by epoch family controls.'),
    'tools.vulkan_reduction_publication': ('administrative', 'Transitive epoch publication acceptance, not connected-model execution.'),
}
EPOCH_PATH = 'docs/vulkan_current_qualification.json'
RECEIPT_FIELDS = {
    'schema_version', 'entry_point', 'mode', 'device', 'argv', 'cwd', 'interpreter',
    'requested_async_execution', 'epoch', 'build_receipt_digest', 'package', 'extension',
    'environment', 'runtime_identity', 'dependencies_before', 'dependencies_after',
    'outputs', 'record_digests',
}


def capture_dependencies(root: Path) -> dict[str, str]:
    return hashes(Path(root), CAPTURE_PATHS_V1)


def _closure(root):
    # Snapshot discovery as well as known hashes: additions must not go unnoticed.
    return {
        'build': build_closure(root),
        'families': {family: family_controls(root, epochs.controls_family(family))
                     for family in sorted(set().union(*map(set, MODE_FAMILIES.values())))},
    }


def _encode(document):
    return (json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True,
                       allow_nan=False) + '\n').encode('utf-8')


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('nonfinite JSON constant')
    doc = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)
    if type(doc) is not dict:
        raise ValueError('expected JSON object')
    return doc


def _fields(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(label + ': wrong fields')


def _version(document):
    if type(document.get('schema_version')) is not int or document['schema_version'] != 1:
        raise ValueError('unsupported schema version')


def _absolute(path, *, allow_symlink=False):
    text = str(path)
    if (not text.startswith('/') or '\x00' in text
            or any(p in ('', '.', '..') for p in text.split('/')[1:])):
        raise ValueError('unsafe/noncanonical absolute path')
    path = Path(text)
    for parent in (path, *path.parents):
        if not allow_symlink and parent.is_symlink():
            raise ValueError('symlink path not permitted')
    return path


def _attempt_path(root, output):
    output = _absolute(output)
    if not output.is_relative_to(root / '.superpowers') or output == root / '.superpowers':
        raise ValueError('output must be an excluded .superpowers attempt')
    ignored = subprocess.run(['git', 'check-ignore', '-q', '--', str(output.relative_to(root))], cwd=root)
    if ignored.returncode != 0:
        raise ValueError('attempt must be git-excluded')
    return output


def _command(root, epoch_path, mode, output, interpreter):
    # A virtualenv interpreter is normally a symlink; argv preserves its name.
    _absolute(interpreter, allow_symlink=True)
    return [interpreter, str(root / 'tools/capture_vulkan_model_evidence.py'),
            '--epoch', str(epoch_path), '--mode', mode, '--device', 'vk:0', '--output', str(output)]


def _epoch_reference(root, epoch, raw):
    return {'path': EPOCH_PATH, 'sha256': hashlib.sha256(raw).hexdigest(), 'epoch_id': epoch['epoch_id']}


def _controls(root, epoch):
    """Cheap structure/ID and current controls, never a semantic replay."""
    _fields(epoch, EPOCH_KEYS, 'epoch')
    _version(epoch)
    _fields(epoch['environment'], ENVIRONMENT_KEYS, 'epoch environment')
    if epoch['environment']['device'] != 'vk:0':
        raise ValueError('wrong epoch device')
    _fields(epoch['modes'], ('async', 'sync'), 'epoch modes')
    controls = {}
    for mode, bundle in epoch['modes'].items():
        _fields(bundle, BUNDLE_KEYS, 'epoch bundle')
        _version(bundle)
        if (bundle['mode'] != mode or bundle['environment'] != epoch['environment']
                or bundle['receipt_digest'] != epoch['build_receipt']['digest']):
            raise ValueError('epoch bundle identity mismatch')
        _fields(bundle['families'], MODE_FAMILIES[mode], 'epoch families')
        controls[mode] = {}
        for family, body in bundle['families'].items():
            _fields(body, FAMILY_KEYS, 'epoch family')
            declared = body['controls']
            if type(declared) is not dict or not declared:
                raise ValueError('missing epoch controls')
            for rel in declared:
                if (type(rel) is not str or rel.startswith('/') or '\x00' in rel
                        or any(p in ('', '.', '..') for p in rel.split('/'))):
                    raise ValueError('unsafe epoch control')
                _absolute(root / rel)
            actual = hashes(root, declared)
            if actual != declared:
                raise ValueError('epoch controls changed')
            controls[mode][family] = actual
    if compute_epoch_id(epoch['environment'], epoch['build_receipt']['digest'], controls) != epoch['epoch_id']:
        raise ValueError('epoch ID mismatch')
    return controls


def _runtime(actual, expected, environment, mode, receipt):
    keys = set(ENVIRONMENT_KEYS) | set(RUNTIME_INFORMATIONAL) | {'extension_sha256', 'execution_mode'}
    for runtime in (actual, expected):
        _fields(runtime, keys, 'runtime')
        # Live values may be ``str`` subclasses (torch.__version__ is a TorchVersion);
        # the JSON-loaded epoch copy is exactly ``str``. Compare the content: copy each
        # str-subclass value to an exact ``str`` with the base method (never a subclass
        # __str__), leave every non-str value alone so it still fails below, and do not
        # mutate the caller's mapping.
        runtime = {k: str.__str__(v) if isinstance(v, str) else v for k, v in runtime.items()}
        if any(type(v) is not str or not v.strip() for v in runtime.values()):
            raise ValueError('invalid runtime values')
        if (runtime['execution_mode'] != mode or runtime['device'] != 'vk:0'
                or runtime['extension_sha256'] != receipt['extension']['sha256']
                or {k: runtime[k] for k in ENVIRONMENT_KEYS} != environment):
            raise ValueError('runtime mode/artifact/environment mismatch')
        if (not re.fullmatch('[0-9a-f]{40}', runtime['checkout_head'])
                or not re.fullmatch('[0-9a-f]{40}', runtime['pytorch_git_revision'])
                or not re.fullmatch('[0-9a-f]{64}', runtime['extension_sha256'])):
            raise ValueError('malformed runtime identity')
        _absolute(runtime['extension_path'])
    if any(actual[k] != expected[k] for k in keys - RUNTIME_INFORMATIONAL):
        raise ValueError('runtime identity mismatch')


def _document(document, mode, epoch, dependencies):
    _fields(document, ('schema_version', 'records'), 'model document')
    _version(document)
    records = document['records']
    _fields(records, (s + '.' + mode for s in MODEL_INVENTORY_V1), 'model inventory')
    pins = {k: dependencies[k] for k in MODEL_SOURCE_PATHS_V1}
    for key, record in records.items():
        if (type(record) is not dict or type(record.get('scenario')) is not dict
                or record['scenario'].get('id') != key.rsplit('.', 1)[0]):
            raise ValueError('model scenario/key mismatch')
        if record.get('source_identity') != pins:
            raise ValueError('model embedded source identity mismatch')
        _runtime(record.get('runtime_identity'), epoch['modes'][mode]['runtime_identity'],
                 epoch['environment'], mode, epoch['build_receipt'])
    return {key: digest(record) for key, record in records.items()}


@contextmanager
def _release():
    previous = os.environ.get('VULKAN_EVIDENCE_RELEASE')
    os.environ['VULKAN_EVIDENCE_RELEASE'] = '1'
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('VULKAN_EVIDENCE_RELEASE', None)
        else:
            os.environ['VULKAN_EVIDENCE_RELEASE'] = previous


def _write(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _success_receipt(output, result):
    # A failed/partial write is not visible under the success-marker name.
    pending = output / 'receipt.pending.json'
    target = output / 'receipt.json'
    _write(pending, _encode(result))
    linked = False
    try:
        os.link(pending, target)  # exclusive publication, never replace an entry
        linked = True
        _sync_directory(output)
    except Exception:
        if linked and target.lstat().st_ino == pending.lstat().st_ino:
            target.unlink()
        raise
    finally:
        # This is our own newly-created temporary, not a previous attempt.
        try:
            pending.unlink()
        except OSError:
            pass


def capture_attempt(root: Path, epoch_path: Path, mode: str, device: str,
                    output: Path, *, argv: list[str], cwd: Path) -> dict:
    root = _absolute(root)
    epoch_path = _absolute(epoch_path)
    output = _attempt_path(root, output)
    if (mode not in ('async', 'sync') or device != 'vk:0'
            or epoch_path != root / EPOCH_PATH or Path.cwd() != root or Path(cwd) != root
            or argv != _command(root, epoch_path, mode, output, sys.executable)):
        raise ValueError('capture cwd/argv/epoch/mode/device mismatch')
    requested = '1' if mode == 'async' else '0'
    if os.environ.get('PYTORCH_VULKAN_ASYNC_EXECUTION') != requested:
        raise ValueError('requested execution environment mismatch')
    if output.exists():
        raise ValueError('attempt already exists')
    output.mkdir(parents=True, exist_ok=False)
    timings = {}
    started = time.monotonic()
    original_path = sys.path[:]
    try:
        with _release():
            raw = epoch_path.read_bytes()
            epoch = _json(raw)
            controls = _controls(root, epoch)
            before = capture_dependencies(root)
            closure = _closure(root)
            receipt = epoch['build_receipt']
            # The sole pre-bootstrap validator: identity checks, no autograd.
            receipts.validate_receipt(receipt, root, release=True)
            inputs = hashes(root, receipt['inputs'])
            wrapper = importlib.import_module('pytorch_vulkan')
            receipts.verify_loaded(receipt, wrapper._C.__file__, wrapper.__file__)
            if wrapper._C.execution_mode() != mode:
                raise ValueError('actual loaded execution mode mismatch')
            epochs.validate_epoch(root, epoch, release=True)
            timings['validation_seconds'] = time.monotonic() - started
            sys.path.insert(0, str(root / 'tests/python'))
            models = importlib.import_module('composed_matmul_evidence')
            if set(models.SOURCE_IDENTITY_PATHS) != set(MODEL_SOURCE_PATHS_V1):
                raise ValueError('model source inventory changed; version review required')
            runtime_provider = importlib.import_module('vector_matmul_capability_evidence')
            runtime = runtime_provider.runtime_identity(root)
            _runtime(runtime, epoch['modes'][mode]['runtime_identity'], epoch['environment'], mode, receipt)
            capture_started = time.monotonic()
            document = models.capture_composed_evidence(device=device, root=root)
            timings['capture_seconds'] = time.monotonic() - capture_started
            post_started = time.monotonic()
            record_digests = _document(document, mode, epoch, before)
            current_runtime = runtime_provider.runtime_identity(root)
            _runtime(current_runtime, runtime, epoch['environment'], mode, receipt)
            receipts.verify_loaded(receipt, wrapper._C.__file__, wrapper.__file__)
            after = capture_dependencies(root)
            if (wrapper._C.execution_mode() != mode or before != after
                    or _controls(root, epoch) != controls or _closure(root) != closure
                    or hashes(root, receipt['inputs']) != inputs
                    or epoch_path.read_bytes() != raw or _json(raw)['build_receipt'] != receipt
                    or os.environ.get('PYTORCH_VULKAN_ASYNC_EXECUTION') != requested):
                raise ValueError('capture dependency/epoch/receipt/mode changed')
            result = {
                'schema_version': 1, 'entry_point': 'wrapper-first', 'mode': mode, 'device': device,
                'argv': argv, 'cwd': str(root), 'interpreter': sys.executable,
                'requested_async_execution': requested, 'epoch': _epoch_reference(root, epoch, raw),
                'build_receipt_digest': receipt['digest'],
                'package': {k: receipt['package_source'][k] for k in ('path', 'sha256')},
                'extension': {k: receipt['extension'][k] for k in ('path', 'sha256')},
                'environment': epoch['environment'], 'runtime_identity': runtime,
                'dependencies_before': before, 'dependencies_after': after,
                'outputs': {}, 'record_digests': record_digests,
            }
            payload = _encode(document)
            _write(output / 'models.json', payload)
            result['outputs'] = {'models.json': hashlib.sha256(payload).hexdigest()}
            timings['postcheck_seconds'] = time.monotonic() - post_started
            _write(output / 'timings.json', _encode(timings))
            _sync_directory(output)
            # Success marker is last; no failed capture earns a receipt.
            _success_receipt(output, result)
            return result
    except Exception as error:
        # Keep the attempt and diagnostic, without disguising the original failure.
        try:
            _write(output / 'failure.json', _encode({'error': str(error), 'timings': timings}))
        except OSError:
            pass
        raise
    finally:
        sys.path[:] = original_path
