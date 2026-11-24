"""Administrative envelope assembly and explicit offline/live qualification.

Importing this module does no replay or backend registration. Never imported by
measured capture. Assembly alone is NOT semantic qualification.
"""
import importlib
import logging
import os
from pathlib import Path
import sys
import time

from tools.vulkan_bootstrap_integrity import (
    BootstrapCandidate, strict_json, encode_document, content_id, validate_integrity,
)
from tools.vulkan_evidence_common import file_sha
from tools import vulkan_model_capture as capture


def assemble_model_envelope(root: Path, epoch: dict,
                            async_attempt: Path, sync_attempt: Path) -> dict:
    root = capture._absolute(root)
    raw = (root / capture.EPOCH_PATH).read_bytes()
    if strict_json(raw) != epoch:
        raise ValueError('assembly requires the unchanged current epoch')
    capture._controls(root, epoch)
    reference = capture._epoch_reference(root, epoch, raw)
    dependencies = capture.capture_dependencies(root)
    attempts = [capture._attempt_path(root, p) for p in (async_attempt, sync_attempt)]
    if attempts[0] == attempts[1]:
        raise ValueError('distinct mode attempts required')
    receipts, records = {}, {}
    for mode, attempt in zip(('async', 'sync'), attempts):
        receipt_path = capture._absolute(attempt / 'receipt.json')
        payload_path = capture._absolute(attempt / 'models.json')
        receipt = strict_json(receipt_path.read_bytes())
        capture._fields(receipt, capture.RECEIPT_FIELDS, 'success receipt')
        capture._version(receipt)
        if (receipt['entry_point'] != 'wrapper-first' or receipt['mode'] != mode
                or receipt['device'] != 'vk:0' or receipt['cwd'] != str(root)
                or receipt['requested_async_execution'] != ('1' if mode == 'async' else '0')
                or receipt['argv'] != capture._command(root, root / capture.EPOCH_PATH,
                    mode, attempt, receipt['interpreter'])
                or receipt['epoch'] != reference
                or receipt['build_receipt_digest'] != epoch['build_receipt']['digest']
                or receipt['environment'] != epoch['environment']
                or receipt['dependencies_before'] != dependencies
                or receipt['dependencies_after'] != dependencies):
            raise ValueError('attempt mode/command/epoch/environment/dependencies mismatch')
        for field, key in (('package', 'package_source'), ('extension', 'extension')):
            identity = {k: epoch['build_receipt'][key][k] for k in ('path', 'sha256')}
            if receipt[field] != identity or file_sha(capture._absolute(identity['path'])) != identity['sha256']:
                raise ValueError('attempt loaded artifact mismatch')
        capture._runtime(receipt['runtime_identity'], epoch['modes'][mode]['runtime_identity'],
                         epoch['environment'], mode, epoch['build_receipt'])
        document_raw = payload_path.read_bytes()
        document = strict_json(document_raw)
        digests = capture._document(document, mode, epoch, dependencies)
        if (receipt['record_digests'] != digests
                or receipt['outputs'] != {'models.json': file_sha(payload_path)}
                or document_raw != encode_document(document)):
            raise ValueError('attempt immutable payload/digest mismatch')
        receipts[mode] = receipt
        records.update(document['records'])
    if (root / capture.EPOCH_PATH).read_bytes() != raw or capture.capture_dependencies(root) != dependencies:
        raise ValueError('assembly inputs changed')
    envelope = {
        'schema_version': 1,
        'inventory': {'schema_version': 1, 'scenario_ids': list(capture.MODEL_INVENTORY_V1)},
        'epoch': reference, 'build_receipt_digest': epoch['build_receipt']['digest'],
        'captures': receipts, 'document': {'schema_version': 1, 'records': records},
    }
    envelope['content_id'] = content_id(envelope, 'content_id')
    return envelope


def _bootstrap(root, candidate):
    """Only identity/structure work before wrapper registration; no backward."""
    validate_integrity(root, candidate)
    epoch = strict_json((root / capture.EPOCH_PATH).read_bytes())
    capture._controls(root, epoch)
    receipt = epoch['build_receipt']
    capture.receipts.validate_receipt(receipt, root, release=True)
    wrapper = importlib.import_module('pytorch_vulkan')
    capture.receipts.verify_loaded(receipt, wrapper._C.__file__, wrapper.__file__)
    return epoch, wrapper


def _phase(timings, label, started, operation):
    before = time.monotonic()
    result = operation()
    timings[label] = time.monotonic() - before
    elapsed = time.monotonic() - started
    logging.getLogger(__name__).info('%s calls=1 seconds=%.6f elapsed=%.6f', label, timings[label], elapsed)
    if elapsed >= 240:
        raise ValueError('qualification reached 240 seconds; STOP for gate-placement/budget approval')
    return result


def _offline(root, candidate, epoch, started, timings):
    # The public selection API performs full validate_epoch(root, epoch,
    # release=True) on a cache miss, with default current history/external checks.
    # Unlike a direct replay, it safely warms the unchanged manifest selection
    # cache. Never modify that cache or duplicate a full replay explicitly here.
    _phase(timings, 'epoch_selection_seconds', started,
           lambda: capture.epochs.eligible_records(root, release=True, required=True))
    capabilities = importlib.import_module('tools.validate_vulkan_capabilities')
    validate_capabilities_file = capabilities.validate
    _phase(timings, 'capabilities_seconds', started, lambda: validate_capabilities_file(root))
    original_path = sys.path[:]
    try:
        sys.path.insert(0, str(root / 'tests/python'))
        models = importlib.import_module('composed_matmul_evidence')
        if (tuple(sorted(models.REQUIRED_SCENARIOS)) != capture.MODEL_INVENTORY_V1
                or candidate.envelope['inventory']['scenario_ids'] != list(capture.MODEL_INVENTORY_V1)
                or set(models.SOURCE_IDENTITY_PATHS) != set(capture.MODEL_SOURCE_PATHS_V1)):
            raise ValueError('model inventory changed; version review required')
        document = candidate.envelope['document']
        _phase(timings, 'models_seconds', started,
               lambda: models.validate_composed_evidence(document, root))
        # Reuse the capture binding contract after unchanged semantic validation.
        for mode in ('async', 'sync'):
            selected = {'schema_version': 1, 'records': {
                key: record for key, record in document['records'].items() if key.endswith('.' + mode)}}
            capture._document(selected, mode, epoch, candidate.pointer['current']['controls'])
        return models
    finally:
        sys.path[:] = original_path


def _summary(candidate, timings, started, level):
    result = {'level': level, 'epoch_id': candidate.envelope['epoch']['epoch_id'],
            'model_content_id': candidate.envelope['content_id'],
            'records': {mode: {kind: len(records) for kind, records in selection.items()}
                        for mode, selection in candidate.pointer['selections'].items()},
            # Counts are these orchestration calls, NOT counts of transitive CPU
            # replays. Those remain owned by the unchanged public validators.
            'phase_calls': {name.removesuffix('_seconds'): 1 for name in timings},
            'timings': dict(timings), 'elapsed_seconds': time.monotonic() - started}
    logging.getLogger(__name__).info('qualification level=%s epoch=%s model=%s seconds=%.6f',
        level, result['epoch_id'], result['model_content_id'], result['elapsed_seconds'])
    return result


def _finish(result, started):
    # Last measured total includes post-bindings, mode checks, summary work and
    # caller-state restoration, not just the last wrapped semantic phase.
    elapsed = time.monotonic() - started
    if elapsed >= 240:
        raise ValueError('qualification reached 240 seconds; STOP for gate-placement/budget approval')
    result['elapsed_seconds'] = elapsed
    return result


def validate_offline(root: Path, candidate: BootstrapCandidate) -> dict:
    """Full current release semantics, wrapper-first, without any device probes."""
    root = Path(root).resolve()
    started, timings = time.monotonic(), {}
    with capture._release():
        epoch, _ = _phase(timings, 'bootstrap_seconds', started, lambda: _bootstrap(root, candidate))
        _offline(root, candidate, epoch, started, timings)
        result = _summary(candidate, timings, started, 'offline')
    return _finish(result, started)


def qualify_live(root: Path, candidate: BootstrapCandidate, mode: str) -> dict:
    """Explicit GPU boundary; one matching execution mode per process."""
    if mode not in ('async', 'sync'):
        raise ValueError('invalid live execution mode')
    requested = '1' if mode == 'async' else '0'
    if os.environ.get('PYTORCH_VULKAN_ASYNC_EXECUTION') != requested:
        raise ValueError('requested execution mode environment mismatch')
    root = Path(root).resolve()
    started, timings = time.monotonic(), {}
    original_path = sys.path[:]
    try:
        with capture._release():
            epoch, wrapper = _phase(timings, 'bootstrap_seconds', started, lambda: _bootstrap(root, candidate))
            if wrapper._C.execution_mode() != mode:
                raise ValueError('actual loaded execution mode mismatch; use one mode per process')
            models = _offline(root, candidate, epoch, started, timings)
            sys.path.insert(0, str(root / 'tests/python'))
            _phase(timings, 'epoch_live_seconds', started, lambda: capture.epochs.live_qualify(root, mode))
            _phase(timings, 'models_live_seconds', started,
                   lambda: models.qualify_composed_current_runtime(candidate.envelope['document'], root))
            if (wrapper._C.execution_mode() != mode
                    or os.environ.get('PYTORCH_VULKAN_ASYNC_EXECUTION') != requested):
                raise ValueError('live execution mode changed')
            result = _summary(candidate, timings, started, 'live')
            result.update(mode=mode, model_records=len(candidate.pointer['selections'][mode]['models']))
    finally:
        sys.path[:] = original_path
    return _finish(result, started)
