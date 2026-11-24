#!/usr/bin/env python3
"""Explicit bootstrap migration preparation and last-pointer activation.

No GPU work. Strict CPU validation is wrapper-first. Cooperating writers only:
this is NOT crash-atomic multi-file publication or protection from hostile races.
Interruptions retain immutable evidence; inspect transaction context before retry.
Restoring schema 1 does not restore current release readiness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import stat
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import vulkan_bootstrap_integrity as integrity
from tools.vulkan_evidence_common import digest
from tools.vulkan_epoch_replace import (
    _directories, _regular_bytes, _write_exclusive, _fsync_directory,
    _cleanup, _lock, _temporary,
)

POINTER = 'docs/vulkan_bootstrap_provenance.json'
EPOCH = 'docs/vulkan_current_qualification.json'
LOCK = '.vulkan_bootstrap_replace.lock'
PREFIX = '.vulkan-bootstrap-'
OBSERVATIONS = {'ledger': 'docs/vulkan_evidence_ledger.json',
                'manifest': 'docs/vulkan_capabilities.json'}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _absolute(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError(f'absolute path required: {path}')
    _directories(path.parent)
    return path


def _excluded(root, path):
    path = _absolute(path)
    _directories(root)
    if not path.is_relative_to(root / '.superpowers'):
        raise ValueError('candidate must be in an excluded root/.superpowers directory')
    return path


def _decode(raw):
    bundle = integrity.strict_json(raw)
    if (set(bundle) != {'schema_version', 'pointer', 'predecessor_hex', 'envelope'}
            or type(bundle['schema_version']) is not int or bundle['schema_version'] != 1):
        raise ValueError('invalid candidate bundle fields/version')
    value = bundle['predecessor_hex']
    if (not isinstance(value, str) or not value or len(value) % 2
            or re.fullmatch('[0-9a-f]+', value) is None):
        raise ValueError('invalid candidate predecessor_hex')
    if type(bundle['pointer']) is not dict or type(bundle['envelope']) is not dict:
        raise ValueError('candidate pointer/envelope must be objects')
    return integrity.BootstrapCandidate(bundle['pointer'], bytes.fromhex(value), bundle['envelope'])


def _attempt_snapshot(attempts, names):
    if set(attempts) != {'async', 'sync'}:
        raise ValueError('both predecessor attempts are required')
    return {(_absolute(Path(directory) / name)): _regular_bytes(Path(directory) / name)
            for directory in attempts.values() for name in names}


def _unchanged(snapshot):
    for path, raw in snapshot.items():
        if _regular_bytes(path) != raw:
            raise ValueError(f'publication input bytes changed: {path}')


def _hard_bindings(root, epoch, controls):
    """Freeze hard source/artifact bindings, not explanatory observations."""
    relative = dict(epoch['build_receipt']['inputs'])
    relative.update(controls)
    for bundle in epoch['modes'].values():
        for family in bundle['families'].values():
            relative.update(family['controls'])
    bindings = {}
    for name, expected in relative.items():
        if (not isinstance(name, str) or Path(name).is_absolute()
                or any(part in ('', '.', '..') for part in name.split('/'))):
            raise ValueError('unsafe source binding path')
        bindings[root / name] = expected
    for key in ('extension', 'package_source'):
        identity = epoch['build_receipt'][key]
        bindings[_absolute(identity['path'])] = identity['sha256']
    _check_hard(bindings)
    return bindings


def _check_hard(bindings):
    for path, expected in bindings.items():
        if _sha(_regular_bytes(path)) != expected:
            raise ValueError(f'hard source/artifact binding changed: {path}')


def _publication_bindings(root, candidate):
    pointer = candidate.pointer
    for observation in pointer['publication_observations'].values():
        if isinstance(observation, dict) and 'path' in observation:
            if observation['path'] not in OBSERVATIONS.values():
                raise ValueError('noncanonical publication observation')
            if _sha(_regular_bytes(root / observation['path'])) != observation['sha256']:
                raise ValueError('publication observation snapshot changed')
    for group in ('controls', 'outputs'):
        for name, value in pointer['migration']['divergence'][group].items():
            if _sha(_regular_bytes(root / name)) != value['after']:
                raise ValueError(f'publication divergence input changed: {name}')


def _authenticate(root, candidate, attempts):
    declared = candidate.pointer['migration']['predecessor']
    actual = integrity.authenticate_predecessor(root, candidate.predecessor,
        origin_commit=declared['origin_commit'], attempts=attempts)
    if actual != declared:
        raise ValueError('publication predecessor authentication facts differ')


def _strict(root, candidate, phases, label):
    # Lazy import; the unchanged Task-4 API supplies registration/loaded checks,
    # release mode, public manifest validation and full epoch/model semantics.
    from tools.vulkan_model_qualification import validate_offline
    start = time.monotonic()
    result = None
    try:
        result = validate_offline(root, candidate)
    finally:
        phases[label] = {'seconds': time.monotonic() - start, 'validation': result}
        logging.getLogger(__name__).info('publication phase=%s calls=1 seconds=%.6f completed=%s',
            label, phases[label]['seconds'], result is not None)
    if phases[label]['seconds'] >= 240:
        raise ValueError('publication validation reached 240 seconds; STOP for budget approval')


def prepare_candidate(root: Path, *, async_attempt: Path, sync_attempt: Path,
                      origin_commit: str, predecessor_attempts: dict[str, Path],
                      output: Path) -> dict:
    """Validate an in-memory candidate BEFORE exclusively writing excluded bytes."""
    root = _absolute(root)
    output = _excluded(root, output)
    if output.exists() or output.is_symlink():
        raise ValueError('candidate output must be fresh')
    snapshot = {root / name: _regular_bytes(root / name) for name in (POINTER, EPOCH, *OBSERVATIONS.values())}
    snapshot.update(_attempt_snapshot(predecessor_attempts, ('receipt.json', 'mse.json', 'models.json')))
    snapshot.update(_attempt_snapshot({'async': async_attempt, 'sync': sync_attempt}, ('receipt.json', 'models.json')))
    old = snapshot[root / POINTER]
    predecessor = integrity.authenticate_predecessor(root, old, origin_commit=origin_commit,
                                                    attempts=predecessor_attempts)
    epoch = integrity.strict_json(snapshot[root / EPOCH])
    from tools.vulkan_model_qualification import assemble_model_envelope
    envelope = assemble_model_envelope(root, epoch, async_attempt, sync_attempt)
    model_raw = integrity.encode_document(envelope)
    pointer = {'schema_version': 2, 'migration': {'schema_version': 1,
        'kind': 'authenticated-bootstrap-model-envelope', 'predecessor': predecessor,
        'divergence': {group: {name: {'before': fact['sha256'], 'after': _sha(_regular_bytes(root / name))}
            for name, fact in predecessor[group].items()} for group in ('controls', 'outputs')}},
        'current': {'epoch': envelope['epoch'], 'build_receipt_digest': envelope['build_receipt_digest'],
            'controls': envelope['captures']['async']['dependencies_before'],
            'model': {'path': f"docs/vulkan_model_qualification/{envelope['content_id']}.json",
                      'sha256': _sha(model_raw), 'content_id': envelope['content_id']}},
        'selections': {mode: {'mse': {key: digest(record) for key, record in
            epoch['modes'][mode]['families']['mse']['records'].items()},
            'models': {key: digest(record) for key, record in envelope['document']['records'].items()
                       if key.endswith('.' + mode)}} for mode in ('async', 'sync')},
        'publication_observations': {'schema_version': 1, **{key: {'path': name,
            'sha256': _sha(snapshot[root / name])} for key, name in OBSERVATIONS.items()}}}
    candidate = integrity.BootstrapCandidate(pointer, old, envelope)
    hard = _hard_bindings(root, epoch, pointer['current']['controls'])
    phases = {}
    _strict(root, candidate, phases, 'prepare')
    _unchanged(snapshot)
    _check_hard(hard)
    _publication_bindings(root, candidate)
    raw = integrity.encode_document({'schema_version': 1, 'pointer': pointer,
        'predecessor_hex': old.hex(), 'envelope': envelope})
    _write_exclusive(output, raw)
    _fsync_directory(output.parent)
    return {'candidate_path': str(output), 'sha256': _sha(raw), 'phases': phases}


def _directory_identity(path):
    _directories(path)
    value = path.lstat()
    return value.st_dev, value.st_ino


def _immutable_directory(path):
    _directories(path.parent)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass  # A race is acceptable only if it left a real non-symlink directory.
    identity = _directory_identity(path)
    _fsync_directory(path.parent)
    if _directory_identity(path) != identity:
        raise ValueError(f'immutable directory identity changed: {path}')
    return identity


def _immutable(path, raw):
    try:
        _write_exclusive(path, raw)
    except FileExistsError:
        if _regular_bytes(path) != raw:
            raise ValueError(f'immutable collision: {path}')
        # A matching object left by an interrupted earlier writer may have
        # reached the page cache without a successful file fsync.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f'immutable reuse is not a regular file: {path}')
            os.fsync(fd)
        finally:
            _cleanup([('immutable reuse close', lambda: os.close(fd))], sys.exc_info()[1],
                     {'immutable_path': str(path), 'state': 'immutable reuse; manual review on failure'})
    _fsync_directory(path.parent)
    if _regular_bytes(path) != raw:
        raise ValueError(f'immutable verification failed: {path}')


def install_candidate(root: Path, candidate_path: Path, *, expected_current_sha256: str,
                      predecessor_attempts: dict[str, Path]) -> dict:
    """Authenticate, validate, publish immutable objects, activate pointer last.

    Ordinary failures permit exact-installed-byte conditional rollback only.
    BaseException (including KeyboardInterrupt) never promises rollback.
    """
    root = _absolute(root)
    candidate_path = _excluded(root, candidate_path)
    docs = root / 'docs'
    _directories(docs)
    if not isinstance(expected_current_sha256, str) or re.fullmatch('[0-9a-f]{64}', expected_current_sha256) is None:
        raise ValueError('expected current SHA256 must be 64 lowercase hex characters')
    current = root / POINTER
    phases = {}
    transaction = {'current_path': str(current), 'expected_current_sha256': expected_current_sha256,
                   'state': 'installation not completed; manual review on failure', 'phases': phases}
    try:
        with _lock(docs, transaction, name=LOCK):
            lock_path = docs / LOCK
            lock_stat = lock_path.lstat()
            lock_identity = lock_stat.st_dev, lock_stat.st_ino
            docs_identity = _directory_identity(docs)
            old = _regular_bytes(current)
            if _sha(old) != expected_current_sha256:
                raise ValueError('current bootstrap SHA256 changed')
            raw = _regular_bytes(candidate_path)
            candidate = _decode(raw)
            if candidate.predecessor != old:
                raise ValueError('candidate predecessor differs from current raw bytes')
            snapshot = _attempt_snapshot(predecessor_attempts, ('receipt.json', 'mse.json', 'models.json'))
            snapshot.update({root / name: _regular_bytes(root / name) for name in (EPOCH, *OBSERVATIONS.values())})
            epoch = integrity.strict_json(snapshot[root / EPOCH])
            hard = _hard_bindings(root, epoch, candidate.pointer['current']['controls'])
            _authenticate(root, candidate, predecessor_attempts)
            _strict(root, candidate, phases, 'initial')
            _publication_bindings(root, candidate)
            _unchanged(snapshot)

            def check_inputs(expected_pointer=old):
                _unchanged(snapshot)
                _check_hard(hard)
                if _regular_bytes(candidate_path) != raw:
                    raise ValueError('candidate bytes changed')
                if _regular_bytes(current) != expected_pointer:
                    raise ValueError('current bytes changed during publication')
                _publication_bindings(root, candidate)
                present = lock_path.lstat()
                if (present.st_dev, present.st_ino) != lock_identity:
                    raise ValueError('publication lock inode changed')
                if _directory_identity(docs) != docs_identity:
                    raise ValueError('publication docs directory changed')

            check_inputs()
            archive = root / candidate.pointer['migration']['predecessor']['path']
            model = root / candidate.pointer['current']['model']['path']
            # Integrity has validated canonical content-addressed names before
            # these destination paths are used for any filesystem mutation.
            transaction.update(archive_path=str(archive), model_path=str(model), old_sha256=_sha(old),
                               state='immutable publication pending; recovery/manual review required')
            directories = {path.parent: _immutable_directory(path.parent) for path in (archive, model)}
            _immutable(archive, old)
            model_raw = integrity.encode_document(candidate.envelope)
            _immutable(model, model_raw)

            def check_objects():
                for directory, identity in directories.items():
                    if _directory_identity(directory) != identity:
                        raise ValueError('immutable directory identity changed before activation/readback')
                if _regular_bytes(archive) != old or _regular_bytes(model) != model_raw:
                    raise ValueError('immutable bytes changed before activation/readback')

            new = integrity.encode_document(candidate.pointer)
            transaction['new_sha256'] = _sha(new)
            with (_temporary(docs, new, transaction, prefix=PREFIX) as install_temp,
                  _temporary(docs, old, transaction, prefix=PREFIX) as rollback_temp):
                _authenticate(root, candidate, predecessor_attempts)
                _strict(root, candidate, phases, 'preactivation')
                check_inputs()
                check_objects()
                if _regular_bytes(install_temp) != new or _regular_bytes(rollback_temp) != old:
                    raise ValueError('staged temporary bytes changed before activation')
                try:
                    # Catch ordinary failures even if replace performed the
                    # rename then raised: compare bytes, not a success flag.
                    os.replace(install_temp, current)
                    transaction['state'] = 'pointer activated; strict readback pending'
                    _fsync_directory(docs)
                    if _regular_bytes(current) != new:
                        raise ValueError('activated pointer differs from installed bytes')
                    readback = integrity.load_candidate(root)
                    _strict(root, readback, phases, 'readback')
                    check_inputs(new)
                    check_objects()
                    transaction['state'] = 'installed and validated; cleanup pending'
                except Exception as error:
                    try:
                        present = _regular_bytes(current)
                        if present == new:
                            if _regular_bytes(rollback_temp) != old:
                                raise ValueError('staged rollback bytes changed')
                            os.replace(rollback_temp, current)
                            _fsync_directory(docs)
                            if _regular_bytes(current) != old:
                                raise ValueError('restored bytes could not be verified')
                        elif present != old:
                            raise ValueError('current is no longer exact installed bytes')
                    except Exception as recovery:
                        raise ValueError(f'automatic rollback refused or failed: {recovery}; original failure: {error}') from error
                    raise ValueError(f'install failed; previous raw pointer restored (not release success); {error}') from error
        return {'old_sha256': _sha(old), 'new_sha256': _sha(new), 'archive_path': str(archive),
                'model_path': str(model), 'phases': phases}
    except BaseException as error:
        context = 'transaction context; recovery/manual review required: ' + json.dumps(transaction, sort_keys=True)
        if isinstance(error, Exception):
            raise ValueError(f'{error}; {context}') from error
        error.add_note(context)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    for name in ('async-attempt', 'sync-attempt', 'out'):
        prepare.add_argument('--' + name, type=Path, required=True)
    prepare.add_argument('--origin-commit', required=True)
    install = sub.add_parser('install')
    install.add_argument('--candidate', type=Path, required=True)
    install.add_argument('--expected-current-sha256', required=True)
    for command in (prepare, install):
        command.add_argument('--predecessor-async', type=Path, required=True)
        command.add_argument('--predecessor-sync', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    attempts = {'async': args.predecessor_async, 'sync': args.predecessor_sync}
    try:
        if args.command == 'prepare':
            result = prepare_candidate(ROOT, async_attempt=args.async_attempt, sync_attempt=args.sync_attempt,
                origin_commit=args.origin_commit, predecessor_attempts=attempts, output=args.out)
        else:
            result = install_candidate(ROOT, args.candidate, expected_current_sha256=args.expected_current_sha256,
                                       predecessor_attempts=attempts)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'bootstrap replacement failed: {error}; STOP and review before retrying.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
