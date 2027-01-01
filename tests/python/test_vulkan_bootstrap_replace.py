"""CPU-only transaction tests. All publication roots are owned temp directories."""
import os
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys

import pytest

from tools import vulkan_epoch_replace as filesystem
from tools import vulkan_bootstrap_integrity as integrity
# Reuse production-shaped, git-authenticated test data and external/runtime/CPU
# leaves. No publisher algorithm is replaced. These fixtures never import Torch.
from test_vulkan_bootstrap_integrity import (
    original_objects, origin_fixture, built_candidate, candidate_fixture, strict_boundary,
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def docs_bytes(root):
    return {str(p.relative_to(root)): p.read_bytes()
            for p in (root / 'docs').rglob('*') if p.is_file()}


@pytest.fixture
def transaction_layout(strict_boundary):
    p = strict_boundary
    root, candidate = p.root, p.candidate
    current = root / 'docs/vulkan_bootstrap_provenance.json'
    current.write_bytes(candidate.predecessor)
    archive = root / candidate.pointer['migration']['predecessor']['path']
    model = root / candidate.pointer['current']['model']['path']
    archive.unlink()
    archive.parent.rmdir()
    model.unlink()
    model.parent.rmdir()
    for key, name in [('ledger', 'vulkan_evidence_ledger.json'), ('manifest', 'vulkan_capabilities.json')]:
        candidate.pointer['publication_observations'][key]['sha256'] = sha((root / 'docs' / name).read_bytes())
    for mapping in candidate.pointer['migration']['divergence'].values():
        for name, value in mapping.items():
            value['after'] = sha((root / name).read_bytes())
    models = {}
    for mode, receipt in candidate.envelope['captures'].items():
        attempt = Path(receipt['argv'][-1])
        attempt.mkdir(parents=True)
        (attempt / 'receipt.json').write_bytes(integrity.encode_document(receipt))
        document = {'schema_version': 1, 'records': {
            key: rec for key, rec in candidate.envelope['document']['records'].items() if key.endswith('.' + mode)}}
        (attempt / 'models.json').write_bytes(integrity.encode_document(document))
        models[mode] = attempt
    # Recovery paths differ from the original argv identities deliberately.
    attempts = {mode: root.parent / (mode + '-synthetic-recovery') for mode in ('async', 'sync')}
    bundle = root / '.superpowers/candidate.json'
    bundle.write_bytes(integrity.encode_document({'schema_version': 1, 'pointer': candidate.pointer,
        'predecessor_hex': candidate.predecessor.hex(), 'envelope': candidate.envelope}))
    historical = root / 'docs/vulkan_epoch_archive/prior.json'
    historical.parent.mkdir(exist_ok=True)
    historical.write_bytes(b'immutable prior epoch\n')
    return dict(inputs=(root, bundle, attempts), p=p, root=root, candidate=candidate,
                bundle=bundle, attempts=attempts, models=models, current=current,
                archive=archive, model=model, before=docs_bytes(root))


def install(layout, **kwargs):
    from tools import vulkan_bootstrap_replace as replace
    return replace.install_candidate(layout['root'], layout['bundle'],
        expected_current_sha256=kwargs.pop('expected_current_sha256', sha(layout['candidate'].predecessor)),
        predecessor_attempts=layout['attempts'], **kwargs)


def test_wrong_expected_predecessor_has_no_durable_writes(transaction_layout):
    p = transaction_layout
    with pytest.raises(ValueError, match='SHA256'):
        install(p, expected_current_sha256='0' * 64)
    assert docs_bytes(p['root']) == p['before']


def assert_exact_write_set(before, after, outputs):
    changed = {name for name in before.keys() | after.keys() if after.get(name) != before.get(name)}
    assert changed == outputs


def test_fix1_exact_write_set_detects_deleted_historical_sentinel(tmp_path):
    docs = tmp_path / 'docs'
    (docs / 'vulkan_epoch_archive').mkdir(parents=True)
    sentinel = docs / 'vulkan_epoch_archive/prior.json'
    sentinel.write_bytes(b'protected prior epoch')
    pointer = docs / 'pointer.json'
    pointer.write_bytes(b'old pointer')
    before = docs_bytes(tmp_path)
    sentinel.unlink()
    pointer.write_bytes(b'new pointer')
    (docs / 'archive.json').write_bytes(b'predecessor')
    (docs / 'envelope.json').write_bytes(b'envelope')
    with pytest.raises(AssertionError):
        assert_exact_write_set(before, docs_bytes(tmp_path), {'docs/pointer.json', 'docs/archive.json', 'docs/envelope.json'})


def test_install_exact_three_classes_and_full_readback(transaction_layout):
    p = transaction_layout
    result = install(p)
    after = docs_bytes(p['root'])
    assert_exact_write_set(p['before'], after,
        {str(path.relative_to(p['root'])) for path in (p['current'], p['archive'], p['model'])})
    assert p['archive'].read_bytes() == p['candidate'].predecessor
    assert integrity.load_candidate(p['root']) == p['candidate']
    assert result['new_sha256'] == sha(p['current'].read_bytes())
    assert set(result['phases']) == {'initial', 'preactivation', 'readback'}
    assert all(phase['seconds'] >= 0 for phase in result['phases'].values())
    assert p['p'].events.count('models') == 3  # initial, preactivation, readback


def test_prepare_has_only_excluded_output_and_one_semantic_pass(transaction_layout):
    from tools import vulkan_bootstrap_replace as replace
    p = transaction_layout
    output = p['root'] / '.superpowers/prepared.json'
    result = replace.prepare_candidate(p['root'], async_attempt=p['models']['async'], sync_attempt=p['models']['sync'],
        origin_commit=p['candidate'].pointer['migration']['predecessor']['origin_commit'],
        predecessor_attempts=p['attempts'], output=output)
    assert docs_bytes(p['root']) == p['before']
    assert result['sha256'] == sha(output.read_bytes())
    assert integrity.strict_json(output.read_bytes()) == integrity.strict_json(p['bundle'].read_bytes())
    assert p['p'].events.count('models') == 1


@pytest.mark.parametrize('key,value', [('extra', 1), ('schema_version', True),
    ('schema_version', 2), ('predecessor_hex', 'zz'), ('predecessor_hex', 'AA'), ('envelope', [])])
def test_bundle_strict_fields(transaction_layout, key, value):
    p = transaction_layout
    document = integrity.strict_json(p['bundle'].read_bytes())
    document[key] = value
    p['bundle'].write_bytes(integrity.encode_document(document))
    with pytest.raises((ValueError, TypeError)):
        install(p)
    assert docs_bytes(p['root']) == p['before']


@pytest.mark.parametrize('phase', [0, 1])
@pytest.mark.parametrize('target', ['candidate', 'current', 'epoch', 'ledger', 'manifest',
    'source', 'artifact', 'receipt', 'mse', 'models', 'lock'])
def test_mutations_during_validation_never_activate(transaction_layout, monkeypatch, phase, target):
    from tools import vulkan_model_qualification as qualification
    p = transaction_layout
    paths = {'candidate': p['bundle'], 'current': p['current'],
        'epoch': p['root'] / 'docs/vulkan_current_qualification.json',
        'ledger': p['root'] / 'docs/vulkan_evidence_ledger.json',
        'manifest': p['root'] / 'docs/vulkan_capabilities.json',
        'source': p['root'] / next(iter(p['candidate'].pointer['current']['controls'])),
        'artifact': Path(p['p'].receipt['extension']['path']),
        **{name: p['attempts']['async'] / (name + '.json') for name in ('receipt', 'mse', 'models')},
        'lock': p['root'] / 'docs/.vulkan_bootstrap_replace.lock'}
    original = qualification.validate_offline
    calls = 0
    renames = []
    original_rename = os.replace
    def rename(src, dst):
        if dst == p['current']: renames.append(dst)
        return original_rename(src, dst)
    monkeypatch.setattr(os, 'replace', rename)
    def validate(*args):
        nonlocal calls
        result = original(*args)
        if calls == phase:
            path = paths[target]
            if target == 'lock':
                replacement = path.with_name('other-lock')
                replacement.write_bytes(b'other owner')
                os.replace(replacement, path)
            else:
                # Valid JSON whitespace regeneration is still a raw snapshot change.
                path.write_bytes(path.read_bytes() + b'\n')
        calls += 1
        return result
    monkeypatch.setattr(qualification, 'validate_offline', validate)
    with pytest.raises((ValueError, OSError)):
        install(p)
    assert p['current'].read_bytes() != integrity.encode_document(p['candidate'].pointer)
    assert renames == [], 'publication must reject changed inputs BEFORE activation'
    if target == 'lock': assert paths['lock'].read_bytes() == b'other owner'


@pytest.mark.parametrize('same', [True, False])
@pytest.mark.parametrize('target', ['archive', 'model'])
def test_immutable_reuse_or_collision(transaction_layout, target, same):
    p = transaction_layout
    path = p[target]
    path.parent.mkdir()
    data = p['candidate'].predecessor if target == 'archive' else integrity.encode_document(p['candidate'].envelope)
    path.write_bytes(data if same else b'collision')
    if same:
        install(p)
        assert path.read_bytes() == data
    else:
        with pytest.raises(ValueError, match='collision|immutable'):
            install(p)
        assert p['current'].read_bytes() == p['candidate'].predecessor
        assert path.read_bytes() == b'collision'


@pytest.mark.parametrize('interrupt', [False, True])
@pytest.mark.parametrize('where', ['archive', 'model', 'rename-before', 'rename-after', 'postcheck'])
def test_interrupted_publication_retains_immutable_context(transaction_layout, monkeypatch, interrupt, where):
    from tools import vulkan_bootstrap_replace as replace
    from tools import vulkan_model_qualification as qualification
    p = transaction_layout
    error = KeyboardInterrupt if interrupt else OSError
    write = replace._write_exclusive
    rename = os.replace
    validate = qualification.validate_offline
    calls = 0
    def failing_write(path, data):
        if path == p.get(where): raise error('injected durable write')
        return write(path, data)
    def failing_rename(src, dst):
        if dst == p['current'] and Path(src).read_bytes() == integrity.encode_document(p['candidate'].pointer):
            if where == 'rename-before': raise error('injected rename before')
            rename(src, dst)
            if where == 'rename-after': raise error('injected rename after')
            return
        return rename(src, dst)
    def failing_validate(*args):
        nonlocal calls
        calls += 1
        if calls == 3 and where == 'postcheck': raise error('injected postcheck')
        return validate(*args)
    monkeypatch.setattr(replace, '_write_exclusive', failing_write)
    monkeypatch.setattr(os, 'replace', failing_rename)
    monkeypatch.setattr(qualification, 'validate_offline', failing_validate)
    with pytest.raises((KeyboardInterrupt if interrupt else ValueError)) as caught:
        install(p)
    text = str(caught.value) + str(getattr(caught.value, '__notes__', []))
    assert 'context' in text and ('review' in text or 'recovery' in text)
    activated = interrupt and where in ('rename-after', 'postcheck')
    assert p['current'].read_bytes() == (integrity.encode_document(p['candidate'].pointer) if activated else p['candidate'].predecessor)
    if where != 'archive': assert p['archive'].read_bytes() == p['candidate'].predecessor


def test_postcheck_other_writer_not_clobbered(transaction_layout, monkeypatch):
    from tools import vulkan_model_qualification as qualification
    p = transaction_layout
    original = qualification.validate_offline
    calls = 0
    def validate(*args):
        nonlocal calls
        calls += 1
        if calls == 3:
            p['current'].write_bytes(b'other writer')
            raise ValueError('postcheck primary')
        return original(*args)
    monkeypatch.setattr(qualification, 'validate_offline', validate)
    with pytest.raises(ValueError, match='rollback refused.*postcheck primary'):
        install(p)
    assert p['current'].read_bytes() == b'other writer'


@pytest.mark.parametrize('target', ['ledger', 'artifact', 'candidate', 'archive', 'model', 'lock'])
def test_postcheck_input_mutation_cannot_report_success(transaction_layout, monkeypatch, target):
    from tools import vulkan_model_qualification as qualification
    p = transaction_layout
    paths = {'ledger': p['root'] / 'docs/vulkan_evidence_ledger.json',
             'artifact': Path(p['p'].receipt['extension']['path']), 'candidate': p['bundle'],
             'archive': p['archive'], 'model': p['model'],
             'lock': p['root'] / 'docs/.vulkan_bootstrap_replace.lock'}
    original = qualification.validate_offline
    calls = 0
    def validate(*args):
        nonlocal calls
        result = original(*args)
        calls += 1
        if calls == 3:
            path = paths[target]
            if target == 'lock':
                replacement = path.with_name('other-lock')
                replacement.write_bytes(b'other owner')
                os.replace(replacement, path)
            else: path.write_bytes(path.read_bytes() + b'\n')
        return result
    monkeypatch.setattr(qualification, 'validate_offline', validate)
    with pytest.raises(ValueError, match='previous raw pointer restored'): install(p)
    assert p['current'].read_bytes() == p['candidate'].predecessor
    if target == 'lock': assert paths['lock'].read_bytes() == b'other owner'


@pytest.mark.parametrize('target', ['docs', 'archive-dir', 'model-dir', 'candidate', 'current', 'attempt', 'archive', 'model'])
def test_unsafe_paths_rejected(transaction_layout, target):
    p = transaction_layout
    if target == 'docs': path = p['root'] / 'docs'
    elif target == 'archive-dir': path = p['archive'].parent
    elif target == 'model-dir': path = p['model'].parent
    elif target == 'attempt': path = p['attempts']['async']
    else: path = p['bundle'] if target == 'candidate' else p[target]
    if path.exists():
        other = path.with_name(path.name + '-real')
        path.rename(other)
    else:
        other = p['root'] / '.superpowers/alias-target'
        if target.endswith('dir'): other.mkdir()
        else:
            path.parent.mkdir(exist_ok=True)
            other.write_bytes(b'alias')
    path.symlink_to(other, target_is_directory=other.is_dir())
    with pytest.raises((ValueError, OSError)):
        install(p)


@pytest.mark.parametrize('output', ['docs/new.json', 'docs/vulkan_bootstrap_archive/new.json', 'tools/new.json'])
def test_prepare_requires_fresh_excluded_output(transaction_layout, output):
    from tools import vulkan_bootstrap_replace as replace
    p = transaction_layout
    path = p['root'] / output
    with pytest.raises((ValueError, OSError)):
        replace.prepare_candidate(p['root'], async_attempt=p['models']['async'], sync_attempt=p['models']['sync'],
            origin_commit=p['candidate'].pointer['migration']['predecessor']['origin_commit'],
            predecessor_attempts=p['attempts'], output=path)
    assert docs_bytes(p['root']) == p['before']


@pytest.mark.parametrize('command', ['prepare', 'install'])
def test_cli_actual_argv_uses_same_strict_transaction(transaction_layout, monkeypatch, capsys, command):
    from tools import vulkan_bootstrap_replace as replace
    p = transaction_layout
    monkeypatch.setattr(replace, 'ROOT', p['root'])
    args = ['publisher', command, '--predecessor-async', str(p['attempts']['async']),
            '--predecessor-sync', str(p['attempts']['sync'])]
    output = p['root'] / '.superpowers/from-cli.json'
    if command == 'prepare':
        args += ['--async-attempt', str(p['models']['async']), '--sync-attempt', str(p['models']['sync']),
            '--origin-commit', p['candidate'].pointer['migration']['predecessor']['origin_commit'], '--out', str(output)]
    else:
        args += ['--candidate', str(p['bundle']), '--expected-current-sha256', sha(p['candidate'].predecessor)]
    monkeypatch.setattr(sys, 'argv', args)
    assert replace.main() == 0
    result = json.loads(capsys.readouterr().out)
    if command == 'prepare':
        assert result['sha256'] == sha(output.read_bytes())
        assert docs_bytes(p['root']) == p['before']
    else:
        assert result['new_sha256'] == sha(p['current'].read_bytes())
    assert p['p'].events.count('loaded') == (1 if command == 'prepare' else 3)


def test_help_is_backend_independent():
    script = Path(__file__).resolve().parents[2] / 'tools/vulkan_bootstrap_replace.py'
    code = '''
import sys, runpy
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('torch', 'pytorch_vulkan'):
            raise AssertionError('forbidden import: ' + fullname)
sys.meta_path.insert(0, Block())
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
'''
    result = subprocess.run([sys.executable, '-c', code, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '{prepare,install}' in result.stdout


@pytest.mark.parametrize('fault', ['semantic', 'existing', 'source', 'attempt'])
def test_prepare_failure_leaves_no_output(transaction_layout, monkeypatch, fault):
    from tools import vulkan_bootstrap_replace as replace, vulkan_model_qualification as qualification
    p = transaction_layout
    output = p['root'] / '.superpowers/no-output.json'
    if fault == 'semantic': p['p'].state['fail'] = 'models'
    if fault == 'existing': output.write_bytes(b'owned by caller')
    original = qualification.validate_offline
    def validate(*args):
        result = original(*args)
        if fault in ('source', 'attempt'):
            path = (p['models']['sync'] / 'models.json' if fault == 'attempt' else
                    Path(p['p'].receipt['extension']['path']))
            path.write_bytes(path.read_bytes() + b'\n')
        return result
    monkeypatch.setattr(qualification, 'validate_offline', validate)
    with pytest.raises(ValueError):
        replace.prepare_candidate(p['root'], async_attempt=p['models']['async'], sync_attempt=p['models']['sync'],
            origin_commit=p['candidate'].pointer['migration']['predecessor']['origin_commit'],
            predecessor_attempts=p['attempts'], output=output)
    assert docs_bytes(p['root']) == p['before']
    if fault == 'existing': assert output.read_bytes() == b'owned by caller'
    else: assert not output.exists()


@pytest.mark.parametrize('target', ['ledger', 'manifest', 'attempt', 'epoch', 'current'])
def test_changed_since_prepare_fails_before_immutable_publication(transaction_layout, target):
    p = transaction_layout
    if target == 'attempt': path = p['attempts']['sync'] / 'models.json'
    elif target == 'current': path = p['current']
    else: path = p['root'] / ('docs/' + {'ledger': 'vulkan_evidence_ledger.json',
        'manifest': 'vulkan_capabilities.json', 'epoch': 'vulkan_current_qualification.json'}[target])
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError): install(p)
    assert not p['archive'].exists() and not p['model'].exists()


@pytest.mark.parametrize('race', ['directory', 'symlink', 'file'])
@pytest.mark.parametrize('target', ['archive', 'model'])
def test_missing_directory_created_only_under_lock_and_races_revalidated(transaction_layout, monkeypatch, race, target):
    p = transaction_layout
    directory = p[target].parent
    original = Path.mkdir
    def mkdir(path, *args, **kwargs):
        if path in (p['archive'].parent, p['model'].parent):
            assert (p['root'] / 'docs/.vulkan_bootstrap_replace.lock').is_file()
        if path == directory:
            if race == 'directory': original(path)
            elif race == 'file': path.write_bytes(b'other writer')
            else:
                other = p['root'] / '.superpowers/other-directory'
                original(other)
                path.symlink_to(other, target_is_directory=True)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'mkdir', mkdir)
    if race == 'directory':
        install(p)
        assert p['current'].read_bytes() == integrity.encode_document(p['candidate'].pointer)
    else:
        with pytest.raises(ValueError): install(p)
        assert p['current'].read_bytes() == p['candidate'].predecessor


@pytest.mark.parametrize('target', ['archive', 'model'])
def test_samebytes_replaced_immutable_directory_is_rejected_before_activation(transaction_layout, monkeypatch, target):
    from tools import vulkan_model_qualification as qualification
    p = transaction_layout
    original = qualification.validate_offline
    calls = 0
    def validate(*args):
        nonlocal calls
        result = original(*args)
        calls += 1
        if calls == 2:
            directory = p[target].parent
            saved = directory.with_name(directory.name + '-replaced')
            directory.rename(saved)
            directory.mkdir()
            p[target].write_bytes((saved / p[target].name).read_bytes())
        return result
    monkeypatch.setattr(qualification, 'validate_offline', validate)
    with pytest.raises(ValueError, match='directory identity changed'): install(p)
    assert p['current'].read_bytes() == p['candidate'].predecessor


@pytest.mark.parametrize('target', ['lock', 'temporary', 'archive', 'model', 'directory'])
def test_fsync_failures_never_report_success_and_preserve_context(transaction_layout, monkeypatch, target):
    p = transaction_layout
    original = os.fsync
    failed = False
    def fsync(fd):
        nonlocal failed
        path = Path(os.readlink('/proc/self/fd/' + str(fd)))
        matches = {'lock': path.name == '.vulkan_bootstrap_replace.lock',
                   'temporary': path.name.startswith('.vulkan-bootstrap-'),
                   'archive': path == p['archive'], 'model': path == p['model'],
                   'directory': path == p['root'] / 'docs'}
        if matches[target] and not failed:
            failed = True
            raise OSError('injected ' + target + ' fsync')
        return original(fd)
    monkeypatch.setattr(os, 'fsync', fsync)
    with pytest.raises(ValueError, match='context') as caught: install(p)
    assert 'injected ' + target in str(caught.value)
    assert failed and p['current'].read_bytes() == p['candidate'].predecessor
    assert not (p['root'] / 'docs/.vulkan_bootstrap_replace.lock').exists()
    assert not list((p['root'] / 'docs').glob('.vulkan-bootstrap-*.tmp'))


@pytest.mark.parametrize('cleanup', ['lock', 'temporary', 'directory'])
def test_cleanup_failure_preserves_primary_and_recovery_context(transaction_layout, monkeypatch, cleanup):
    from tools import vulkan_model_qualification as qualification
    p = transaction_layout
    p['p'].state['fail'] = 'models'
    original_unlink = Path.unlink
    original_sync = filesystem._fsync_directory
    def unlink(path, *args, **kwargs):
        if cleanup == 'lock' and path.name == '.vulkan_bootstrap_replace.lock':
            raise OSError('injected lock cleanup')
        if cleanup == 'temporary' and path.name.startswith('.vulkan-bootstrap-'):
            raise OSError('injected temporary cleanup')
        return original_unlink(path, *args, **kwargs)
    def sync(path):
        if cleanup == 'directory' and p['p'].events.count('models'):
            raise OSError('injected directory cleanup')
        return original_sync(path)
    if cleanup == 'temporary':
        # Fail inside the staged-pointer context, after two temporary creations.
        p['p'].state.pop('fail')
        original = qualification.validate_offline
        calls = 0
        def validate(*args):
            nonlocal calls
            calls += 1
            if calls == 2: raise ValueError('cpu forgery')
            return original(*args)
        monkeypatch.setattr(qualification, 'validate_offline', validate)
    monkeypatch.setattr(Path, 'unlink', unlink)
    monkeypatch.setattr(filesystem, '_fsync_directory', sync)
    with pytest.raises(ValueError) as caught: install(p)
    assert 'cpu forgery' in str(caught.value)
    assert 'cleanup failures' in str(caught.value) and 'transaction context' in str(caught.value)
    assert p['current'].read_bytes() == p['candidate'].predecessor


@pytest.mark.parametrize('argument', ['root', 'candidate', 'attempt'])
def test_traversal_spelling_is_rejected(transaction_layout, argument):
    from tools import vulkan_bootstrap_replace as replace
    p = transaction_layout
    root, bundle, attempts = p['inputs']
    if argument == 'root': root = root / 'docs/..'
    if argument == 'candidate': bundle = bundle.parent / '..' / '.superpowers' / bundle.name
    if argument == 'attempt': attempts = {**attempts, 'async': attempts['async'] / '..' / attempts['async'].name}
    with pytest.raises((ValueError, OSError)):
        replace.install_candidate(root, bundle, expected_current_sha256=sha(p['candidate'].predecessor), predecessor_attempts=attempts)
    assert docs_bytes(p['root']) == p['before']


@pytest.mark.parametrize('fail', [False, True])
def test_strict_phase_records_cost_and_never_masks_primary(monkeypatch, caplog, fail):
    from tools import vulkan_bootstrap_replace as replace, vulkan_model_qualification as qualification
    def validate(*args):
        if fail: raise ValueError('primary strict failure')
        return {'level': 'offline'}
    monkeypatch.setattr(qualification, 'validate_offline', validate)
    ticks = iter([0, 240])
    monkeypatch.setattr(replace.time, 'monotonic', lambda: next(ticks))
    phases = {}
    with caplog.at_level('INFO'):
        with pytest.raises(ValueError, match='primary strict failure' if fail else '240 seconds'):
            replace._strict(Path('/not-used'), None, phases, 'test')
    assert phases['test']['seconds'] == 240
    assert 'publication phase=test calls=1 seconds=240' in caplog.text


@pytest.mark.parametrize('which', ['install', 'rollback'])
def test_staged_temporary_mutation_is_rejected_before_pointer_rename(transaction_layout, monkeypatch, which):
    from tools import vulkan_bootstrap_replace as replace
    p = transaction_layout
    original = replace._temporary
    renamed = []
    original_rename = os.replace
    @contextmanager
    def temporary(parent, data, transaction, **kwargs):
        with original(parent, data, transaction, **kwargs) as path:
            if (which == 'rollback') == (data == p['candidate'].predecessor):
                path.write_bytes(b'substituted staged bytes')
            yield path
    def rename(src, dst):
        if dst == p['current']: renamed.append(dst)
        return original_rename(src, dst)
    monkeypatch.setattr(replace, '_temporary', temporary)
    monkeypatch.setattr(os, 'replace', rename)
    with pytest.raises(ValueError): install(p)
    assert renamed == []
    assert p['current'].read_bytes() == p['candidate'].predecessor


@pytest.mark.parametrize('raw', [b'{"schema_version":1,"schema_version":1}',
    b'{"schema_version":NaN}', b'[]', b'\xff', b'{}'])
def test_candidate_bundle_decoder_rejects_ambiguous_json(raw):
    from tools import vulkan_bootstrap_replace as replace
    with pytest.raises(ValueError): replace._decode(raw)


@pytest.mark.parametrize('field', ['schema_version', 'pointer', 'predecessor_hex', 'envelope'])
def test_candidate_bundle_decoder_requires_every_field(field):
    from tools import vulkan_bootstrap_replace as replace
    bundle = {'schema_version': 1, 'pointer': {}, 'predecessor_hex': '7b7d', 'envelope': {}}
    del bundle[field]
    with pytest.raises(ValueError): replace._decode(integrity.encode_document(bundle))


@pytest.mark.parametrize('target', ['lock', 'temporary'])
def test_successful_activation_cleanup_error_is_not_reported_as_success(transaction_layout, monkeypatch, target):
    p = transaction_layout
    original = Path.unlink
    def unlink(path, *args, **kwargs):
        match = (path.name == '.vulkan_bootstrap_replace.lock' if target == 'lock'
                 else path.name.startswith('.vulkan-bootstrap-'))
        if match: raise OSError('owned cleanup failure')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'unlink', unlink)
    with pytest.raises(ValueError, match='cleanup failures') as caught: install(p)
    assert p['current'].read_bytes() == integrity.encode_document(p['candidate'].pointer)
    assert p['archive'].read_bytes() == p['candidate'].predecessor
    assert p['model'].read_bytes() == integrity.encode_document(p['candidate'].envelope)
    assert 'previous raw pointer restored' not in str(caught.value)


def test_reused_immutable_file_is_fsynced_not_only_its_directory(tmp_path, monkeypatch):
    from tools import vulkan_bootstrap_replace as replace
    path = tmp_path / 'immutable.json'
    path.write_bytes(b'same bytes')
    original = os.fsync
    synced = []
    def fsync(fd):
        synced.append(Path(os.readlink('/proc/self/fd/' + str(fd))))
        return original(fd)
    monkeypatch.setattr(os, 'fsync', fsync)
    replace._immutable(path, b'same bytes')
    assert path in synced, 'a previously interrupted object may not yet have durable file data'
    assert path.read_bytes() == b'same bytes'


def test_reused_immutable_cleanup_keeps_primary_fsync_error(tmp_path, monkeypatch):
    from tools import vulkan_bootstrap_replace as replace
    path = tmp_path / 'immutable.json'
    path.write_bytes(b'same bytes')
    original = os.close
    def fsync(fd): raise ValueError('primary file fsync error')
    def close(fd):
        original(fd)
        raise OSError('file close error')
    monkeypatch.setattr(os, 'fsync', fsync)
    monkeypatch.setattr(os, 'close', close)
    with pytest.raises(ValueError, match='primary file fsync error.*cleanup failures.*file close error'):
        replace._immutable(path, b'same bytes')
    assert path.read_bytes() == b'same bytes'


def test_import_boundary():
    code = '''
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('torch', 'pytorch_vulkan'):
            raise AssertionError('forbidden import: ' + fullname)
sys.meta_path.insert(0, Block())
import tools.vulkan_epoch_replace
import tools.vulkan_bootstrap_replace
'''
    subprocess.run([sys.executable, '-c', code], check=True)


@pytest.mark.parametrize('bootstrap', [False, True])
def test_lock_and_temporary_names(tmp_path, bootstrap):
    lock = '.vulkan_bootstrap_replace.lock' if bootstrap else '.vulkan_epoch_replace.lock'
    prefix = '.vulkan-bootstrap-' if bootstrap else '.vulkan-epoch-'
    kwargs = {'name': lock} if bootstrap else {}
    temp_kwargs = {'prefix': prefix} if bootstrap else {}
    with filesystem._lock(tmp_path, {}, **kwargs):
        assert (tmp_path / lock).is_file()
        with filesystem._temporary(tmp_path, b'payload', {}, **temp_kwargs) as temp:
            assert temp.name.startswith(prefix)
            assert temp.read_bytes() == b'payload'
        assert not temp.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('value', ['', '..', '.', '../escape', '/absolute', 'a/b', 'x\\y', 'bad\x00'])
@pytest.mark.parametrize('helper', ['lock', 'temporary'])
def test_helper_names_reject_unsafe_paths(tmp_path, value, helper):
    with pytest.raises(ValueError, match='name|prefix'):
        if helper == 'lock':
            with filesystem._lock(tmp_path, {}, name=value):
                pytest.fail('unsafe lock accepted')
        else:
            with filesystem._temporary(tmp_path, b'', {}, prefix=value):
                pytest.fail('unsafe prefix accepted')
    assert list(tmp_path.iterdir()) == []
