"""CPU-only tooling fixtures; none are Vulkan execution evidence."""
import copy
import hashlib
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('pointer_present', [False, True])
def test_fix1_legacy_owned_rollback_restores_schema1_or_pointerless_root(tmp_path, monkeypatch, pointer_present):
    validator = module('validate_vulkan_bootstrap_provenance')
    (tmp_path / 'docs').mkdir()
    name = validator.SIDECAR if pointer_present else 'first.json'
    old = b'{"schema_version":1}\n' if pointer_present else b'old'
    new = b'{"schema_version":1,"candidate":true}\n' if pointer_present else b'new'
    (tmp_path / name).write_bytes(old)
    replace = validator.os.replace
    def fail(source, destination):
        if Path(destination).name == 'second.json': raise OSError('forward failure')
        return replace(source, destination)
    monkeypatch.setattr(validator.os, 'replace', fail)
    with pytest.raises(OSError, match='forward failure'):
        validator.publish_bytes(tmp_path, {name: new, 'second.json': b'new'}, lambda: None)
    assert (tmp_path / name).read_bytes() == old
    assert not list(tmp_path.glob('.composed-publication-*'))


@pytest.mark.parametrize('replacement', [b'{"schema_version":2}\n', b'{"schema_version":1,"other":true}\n'])
def test_fix1_archive_rechecks_authority_after_runtime_validation(tmp_path, monkeypatch, replacement):
    validator = module('validate_vulkan_bootstrap_provenance')
    root = tmp_path / 'checkout'
    root.mkdir()
    document = cpu_provenance_fixture(root, validator)
    extension = document['extension']
    runtime = lambda mode: {'execution_mode': mode, 'extension_sha256': extension['sha256'],
                            'extension_path': extension['path']}
    for name in validator.OUTPUT_PATHS:
        if name in validator.OUTPUT_PATHS[:2]:
            mode = 'async' if name == validator.OUTPUT_PATHS[0] else 'sync'
            payload = {key: {'mse_autograd_evidence': {'runtime_identity': runtime(mode)}} for key in validator.mse_ids()}
        elif name == validator.OUTPUT_PATHS[2]:
            payload = {'records': {key: {'runtime_identity': runtime(mode)}
                for mode in ('async', 'sync') for key in validator.model_ids(mode)}}
        else: payload = {'cpu_fixture': name}
        (root / name).write_bytes((json.dumps(payload, sort_keys=True) + '\n').encode())
    document['outputs'] = {name: validator.digest((root / name).read_bytes()) for name in validator.OUTPUT_PATHS}
    pointer = root / validator.SIDECAR
    pointer.write_bytes((json.dumps(document, sort_keys=True) + '\n').encode())
    destination = root / '.superpowers/new-archive'
    original = validator.check_runtime
    calls = 0
    total = 2 * len(validator.mse_ids()) + len(validator.model_ids('async')) + len(validator.model_ids('sync'))
    def runtime_leaf(*args):
        nonlocal calls
        original(*args)
        calls += 1
        if calls == total: pointer.write_bytes(replacement)
    original_guard = validator._guard_legacy_write
    def guard(actual_root):
        assert Path(actual_root) == root, 'fixture escaped to default canonical root'
        return original_guard(actual_root)
    monkeypatch.setattr(validator, '_guard_legacy_write', guard)
    monkeypatch.setattr(validator, 'check_runtime', runtime_leaf)
    monkeypatch.setattr(validator.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0))
    with pytest.raises(ValueError, match='schema-2|sidecar.*changed'):
        validator.archive_baseline(destination, root=root)
    assert calls == total
    assert pointer.read_bytes() == replacement
    assert not destination.exists() and not destination.parent.exists()


@pytest.mark.parametrize('substitution', ['schema2', 'nonpointer-existing', 'nonpointer-new'])
def test_fix1_legacy_rollback_refuses_other_writer_bytes(tmp_path, monkeypatch, substitution):
    validator = module('validate_vulkan_bootstrap_provenance')
    (tmp_path / 'docs').mkdir()
    pointer = tmp_path / validator.SIDECAR
    old = b'{"schema_version": 1}\n'
    pointer.write_bytes(old)
    first_name = validator.SIDECAR if substitution == 'schema2' else 'first.json'
    first = tmp_path / first_name
    if substitution == 'nonpointer-existing': first.write_bytes(b'original first')
    new = b'{"schema_version": 2,"authority":"other"}\n' if substitution == 'schema2' else b'other writer'
    installed = b'{"schema_version": 1,"legacy":true}\n' if substitution == 'schema2' else b'installed first'
    replace = validator.os.replace
    def interleave(source, destination):
        if Path(destination) == tmp_path / 'second.json':
            raise OSError('primary second replacement failure')
        result = replace(source, destination)
        if Path(destination) == first and Path(source).name == 'new-0':
            first.write_bytes(new)
        return result
    monkeypatch.setattr(validator.os, 'replace', interleave)
    with pytest.raises(RuntimeError, match='recovery retained') as caught:
        validator.publish_bytes(tmp_path, {first_name: installed, 'second.json': b'second'}, lambda: None)
    assert first.read_bytes() == new
    text = str(caught.value)
    assert ('schema-2' if substitution == 'schema2' else 'primary second replacement failure') in text
    assert 'rollback' in text
    recovery, = tmp_path.glob('.composed-publication-*')
    manifest = json.loads((recovery / 'recovery.json').read_bytes())
    backup = manifest['originals'][first_name]
    if substitution == 'nonpointer-new': assert backup is None
    else: assert (recovery / backup).read_bytes() == (old if substitution == 'schema2' else b'original first')


def test_fix1_legacy_rollback_and_cleanup_diagnostics_keep_primary(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    (tmp_path / 'first.json').write_bytes(b'old')
    replace = validator.os.replace
    def fail_second(source, destination):
        if Path(destination).name == 'second.json': raise OSError('primary forward failure')
        return replace(source, destination)
    def cleanup(path): raise OSError('cleanup failure')
    monkeypatch.setattr(validator.os, 'replace', fail_second)
    monkeypatch.setattr(validator.shutil, 'rmtree', cleanup)
    with pytest.raises(RuntimeError) as caught:
        validator.publish_bytes(tmp_path, {'first.json': b'new', 'second.json': b'new'}, lambda: None)
    assert (tmp_path / 'first.json').read_bytes() == b'old'
    assert 'primary forward failure' in str(caught.value) and 'cleanup failure' in str(caught.value)
    assert 'recovery retained' in str(caught.value)
    assert len(list(tmp_path.glob('.composed-publication-*'))) == 1


@pytest.mark.parametrize('entry', ['publish_bytes', 'publish_attempts', 'archive_baseline'])
def test_schema2_rejects_every_legacy_write_entry_before_imports(tmp_path, monkeypatch, entry):
    import builtins
    validator = module('validate_vulkan_bootstrap_provenance')
    docs = tmp_path / 'docs'
    docs.mkdir()
    pointer = docs / 'vulkan_bootstrap_provenance.json'
    raw = b'{"schema_version": 2}\n'
    pointer.write_bytes(raw)
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name.split('.')[0] in ('torch', 'pytorch_vulkan', 'mse_capability_evidence', 'composed_matmul_evidence'):
            pytest.fail('legacy guard ran after semantic import')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    def forbidden(): pytest.fail('legacy validation callback ran')
    with pytest.raises(ValueError, match='schema.?2'):
        if entry == 'publish_bytes': validator.publish_bytes(tmp_path, {validator.SIDECAR: b'overwrite'}, forbidden)
        elif entry == 'publish_attempts': validator.publish_attempts(None, None, None, root=tmp_path)
        else: validator.archive_baseline(tmp_path / '.superpowers/archive', root=tmp_path)
    assert {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == {
        'docs/vulkan_bootstrap_provenance.json': raw}


@pytest.mark.parametrize('flag', ['--publish', '--archive-baseline', '--artifact-transition', '--baseline-migration'])
def test_schema2_legacy_cli_guard_precedes_transitions(tmp_path, monkeypatch, capsys, flag):
    validator = module('validate_vulkan_bootstrap_provenance')
    (tmp_path / 'docs').mkdir()
    pointer = tmp_path / validator.SIDECAR
    pointer.write_bytes(b'{"schema_version": 2}\n')
    monkeypatch.setattr(validator, 'ROOT', tmp_path)
    def forbidden(*args, **kwargs): pytest.fail('legacy CLI reached publication/archive leaf')
    monkeypatch.setattr(validator, 'archive_baseline', forbidden)
    monkeypatch.setattr(validator, 'publish_attempts', forbidden)
    argv = ['validator', flag]
    if flag != '--publish': argv.append(str(tmp_path / '.superpowers/not-present'))
    monkeypatch.setattr(sys, 'argv', argv)
    assert validator.main() == 1
    assert 'schema-2' in capsys.readouterr().err
    assert pointer.read_bytes() == b'{"schema_version": 2}\n'
    assert list(tmp_path.rglob('*')) == [tmp_path / 'docs', pointer]


@pytest.mark.parametrize('pointer_present', [False, True])
def test_legacy_write_guard_preserves_schema1_and_pointerless_temp_roots(tmp_path, pointer_present):
    validator = module('validate_vulkan_bootstrap_provenance')
    if pointer_present:
        (tmp_path / 'docs').mkdir()
        (tmp_path / validator.SIDECAR).write_bytes(b'{"schema_version": 1}\n')
    target = tmp_path / 'fixture.json'
    validator.publish_bytes(tmp_path, {'fixture.json': b'CPU fixture'}, lambda: None)
    assert target.read_bytes() == b'CPU fixture'
    if pointer_present: assert (tmp_path / validator.SIDECAR).read_bytes() == b'{"schema_version": 1}\n'


def test_schema2_legacy_write_guard_rechecks_after_validation_before_staging(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    (tmp_path / 'docs').mkdir()
    pointer = tmp_path / validator.SIDECAR
    pointer.write_bytes(b'{"schema_version": 1}\n')
    new = b'{"schema_version": 2}\n'
    def concurrent_activation(): pointer.write_bytes(new)
    with pytest.raises(ValueError, match='schema-2'):
        validator.publish_bytes(tmp_path, {validator.SIDECAR: b'legacy overwrite'}, concurrent_activation)
    assert pointer.read_bytes() == new
    assert list(tmp_path.iterdir()) == [tmp_path / 'docs']


def module(name):
    assert (ROOT / 'tools' / (name + '.py')).exists(), 'approved tool not implemented'
    return importlib.import_module('tools.' + name)


@pytest.mark.parametrize('exit_code', [0, 7])
def test_driver_bootstraps_before_pytest_import_and_forwards_exact_args(tmp_path, exit_code):
    driver = ROOT / 'tools/vulkan_wrapper_pytest.py'
    assert driver.exists(), 'wrapper-first driver missing'
    (tmp_path / 'pytorch_vulkan.py').write_text("import os\nos.environ['CPU_FIXTURE_BOOTSTRAPPED'] = 'yes'\n")
    (tmp_path / 'pytest.py').write_text(
        "import os, json\nassert os.environ.get('CPU_FIXTURE_BOOTSTRAPPED') == 'yes'\n"
        "def main(args):\n print(json.dumps(args))\n return " + str(exit_code) + '\n')
    args = ['-q', '-rs', 'tests/python', '-k', 'a or b', '--maxfail=1']
    result = subprocess.run([sys.executable, str(driver), *args], cwd=tmp_path,
                            env=os.environ | {'PYTHONPATH': str(tmp_path)},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == exit_code, result.stderr
    assert json.loads(result.stdout) == args


def test_recorder_imports_wrapper_before_loading_capture_helpers(monkeypatch, tmp_path):
    recorder = module('capture_vulkan_composed_evidence')
    order = []
    wrapper = SimpleNamespace(_C=SimpleNamespace(execution_mode=lambda: 'async'))
    original = recorder.importlib.import_module

    def load(name):
        order.append(name)
        if name == 'pytorch_vulkan':
            return wrapper
        if name == 'mse_capability_evidence':
            assert order[0] == 'pytorch_vulkan'
            return SimpleNamespace(capture_all_mse_cases=lambda **kw: {'CPU-only': kw})
        if name == 'composed_matmul_evidence':
            assert order[0] == 'pytorch_vulkan'
            return SimpleNamespace(capture_composed_evidence=lambda **kw: {'CPU-only': kw})
        return original(name)

    monkeypatch.setattr(recorder.importlib, 'import_module', load)
    mse, models = recorder.capture('async', 'vk:0')
    assert order[:3] == ['pytorch_vulkan', 'mse_capability_evidence', 'composed_matmul_evidence']
    assert mse == models == {'CPU-only': {'device': 'vk:0'}}
    with pytest.raises(ValueError, match='mode'):
        recorder.capture('sync', 'vk:0')
    with pytest.raises(ValueError, match='device'):
        recorder.capture('async', 'vk:1')


def test_recorder_refuses_existing_or_nonexcluded_output(tmp_path):
    recorder = module('capture_vulkan_composed_evidence')
    # tmp_path may itself be in the approved excluded execution workspace.
    # An existing ordinary repository directory is unambiguously nonexcluded.
    with pytest.raises(ValueError, match='excluded'):
        recorder.new_attempt(ROOT / 'tests', ROOT)
    with pytest.raises(ValueError, match='already exists'):
        recorder.new_attempt(ROOT / '.superpowers', ROOT)


def cpu_provenance_fixture(tmp_path, validator):
    # Synthetic minimal document used only to test strict provenance mechanics.
    # Never written at the published repository paths or labelled GPU proof.
    for name in validator.IDENTITY_PATHS:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b'CPU-only source fixture')
    extension = tmp_path / 'build/CPU-only-extension.so'
    extension.parent.mkdir(exist_ok=True)
    extension.write_bytes(b'CPU-only extension fixture')
    docs = {name: b'CPU-only output fixture' for name in validator.OUTPUT_PATHS}
    for name, data in docs.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    document = {
        'schema_version': 1, 'entry_point': 'wrapper-first',
        'source_identity': validator.identity(tmp_path),
        'extension': {'path': str(extension), 'sha256': validator.digest(extension.read_bytes())},
        'outputs': {name: validator.digest(data) for name, data in docs.items()},
        'captures': {mode: {
            'command': ['/CPU-only/python', str(tmp_path / 'tools/capture_vulkan_composed_evidence.py'),
                        '--mode', mode, '--device', 'vk:0', '--output', '/CPU-only/' + mode],
            'mse_record_ids': validator.mse_ids(), 'model_record_ids': validator.model_ids(mode),
        } for mode in ('async', 'sync')},
    }
    return document


def test_baseline_archive_copies_exact_current_publication_and_records_payload_hashes(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    root = tmp_path / 'checkout'
    root.mkdir()
    document = cpu_provenance_fixture(root, validator)
    extension = document['extension']
    runtime = lambda mode: {'execution_mode': mode, 'extension_sha256': extension['sha256'],
                            'extension_path': extension['path']}
    outputs = {}
    for name in validator.OUTPUT_PATHS:
        if name == validator.OUTPUT_PATHS[0]:
            payload = {key: {'mse_autograd_evidence': {'runtime_identity': runtime('async')}}
                       for key in validator.mse_ids()}
        elif name == validator.OUTPUT_PATHS[1]:
            payload = {key: {'mse_autograd_evidence': {'runtime_identity': runtime('sync')}}
                       for key in validator.mse_ids()}
        elif name == validator.OUTPUT_PATHS[2]:
            payload = {'records': {key: {'runtime_identity': runtime(mode)}
                                   for mode in ('async', 'sync')
                                   for key in validator.model_ids(mode)}}
        else:
            payload = {'cpu_fixture': name}
        data = (json.dumps(payload, sort_keys=True) + '\n').encode()
        (root / name).write_bytes(data)
        outputs[name] = validator.digest(data)
    document['outputs'] = outputs
    sidecar = root / validator.SIDECAR
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar_bytes = (json.dumps(document, sort_keys=True) + '\n').encode()
    sidecar.write_bytes(sidecar_bytes)
    archive = root / '.superpowers/task-7-bootstrap-baseline-epoch-v1/predecessor'
    monkeypatch.setattr(validator.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0))
    manifest = validator.archive_baseline(archive, root)
    assert (archive / Path(validator.SIDECAR).name).read_bytes() == sidecar_bytes
    for name in validator.OUTPUT_PATHS:
        assert (archive / Path(name).name).read_bytes() == (root / name).read_bytes()
        payload = json.loads((root / name).read_bytes())
        records = payload.get('records', payload)
        expected = {str(key): validator.digest(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                                           allow_nan=False).encode())
                    for key, record in records.items()}
        assert manifest['files'][Path(name).name]['record_payload_sha256'] == expected


def test_baseline_migration_document_rejects_unknown_fields_and_wrong_policy():
    validator = module('validate_vulkan_bootstrap_provenance')
    migration = {
        'schema_version': 1, 'kind': 'fresh-baseline-epoch',
        'measurement_policy': 'not-preserved-new-epoch',
        'predecessor': {'sidecar_sha256': 'a' * 64, 'manifest_sha256': 'b' * 64,
                        'extension_sha256': 'c' * 64,
                        'source_identity': {path: '6' * 64 for path in validator.IDENTITY_PATHS},
                        'outputs': {path: '7' * 64 for path in validator.OUTPUT_PATHS}},
        'new_extension': {'path': '/CPU-only/new.so', 'sha256': 'd' * 64},
        'source_delta': {path: {'before': 'e' * 64, 'after': 'f' * 64}
                         for path in validator.BASELINE_SOURCE_PATHS},
        'control_delta': {path: {'before': '1' * 64, 'after': '2' * 64}
                          for path in validator.BASELINE_CONTROL_PATHS},
        'receipt_sha256': {'async': '3' * 64, 'sync': '4' * 64},
        'capture_source_identity': {path: '5' * 64 for path in validator.IDENTITY_PATHS},
    }
    validator.validate_baseline_migration_document(migration)
    unknown = copy.deepcopy(migration)
    unknown['counter_allowlist'] = ['anything']
    with pytest.raises(ValueError, match='wrong fields'):
        validator.validate_baseline_migration_document(unknown)
    wrong_policy = copy.deepcopy(migration)
    wrong_policy['measurement_policy'] = 'preserve'
    with pytest.raises(ValueError, match='kind/policy'):
        validator.validate_baseline_migration_document(wrong_policy)
    wrong_delta = copy.deepcopy(migration)
    wrong_delta['source_delta'].pop(next(iter(wrong_delta['source_delta'])))
    with pytest.raises(ValueError, match='source delta: wrong fields'):
        validator.validate_baseline_migration_document(wrong_delta)


def test_baseline_archive_refuses_existing_or_outside_destinations(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    root = tmp_path / 'checkout'
    root.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    with pytest.raises(ValueError, match='absolute path under .superpowers'):
        validator.archive_baseline(outside / 'archive', root)
    existing = root / '.superpowers/existing'
    existing.mkdir(parents=True)
    with pytest.raises(ValueError, match='absolute path under .superpowers'):
        validator.archive_baseline(existing, root)


def test_provenance_missing_is_failure_and_validator_never_imports_wrapper(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    original = __import__('builtins').__import__
    def blocked(name, *args, **kwargs):
        assert not name.startswith(('torch', 'pytorch_vulkan', 'composed_matmul_evidence'))
        return original(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', blocked)
    with pytest.raises(ValueError, match='missing'):
        validator.validate_file(tmp_path / 'missing.json', tmp_path)


@pytest.fixture
def legacy_dispatch(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    document = cpu_provenance_fixture(tmp_path, validator)
    extension = document['extension']
    runtime = lambda mode: {'execution_mode': mode, 'extension_sha256': extension['sha256'],
                            'extension_path': extension['path']}
    for mode, rel in zip(('async', 'sync'), validator.OUTPUT_PATHS[:2]):
        payload = {key: {'mse_autograd_evidence': {'runtime_identity': runtime(mode)}} for key in validator.mse_ids()}
        (tmp_path / rel).write_text(json.dumps(payload))
    payload = {'records': {key: {'runtime_identity': runtime(mode)} for mode in ('async', 'sync')
                          for key in validator.model_ids(mode)}}
    (tmp_path / validator.OUTPUT_PATHS[2]).write_text(json.dumps(payload))
    document['outputs'] = {rel: validator.digest((tmp_path / rel).read_bytes()) for rel in validator.OUTPUT_PATHS}
    path = tmp_path / validator.SIDECAR
    path.write_text(json.dumps(document))
    return validator, tmp_path, path, document


def test_task4_schema1_dispatch_compatibility(legacy_dispatch):
    validator, root, path, document = legacy_dispatch
    assert validator.validate_file(path, root) == document
    assert validator.validate_file(path, root, require_schema=1) == document
    with pytest.raises(ValueError, match='schema'):
        validator.validate_file(path, root, require_schema=2)
    with pytest.raises(ValueError, match='schema'):
        validator.validate_file(path, root, level='offline')
    # Legacy duplicate-key behavior remains last-wins, including nested keys.
    raw = path.read_text().replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1', 1)
    path.write_text(raw)
    assert validator.load(path) == document
    assert validator.validate_file(path, root) == document
    (root / validator.OUTPUT_PATHS[0]).write_text('{}')
    with pytest.raises(ValueError, match='outputs'):
        validator.validate_file(path, root)


def test_task4_fix1_schema1_relative_path_and_output_overlay_preserved(legacy_dispatch, monkeypatch):
    validator, root, path, document = legacy_dispatch
    overlay = root / 'overlay'
    for rel in validator.OUTPUT_PATHS:
        target = overlay / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / rel).read_bytes())
        (root / rel).write_bytes(b'wrong canonical output')
    cwd = root / 'caller'
    cwd.mkdir()
    (cwd / 'pointer.json').write_bytes(path.read_bytes())
    monkeypatch.chdir(cwd)
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert validator.validate_file('pointer.json', root, output_root=overlay) == document
    with pytest.raises(ValueError, match='outputs'):
        validator.validate_file('pointer.json', root)
    assert {p: p.read_bytes() for p in root.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('raw', [
    '{"schema_version":2,"schema_version":1}',
    '{"schema_version":1,"schema_version":2}',
    '{"schema_version":2,"x":{"a":1,"a":2}}',
    '{"schema_version":2,"x":NaN}',
    '{"schema_version":true}', '{"schema_version":3}',
])
def test_task4_dispatch_rejects_ambiguous_or_unknown_schema(tmp_path, raw):
    validator = module('validate_vulkan_bootstrap_provenance')
    path = tmp_path / 'pointer.json'
    path.write_text(raw)
    with pytest.raises(ValueError, match='duplicate|schema|nonfinite'):
        validator.validate_file(path, tmp_path)


def test_task4_dispatch_ignores_nested_and_quoted_versions(legacy_dispatch):
    validator, root, path, document = legacy_dispatch
    # Unknown fields still rejected by legacy semantics, not misrouted to v2.
    document['nested'] = {'schema_version': 2}
    document['text'] = '\\"schema_version\\":2'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='provenance: wrong fields'):
        validator.validate_file(path, root)


def test_task4_cli_schema_requirement_and_offline_dispatch(legacy_dispatch, monkeypatch, capsys):
    validator, root, path, document = legacy_dispatch
    monkeypatch.setattr(validator, 'ROOT', root)
    monkeypatch.setattr(sys, 'argv', ['validator', '--provenance', str(path), '--require-schema', '2', '--offline'])
    assert validator.main() == 1
    assert 'schema' in capsys.readouterr().err


@pytest.mark.parametrize('warm', [False, True])
@pytest.mark.parametrize('action', ['help', 'schema1', 'missing'])
def test_task4_pure_cli_import_boundary(legacy_dispatch, warm, action):
    validator, root, path, document = legacy_dispatch
    program = '''import builtins, importlib, importlib.abc, sys, types
from pathlib import Path
forbidden=('torch','pytorch_vulkan','composed_matmul_evidence','tools.vulkan_model_qualification')
if sys.argv[2]=='warm':
    for name in forbidden: sys.modules[name]=types.ModuleType(name)
def check(name):
    assert not any(name==p or name.startswith(p+'.') for p in forbidden), name
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args): check(fullname)
sys.meta_path.insert(0,Block())
old=builtins.__import__
def guarded(name,*a,**kw):
    check(name)
    return old(name,*a,**kw)
builtins.__import__=guarded
old_dynamic=importlib.import_module
def dynamic(name,*a):
    check(name)
    return old_dynamic(name,*a)
importlib.import_module=dynamic
from tools import validate_vulkan_bootstrap_provenance as v
root=Path(sys.argv[1]); action=sys.argv[3]; v.ROOT=root
sys.argv=['validator','--help'] if action=='help' else ['validator','--provenance',str(root/('missing.json' if action=='missing' else v.SIDECAR))]
raise SystemExit(v.main())
'''
    result = subprocess.run([sys.executable, '-c', program, str(root), 'warm' if warm else 'cold', action],
        env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    assert result.returncode == (1 if action == 'missing' else 0), result.stdout + result.stderr
    if action == 'missing': assert 'missing/invalid provenance input' in result.stderr


def test_provenance_rejects_both_transition_contracts(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    document = cpu_provenance_fixture(tmp_path, validator)
    document['artifact_transition'] = {}
    document['baseline_migration'] = {}
    with pytest.raises(ValueError, match='mutually exclusive'):
        validator.validate_document(document, tmp_path)


@pytest.mark.parametrize('mutation', ['entrypoint', 'source', 'output', 'ids', 'mode', 'command', 'extension', 'extra'])
def test_provenance_rejects_wrong_stale_or_tampered_cpu_fixture(tmp_path, mutation):
    validator = module('validate_vulkan_bootstrap_provenance')
    document = cpu_provenance_fixture(tmp_path, validator)
    validator.validate_document(document, tmp_path)
    if mutation == 'entrypoint': document['entry_point'] = 'cpu-first'
    if mutation == 'source': document['source_identity'][validator.IDENTITY_PATHS[0]] = '0' * 64
    if mutation == 'output': document['outputs'][validator.OUTPUT_PATHS[0]] = '0' * 64
    if mutation == 'ids': document['captures']['async']['mse_record_ids'].pop()
    if mutation == 'mode': document['captures']['other'] = document['captures'].pop('sync')
    if mutation == 'command': document['captures']['async']['command'][1] = 'pytest'
    if mutation == 'extension': document['extension']['sha256'] = '0' * 64
    if mutation == 'extra': document['fake_proof'] = True
    with pytest.raises(ValueError):
        validator.validate_document(document, tmp_path)


def test_publication_validation_failure_preserves_all_original_bytes(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    files = {'a.json': b'original-a', 'b.json': b'original-b'}
    for name, data in files.items(): (tmp_path / name).write_bytes(data)
    def reject(): raise ValueError('injected validation failure')
    with pytest.raises(ValueError, match='validation'):
        validator.publish_bytes(tmp_path, {name: b'candidate' for name in files}, reject)
    assert {name: (tmp_path / name).read_bytes() for name in files} == files


def test_publication_write_failure_rolls_back_multiple_documents(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    files = {'a.json': b'original-a', 'b.json': b'original-b'}
    for name, data in files.items(): (tmp_path / name).write_bytes(data)
    replace = validator.os.replace
    calls = []
    def fail_second(source, destination):
        calls.append(destination)
        if len(calls) == 2: raise OSError('injected write failure')
        return replace(source, destination)
    monkeypatch.setattr(validator.os, 'replace', fail_second)
    with pytest.raises(OSError, match='write failure'):
        validator.publish_bytes(tmp_path, {name: b'candidate' for name in files}, lambda: None)
    assert {name: (tmp_path / name).read_bytes() for name in files} == files


def test_runner_and_ctest_explicit_driver_and_independent_provenance_gate(monkeypatch, tmp_path):
    from tools import run_vulkan_qualification as runner
    calls = []
    monkeypatch.setattr(runner, 'device_available', lambda *a: {'status': 'available', 'reason': 'CPU fixture'})
    def command(argv, *a, **kw):
        calls.append(argv)
        return {'exit_code': 1 if 'tools/validate_vulkan_bootstrap_provenance.py' in argv else 0,
                'stdout': '', 'stderr': '', 'timeout_seconds': kw.get('timeout_seconds', 300)}
    monkeypatch.setattr(runner, 'run_command', command)
    report = runner.run_qualification(tmp_path / 'report.json', run_build=False, additional_device='vk:1')
    assert report['entry_point'] == 'wrapper-first'
    gate = next(g for g in report['gates'] if g['name'] == 'bootstrap_provenance')
    assert gate['status'] == 'fail'
    assert all('-m' not in c or 'pytest' not in c for c in calls)
    python_tests = [c for c in calls if any('test_vulkan_' in arg and '.py' in arg for arg in c)]
    assert python_tests and all(c[1] == 'tools/vulkan_wrapper_pytest.py' for c in python_tests)
    cmake = (ROOT / 'CMakeLists.txt').read_text()
    assert 'vulkan_bootstrap_provenance_validation' in cmake
    assert '-m pytest' not in cmake
    assert cmake.count('${CMAKE_CURRENT_SOURCE_DIR}/tools/vulkan_wrapper_pytest.py') == 3


def test_common_dependencies_bind_actual_driver_and_recorder():
    from composed_evidence_common import DEPENDENCIES
    assert {'tools/vulkan_wrapper_pytest.py', 'tools/capture_vulkan_composed_evidence.py'} <= set(DEPENDENCIES)


@pytest.mark.parametrize('tool', ['capture_vulkan_composed_evidence',
                                  'validate_vulkan_composed_matmul',
                                  'validate_vulkan_bootstrap_provenance'])
def test_public_tool_help_uses_semantic_names(tool):
    import re
    path = ROOT / 'tools' / (tool + '.py')
    assert path.exists(), 'semantic entrypoint missing'
    result = subprocess.run([sys.executable, str(path), '--help'], cwd=ROOT,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert not re.search(r'\bG[123]\b|capture_vulkan_g3', result.stdout)


def test_semantic_generation_path_and_durable_operational_docs():
    assert (ROOT / 'tests/python/test_vulkan_composed_generation.py').is_file()
    assert not (ROOT / 'tests/python/test_vulkan_g3_generation.py').exists()
    guide = (ROOT / 'docs/vulkan-bootstrap-evidence.md').read_text()
    marker = '## Historical schema-1 publication contracts (refused against schema 2)'
    assert guide.count(marker) == 1
    current, historical = guide.split(marker)
    # Current (schema-2) commands: model-only capture, prepare, install.
    captures = [shlex.split(line) for line in current.splitlines()
                if 'tools/capture_vulkan_model_evidence.py' in line and line.startswith('PYTORCH_VULKAN')]
    assert [c[0] for c in captures] == ['PYTORCH_VULKAN_ASYNC_EXECUTION=1',
                                        'PYTORCH_VULKAN_ASYNC_EXECUTION=0']
    for command, mode in zip(captures, ('async', 'sync')):
        # capture_attempt rejects a relative script path in argv, so the
        # documented command must spell the absolute script path.
        assert command[command.index('--mode') + 1] == mode
        assert command[2] == '$PWD/tools/capture_vulkan_model_evidence.py'
        assert command[command.index('--device') + 1] == 'vk:0'
        assert command[command.index('--epoch') + 1] == '$PWD/docs/vulkan_current_qualification.json'
        assert command.index('--epoch') < command.index('--mode') < command.index('--device') < command.index('--output')
    prepare, = [shlex.split(line) for line in current.splitlines()
                if 'tools/vulkan_bootstrap_replace.py prepare' in line]
    install, = [shlex.split(line) for line in current.splitlines()
                if 'tools/vulkan_bootstrap_replace.py install' in line]
    for command, flags in ((prepare, ('--async-attempt', '--sync-attempt', '--predecessor-async',
                                      '--predecessor-sync', '--origin-commit', '--out')),
                           (install, ('--candidate', '--expected-current-sha256',
                                      '--predecessor-async', '--predecessor-sync'))):
        assert all(flag in command for flag in flags)
        assert '--publish' not in command
    assert install[install.index('--expected-current-sha256') + 1] == '$PREDECESSOR_SHA256'
    # Strict schema-2 and live commands, each sequential and mode-matched.
    assert '.venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --require-schema 2\n' in current
    assert '.venv/bin/python tools/validate_vulkan_bootstrap_provenance.py --require-schema 2 --offline\n' in current
    for env, mode in (('1', 'async'), ('0', 'sync')):
        assert (f'PYTORCH_VULKAN_ASYNC_EXECUTION={env} .venv/bin/python '
                f'tools/validate_vulkan_composed_matmul.py --live --mode {mode}\n') in current
    # No legacy writer or capture entrypoint is presented as a current command.
    for token in ('--publish', '--archive-baseline', '--baseline-migration', '--artifact-transition',
                  'capture_vulkan_composed_evidence.py --mode'):
        assert not [line for line in current.splitlines()
                    if token in line and line.lstrip().startswith(('PYTHONPATH=', 'PYTORCH_VULKAN', '.venv'))], token
    # Exact three durable output classes, excluded bundle and recovery vocabulary.
    flat = ' '.join(current.split())
    for text in ('docs/vulkan_bootstrap_archive/<raw-sha256>.json',
                 'docs/vulkan_model_qualification/<content-id>.json',
                 'docs/vulkan_bootstrap_provenance.json', 'not a fourth', 'excluded preparation',
                 'not a crash-atomic', 'stale lock', 'UNRESOLVED', 'any.all_out',
                 'nested-process ownership hold', '_validate_conformance_skip'):
        assert text in flat, text
    # Every runner example names the receipt-owned build; writing it authorizes nothing.
    runner = [line for line in guide.splitlines() if 'tools/run_vulkan_qualification.py' in line
              and line.lstrip().startswith('.venv/')]
    assert runner and all('--build "$RECEIPT_BUILD"' in line for line in runner)
    # Legacy schema-1 examples keep their narrow contracts but are labeled historical/refused.
    commands = [shlex.split(line) for line in historical.splitlines()
                if line.startswith('PYTHONPATH=') and '--publish' in line]
    assert len(commands) == 2
    assert commands[0][0] == commands[1][0] == 'PYTHONPATH=.:build:tests/python'
    assert '--baseline-migration' not in commands[0]
    assert commands[1][-2] == '--baseline-migration'
    assert commands[0].index('--publish') < commands[0].index('--archive')
    assert historical.count('tools/capture_vulkan_composed_evidence.py --mode') == 2
    assert 'schema-2 bootstrap authority forbids legacy publication/archive/transitions' in ' '.join(historical.split())
    assert 'pending' not in guide.lower()
    lifecycle = (ROOT / 'docs/vulkan-evidence-lifecycle.md').read_text()
    for text in ('UNRESOLVED', 'docs/vulkan_bootstrap_archive/<raw-sha256>.json',
                 'docs/vulkan_model_qualification/<content-id>.json',
                 'not a crash-atomic multi-file', '`aten::any.all_out`'):
        assert text in ' '.join(lifecycle.split()), text
    assert 'has been stale since' not in lifecycle
    assert 'ownership hold' in ' '.join(lifecycle.split())
    import re
    for name in ('README.md', 'docs/vulkan_operator_capability_matrix.md',
                 'docs/vulkan-bootstrap-evidence.md'):
        assert not re.search(r'\bG[123]\b', (ROOT / name).read_text()), name


@pytest.mark.parametrize('root_present', [False, True])
@pytest.mark.parametrize('anchored', [True, False])
def test_benchmark_ignore_policy_is_independent_of_output_presence(tmp_path, monkeypatch,
                                                                 root_present, anchored):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True,
                   capture_output=True, text=True, timeout=10)
    policy = (ROOT / '.gitignore').read_text()
    assert '/vulkan_gemm_benchmark.json' in policy.splitlines()
    if not anchored:
        policy = policy.replace('/vulkan_gemm_benchmark.json', 'vulkan_gemm_benchmark.json')
    # Move the rule's line number without changing its meaning.
    (tmp_path / '.gitignore').write_text('# CPU-only policy fixture\n' + policy)
    docs = tmp_path / 'docs'
    docs.mkdir()
    for path in (ROOT / 'docs').glob('*.json'):
        (docs / path.name).write_bytes(b'CPU-only document fixture\n')
    measured = docs / 'vulkan_gemm_benchmark.json'
    measured.write_bytes(b'CPU-only measured benchmark fixture\n')
    generated = tmp_path / 'vulkan_gemm_benchmark.json'
    if root_present:
        generated.write_bytes(b'CPU-only generated benchmark fixture\n')
    before = {path: file_state(path) for path in (measured, generated) if path.exists()}
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    if anchored:
        test_only_root_generated_benchmark_is_ignored()
    else:
        result = subprocess.run(['git', 'check-ignore', '--no-index',
                                 'docs/vulkan_gemm_benchmark.json'], cwd=tmp_path,
                                capture_output=True, text=True, timeout=10)
        assert result.returncode == 0
        assert result.stdout.strip() == 'docs/vulkan_gemm_benchmark.json'
        with pytest.raises(AssertionError):
            test_only_root_generated_benchmark_is_ignored()
    assert generated.exists() == root_present
    assert {path: file_state(path) for path in before} == before


def test_only_root_generated_benchmark_is_ignored():
    # --no-index checks policy even before Git records the tracked deletion.
    result = subprocess.run(['git', 'check-ignore', '--no-index', '-v',
                             'vulkan_gemm_benchmark.json',
                             'docs/vulkan_gemm_benchmark.json'], cwd=ROOT,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    matches = result.stdout.splitlines()
    assert len(matches) == 1
    source, path = matches[0].split('\t')
    ignore_file, line, pattern = source.split(':', 2)
    assert ignore_file == '.gitignore' and line.isdigit()
    assert pattern == '/vulkan_gemm_benchmark.json'
    assert path == 'vulkan_gemm_benchmark.json'
    for name in ('vulkan_capabilities.json', 'vulkan_coverage.json',
                 'vulkan_workload_coverage.json', 'vulkan_composed_matmul_coverage.json',
                 'vulkan_mse_sync_coverage.json', 'vulkan_general_matmul_sync_coverage.json',
                 'vulkan-runtime-foundation-qualification.json'):
        assert (ROOT / 'docs' / name).is_file(), name


def test_preservation_rejects_numerical_changes_but_allows_only_new_source_provenance():
    validator = module('validate_vulkan_bootstrap_provenance')
    old = {'cpu': {'value': 1}, 'source_identity': {'old': 'hash'},
           'runtime_identity': {'checkout_head': 'old', 'extension_path': '/old', 'device': 'vk:0'}}
    fresh = copy.deepcopy(old)
    fresh['source_identity'] = {'new': 'hash'}
    fresh['runtime_identity']['checkout_head'] = 'new'
    fresh['runtime_identity']['extension_path'] = '/new'
    validator.preserve_measurements(old, fresh)
    fresh['cpu']['value'] = 2
    with pytest.raises(ValueError, match='measurement'):
        validator.preserve_measurements(old, fresh)


@pytest.fixture
def artifact_transition_fixture(tmp_path):
    """Synthetic CPU-only 198-record archive/receipts, never hardware evidence."""
    validator = module('validate_vulkan_bootstrap_provenance')
    root = tmp_path / 'root'
    root.mkdir()
    for name in validator.IDENTITY_PATHS:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'CPU-only control source')
    old_transfer, new_transfer = b'old CPU-only transfer', b'new CPU-only transfer'
    sources = {}
    for name, payload in [('src/vulkan_transfer.cpp', new_transfer), ('src/unchanged.cpp', b'unchanged')]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        sources[name] = validator.digest(payload)
    old_sources = dict(sources, **{'src/vulkan_transfer.cpp': validator.digest(old_transfer)})
    extension = root / 'build/CPU-only-extension.so'
    extension.parent.mkdir()
    extension.write_bytes(b'new CPU-only extension')
    old_sha = validator.digest(b'old CPU-only extension')
    new_extension = {'path': str(extension), 'sha256': validator.digest(extension.read_bytes())}
    archive = root / '.superpowers/archive'
    archive.mkdir(parents=True)

    def record(mode, fresh=False, mse=False):
        runtime = {'pytorch_version': '2.4.0+cpu', 'pytorch_git_revision': 'a' * 40,
                   'checkout_head': 'b' * 40, 'extension_sha256': new_extension['sha256'] if fresh else old_sha,
                   'extension_path': str(extension), 'device': 'vk:0', 'hardware': 'CPU-only GPU fixture',
                   'driver': 'CPU-only driver fixture', 'vulkan_api_version': '1.4.354',
                   'vulkan_instance_version': '1.4.363', 'execution_mode': mode}
        evidence = {'runtime_identity': runtime, 'source_identity': copy.deepcopy(sources if fresh else old_sources),
                    'cpu': [1.0], 'vulkan': [1.0], 'route': ['aten::mm'], 'counters': [1, 0, 0, 0]}
        return {'mse_autograd_evidence': evidence} if mse else evidence

    originals = {name: {'unaffected': {'cpu_only': True}} for name in validator.OUTPUT_PATHS}
    for mode, name in [('async', validator.OUTPUT_PATHS[0]), ('sync', validator.OUTPUT_PATHS[1])]:
        originals[name].update({key: record(mode, mse=True) for key in validator.mse_ids()})
    originals[validator.OUTPUT_PATHS[2]] = {'schema_version': 1, 'records': {
        key: record(mode) for mode in ('async', 'sync') for key in validator.model_ids(mode)}}
    manifest = {'files': {}}
    for name, data in originals.items():
        payload = (json.dumps(data, sort_keys=True) + '\n').encode()
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(payload)
        short = Path(name).name
        (archive / short).write_bytes(payload)
        records = data.get('records', data)
        manifest['files'][short] = {'sha256': validator.digest(payload), 'size': len(payload),
            'record_payload_sha256': {key: validator.digest(json.dumps(value, sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()) for key, value in records.items()}}
    (archive / 'manifest.json').write_text(json.dumps(manifest))
    receipts, fresh, attempts = {}, {}, {}
    for mode in ('async', 'sync'):
        attempt = root / '.superpowers' / mode
        attempt.mkdir()
        mse = {key: record(mode, fresh=True, mse=True) for key in validator.mse_ids()}
        models = {'schema_version': 1, 'records': {key: record(mode, fresh=True) for key in validator.model_ids(mode)}}
        for name, data in [('mse.json', mse), ('models.json', models)]:
            (attempt / name).write_text(json.dumps(data))
        receipt = {'schema_version': 1, 'entry_point': 'wrapper-first', 'mode': mode,
            'command': ['/CPU-only/python', str(root / 'tools/capture_vulkan_composed_evidence.py'),
                        '--mode', mode, '--device', 'vk:0', '--output', str(attempt)],
            'source_identity': validator.identity(root), 'extension': dict(new_extension),
            'outputs': {name: validator.digest((attempt / name).read_bytes()) for name in ('mse.json', 'models.json')},
            'mse_record_ids': validator.mse_ids(), 'model_record_ids': validator.model_ids(mode)}
        (attempt / 'receipt.json').write_text(json.dumps(receipt))
        receipts[mode], fresh[mode], attempts[mode] = receipt, (mse, models), attempt
    transition = {'schema_version': 1, 'kind': 'contiguous-bool-transfer',
        'baseline_manifest_sha256': validator.digest((archive / 'manifest.json').read_bytes()),
        'old_extension_sha256': old_sha, 'new_extension': new_extension,
        'source_delta': {'src/vulkan_transfer.cpp': {'before': old_sources['src/vulkan_transfer.cpp'],
                                                  'after': sources['src/vulkan_transfer.cpp']}},
        'receipt_sha256': {mode: validator.digest((attempts[mode] / 'receipt.json').read_bytes())
                           for mode in ('async', 'sync')},
        'capture_source_identity': validator.identity(root)}
    return SimpleNamespace(validator=validator, root=root, archive=archive, originals=originals,
                           receipts=receipts, fresh=fresh, attempts=attempts, transition=transition)


def check_artifact_transition(fixture):
    check = getattr(fixture.validator, 'validate_artifact_transition', None)
    assert callable(check), 'missing explicit baseline/receipt-bound artifact transition guard'
    return check(fixture.transition, fixture.archive, fixture.originals,
                 fixture.receipts, fixture.fresh, fixture.root)


def test_artifact_transition_changed_extension_rejected_by_default(artifact_transition_fixture):
    f = artifact_transition_fixture
    key = f.validator.mse_ids()[0]
    with pytest.raises(ValueError, match='measurement'):
        f.validator.preserve_measurements(f.originals[f.validator.OUTPUT_PATHS[0]][key], f.fresh['async'][0][key])


def test_artifact_transition_accepts_only_matching_explicit_guard_without_mutation(artifact_transition_fixture):
    f = artifact_transition_fixture
    before = json.dumps([f.originals, f.receipts, f.fresh, f.transition], sort_keys=True)
    pair = check_artifact_transition(f)
    assert pair == (f.transition['old_extension_sha256'], f.transition['new_extension']['sha256'])
    key = f.validator.mse_ids()[0]
    f.validator.preserve_measurements(f.originals[f.validator.OUTPUT_PATHS[0]][key],
                                     f.fresh['async'][0][key], extension_transition=pair)
    assert json.dumps([f.originals, f.receipts, f.fresh, f.transition], sort_keys=True) == before


@pytest.mark.parametrize('mutation', [
    'archive_digest', 'old_sha', 'new_sha', 'receipt_digest', 'raw_receipt', 'raw_output',
    'source_before', 'source_after', 'extra_source', 'source_drift', 'actual_source',
    'controls', 'mode_extension', 'driver', 'instance', 'hardware', 'api', 'reference',
    'mode', 'measurement', 'route', 'counter', 'missing_mse', 'missing_model',
    'old_model_sha', 'unrelated_record', 'extra_field', 'wrong_kind', 'actual_extension',
    'baseline_bytes', 'current_baseline', 'stale_controls',
])
def test_artifact_transition_rejects_tampering(artifact_transition_fixture, mutation):
    f = artifact_transition_fixture
    t = f.transition
    evidence = f.fresh['async'][0][f.validator.mse_ids()[0]]['mse_autograd_evidence']
    if mutation == 'archive_digest': t['baseline_manifest_sha256'] = '0' * 64
    elif mutation == 'old_sha': t['old_extension_sha256'] = '0' * 64
    elif mutation == 'new_sha': t['new_extension']['sha256'] = '0' * 64
    elif mutation == 'receipt_digest': t['receipt_sha256']['sync'] = '0' * 64
    elif mutation == 'raw_receipt': (f.attempts['sync'] / 'receipt.json').write_text('{}')
    elif mutation == 'raw_output': (f.attempts['sync'] / 'mse.json').write_text('{}')
    elif mutation == 'source_before': t['source_delta']['src/vulkan_transfer.cpp']['before'] = '0' * 64
    elif mutation == 'source_after': t['source_delta']['src/vulkan_transfer.cpp']['after'] = '0' * 64
    elif mutation == 'extra_source': t['source_delta']['src/unchanged.cpp'] = {'before': '0' * 64, 'after': '1' * 64}
    elif mutation == 'source_drift': evidence['source_identity']['src/unchanged.cpp'] = '0' * 64
    elif mutation == 'actual_source': (f.root / 'src/unchanged.cpp').write_bytes(b'tampered')
    elif mutation == 'controls': t['capture_source_identity'][f.validator.IDENTITY_PATHS[0]] = '0' * 64
    elif mutation == 'mode_extension': f.receipts['sync']['extension']['sha256'] = '0' * 64
    elif mutation in {'driver', 'instance', 'hardware', 'api', 'reference', 'mode'}:
        key = {'instance': 'vulkan_instance_version', 'api': 'vulkan_api_version',
               'reference': 'pytorch_git_revision', 'mode': 'execution_mode'}.get(mutation, mutation)
        evidence['runtime_identity'][key] = 'tampered'
    elif mutation == 'measurement': evidence['vulkan'][0] = 2.0
    elif mutation == 'route': evidence['route'] = ['aten::dot']
    elif mutation == 'counter': evidence['counters'][0] = 2
    elif mutation == 'missing_mse': f.fresh['async'][0].pop(f.validator.mse_ids()[0])
    elif mutation == 'missing_model': f.fresh['sync'][1]['records'].pop(f.validator.model_ids('sync')[0])
    elif mutation == 'old_model_sha':
        f.originals[f.validator.OUTPUT_PATHS[2]]['records'][f.validator.model_ids('async')[0]]['runtime_identity']['extension_sha256'] = '0' * 64
    elif mutation == 'unrelated_record': f.originals[f.validator.OUTPUT_PATHS[0]]['unaffected']['cpu_only'] = False
    elif mutation == 'extra_field': t['bypass'] = True
    elif mutation == 'wrong_kind': t['kind'] = 'arbitrary-source-change'
    elif mutation == 'actual_extension': Path(t['new_extension']['path']).write_bytes(b'tampered')
    elif mutation == 'baseline_bytes': (f.archive / 'vulkan_coverage.json').write_text('{}')
    elif mutation == 'current_baseline': (f.root / f.validator.OUTPUT_PATHS[0]).write_text('{}')
    elif mutation == 'stale_controls': (f.root / f.validator.IDENTITY_PATHS[-1]).write_bytes(b'changed policy after capture')
    # Rebind authentic-looking receipt/output hashes for semantic mutations, so
    # rejection must come from inventory/source/runtime/measurement guards too.
    if mutation in {'source_drift', 'driver', 'instance', 'hardware', 'api', 'reference',
                    'mode', 'measurement', 'route', 'counter', 'missing_mse', 'missing_model'}:
        for mode in ('async', 'sync'):
            attempt = f.attempts[mode]
            for name, data in zip(('mse.json', 'models.json'), f.fresh[mode]):
                (attempt / name).write_text(json.dumps(data))
            f.receipts[mode]['outputs'] = {name: f.validator.digest((attempt / name).read_bytes())
                                          for name in ('mse.json', 'models.json')}
            (attempt / 'receipt.json').write_text(json.dumps(f.receipts[mode]))
            t['receipt_sha256'][mode] = f.validator.digest((attempt / 'receipt.json').read_bytes())
    before = json.dumps([f.originals, f.receipts, f.fresh, f.transition], sort_keys=True)
    with pytest.raises(ValueError):
        check_artifact_transition(f)
    assert json.dumps([f.originals, f.receipts, f.fresh, f.transition], sort_keys=True) == before


def test_baseline_migration_final_guard_rejects_live_predecessor_drift(artifact_transition_fixture):
    f = artifact_transition_fixture
    name = f.validator.OUTPUT_PATHS[0]
    original = (f.root / name).read_bytes()
    try:
        (f.root / name).write_bytes(original + b' drift after initial archive read')
        with pytest.raises(ValueError, match='published baseline changed'):
            f.validator.validate_baseline_live_matches(f.archive, f.originals, f.root)
    finally:
        (f.root / name).write_bytes(original)


def _cpu_old_artifact_publication_baseline(validator, source_documents):
    """Private synthetic history, never a recapture or canonical evidence rewrite."""
    originals = copy.deepcopy(source_documents)
    old_extension = validator.digest(b'CPU-only previous extension fixture')
    old_transfer = validator.digest(b'CPU-only previous transfer source fixture')
    for name in validator.OUTPUT_PATHS[:3]:
        records = originals[name].get('records', originals[name])
        for key, record in records.items():
            if key.startswith(('mse-ad.', 'g3.')):
                evidence = record.get('mse_autograd_evidence', record)
                evidence['runtime_identity']['extension_sha256'] = old_extension
                evidence['source_identity']['src/vulkan_transfer.cpp'] = old_transfer
    return originals


@pytest.mark.parametrize('publication_state', ['pre-transition', 'post-transition'])
def test_artifact_transition_publication_cpu_replay_fixture(tmp_path, publication_state):
    """Exercise the real publisher/semantic validators on copied CPU fixtures.

    These constructed attempts are NOT GPU receipts and never leave tmp_path.
    Canonical history/source/binary files are read-only throughout this test.
    """
    validator = module('validate_vulkan_bootstrap_provenance')
    source_documents = {name: json.loads((ROOT / name).read_bytes()) for name in validator.OUTPUT_PATHS}
    if publication_state == 'pre-transition':
        source_transfer = '705429bd82d3e5919ab28dc5db5efc263c14787a559b53e1f0e0f866b601face'
        source_extension = '375f27fd56ca33c3e4aa1f190402d24c9806c395e8b3d92bf8973e775dae5e77'
    else:
        source_transfer = validator.digest((ROOT / 'src/vulkan_transfer.cpp').read_bytes())
        source_extension = validator.digest((ROOT / 'build/pytorch_vulkan/_C.cpython-312-x86_64-linux-gnu.so').read_bytes())
    for name in validator.OUTPUT_PATHS[:3]:
        records = source_documents[name].get('records', source_documents[name])
        for key, record in records.items():
            if key.startswith(('mse-ad.', 'g3.')):
                evidence = record.get('mse_autograd_evidence', record)
                # This is a synthetic replay baseline: bind every unchanged path
                # to current fixture bytes so the intentional transfer-only
                # delta reaches the Bool transition's measurement assertion.
                for path in evidence['source_identity']:
                    if path != 'src/vulkan_transfer.cpp':
                        evidence['source_identity'][path] = validator.digest((ROOT / path).read_bytes())
                evidence['source_identity']['src/vulkan_transfer.cpp'] = source_transfer
                evidence['runtime_identity']['extension_sha256'] = source_extension
    source_before = json.dumps(source_documents, sort_keys=True)
    originals = _cpu_old_artifact_publication_baseline(validator, source_documents)
    assert json.dumps(source_documents, sort_keys=True) == source_before
    current_checkout = originals[validator.OUTPUT_PATHS[0]][validator.mse_ids()[0]][
        "mse_autograd_evidence"
    ]["runtime_identity"]["checkout_head"]
    root = tmp_path / 'CPU-only-publication'
    root.mkdir()
    for name in ('src', 'python', 'tests', 'tools'):
        (root / name).symlink_to(ROOT / name, target_is_directory=True)
    (root / 'CMakeLists.txt').symlink_to(ROOT / 'CMakeLists.txt')
    (root / 'docs').mkdir()
    archive = root / '.superpowers/archive'
    archive.mkdir(parents=True)
    manifest = {'files': {}}
    for name in validator.OUTPUT_PATHS:
        payload = (json.dumps(originals[name], allow_nan=False).encode()
                   if name in validator.OUTPUT_PATHS[:3] else (ROOT / name).read_bytes())
        (root / name).write_bytes(payload)
        short = Path(name).name
        (archive / short).write_bytes(payload)
        data = json.loads(payload)
        records = data.get('records', data)
        if isinstance(records, list): records = {str(i): record for i, record in enumerate(records)}
        manifest['files'][short] = {'sha256': validator.digest(payload), 'size': len(payload),
            'record_payload_sha256': {key: validator.digest(json.dumps(value, sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()) for key, value in records.items()}}
    (archive / 'manifest.json').write_text(json.dumps(manifest))
    original_bytes = {name: (root / name).read_bytes() for name in validator.OUTPUT_PATHS}
    extension_path = ROOT / 'build/pytorch_vulkan/_C.cpython-312-x86_64-linux-gnu.so'
    extension = {'path': str(extension_path.resolve()), 'sha256': validator.digest(extension_path.read_bytes())}
    first_old = originals[validator.OUTPUT_PATHS[0]][validator.mse_ids()[0]]['mse_autograd_evidence']
    delta = {'before': first_old['source_identity']['src/vulkan_transfer.cpp'],
             'after': validator.digest((ROOT / 'src/vulkan_transfer.cpp').read_bytes())}
    assert first_old['runtime_identity']['extension_sha256'] != extension['sha256']
    assert delta['before'] != delta['after']
    attempts = {}
    for mode, name in [('async', validator.OUTPUT_PATHS[0]), ('sync', validator.OUTPUT_PATHS[1])]:
        attempt = root / '.superpowers' / mode
        attempt.mkdir()
        mse = {key: copy.deepcopy(originals[name][key]) for key in validator.mse_ids()}
        models = {'schema_version': 1, 'records': {key: copy.deepcopy(originals[validator.OUTPUT_PATHS[2]]['records'][key])
                                                  for key in validator.model_ids(mode)}}
        for record in [*mse.values(), *models['records'].values()]:
            evidence = record.get('mse_autograd_evidence', record)
            evidence['source_identity']['src/vulkan_transfer.cpp'] = delta['after']
            evidence['runtime_identity']['extension_sha256'] = extension['sha256']
            evidence['runtime_identity']['extension_path'] = extension['path']
            evidence['runtime_identity']['checkout_head'] = current_checkout
        for filename, data in [('mse.json', mse), ('models.json', models)]:
            (attempt / filename).write_text(json.dumps(data, allow_nan=False))
        receipt = {'schema_version': 1, 'entry_point': 'wrapper-first', 'mode': mode,
            'command': ['/CPU-only/python', str(root / 'tools/capture_vulkan_composed_evidence.py'),
                        '--mode', mode, '--device', 'vk:0', '--output', str(attempt)],
            'source_identity': validator.identity(root), 'extension': extension,
            'outputs': {filename: validator.digest((attempt / filename).read_bytes()) for filename in ('mse.json', 'models.json')},
            'mse_record_ids': validator.mse_ids(), 'model_record_ids': validator.model_ids(mode)}
        (attempt / 'receipt.json').write_text(json.dumps(receipt))
        attempts[mode] = attempt
    transition = {'schema_version': 1, 'kind': 'contiguous-bool-transfer',
        'baseline_manifest_sha256': validator.digest((archive / 'manifest.json').read_bytes()),
        'old_extension_sha256': first_old['runtime_identity']['extension_sha256'],
        'new_extension': extension, 'source_delta': {'src/vulkan_transfer.cpp': delta},
        'receipt_sha256': {mode: validator.digest((attempt / 'receipt.json').read_bytes()) for mode, attempt in attempts.items()},
        'capture_source_identity': validator.identity(root)}
    approval = root / '.superpowers/CPU-only-transition.json'
    approval.write_text(json.dumps(transition))
    with pytest.raises(ValueError, match='measurement'):
        validator.publish_attempts(attempts['async'], attempts['sync'], archive, root)
    assert {name: (root / name).read_bytes() for name in original_bytes} == original_bytes
    published = validator.publish_attempts(attempts['async'], attempts['sync'], archive, root,
                                           artifact_transition=approval)
    assert published['artifact_transition'] == transition
    validator.validate_file(root / validator.SIDECAR, root)
    assert {name: (archive / Path(name).name).read_bytes() for name in original_bytes} == original_bytes
    updated = json.loads((root / validator.OUTPUT_PATHS[0]).read_text())
    assert all(updated[key] == value for key, value in originals[validator.OUTPUT_PATHS[0]].items()
               if key not in validator.mse_ids())
    for name in validator.OUTPUT_PATHS[3:]:
        assert (root / name).read_bytes() == original_bytes[name]
    assert not list(root.glob('.composed-publication-*'))


def test_fresh_baseline_epoch_publishes_cpu_fixture_with_new_measurements(tmp_path, monkeypatch):
    """Exercise epoch publication on copies only; this is not GPU evidence."""
    validator = module('validate_vulkan_bootstrap_provenance')
    source_documents = {name: json.loads((ROOT / name).read_bytes()) for name in validator.OUTPUT_PATHS}
    original_sidecar = json.loads((ROOT / validator.SIDECAR).read_bytes())
    old_extension_sha = validator.digest(b'CPU-only synthetic predecessor extension')
    old_sources = {path: validator.digest(('CPU-only predecessor:' + path).encode())
                   for path in validator.BASELINE_SOURCE_PATHS}
    old_controls = {path: validator.digest(('CPU-only predecessor control:' + path).encode())
                    for path in validator.BASELINE_CONTROL_PATHS}
    for name in validator.OUTPUT_PATHS[:3]:
        records = source_documents[name].get('records', source_documents[name])
        for record in records.values():
            evidence = record.get('mse_autograd_evidence', record)
            if 'source_identity' not in evidence:
                continue
            for path in evidence['source_identity']:
                evidence['source_identity'][path] = old_sources.get(
                    path, validator.digest((ROOT / path).read_bytes())
                )
            if 'runtime_identity' in evidence:
                evidence['runtime_identity']['extension_sha256'] = old_extension_sha
                evidence['runtime_identity']['extension_path'] = original_sidecar['extension']['path']
    root = tmp_path / 'CPU-only-epoch-publication'
    root.mkdir()
    for name in ('src', 'python', 'tests', 'tools'):
        (root / name).symlink_to(ROOT / name, target_is_directory=True)
    (root / 'CMakeLists.txt').symlink_to(ROOT / 'CMakeLists.txt')
    (root / 'docs').mkdir()
    archive = root / '.superpowers/epoch-archive'
    archive.mkdir(parents=True)

    baseline_bytes, manifest_files = {}, {}
    originals = {}
    for name in validator.OUTPUT_PATHS:
        payload = ((json.dumps(source_documents[name], allow_nan=False, sort_keys=True) + '\n').encode()
                   if name in validator.OUTPUT_PATHS[:3] else (ROOT / name).read_bytes())
        (root / name).write_bytes(payload)
        (archive / Path(name).name).write_bytes(payload)
        baseline_bytes[name] = payload
        originals[name] = json.loads(payload)
        records = originals[name].get('records', originals[name])
        if isinstance(records, list): records = {str(i): record for i, record in enumerate(records)}
        manifest_files[Path(name).name] = {
            'sha256': validator.digest(payload), 'size': len(payload),
            'record_payload_sha256': {str(key): validator.digest(json.dumps(
                value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
                for key, value in records.items()}}

    # Keep unrelated identity paths current; this synthetic epoch models only
    # the two explicitly approved qualification-control changes.
    predecessor_identity = validator.identity(root)
    predecessor_identity.update(old_controls)
    predecessor_extension = dict(original_sidecar['extension'])
    predecessor_extension['sha256'] = old_extension_sha
    predecessor_sidecar = {**original_sidecar,
        'source_identity': predecessor_identity,
        'extension': predecessor_extension,
        'outputs': {name: validator.digest(payload) for name, payload in baseline_bytes.items()}}
    predecessor_bytes = (json.dumps(predecessor_sidecar, sort_keys=True) + '\n').encode()
    (archive / Path(validator.SIDECAR).name).write_bytes(predecessor_bytes)
    manifest_files[Path(validator.SIDECAR).name] = {
        'sha256': validator.digest(predecessor_bytes), 'size': len(predecessor_bytes),
        'record_payload_sha256': {}}
    manifest = {'authority': str(archive.resolve()), 'files': manifest_files,
        'predecessor': {'sidecar_sha256': validator.digest(predecessor_bytes),
                        'extension': predecessor_sidecar['extension'],
                        'source_identity': predecessor_sidecar['source_identity'],
                        'outputs': predecessor_sidecar['outputs']}}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    (archive / 'manifest.json').write_bytes(manifest_bytes)

    extension_path = ROOT / 'build/pytorch_vulkan/_C.cpython-312-x86_64-linux-gnu.so'
    extension = {'path': str(extension_path.resolve()),
                 'sha256': validator.digest(extension_path.read_bytes())}
    current_checkout = originals[validator.OUTPUT_PATHS[0]][validator.mse_ids()[0]][
        'mse_autograd_evidence']['runtime_identity']['checkout_head']
    attempts, receipts, fresh = {}, {}, {}
    for mode, name in (('async', validator.OUTPUT_PATHS[0]), ('sync', validator.OUTPUT_PATHS[1])):
        attempt = root / '.superpowers' / ('epoch-' + mode)
        attempt.mkdir()
        mse = {key: copy.deepcopy(originals[name][key]) for key in validator.mse_ids()}
        models = {'schema_version': 1, 'records': {
            key: copy.deepcopy(originals[validator.OUTPUT_PATHS[2]]['records'][key])
            for key in validator.model_ids(mode)}}
        for record in [*mse.values(), *models['records'].values()]:
            evidence = record.get('mse_autograd_evidence', record)
            for source_path in validator.BASELINE_SOURCE_PATHS:
                evidence['source_identity'][source_path] = validator.digest((ROOT / source_path).read_bytes())
                evidence['runtime_identity']['extension_sha256'] = extension['sha256']
                evidence['runtime_identity']['extension_path'] = extension['path']
                evidence['runtime_identity']['checkout_head'] = current_checkout
            evidence['counters'][0] += 1
        for filename, data in (('mse.json', mse), ('models.json', models)):
            (attempt / filename).write_text(json.dumps(data, allow_nan=False))
        receipt = {'schema_version': 1, 'entry_point': 'wrapper-first', 'mode': mode,
            'command': ['/CPU-only/python', str(root / 'tools/capture_vulkan_composed_evidence.py'),
                        '--mode', mode, '--device', 'vk:0', '--output', str(attempt)],
            'source_identity': validator.identity(root), 'extension': extension,
            'outputs': {filename: validator.digest((attempt / filename).read_bytes())
                        for filename in ('mse.json', 'models.json')},
            'mse_record_ids': validator.mse_ids(), 'model_record_ids': validator.model_ids(mode)}
        (attempt / 'receipt.json').write_text(json.dumps(receipt))
        attempts[mode], receipts[mode], fresh[mode] = attempt, receipt, (mse, models)

    source_delta = {}
    first_old = originals[validator.OUTPUT_PATHS[0]][validator.mse_ids()[0]]['mse_autograd_evidence']['source_identity']
    for path in validator.BASELINE_SOURCE_PATHS:
        source_delta[path] = {'before': first_old[path],
                              'after': validator.digest((ROOT / path).read_bytes())}
    current_identity = validator.identity(root)
    control_delta = {path: {'before': predecessor_sidecar['source_identity'][path],
                            'after': value}
                     for path, value in current_identity.items()
                     if predecessor_sidecar['source_identity'][path] != value}
    migration = {'schema_version': 1, 'kind': 'fresh-baseline-epoch',
        'measurement_policy': 'not-preserved-new-epoch',
        'predecessor': {'sidecar_sha256': validator.digest(predecessor_bytes),
                        'manifest_sha256': validator.digest(manifest_bytes),
                        'extension_sha256': predecessor_sidecar['extension']['sha256'],
                        'source_identity': predecessor_sidecar['source_identity'],
                        'outputs': predecessor_sidecar['outputs']},
        'new_extension': extension, 'source_delta': source_delta,
        'control_delta': control_delta,
        'receipt_sha256': {mode: validator.digest((attempts[mode] / 'receipt.json').read_bytes())
                           for mode in ('async', 'sync')},
        'capture_source_identity': current_identity}
    migration_path = root / '.superpowers/approved-CPU-only-migration.json'
    migration_path.write_text(json.dumps(migration))

    invalid = copy.deepcopy(migration)
    invalid['source_delta'][validator.BASELINE_SOURCE_PATHS[0]]['after'] = '0' * 64
    with pytest.raises(ValueError):
        validator.validate_baseline_migration(invalid, archive, originals, receipts, fresh, root)
    invalid = copy.deepcopy(migration)
    invalid['control_delta'][validator.BASELINE_CONTROL_PATHS[0]]['after'] = '0' * 64
    with pytest.raises(ValueError):
        validator.validate_baseline_migration(invalid, archive, originals, receipts, fresh, root)
    invalid = copy.deepcopy(migration)
    invalid['new_extension']['sha256'] = '0' * 64
    with pytest.raises(ValueError):
        validator.validate_baseline_migration(invalid, archive, originals, receipts, fresh, root)
    invalid = copy.deepcopy(migration)
    invalid['receipt_sha256']['async'] = '0' * 64
    with pytest.raises(ValueError):
        validator.validate_baseline_migration(invalid, archive, originals, receipts, fresh, root)
    invalid = copy.deepcopy(migration)
    invalid['predecessor']['manifest_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        validator.validate_baseline_migration(invalid, archive, originals, receipts, fresh, root)
    archived_doc = archive / Path(validator.OUTPUT_PATHS[0]).name
    archived_bytes = archived_doc.read_bytes()
    try:
        archived_doc.write_bytes(archived_bytes + b' tampered archive')
        with pytest.raises(ValueError):
            validator.validate_baseline_migration(migration, archive, originals, receipts, fresh, root)
    finally:
        archived_doc.write_bytes(archived_bytes)
    live_doc = root / validator.OUTPUT_PATHS[0]
    live_bytes = live_doc.read_bytes()
    try:
        live_doc.write_bytes(live_bytes + b' changed live predecessor')
        with pytest.raises(ValueError, match='published baseline changed'):
            validator.validate_baseline_live_matches(archive, originals, root)
    finally:
        live_doc.write_bytes(live_bytes)

    monkeypatch.setattr(validator, 'preserve_measurements',
                        lambda *a, **kw: pytest.fail('fresh epoch must not preserve historical measurements'))
    replace = validator.os.replace
    replace_calls = []
    def fail_second_replacement(source, destination):
        replace_calls.append(destination)
        if len(replace_calls) == 2:
            raise OSError('injected CPU-only fresh epoch publication failure')
        return replace(source, destination)
    monkeypatch.setattr(validator.os, 'replace', fail_second_replacement)
    with pytest.raises(OSError, match='fresh epoch publication failure'):
        validator.publish_attempts(attempts['async'], attempts['sync'], archive, root,
                                   baseline_migration=migration_path)
    monkeypatch.setattr(validator.os, 'replace', replace)
    assert len(replace_calls) >= 3  # The first replacement was rolled back.
    assert {name: (root / name).read_bytes() for name in validator.OUTPUT_PATHS} == baseline_bytes
    assert not (root / validator.SIDECAR).exists()
    sidecar = validator.publish_attempts(attempts['async'], attempts['sync'], archive, root,
                                         baseline_migration=migration_path)
    assert sidecar['baseline_migration'] == migration
    for mode, name in (('async', validator.OUTPUT_PATHS[0]), ('sync', validator.OUTPUT_PATHS[1])):
        published = json.loads((root / name).read_bytes())
        for key in validator.mse_ids():
            assert published[key]['mse_autograd_evidence']['counters'][0] == \
                   originals[name][key]['mse_autograd_evidence']['counters'][0] + 1
    assert {name: (root / name).read_bytes() for name in validator.OUTPUT_PATHS[4:]} == \
           {name: baseline_bytes[name] for name in validator.OUTPUT_PATHS[4:]}


def test_artifact_transition_sidecar_cannot_rebind_receipt_to_another_extension(artifact_transition_fixture):
    f = artifact_transition_fixture
    receipt = f.receipts['sync']
    receipt['extension']['sha256'] = '0' * 64
    for record in [*f.fresh['sync'][0].values(), *f.fresh['sync'][1]['records'].values()]:
        record.get('mse_autograd_evidence', record)['runtime_identity']['extension_sha256'] = '0' * 64
    attempt = f.attempts['sync']
    for name, data in zip(('mse.json', 'models.json'), f.fresh['sync']):
        (attempt / name).write_text(json.dumps(data))
    receipt['outputs'] = {name: f.validator.digest((attempt / name).read_bytes()) for name in ('mse.json', 'models.json')}
    (attempt / 'receipt.json').write_text(json.dumps(receipt))
    f.transition['receipt_sha256']['sync'] = f.validator.digest((attempt / 'receipt.json').read_bytes())
    document = {'schema_version': 1, 'entry_point': 'wrapper-first',
        'source_identity': f.validator.identity(f.root), 'extension': f.transition['new_extension'],
        'outputs': {name: f.validator.digest((f.root / name).read_bytes()) for name in f.validator.OUTPUT_PATHS},
        'captures': {mode: {key: f.receipts[mode][key] for key in ('command', 'mse_record_ids', 'model_record_ids')}
                     for mode in ('async', 'sync')},
        'artifact_transition': f.transition}
    with pytest.raises(ValueError, match='receipt'):
        f.validator.validate_document(document, f.root)


def test_record_inventory_tampering_fails_even_if_output_hash_was_rebound(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    document = cpu_provenance_fixture(tmp_path, validator)
    for mode, name in [('async', validator.OUTPUT_PATHS[0]), ('sync', validator.OUTPUT_PATHS[1])]:
        data = {key: {'mse_autograd_evidence': {'runtime_identity': {
            'execution_mode': mode, 'extension_sha256': document['extension']['sha256'],
            'extension_path': document['extension']['path']}}} for key in validator.mse_ids()}
        (tmp_path / name).write_text(json.dumps(data))
    models = {'schema_version': 1, 'records': {key: {'runtime_identity': {
        'execution_mode': mode, 'extension_sha256': document['extension']['sha256'],
        'extension_path': document['extension']['path']}}
        for mode in ('async', 'sync') for key in validator.model_ids(mode)}}
    (tmp_path / validator.OUTPUT_PATHS[2]).write_text(json.dumps(models))
    document['outputs'] = {name: validator.digest((tmp_path / name).read_bytes()) for name in validator.OUTPUT_PATHS}
    sidecar = tmp_path / 'CPU-only-sidecar.json'
    sidecar.write_text(json.dumps(document))
    validator.validate_file(sidecar, tmp_path)
    models['records'].pop(next(iter(models['records'])))
    (tmp_path / validator.OUTPUT_PATHS[2]).write_text(json.dumps(models))
    document['outputs'][validator.OUTPUT_PATHS[2]] = validator.digest((tmp_path / validator.OUTPUT_PATHS[2]).read_bytes())
    sidecar.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='inventory'):
        validator.validate_file(sidecar, tmp_path)


def file_state(path):
    data = path.read_bytes()
    return (data, hashlib.sha256(data).hexdigest(), path.stat().st_mtime_ns)


@pytest.mark.parametrize('unsafe', [
    'outside-parent', 'nested-outside-parent', 'inside-parent-alias', 'nested-inside-parent-alias',
    'outside-file-link', 'inside-file-link', 'dangling-file-link',
    'absolute', 'dotdot', 'dot', 'empty', 'double-slash', 'trailing-slash',
    'missing-parent', 'nondirectory-parent', 'directory-leaf',
])
def test_publication_preflights_all_paths_without_staging_or_outside_writes(tmp_path, monkeypatch, unsafe):
    validator = module('validate_vulkan_bootstrap_provenance')
    root, outside = tmp_path / 'trusted-root', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    sentinel = outside / 'sentinel.json'
    sentinel.write_bytes(b'outside sentinel')
    first = root / 'first.json'
    first.write_bytes(b'first original')
    inside = root / 'inside'
    inside.mkdir()
    (inside / 'sentinel.json').write_bytes(b'inside sentinel')
    name = 'docs/sentinel.json'
    if unsafe == 'outside-parent':
        (root / 'docs').symlink_to(outside, target_is_directory=True)
    elif unsafe == 'nested-outside-parent':
        (root / 'docs').mkdir()
        (root / 'docs' / 'nested').symlink_to(outside, target_is_directory=True)
        name = 'docs/nested/sentinel.json'
    elif unsafe == 'inside-parent-alias':
        (root / 'docs').symlink_to(inside, target_is_directory=True)
    elif unsafe == 'nested-inside-parent-alias':
        (root / 'docs').mkdir()
        (root / 'docs' / 'nested').symlink_to(inside, target_is_directory=True)
        name = 'docs/nested/sentinel.json'
    elif unsafe.endswith('file-link'):
        (root / 'docs').mkdir()
        target = sentinel if unsafe == 'outside-file-link' else inside / 'sentinel.json'
        if unsafe == 'dangling-file-link': target = outside / 'absent.json'
        (root / name).symlink_to(target)
    elif unsafe == 'absolute': name = str(sentinel)
    elif unsafe == 'dotdot': name = '../outside/sentinel.json'
    elif unsafe == 'dot': name = './first.json'
    elif unsafe == 'empty': name = ''
    elif unsafe == 'double-slash': name = 'inside//sentinel.json'
    elif unsafe == 'trailing-slash': name = 'first.json/'
    elif unsafe == 'missing-parent': name = 'missing/sentinel.json'
    elif unsafe == 'nondirectory-parent': name = 'first.json/sentinel.json'
    elif unsafe == 'directory-leaf': name = 'inside'
    before = {p: file_state(p) for p in [sentinel, first, inside / 'sentinel.json']}
    link_before = (root / name).readlink() if not Path(name).is_absolute() and (root / name).is_symlink() else None
    staged, validated = [], []
    original = validator.tempfile.mkdtemp
    def track_staging(*args, **kwargs):
        staged.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(validator.tempfile, 'mkdtemp', track_staging)
    error = None
    try:
        validator.publish_bytes(root, {'first.json': b'new first', name: b'candidate'}, lambda: validated.append(True))
    except Exception as caught:
        error = caught
    # On RED, this proves the actual outside sentinel overwrite, not merely a
    # missing exception. All fixture files are inside the approved pytest root.
    assert {p: file_state(p) for p in before} == before
    assert not (outside / 'absent.json').exists()
    if link_before is not None:
        assert (root / name).is_symlink() and (root / name).readlink() == link_before
    assert isinstance(error, ValueError), repr(error)
    assert not staged and not validated


def test_publication_rechecks_paths_changed_by_validation_before_staging(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    root, outside = tmp_path / 'root', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    (root / 'docs').mkdir()
    sentinel = outside / 'target.json'
    sentinel.write_bytes(b'outside sentinel')
    before = file_state(sentinel)
    def changed_parent():
        (root / 'docs').rmdir()
        (root / 'docs').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        validator.publish_bytes(root, {'docs/target.json': b'candidate'}, changed_parent)
    assert file_state(sentinel) == before
    assert not list(root.glob('.composed-publication-*'))


def test_regular_publication_accepts_resolved_supplied_fixture_root_and_new_leaf(tmp_path):
    validator = module('validate_vulkan_bootstrap_provenance')
    root = tmp_path / 'trusted-fixture-root'
    root.mkdir()
    (root / 'docs').mkdir()
    alias = tmp_path / 'root-authority-alias'
    alias.symlink_to(root, target_is_directory=True)
    (root / 'docs/old.json').write_bytes(b'old')
    validator.publish_bytes(alias, {'docs/old.json': b'new', 'docs/new.json': b'created'}, lambda: None)
    assert (root / 'docs/old.json').read_bytes() == b'new'
    assert (root / 'docs/new.json').read_bytes() == b'created'
    assert not list(root.glob('.composed-publication-*'))


def test_failed_rollback_retains_confined_recovery_bytes(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    originals = {'a.json': b'original-a', 'b.json': b'original-b'}
    for name, data in originals.items(): (tmp_path / name).write_bytes(data)
    replace = validator.os.replace
    calls = []
    def failure(source, destination):
        calls.append(destination)
        if len(calls) >= 2: raise OSError('injected publication/rollback failure')
        return replace(source, destination)
    monkeypatch.setattr(validator.os, 'replace', failure)
    with pytest.raises(RuntimeError, match='recovery retained'):
        validator.publish_bytes(tmp_path, {name: b'candidate' for name in originals}, lambda: None)
    recovery, = tmp_path.glob('.composed-publication-*')
    manifest = json.loads((recovery / 'recovery.json').read_text())
    assert manifest['root'] == str(tmp_path.resolve())
    for name, backup in manifest['originals'].items():
        assert (recovery / backup).read_bytes() == originals[name]


def test_parent_change_between_replacements_never_redirects_rollback_outside(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    root, outside = tmp_path / 'root', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    (root / 'docs').mkdir()
    originals = {'docs/a.json': b'original-a', 'docs/b.json': b'original-b'}
    for name, data in originals.items():
        (root / name).write_bytes(data)
        (outside / Path(name).name).write_bytes(b'outside sentinel')
    before = {p: file_state(p) for p in outside.iterdir()}
    replace = validator.os.replace
    calls = []
    def change_after_first(source, destination):
        calls.append(destination)
        result = replace(source, destination)
        if len(calls) == 1:
            (root / 'docs').rename(root / 'moved-docs')
            (root / 'docs').symlink_to(outside, target_is_directory=True)
        return result
    monkeypatch.setattr(validator.os, 'replace', change_after_first)
    with pytest.raises(RuntimeError, match='recovery retained'):
        validator.publish_bytes(root, {name: b'candidate' for name in originals}, lambda: None)
    assert len(calls) == 1  # No unsafe second replacement OR rollback attempt.
    assert {p: file_state(p) for p in before} == before
    recovery, = root.glob('.composed-publication-*')
    manifest = json.loads((recovery / 'recovery.json').read_text())
    for name, backup in manifest['originals'].items():
        assert (recovery / backup).read_bytes() == originals[name]


def test_capture_publication_guards_products_before_reading_or_staging_candidate(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    root, outside = tmp_path / 'root', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    sentinel = outside / 'vulkan_coverage.json'
    sentinel.write_bytes(b'outside sentinel')
    (root / 'docs').symlink_to(outside, target_is_directory=True)
    before = file_state(sentinel)
    def forbidden(*args, **kwargs):
        pytest.fail('unsafe publication must fail before archive reads/candidate staging')
    monkeypatch.setattr(validator, 'load', forbidden)
    monkeypatch.setattr(validator.tempfile, 'mkdtemp', forbidden)
    with pytest.raises(ValueError, match='unsafe publication'):
        validator.publish_attempts(tmp_path / 'async', tmp_path / 'sync', tmp_path / 'archive', root)
    assert file_state(sentinel) == before


@pytest.mark.parametrize('kind', ['missing', 'file'])
def test_publication_requires_existing_directory_root(tmp_path, kind):
    validator = module('validate_vulkan_bootstrap_provenance')
    root = tmp_path / 'invalid-root'
    if kind == 'file': root.write_bytes(b'not a directory')
    validated = []
    with pytest.raises(ValueError, match='publication root'):
        validator.publish_bytes(root, {'target.json': b'candidate'}, lambda: validated.append(True))
    assert not validated


def test_publication_rollback_removes_only_its_new_regular_leaf(tmp_path, monkeypatch):
    validator = module('validate_vulkan_bootstrap_provenance')
    original = tmp_path / 'old.json'
    original.write_bytes(b'original')
    before = file_state(original)
    replace = validator.os.replace
    def fail_existing(source, destination):
        if destination == original: raise OSError('injected publication failure')
        return replace(source, destination)
    monkeypatch.setattr(validator.os, 'replace', fail_existing)
    with pytest.raises(OSError, match='publication failure'):
        validator.publish_bytes(tmp_path, {'new.json': b'created', 'old.json': b'candidate'}, lambda: None)
    assert not (tmp_path / 'new.json').exists()
    assert file_state(original) == before
    assert not list(tmp_path.glob('.composed-publication-*'))


def test_documented_publication_environment_reaches_archive_after_real_runtime_bootstrap(tmp_path):
    from tools.run_vulkan_qualification import run_command
    documented, = [line for line in (ROOT / 'docs/vulkan-bootstrap-evidence.md').read_text().splitlines()
                   if line.startswith('PYTHONPATH=') and ' --publish ' in line
                   and '--baseline-migration' not in line]
    tokens = shlex.split(documented)
    pythonpath = tokens[0].split('=', 1)[1]
    fixture_root = tmp_path / 'trusted-fixture-root'
    fixture_root.mkdir()
    (fixture_root / 'docs').mkdir()
    archive = tmp_path / 'deliberately-missing-archive'
    script = r'''
import json, pathlib, sys
from tools import validate_vulkan_bootstrap_provenance as validator
assert 'pytorch_vulkan' not in sys.modules
events, reverse = [], []
def observe(frame, event, arg):
    name = frame.f_code.co_name
    module = frame.f_globals.get('__name__', '')
    if module == 'pytorch_vulkan' and name == '<module>' and event in ('call', 'return'):
        events.append('wrapper-' + event)
    if module == validator.__name__ and name == 'load' and event == 'call':
        events.append('archive-read')
    if (event == 'call' and module.startswith('torch.autograd')
            and name in ('backward', 'grad', '_engine_run_backward')):
        reverse.append({'function': name, 'wrapper_completed': 'wrapper-return' in events})
    if event == 'c_call' and getattr(arg, '__name__', '') == 'run_backward':
        reverse.append({'function': 'run_backward', 'wrapper_completed': 'wrapper-return' in events})
root, archive = map(pathlib.Path, sys.argv[1:])
sys.setprofile(observe)
try:
    validator.publish_attempts(root / 'unused-async', root / 'unused-sync', archive, root)
except ValueError as error:
    assert str(error) == f'missing/invalid provenance input: {archive / "manifest.json"}', str(error)
else:
    raise AssertionError('missing fixture archive unexpectedly accepted')
finally:
    sys.setprofile(None)
wrapper = sys.modules['pytorch_vulkan']
assert hasattr(wrapper, '_C')
assert events == ['wrapper-call', 'wrapper-return', 'archive-read'], events
assert reverse == [], reverse
assert not list(root.glob('.composed-publication-*'))
assert not list((root / 'docs').iterdir())
print(json.dumps({'boundary': 'runtime-bootstrap-before-missing-archive', 'events': events,
                  'reverse_calls': reverse, 'loaded_extension': wrapper._C.__file__}))
'''
    from tools.qualification_process_supervisor import caller_wait_scope
    with caller_wait_scope(exclusive_wait=True):
        result = run_command([sys.executable, '-c', script, str(fixture_root), str(archive)], ROOT,
                             os.environ | {'PYTHONPATH': pythonpath, 'TMPDIR': '/tmp/opencode'},
                             timeout_seconds=30)
    assert result['exit_code'] == 0, result['stderr']
    observation = json.loads(result['stdout'])
    assert observation['boundary'] == 'runtime-bootstrap-before-missing-archive'
    assert observation['reverse_calls'] == []
    print(result['stdout'].strip())


def test_standalone_provenance_validation_without_build_stays_import_independent(tmp_path):
    from tools.run_vulkan_qualification import run_command
    missing = tmp_path / 'missing-sidecar.json'
    script = r'''
import json, sys
from tools import validate_vulkan_bootstrap_provenance as validator
assert 'pytorch_vulkan' not in sys.modules and 'torch' not in sys.modules
sys.argv = [validator.__file__, '--provenance', sys.argv[1]]
code = validator.main()
assert 'pytorch_vulkan' not in sys.modules and 'torch' not in sys.modules
print(json.dumps({'exit_code': code, 'wrapper_imported': False, 'upstream_imported': False}))
raise SystemExit(code)
'''
    from tools.qualification_process_supervisor import caller_wait_scope
    with caller_wait_scope(exclusive_wait=True):
        result = run_command([sys.executable, '-c', script, str(missing)], ROOT,
                             os.environ | {'PYTHONPATH': '.:tests/python', 'TMPDIR': '/tmp/opencode'},
                             timeout_seconds=30)
    assert result['exit_code'] == 1
    assert 'missing/invalid provenance input' in result['stderr']
    assert 'ModuleNotFoundError' not in result['stderr']
    assert json.loads(result['stdout']) == {'exit_code': 1, 'wrapper_imported': False, 'upstream_imported': False}
    print(result['stdout'].strip())


# ---------------------------------------------------------------------------
# Task 6: canonical current-pointer / envelope / archive presence.
# The test_canonical_* tests inspect the REAL repository and stay red (by
# design, never skipped or downgraded to history) until the schema-2 pointer,
# its immutable envelope and the predecessor archive are published. The
# synthetic tests prove the shared assertions detect each fault; they are NOT
# substitutes for the canonical integration failures.
# ---------------------------------------------------------------------------
from test_vulkan_bootstrap_integrity import (  # noqa: E402,F401  (fixtures registered by name)
    built_candidate, candidate_fixture, origin_fixture, original_objects,
)

CANONICAL_POINTER = 'docs/vulkan_bootstrap_provenance.json'
HISTORICAL_LINEAGE_FILES = (
    'docs/vulkan_coverage.json', 'docs/vulkan_mse_sync_coverage.json',
    'docs/vulkan_composed_matmul_coverage.json', 'docs/vulkan_capabilities.json',
    'docs/vulkan_general_matmul_sync_coverage.json', 'docs/vulkan_workload_coverage.json',
)


def _raw_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_pointer(root):
    integrity = importlib.import_module('tools.vulkan_bootstrap_integrity')
    path = Path(root) / CANONICAL_POINTER
    assert path.is_file(), 'current bootstrap pointer missing'
    pointer = integrity.strict_json(path.read_bytes())
    assert pointer.get('schema_version') == 2 and type(pointer['schema_version']) is int, (
        'canonical pointer is not schema 2 (published current-model pointer required)')
    return pointer


def assert_envelope_present(root, pointer):
    integrity = importlib.import_module('tools.vulkan_bootstrap_integrity')
    model = pointer['current']['model']
    path = Path(root) / model['path']
    assert model['path'] == f"docs/vulkan_model_qualification/{model['content_id']}.json"
    assert path.is_file(), 'immutable model envelope missing'
    assert _raw_sha256(path) == model['sha256']
    envelope = integrity.strict_json(path.read_bytes())
    assert envelope['schema_version'] == 1 and envelope['content_id'] == model['content_id']
    assert integrity.content_id(envelope, 'content_id') == model['content_id']
    assert model['path'] != 'docs/vulkan_composed_matmul_coverage.json'  # history is never the active model
    return envelope


def assert_archive_present(root, pointer):
    integrity = importlib.import_module('tools.vulkan_bootstrap_integrity')
    predecessor = pointer['migration']['predecessor']
    path = Path(root) / predecessor['path']
    assert predecessor['path'] == f"docs/vulkan_bootstrap_archive/{predecessor['sha256']}.json"
    assert path.is_file(), 'predecessor archive missing'
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == predecessor['sha256'] and len(raw) == predecessor['size']
    assert integrity.strict_json(raw)['schema_version'] == 1  # authentic legacy bytes, not an active pointer
    assert path != Path(root) / CANONICAL_POINTER


def test_canonical_pointer_is_the_published_schema_2_current_pointer():
    pointer = canonical_pointer(ROOT)
    assert set(pointer) == {'schema_version', 'migration', 'current', 'selections', 'publication_observations'}
    assert pointer['migration']['kind'] == 'authenticated-bootstrap-model-envelope'
    assert pointer['current']['epoch']['path'] == 'docs/vulkan_current_qualification.json'


def test_canonical_pointer_references_a_present_immutable_model_envelope():
    envelope = assert_envelope_present(ROOT, canonical_pointer(ROOT))
    pointer = canonical_pointer(ROOT)
    assert envelope['epoch'] == pointer['current']['epoch']
    assert envelope['build_receipt_digest'] == pointer['current']['build_receipt_digest']
    assert set(envelope['captures']) == {'async', 'sync'}
    assert len(envelope['document']['records']) == 18


def test_canonical_predecessor_archive_is_present_and_raw_hash_addressed():
    assert_archive_present(ROOT, canonical_pointer(ROOT))


def test_canonical_pointer_passes_standing_integrity_and_resolves_the_active_model():
    from tools import vulkan_bootstrap_integrity as integrity
    document = integrity.resolve_active_model(ROOT)  # pure: no backend, no CPU replay
    assert sorted(document) == ['records', 'schema_version'] and len(document['records']) == 18


def test_canonical_historical_lineage_files_remain_present_beside_the_current_pointer():
    pointer = canonical_pointer(ROOT)
    for name in HISTORICAL_LINEAGE_FILES:
        assert (ROOT / name).is_file(), name
    assert pointer['current']['model']['path'] not in HISTORICAL_LINEAGE_FILES
    assert set(pointer['migration']['predecessor']['outputs']) == set(HISTORICAL_LINEAGE_FILES)


def test_synthetic_presence_assertions_accept_a_complete_candidate_root(candidate_fixture):
    root, candidate = candidate_fixture
    pointer = canonical_pointer(root)
    assert_envelope_present(root, pointer)
    assert_archive_present(root, pointer)


@pytest.mark.parametrize('fault', ['pointer-missing', 'schema-1-pointer', 'envelope-missing',
                                   'envelope-altered', 'archive-missing', 'archive-altered'])
def test_synthetic_presence_assertions_reject_each_fault(candidate_fixture, fault):
    root, candidate = candidate_fixture
    pointer = candidate.pointer
    envelope_path = root / pointer['current']['model']['path']
    archive_path = root / pointer['migration']['predecessor']['path']
    if fault == 'pointer-missing':
        (root / CANONICAL_POINTER).unlink()
    elif fault == 'schema-1-pointer':
        (root / CANONICAL_POINTER).write_bytes(candidate.predecessor)
    elif fault == 'envelope-missing':
        envelope_path.unlink()
    elif fault == 'envelope-altered':
        envelope_path.write_bytes(envelope_path.read_bytes() + b' ')
    elif fault == 'archive-missing':
        archive_path.unlink()
    else:
        archive_path.write_bytes(archive_path.read_bytes() + b' ')
    with pytest.raises(AssertionError):
        loaded = canonical_pointer(root)
        assert_envelope_present(root, loaded)
        assert_archive_present(root, loaded)
