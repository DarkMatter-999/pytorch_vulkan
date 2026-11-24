"""CPU-only protocol proof; leaf doubles never import Torch or the backend."""
import ast
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from tools.vulkan_evidence_common import digest, file_sha, hashes
from tools import vulkan_build_receipt as receipts, vulkan_epoch as epochs

ROOT = Path(__file__).resolve().parents[2]
IDS = tuple('g3.' + s for s in ('mixed-down-up', 'mixed-input-shared', 'mse-parameter-hvp',
    'mutation-down', 'mutation-input', 'mutation-shared', 'output-first', 'sgd-none', 'sgd-zero'))


def encoded(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    from tools import vulkan_model_capture as capture
    root = tmp_path / 'repo'
    root.mkdir()
    # Tests live below the real excluded execution workspace. Read-only
    # check-ignore discovers that parent repository; no fixture git writes.
    for rel in capture.CAPTURE_PATHS_V1:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel)
    # Production wire shape only; never execute this authority's validators.
    authority = json.loads((ROOT / 'docs/vulkan_current_qualification.json').read_bytes())
    receipt = authority['build_receipt']
    for rel in receipt['inputs']:
        leaf = root / rel
        leaf.parent.mkdir(parents=True, exist_ok=True)
        if not leaf.exists(): leaf.write_text(rel)
    receipt['inputs'] = hashes(root, receipt['inputs'])
    package = root / 'build/pytorch_vulkan/__init__.py'
    extension = package.with_name('_C.so')
    package.parent.mkdir(parents=True)
    package.write_bytes(b'package')
    extension.write_bytes(b'extension')
    receipt.update(source_root=str(root), build_dir=str(package.parent.parent))
    receipt['package_source'].update(path=str(package), sha256=file_sha(package))
    receipt['extension'].update(path=str(extension), sha256=file_sha(extension), size=9)
    receipt['digest'] = digest({k: v for k, v in receipt.items() if k != 'digest'})
    environment = authority['environment']
    modes = {}
    for mode in ('async', 'sync'):
        runtime = {**environment, 'execution_mode': mode, 'extension_path': str(extension),
                   'extension_sha256': file_sha(extension), 'checkout_head': 'a' * 40}
        family = {'controls': hashes(root, ['tests/python/composed_matmul_cases.py']),
                  'inventory': [], 'records': {}, 'record_digests': {}}
        bundle = {'schema_version': 1, 'mode': mode, 'receipt_digest': receipt['digest'],
                  'environment': environment, 'runtime_identity': runtime, 'command': [],
                  'families': {name: copy.deepcopy(family) for name in epochs.MODE_FAMILIES[mode]}}
        bundle['digest'] = digest(bundle)
        modes[mode] = bundle
    epoch = epochs.assemble(receipt, modes)
    path = root / 'docs/vulkan_current_qualification.json'
    path.parent.mkdir()
    path.write_bytes(encoded(epoch))
    events = []
    state = {'registered': False, 'verified': False, 'mutate': lambda d: None}
    real_verify = receipts.verify_loaded

    def validate_receipt(r, actual_root, *, release=False):
        assert r == epoch['build_receipt'] and actual_root == root and release
        assert os.environ['VULKAN_EVIDENCE_RELEASE'] == '1'
        assert state.get('samples') == 1
        events.append('receipt')
        return {'artifact': 'verified'}

    def verify(r, extension_file, package_file):
        real_verify(r, extension_file, package_file)
        state['verified'] = True
        events.append('loaded')

    def validate_epoch(actual_root, actual_epoch, *, release=False):
        # A full history/semantic leaf doing backward, not just helper imports.
        assert state['registered'] and state['verified'], 'backward before bootstrap'
        assert release and actual_root == root and actual_epoch == epoch
        assert os.environ['VULKAN_EVIDENCE_RELEASE'] == '1'
        events.append('epoch-backward')
        return {}

    def models(device='vk:0', root=root):
        assert events[-1] == 'runtime' and state['verified']
        events.append('capture')
        mode = wrapper._C.execution_mode()
        runtime = copy.deepcopy(epoch['modes'][mode]['runtime_identity'])
        doc = {'schema_version': 1, 'records': {name + '.' + mode: {
            'scenario': {'id': name}, 'fixture': {}, 'metadata': {}, 'cpu': {}, 'vulkan': {},
            'fd': None, 'phases': {}, 'counters': [], 'runtime_identity': runtime,
            'source_identity': hashes(root, capture.MODEL_SOURCE_PATHS_V1)} for name in IDS}}
        state['mutate'](doc)
        return doc

    wrapper = types.SimpleNamespace(__file__=str(package), _C=types.SimpleNamespace(
        __file__=str(extension), execution_mode=lambda: state.get('reported_mode_override', state['loaded_mode'])))

    def runtime(root):
        events.append('runtime')
        return copy.deepcopy(epoch['modes'][wrapper._C.execution_mode()]['runtime_identity'])

    modules = {'pytorch_vulkan': wrapper,
        'composed_matmul_evidence': types.SimpleNamespace(SOURCE_IDENTITY_PATHS=capture.MODEL_SOURCE_PATHS_V1,
            capture_composed_evidence=models),
        'vector_matmul_capability_evidence': types.SimpleNamespace(runtime_identity=runtime)}
    original_import = importlib.import_module

    def importing(name, *args):
        if name == 'pytorch_vulkan':
            assert events == ['receipt']
            # Match source-established backend initialization: only "0" selects
            # sync; snapshot at registration so env mutation cannot change it.
            state['loaded_mode'] = 'sync' if os.environ.get('PYTORCH_VULKAN_ASYNC_EXECUTION') == '0' else 'async'
            state['registered'] = True
            events.append('wrapper')
        return modules[name] if name in modules else original_import(name, *args)

    monkeypatch.setattr(receipts, 'validate_receipt', validate_receipt)
    monkeypatch.setattr(receipts, 'verify_loaded', verify)
    monkeypatch.setattr(epochs, 'validate_epoch', validate_epoch)
    real_sample = capture.capture_dependencies
    def sample(root):
        state['samples'] = state.get('samples', 0) + 1
        return real_sample(root)
    monkeypatch.setattr(capture, 'capture_dependencies', sample)
    monkeypatch.setattr(importlib, 'import_module', importing)
    for name, module in modules.items(): monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '1')
    monkeypatch.delenv('VULKAN_ASYNC_EXECUTION', raising=False)
    monkeypatch.delenv('VULKAN_EVIDENCE_RELEASE', raising=False)
    monkeypatch.chdir(root)

    def run(mode='async', output=None, argv=None, cwd=None):
        output = output or root / '.superpowers' / mode
        command = [sys.executable, str(root / 'tools/capture_vulkan_model_evidence.py'),
                   '--epoch', str(path), '--mode', mode, '--device', 'vk:0', '--output', str(output)]
        return capture.capture_attempt(root, path, mode, 'vk:0', output,
            argv=command if argv is None else argv, cwd=cwd or root)

    return types.SimpleNamespace(**locals())


def test_wrapper_first_success_and_wire(protocol):
    p = protocol
    result = p.run()
    assert p.events == ['receipt', 'wrapper', 'loaded', 'epoch-backward', 'runtime', 'capture', 'runtime', 'loaded']
    out = p.root / '.superpowers/async'
    assert json.loads((out / 'receipt.json').read_bytes()) == result
    assert result['outputs'] == {'models.json': hashlib.sha256((out / 'models.json').read_bytes()).hexdigest()}
    doc = json.loads((out / 'models.json').read_bytes())
    assert set(doc['records']) == {name + '.async' for name in IDS}
    assert result['record_digests'] == {key: digest(value) for key, value in doc['records'].items()}
    assert 'VULKAN_EVIDENCE_RELEASE' not in os.environ
    assert p.state['samples'] == 2
    assert set(result) == {'schema_version', 'entry_point', 'mode', 'device', 'argv', 'cwd', 'interpreter',
        'requested_async_execution', 'epoch', 'build_receipt_digest', 'package', 'extension', 'environment',
        'runtime_identity', 'dependencies_before', 'dependencies_after', 'outputs', 'record_digests'}


@pytest.mark.parametrize('mode', ['async', 'sync'])
@pytest.mark.parametrize('case', ['real-name-only', 'alias-only', 'wrong-real-with-alias', 'real-setting-after-start'])
def test_canonical_backend_execution_setting(protocol, mode, case):
    p = protocol
    requested = '1' if mode == 'async' else '0'
    opposite = '0' if mode == 'async' else '1'
    p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', requested)
    p.monkeypatch.delenv('VULKAN_ASYNC_EXECUTION', raising=False)
    if case != 'real-name-only': p.monkeypatch.setenv('VULKAN_ASYNC_EXECUTION', requested)
    if case == 'alias-only': p.monkeypatch.delenv('PYTORCH_VULKAN_ASYNC_EXECUTION')
    if case == 'wrong-real-with-alias': p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', opposite)
    if case == 'real-setting-after-start':
        def mutate(document):
            p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', opposite)
        p.state['mutate'] = mutate
    if case == 'real-name-only':
        result = p.run(mode)
        assert result['mode'] == result['runtime_identity']['execution_mode'] == mode
        assert result['requested_async_execution'] == requested
        assert 'VULKAN_ASYNC_EXECUTION' not in os.environ
    else:
        with pytest.raises(ValueError): p.run(mode)
        assert not (p.root / '.superpowers' / mode / 'receipt.json').exists()
        if case == 'real-setting-after-start':
            # Snapshot-mode fake stays in the requested loaded mode. Only the
            # final canonical env guard can detect this particular mutation.
            assert p.state['loaded_mode'] == mode
            assert p.events[-3:] == ['capture', 'runtime', 'loaded']
        else:
            assert not p.state['registered']
            assert not p.events


@pytest.mark.parametrize('fault', ['missing', 'extra', 'scenario', 'crossmode', 'runtime', 'source',
    'dependency', 'epoch', 'package', 'extension', 'partial', 'environment', 'actual-mode'])
def test_failed_capture_never_receipts(protocol, fault):
    p = protocol
    def damage(doc):
        records = doc['records']
        first = next(iter(records))
        if fault == 'missing': records.pop(first)
        if fault == 'extra': records['g3.fabricated.async'] = copy.deepcopy(records[first])
        if fault == 'scenario': records[first]['scenario']['id'] = 'g3.fabricated'
        if fault == 'crossmode': doc['records'] = {key.replace('.async', '.sync'): val for key, val in records.items()}
        if fault == 'runtime': records[first]['runtime_identity']['driver'] = 'wrong'
        if fault == 'source': records[first]['source_identity'] = {}
        if fault == 'dependency': (p.root / 'tests/python/composed_matmul_cases.py').write_text('changed')
        if fault == 'epoch': p.path.write_bytes(encoded(p.epoch) + b' ')
        if fault == 'package': p.package.write_bytes(b'changed')
        if fault == 'extension': p.extension.write_bytes(b'changed')
        if fault == 'partial':
            (p.root / '.superpowers/async/partial.txt').write_text('diagnostic')
            raise RuntimeError('partial')
    if fault == 'environment': p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '0')
    if fault == 'actual-mode': p.state['reported_mode_override'] = 'sync'
    p.state['mutate'] = damage
    with pytest.raises((ValueError, RuntimeError)): p.run()
    out = p.root / '.superpowers/async'
    assert not (out / 'receipt.json').exists()
    if fault != 'environment': assert out.is_dir()
    if fault == 'partial': assert (out / 'partial.txt').read_text() == 'diagnostic'


@pytest.mark.parametrize('fault', ['cwd', 'argv', 'outside', 'existing', 'symlink', 'traversal'])
def test_entrypoint_rejects_unsafe_attempts(protocol, fault):
    p = protocol
    kwargs = {}
    if fault == 'cwd': kwargs['cwd'] = p.root.parent
    if fault == 'argv': kwargs['argv'] = ['wrong']
    if fault == 'outside': kwargs['output'] = p.root / 'not-excluded'
    if fault == 'existing': (p.root / '.superpowers/async').mkdir(parents=True)
    if fault == 'symlink': (p.root / '.superpowers').symlink_to(p.tmp_path, target_is_directory=True)
    if fault == 'traversal': kwargs['output'] = p.root / '.superpowers/../.superpowers/async'
    with pytest.raises(ValueError): p.run(**kwargs)
    assert not p.events


def test_inventory_and_import_boundary():
    from tools import vulkan_model_capture as capture, vulkan_bootstrap_integrity as integrity
    ns = {}
    for filename, names in [('composed_evidence_common.py', {'DEPENDENCIES'}),
                            ('composed_matmul_cases.py', {'COMPOSED_MATMUL_SCENARIOS'}),
                            ('composed_matmul_evidence.py', {'SOURCE_IDENTITY_PATHS', 'REQUIRED_SCENARIOS'})]:
        tree = ast.parse((ROOT / 'tests/python' / filename).read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), ns)
    assert set(capture.MODEL_SOURCE_PATHS_V1) == set(ns['SOURCE_IDENTITY_PATHS'])
    assert capture.MODEL_INVENTORY_V1 == IDS == integrity.MODEL_INVENTORY_V1
    assert capture.MODEL_INVENTORY_V1 == tuple(sorted(ns['REQUIRED_SCENARIOS']))
    assert set(capture.CAPTURE_PATHS_V1) == set(ns['SOURCE_IDENTITY_PATHS']) | integrity.MODEL_EXECUTION_PATHS_V1
    assert not set(capture.CAPTURE_PATHS_V1) & integrity.ADMINISTRATIVE_PATHS
    # Include transitive tools imports and function-local full-preflight imports.
    for filename in ('vulkan_model_capture.py', 'capture_vulkan_model_evidence.py',
        'vulkan_build_receipt.py', 'vulkan_evidence_common.py', 'vulkan_epoch.py',
        'vulkan_evidence_ledger.py', 'validate_vulkan_capabilities.py',
        'vulkan_capability_declarations.py', 'vulkan_reduction_publication.py'):
        tree = ast.parse((ROOT / 'tools' / filename).read_text())
        modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                   and node.module and node.module.startswith('tools.')}
        modules |= {'tools.' + alias.name for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) and node.module == 'tools' for alias in node.names}
        modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names if alias.name.startswith('tools.')}
        modules |= {node.args[0].value for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == 'import_module'
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str) and node.args[0].value.startswith('tools.')}
        assert modules <= capture.TOOL_IMPORT_CLASSIFICATION.keys()
        assert not modules & {'tools.vulkan_model_qualification', 'tools.vulkan_bootstrap_integrity'}
        for name in modules:
            kind, reason = capture.TOOL_IMPORT_CLASSIFICATION[name]
            assert reason and kind in ('measured', 'administrative')
            assert (name.replace('.', '/') + '.py' in capture.CAPTURE_PATHS_V1) == (kind == 'measured')


def test_assembly_binds_unchanged_outputs(protocol):
    from tools.vulkan_model_qualification import assemble_model_envelope
    p = protocol
    p.run()
    p.events.clear()
    p.state.update(registered=False, verified=False, samples=0)
    p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '0')
    p.run('sync')
    before = {mode: (p.root / '.superpowers' / mode / 'models.json').read_bytes() for mode in ('async', 'sync')}
    envelope = assemble_model_envelope(p.root, p.epoch, p.root / '.superpowers/async', p.root / '.superpowers/sync')
    assert len(envelope['document']['records']) == 18
    assert envelope['content_id'] == digest({key: val for key, val in envelope.items() if key != 'content_id'})
    for mode in ('async', 'sync'):
        selected = {key: val for key, val in envelope['document']['records'].items() if key.endswith('.' + mode)}
        assert encoded({'schema_version': 1, 'records': selected}) == before[mode]
    with pytest.raises(ValueError):
        assemble_model_envelope(p.root, p.epoch, p.root / '.superpowers/sync', p.root / '.superpowers/async')


@pytest.mark.parametrize('kind', ['package-path', 'extension-path', 'package-hash', 'extension-hash'])
def test_unchanged_loaded_enforcement(protocol, kind):
    p = protocol
    identity = 'package_source' if kind.startswith('package') else 'extension'
    if kind.endswith('path'):
        old = Path(p.receipt[identity]['path'])
        other = old.with_name('other-' + old.name)
        other.write_bytes(old.read_bytes())
        if identity == 'package_source': p.wrapper.__file__ = str(other)
        else: p.wrapper._C.__file__ = str(other)
    else: Path(p.receipt[identity]['path']).write_bytes(b'wrong-hash')
    with pytest.raises(ValueError): p.run()
    assert not (p.root / '.superpowers/async/receipt.json').exists()


def test_cli_help_is_backend_independent():
    result = subprocess.run([sys.executable, str(ROOT / 'tools/capture_vulkan_model_evidence.py'), '--help'],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--epoch' in result.stdout


@pytest.mark.parametrize('warm', [False, True])
def test_task4_importing_qualification_is_not_backend_bootstrap(warm):
    program = '''import builtins, importlib, importlib.abc, sys, types
forbidden=('torch','pytorch_vulkan','composed_matmul_evidence','tools.validate_vulkan_capabilities')
if sys.argv[1]=='warm':
    for name in forbidden: sys.modules[name]=types.ModuleType(name)
def check(name):
    assert not any(name==p or name.startswith(p+'.') for p in forbidden),name
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,*args): check(name)
sys.meta_path.insert(0,Block())
old=builtins.__import__
def guarded(name,*a,**kw):
    check(name)
    return old(name,*a,**kw)
builtins.__import__=guarded
from tools.vulkan_model_qualification import validate_offline,qualify_live
assert callable(validate_offline) and callable(qualify_live)
'''
    result = subprocess.run([sys.executable, '-c', program, 'warm' if warm else 'cold'],
        env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1'),
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('fault', ['epoch-id', 'control', 'receipt-failure'])
def test_preflight_fails_before_registration(protocol, fault):
    p = protocol
    if fault == 'epoch-id':
        changed = copy.deepcopy(p.epoch)
        changed['epoch_id'] = '0' * 64
        p.path.write_bytes(encoded(changed))
    elif fault == 'control':
        (p.root / 'tests/python/composed_matmul_cases.py').write_text('stale')
    else:
        def reject(*args, **kwargs): raise ValueError('bad receipt')
        p.monkeypatch.setattr(receipts, 'validate_receipt', reject)
    with pytest.raises(ValueError): p.run()
    assert not p.state['registered']
    assert not (p.root / '.superpowers/async/receipt.json').exists()


@pytest.mark.parametrize('fault', ['runtime-provider', 'build-input', 'environment-after', 'source-inventory',
    'malformed-runtime', 'write-models', 'write-receipt', 'sync-receipt', 'build-new-input', 'new-family-control'])
def test_final_checks_and_write_failures(protocol, fault):
    p = protocol
    if fault == 'runtime-provider':
        def wrong_runtime(root):
            p.events.append('runtime')
            return {**p.epoch['modes']['async']['runtime_identity'], 'hardware': 'other'}
        p.modules['vector_matmul_capability_evidence'].runtime_identity = wrong_runtime
    elif fault == 'source-inventory':
        p.modules['composed_matmul_evidence'].SOURCE_IDENTITY_PATHS = ('fictional',)
    elif fault.startswith('write-'):
        original = p.capture._write
        def fail(path, raw):
            if path.name == ('models.json' if fault == 'write-models' else 'receipt.pending.json'):
                raise OSError('synthetic disk failure')
            return original(path, raw)
        p.monkeypatch.setattr(p.capture, '_write', fail)
    elif fault == 'sync-receipt':
        original = p.capture._sync_directory
        def fail(path):
            if (path / 'receipt.json').exists(): raise OSError('synthetic fsync failure')
            return original(path)
        p.monkeypatch.setattr(p.capture, '_sync_directory', fail)
    else:
        def damage(doc):
            if fault in ('build-new-input', 'new-family-control'):
                (p.root / ('src/new.cpp' if fault == 'build-new-input' else 'tests/python/fresh_helper.py')).write_text('new')
            elif fault == 'build-input':
                rel = next(rel for rel in p.receipt['inputs'] if rel not in p.capture.CAPTURE_PATHS_V1)
                (p.root / rel).write_text('changed input')
            elif fault == 'environment-after': p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '0')
            else: next(iter(doc['records'].values()))['runtime_identity']['checkout_head'] = 'bad'
        p.state['mutate'] = damage
    with pytest.raises((ValueError, OSError)): p.run()
    assert not (p.root / '.superpowers/async/receipt.json').exists()
    assert (p.root / '.superpowers/async/failure.json').exists()


@pytest.mark.parametrize('fault', ['outputs', 'digests', 'dependencies', 'inventory', 'artifact', 'epoch', 'same'])
def test_assembly_rejects_coordinated_forgery(protocol, fault):
    from tools.vulkan_model_qualification import assemble_model_envelope
    p = protocol
    p.run()
    p.events.clear()
    p.state.update(registered=False, verified=False, samples=0)
    p.monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '0')
    p.run('sync')
    attempt = p.root / '.superpowers/sync'
    receipt = json.loads((attempt / 'receipt.json').read_bytes())
    if fault == 'outputs': receipt['outputs']['models.json'] = '0' * 64
    if fault == 'digests': receipt['record_digests'] = {k: '0' * 64 for k in receipt['record_digests']}
    if fault == 'dependencies':
        for key in ('dependencies_before', 'dependencies_after'): receipt[key]['fictional.py'] = 'a' * 64
    if fault == 'inventory':
        doc = json.loads((attempt / 'models.json').read_bytes())
        doc['records']['g3.fabricated.sync'] = doc['records'].pop('g3.sgd-none.sync')
        doc['records']['g3.fabricated.sync']['scenario']['id'] = 'g3.fabricated'
        (attempt / 'models.json').write_bytes(encoded(doc))
        receipt['outputs']['models.json'] = file_sha(attempt / 'models.json')
        receipt['record_digests'] = {key: digest(val) for key, val in doc['records'].items()}
    if fault == 'artifact': receipt['extension']['sha256'] = 'b' * 64
    if fault == 'epoch': receipt['epoch']['sha256'] = 'c' * 64
    (attempt / 'receipt.json').write_bytes(encoded(receipt))
    with pytest.raises(ValueError):
        assemble_model_envelope(p.root, p.epoch, p.root / '.superpowers/async',
                                p.root / '.superpowers/async' if fault == 'same' else attempt)


@pytest.mark.parametrize('mode', ['async', 'sync'])
@pytest.mark.parametrize('fault', ['none', 'argv-order', 'cwd', 'partial', 'environment',
    'obsolete-alias-only', 'wrong-real-with-alias', 'environment-after'])
def test_actual_cli_wiring_with_cpu_leaf_runner(protocol, fault, mode):
    p = protocol
    script = p.root / 'tools/capture_vulkan_model_evidence.py'
    script.write_bytes((ROOT / 'tools/capture_vulkan_model_evidence.py').read_bytes())
    # The child executes the actual CLI; only external/runtime leaves are fake.
    runner = p.tmp_path / 'runner.py'
    runner.write_text('''import sys, json, types, runpy, importlib, os
from pathlib import Path
from tools import vulkan_build_receipt as r, vulkan_epoch as e, vulkan_model_capture as c
root=Path(sys.argv[1]); fault=sys.argv[2]; mode=sys.argv[3]
epoch=json.loads((root/c.EPOCH_PATH).read_bytes()); receipt=epoch['build_receipt']
state={'registered':False,'verified':False}
def validate_receipt(receipt, root, *, release=False):
    assert release and not state['registered'] and os.environ['VULKAN_EVIDENCE_RELEASE']=='1'
r.validate_receipt=validate_receipt
original=r.verify_loaded
def loaded(*args):
    original(*args); state['verified']=True
r.verify_loaded=loaded
def full(root, epoch, *, release=False):
    assert state['registered'] and state['verified'] and release
e.validate_epoch=full
def runtime_identity(root):
    return epoch['modes'][state['loaded_mode']]['runtime_identity']
wrapper=types.SimpleNamespace(__file__=receipt['package_source']['path'], _C=types.SimpleNamespace(
    __file__=receipt['extension']['path'],execution_mode=lambda:state['loaded_mode']))
def models(device, root):
    assert state['verified'] and os.environ['VULKAN_EVIDENCE_RELEASE']=='1'
    if fault=='partial': raise RuntimeError('partial stub capture')
    if fault=='environment-after': os.environ['PYTORCH_VULKAN_ASYNC_EXECUTION']='0' if mode=='async' else '1'
    return {'schema_version':1,'records':{name+'.'+state['loaded_mode']:{'scenario':{'id':name},
        'runtime_identity':runtime_identity(root),'source_identity':c.hashes(root,c.MODEL_SOURCE_PATHS_V1)} for name in c.MODEL_INVENTORY_V1}}
modules={'pytorch_vulkan':wrapper,'composed_matmul_evidence':types.SimpleNamespace(
    SOURCE_IDENTITY_PATHS=c.MODEL_SOURCE_PATHS_V1,capture_composed_evidence=models),
    'vector_matmul_capability_evidence':types.SimpleNamespace(runtime_identity=runtime_identity)}
real=importlib.import_module
def importing(name,*args):
    if name=='pytorch_vulkan':
        state['loaded_mode']='sync' if os.environ.get('PYTORCH_VULKAN_ASYNC_EXECUTION')=='0' else 'async'
        state['registered']=True
    return modules[name] if name in modules else real(name,*args)
importlib.import_module=importing
sys.modules.update(modules)
script=root/'tools/capture_vulkan_model_evidence.py'; output=root/'.superpowers/cli'
sys.argv=[str(script),'--epoch',str(root/c.EPOCH_PATH),'--mode',mode,'--device','vk:0','--output',str(output)]
if fault=='argv-order': sys.argv[1:5]=['--mode',mode,'--epoch',str(root/c.EPOCH_PATH)]
runpy.run_path(str(script),run_name='__main__')
''')
    requested = '1' if mode == 'async' else '0'
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTORCH_VULKAN_ASYNC_EXECUTION=requested)
    env.pop('VULKAN_ASYNC_EXECUTION', None)
    if fault in ('environment', 'wrong-real-with-alias'):
        env['PYTORCH_VULKAN_ASYNC_EXECUTION'] = '0' if mode == 'async' else '1'
    if fault == 'obsolete-alias-only': env.pop('PYTORCH_VULKAN_ASYNC_EXECUTION')
    if fault in ('obsolete-alias-only', 'wrong-real-with-alias', 'environment-after'):
        env['VULKAN_ASYNC_EXECUTION'] = requested
    result = subprocess.run([sys.executable, str(runner), str(p.root), fault, mode],
        cwd=p.root.parent if fault == 'cwd' else p.root, env=env, capture_output=True, text=True)
    success = p.root / '.superpowers/cli/receipt.json'
    if fault == 'none':
        assert result.returncode == 0, result.stderr
        receipt = json.loads(success.read_bytes())
        assert receipt['mode'] == mode
        assert receipt['requested_async_execution'] == requested
        assert receipt['runtime_identity']['execution_mode'] == mode
    else:
        assert result.returncode != 0
        assert not success.exists()


def test_existing_counter_reset_remains_after_fixture_reads():
    tree = ast.parse((ROOT / 'tests/python/composed_matmul_evidence.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'capture_composed_case')
    calls = [(n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id, n.lineno)
             for n in ast.walk(function) if isinstance(n, ast.Call)
             and isinstance(n.func, (ast.Attribute, ast.Name))]
    reset = next(line for name, line in calls if name == 'reset_execution_counters')
    assert all(line < reset for name, line in calls if name in ('fixture', 'model_reference'))
    assert all(line > reset for name, line in calls if name in ('training_steps', 'mutation_case', 'model_graph'))


def test_administrative_changes_do_not_expand_model_freshness(protocol):
    p = protocol
    before = p.capture.capture_dependencies(p.root)
    for rel in ('tools/vulkan_bootstrap_integrity.py', 'tools/vulkan_model_qualification.py',
                'tools/run_vulkan_qualification.py', 'tools/vulkan_epoch.py'):
        (p.root / rel).write_text('administrative checker edit')
    assert p.capture.capture_dependencies(p.root) == before
    (p.root / 'tools/vulkan_model_capture.py').write_text('measured edit')
    after = p.capture.capture_dependencies(p.root)
    assert {key for key in before if before[key] != after[key]} == {'tools/vulkan_model_capture.py'}


@pytest.mark.parametrize('raw', [b'{"a":1,"a":2}', b'{"a":{"x":1,"x":2}}',
    b'{"a":NaN}', b'{"a":Infinity}', b'[]', b'{"a":"\xff"}'])
def test_malformed_epoch_json_has_no_success_marker(protocol, raw):
    p = protocol
    p.path.write_bytes(raw)
    with pytest.raises((ValueError, UnicodeError)): p.run()
    assert not p.events
    assert not (p.root / '.superpowers/async/receipt.json').exists()


def test_capture_import_and_help_do_not_import_torch_or_backend():
    code = '''import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in ('torch','pytorch_vulkan'): raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
import tools.vulkan_model_capture
import runpy
sys.argv=['capture_vulkan_model_evidence.py','--help']
runpy.run_path('tools/capture_vulkan_model_evidence.py',run_name='__main__')
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_ignore_rule_failure_is_not_bypassed(protocol):
    p = protocol
    original = subprocess.run
    def reject(command, *args, **kwargs):
        if command[:2] == ['git', 'check-ignore']:
            return subprocess.CompletedProcess(command, 1)
        return original(command, *args, **kwargs)
    p.monkeypatch.setattr(subprocess, 'run', reject)
    with pytest.raises(ValueError, match='git-excluded'): p.run()
    assert not p.events


class _TorchVersionLike(str):
    """Stands in for torch.torch_version.TorchVersion, a ``str`` subclass.

    runtime_identity() returns torch.__version__ unconverted, so a live value is
    not exactly ``str`` while the JSON-loaded epoch copy is.
    """


def _runtime_sample(mode='async'):
    runtime = {
        'checkout_head': 'a' * 40, 'device': 'vk:0', 'driver': 'radv Mesa 0.0-test',
        'execution_mode': mode, 'extension_path': '/abs/pytorch_vulkan/_C.so',
        'extension_sha256': 'b' * 64, 'hardware': 'test gpu',
        'pytorch_git_revision': 'c' * 40, 'pytorch_version': '2.4.0+cpu',
        'vulkan_api_version': '1.4.0', 'vulkan_instance_version': '1.4.0',
    }
    return runtime, {'extension': {'sha256': 'b' * 64}}


def _check_runtime(p, actual, expected, receipt, mode='async'):
    environment = {k: expected[k] for k in p.capture.ENVIRONMENT_KEYS}
    return p.capture._runtime(actual, expected, environment, mode, receipt)


def test_live_str_subclass_runtime_value_is_accepted(protocol):
    expected, receipt = _runtime_sample()
    live = {**expected, 'pytorch_version': _TorchVersionLike('2.4.0+cpu')}
    assert type(live['pytorch_version']) is not str
    _check_runtime(protocol, live, expected, receipt)
    # The comparison is on content: the same subclass, as the *expected* side, also works.
    _check_runtime(protocol, expected, live, receipt)
    assert type(live['pytorch_version']) is _TorchVersionLike  # caller's mapping is not mutated


@pytest.mark.parametrize('bad', [7, None, b'2.4.0', '', '   ', _TorchVersionLike(''), _TorchVersionLike('  ')])
def test_runtime_values_must_still_be_nonblank_strings(protocol, bad):
    expected, receipt = _runtime_sample()
    with pytest.raises(ValueError, match='invalid runtime values'):
        _check_runtime(protocol, {**expected, 'pytorch_version': bad}, expected, receipt)


def test_str_subclass_does_not_hide_an_identity_mismatch(protocol):
    expected, receipt = _runtime_sample()
    with pytest.raises(ValueError, match='mismatch'):
        _check_runtime(protocol, {**expected, 'pytorch_version': _TorchVersionLike('9.9.9')}, expected, receipt)
