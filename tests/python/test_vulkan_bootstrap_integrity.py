"""Pure administrative integrity tests; synthetic fixtures are NOT qualification."""
import hashlib
import json
import copy
from pathlib import Path
import subprocess
import sys
import importlib
import os
import pickle
import shutil
import types

import pytest

from tools import vulkan_bootstrap_integrity as integrity
from tools.vulkan_evidence_common import build_closure, family_controls, hashes
from tools.vulkan_epoch import controls_family
from tools.vulkan_evidence_ledger import PIN_KEYS

ROOT = Path(__file__).resolve().parents[2]
REAL_RUN = subprocess.run
SIDECAR = "docs/vulkan_bootstrap_provenance.json"
ORIGIN_SHA = "abe21330aa4e6c95b97d7117654d563f14da6a84e5739902978f371a6ffd96be"


@pytest.fixture
def strict_boundary(candidate_fixture, monkeypatch):
    """Full integrity is real; CPU replay/external/runtime leaves are doubles."""
    from tools import vulkan_model_qualification as qualification
    from tools import vulkan_model_capture as capture, vulkan_epoch as epochs
    from tools import vulkan_build_receipt as receipts
    root, candidate = candidate_fixture
    epoch = json.loads((root / capture.EPOCH_PATH).read_bytes())
    receipt = epoch['build_receipt']
    events = []
    state = {'registered': False, 'loaded': False, 'mode': 'async'}
    original_receipt = receipts.validate_receipt
    original_loaded = receipts.verify_loaded

    def validate_receipt(r, actual_root, *, release=False, **kwargs):
        if kwargs:  # Unchanged, explicitly labeled pure-integrity checks.
            return original_receipt(r, actual_root, release=release, **kwargs)
        assert r == receipt and actual_root == root and release
        assert os.environ['VULKAN_EVIDENCE_RELEASE'] == '1'
        events.append('receipt')
        if state.get('receipt_error'): raise ValueError('external identity forgery')
        return {'artifact': 'verified'}

    def loaded(*args):
        original_loaded(*args)
        assert state['registered']
        state['loaded'] = True
        events.append('loaded')

    def backward(label):
        assert state['registered'] and state['loaded'], 'autograd before wrapper/loaded'
        assert os.environ['VULKAN_EVIDENCE_RELEASE'] == '1'
        events.append(label)
        if state.get('fail') == label: raise ValueError('cpu forgery')

    def full(actual_root, actual_epoch, *, release=False):
        assert actual_root == root and actual_epoch == epoch and release
        backward('epoch')
        # Current ledger bytes, never the publication observation.
        ledger = json.loads((root / 'docs/vulkan_evidence_ledger.json').read_bytes())
        if ledger.get('forged'): raise ValueError('current ledger forgery')
        return {'records': {}}

    def selection(actual_root, *, mode='async', release=False, required=False):
        assert mode == 'async' and release and required
        if not state.get('nested_selection'):
            full(actual_root, epoch, release=release)
        state['selected'] = True
        return {}

    def capabilities(actual_root):
        assert actual_root == root and state['selected']
        backward('manifest-file')
        # Exercise the unchanged public nested release-mode bridge rather than
        # merely inspecting the environment in this capabilities double.
        state['nested_selection'] = True
        try:
            assert epochs.current_coverage(actual_root, required=True) == {}
        finally:
            state['nested_selection'] = False
        manifest = json.loads((root / 'docs/vulkan_capabilities.json').read_bytes())
        if manifest.get('forged'): raise ValueError('current manifest forgery')

    def models(document, actual_root):
        assert document == candidate.envelope['document'] and actual_root == root
        backward('models')
        if state.get('after_models'): state['after_models'](document)

    def live(actual_root, mode):
        assert actual_root == root and mode == state['mode']
        backward('epoch-live')
        return {'mode': mode}

    wrapper = types.SimpleNamespace(__file__=receipt['package_source']['path'],
        _C=types.SimpleNamespace(__file__=receipt['extension']['path'], execution_mode=lambda: state['mode']))
    model_module = types.SimpleNamespace(REQUIRED_SCENARIOS={s: {} for s in capture.MODEL_INVENTORY_V1},
        SOURCE_IDENTITY_PATHS=capture.MODEL_SOURCE_PATHS_V1,
        validate_composed_evidence=models,
        qualify_composed_current_runtime=lambda document, actual_root: backward('models-live'))
    modules = {'pytorch_vulkan': wrapper, 'composed_matmul_evidence': model_module,
        'tools.validate_vulkan_capabilities': types.SimpleNamespace(validate=capabilities)}
    original_import = importlib.import_module
    def importing(name, *args):
        if name == 'pytorch_vulkan':
            assert events[-1] == 'receipt'
            state['registered'] = True
            events.append('wrapper')
        elif name in modules:
            assert state['loaded'], 'semantic import before loaded check'
        return modules[name] if name in modules else original_import(name, *args)
    monkeypatch.setattr(receipts, 'validate_receipt', validate_receipt)
    monkeypatch.setattr(receipts, 'verify_loaded', loaded)
    monkeypatch.setattr(epochs, 'validate_epoch', full)
    monkeypatch.setattr(epochs, 'eligible_records', selection)
    monkeypatch.setattr(epochs, 'live_qualify', live)
    monkeypatch.setattr(importlib, 'import_module', importing)
    monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '1')
    monkeypatch.setenv('VULKAN_EVIDENCE_RELEASE', 'caller-value')
    return types.SimpleNamespace(**locals())


def test_task4_offline_order_counts_and_release_restore(strict_boundary):
    p = strict_boundary
    result = p.qualification.validate_offline(p.root, p.candidate)
    assert p.events == ['receipt', 'wrapper', 'loaded', 'epoch', 'manifest-file', 'models']
    assert result['level'] == 'offline'
    assert result['epoch_id'] == p.epoch['epoch_id']
    assert result['model_content_id'] == p.candidate.envelope['content_id']
    assert result['records'] == {'async': {'mse': 90, 'models': 9}, 'sync': {'mse': 90, 'models': 9}}
    assert result['elapsed_seconds'] >= 0
    assert result['phase_calls'] == {'bootstrap': 1, 'epoch_selection': 1, 'capabilities': 1, 'models': 1}
    assert os.environ['VULKAN_EVIDENCE_RELEASE'] == 'caller-value'


@pytest.mark.parametrize('leaf', ['epoch', 'manifest-file', 'models'])
def test_task4_semantic_forgery_is_not_integrity_success(strict_boundary, leaf):
    p = strict_boundary
    assert integrity.validate_integrity(p.root, p.candidate)['level'] == 'integrity'
    p.state['fail'] = leaf
    with pytest.raises(ValueError, match='cpu forgery'):
        p.qualification.validate_offline(p.root, p.candidate)
    assert os.environ['VULKAN_EVIDENCE_RELEASE'] == 'caller-value'


def test_task4_external_rejection_precedes_wrapper(strict_boundary):
    p = strict_boundary
    p.state['receipt_error'] = True
    with pytest.raises(ValueError, match='external identity forgery'):
        p.qualification.validate_offline(p.root, p.candidate)
    assert p.events == ['receipt']


@pytest.mark.parametrize('inventory', ['scenarios', 'sources'])
def test_task4_semantic_inventory_cannot_be_redefined(strict_boundary, inventory):
    p = strict_boundary
    if inventory == 'scenarios': p.model_module.REQUIRED_SCENARIOS = {'g3.fabricated': {}}
    else: p.model_module.SOURCE_IDENTITY_PATHS = ('fabricated',)
    with pytest.raises(ValueError, match='inventory'):
        p.qualification.validate_offline(p.root, p.candidate)
    assert 'models' not in p.events


@pytest.mark.parametrize('binding', ['source', 'runtime'])
def test_task4_record_bindings_checked_after_semantics(strict_boundary, binding):
    p = strict_boundary
    def change(document):
        record = next(iter(document['records'].values()))
        if binding == 'source': record['source_identity'] = {}
        else: record['runtime_identity']['driver'] = 'wrong'
    p.state['after_models'] = change
    with pytest.raises(ValueError, match='source|runtime'):
        p.qualification.validate_offline(p.root, p.candidate)
    assert p.events[-1] == 'models'


@pytest.mark.parametrize('mode', ['async', 'sync'])
def test_task4_live_only_matching_process(strict_boundary, monkeypatch, mode):
    p = strict_boundary
    p.state['mode'] = mode
    monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '1' if mode == 'async' else '0')
    result = p.qualification.qualify_live(p.root, p.candidate, mode)
    assert result['level'] == 'live' and result['mode'] == mode and result['model_records'] == 9
    assert p.events[-2:] == ['epoch-live', 'models-live']
    assert p.events.index('loaded') < p.events.index('epoch')
    assert os.environ['VULKAN_EVIDENCE_RELEASE'] == 'caller-value'


@pytest.mark.parametrize('fault', ['requested', 'actual', 'invalid'])
def test_task4_live_wrong_mode_never_qualifies(strict_boundary, monkeypatch, fault):
    p = strict_boundary
    if fault == 'requested': monkeypatch.setenv('PYTORCH_VULKAN_ASYNC_EXECUTION', '0')
    if fault == 'actual': p.state['mode'] = 'sync'
    with pytest.raises(ValueError, match='mode|execution'):
        p.qualification.qualify_live(p.root, p.candidate, 'other' if fault == 'invalid' else 'async')
    assert not {'epoch-live', 'models-live', 'epoch'} & set(p.events)


@pytest.mark.parametrize('warm', [False, True])
def test_task4_actual_strict_cli_order_even_with_cached_modules(strict_boundary, monkeypatch, capsys, warm):
    from tools import validate_vulkan_bootstrap_provenance as validator
    p = strict_boundary
    if warm:
        for name, module in p.modules.items(): monkeypatch.setitem(sys.modules, name, module)
    else:
        for name in p.modules: monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(validator, 'ROOT', ROOT)
    # ROOT is the script location for import lookup; canonical authority is the
    # explicit validate_file root passed by main, replaced only at this boundary.
    original = validator.validate_file
    def validate(path, root, **kwargs):
        assert kwargs == {'require_schema': 2, 'level': 'offline'}
        return original(path, p.root, **kwargs)
    monkeypatch.setattr(validator, 'validate_file', validate)
    monkeypatch.setattr(sys, 'argv', ['validator', '--provenance', str(p.root / SIDECAR),
                                    '--require-schema', '2', '--offline'])
    assert validator.main() == 0
    assert json.loads(capsys.readouterr().out)['level'] == 'offline'
    assert p.events == ['receipt', 'wrapper', 'loaded', 'epoch', 'manifest-file', 'models']


@pytest.mark.parametrize('level', ['integrity', 'offline'])
@pytest.mark.parametrize('selection', ['valid-other-forged', 'forged-other-valid', 'valid-other-missing'])
def test_task4_fix1_relative_pointer_retains_cwd_identity(strict_boundary, monkeypatch, level, selection):
    from tools import validate_vulkan_bootstrap_provenance as validator
    p = strict_boundary
    cwd = p.root.parent / 'caller'
    cwd.mkdir()
    requested = copy.deepcopy(p.candidate.pointer)
    other = copy.deepcopy(p.candidate.pointer)
    forged = requested if selection == 'forged-other-valid' else other
    forged['current']['model']['sha256'] = '0' * 64
    (cwd / 'pointer.json').write_bytes(encoded(requested))
    second = p.root / 'pointer.json'
    if selection != 'valid-other-missing': second.write_bytes(encoded(other))
    monkeypatch.chdir(cwd)
    # Actual load_candidate reads/binds the requested file, not a path-text mock.
    if selection == 'forged-other-valid':
        with pytest.raises(ValueError, match='model raw digest mismatch'):
            validator.validate_file('pointer.json', p.root, require_schema=2, level=level)
    else:
        result = validator.validate_file('pointer.json', p.root, require_schema=2, level=level)
        assert result['level'] == level
    assert (cwd / 'pointer.json').read_bytes() == encoded(requested)
    if second.exists(): assert second.read_bytes() == encoded(other)


@pytest.mark.parametrize('level', ['integrity', 'offline'])
def test_task4_fix1_relative_pointer_symlink_stays_rejected(strict_boundary, monkeypatch, level):
    from tools import validate_vulkan_bootstrap_provenance as validator
    p = strict_boundary
    cwd = p.root.parent / 'caller'
    cwd.mkdir()
    (cwd / 'pointer.json').symlink_to(p.root / SIDECAR)
    # A different valid root-relative file must not mask the requested symlink.
    (p.root / 'pointer.json').write_bytes(encoded(p.candidate.pointer))
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError, match='symlink provenance'):
        validator.validate_file('pointer.json', p.root, require_schema=2, level=level)
    assert not p.events


@pytest.mark.parametrize('level', ['integrity', 'offline'])
def test_task4_fix1_output_root_rejected_before_candidate_import(strict_boundary, monkeypatch, level):
    import builtins
    from tools import validate_vulkan_bootstrap_provenance as validator
    p = strict_boundary
    existing = p.root.parent / 'different'
    existing.mkdir()
    alias = p.root.parent / 'authority-alias'
    alias.symlink_to(p.root, target_is_directory=True)
    before = (p.root / SIDECAR).read_bytes()
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        assert name not in {'tools.vulkan_bootstrap_integrity', 'tools.vulkan_model_qualification'}, 'provider import before overlay rejection'
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    for alternate in (existing, p.root.parent / 'missing', alias):
        with pytest.raises(ValueError, match='output_root'):
            validator.validate_file(p.root / SIDECAR, p.root, output_root=alternate, level=level)
    assert not p.events
    assert (p.root / SIDECAR).read_bytes() == before


@pytest.mark.parametrize('level', ['integrity', 'offline'])
def test_task4_fix1_output_root_equivalent_is_accepted(strict_boundary, monkeypatch, level):
    from tools import validate_vulkan_bootstrap_provenance as validator
    p = strict_boundary
    monkeypatch.chdir(p.root.parent)
    before = {path: path.read_bytes() for path in p.root.rglob('*.json')}
    # Path's lexical normalization removes '.', without dereferencing symlinks.
    equivalent = Path(p.root.name) / '.'
    result = validator.validate_file(p.root / SIDECAR, p.root, output_root=equivalent, level=level)
    assert result['level'] == level
    assert {path: path.read_bytes() for path in p.root.rglob('*.json')} == before


@pytest.mark.parametrize('name', ['ledger', 'manifest'])
def test_task4_current_documents_not_publication_snapshots(strict_boundary, name):
    p = strict_boundary
    path = p.root / p.candidate.pointer['publication_observations'][name]['path']
    doc = json.loads(path.read_bytes())
    # Reserialize actual versioned documents, not made-up observation bytes.
    path.write_text(json.dumps(doc, separators=(',', ':')))
    assert integrity.validate_integrity(p.root, p.candidate)['level'] == 'integrity'
    assert p.qualification.validate_offline(p.root, p.candidate)['level'] == 'offline'
    doc['forged'] = True
    path.write_bytes(encoded(doc))
    # Even refreshing explanatory outer descriptor facts cannot bless semantics.
    p.candidate.pointer['publication_observations'][name]['sha256'] = raw_sha(path.read_bytes())
    assert integrity.validate_integrity(p.root, p.candidate)['level'] == 'integrity'
    with pytest.raises(ValueError, match='current ' + name + ' forgery'):
        p.qualification.validate_offline(p.root, p.candidate)


@pytest.mark.parametrize('boundary', ['manifest', 'ledger'])
def test_task4_real_current_semantic_leaf_failure_propagates(candidate_fixture, boundary):
    """Early real semantic rejection, no CPU backward/device work.

    The child first registers and verifies the genuine canonical receipt-owned
    wrapper; only expensive epoch selection and synthetic receipt checks are
    doubled. This is rejection coverage, never synthetic qualification evidence.
    """
    root, candidate = candidate_fixture
    assert integrity.validate_integrity(root, candidate)['level'] == 'integrity'
    path = root / ('docs/vulkan_capabilities.json' if boundary == 'manifest' else 'docs/vulkan_evidence_ledger.json')
    doc = json.loads(path.read_bytes())
    if boundary == 'manifest':
        doc['entries'][0]['status'] = 'fabricated'
    else:
        from tools.vulkan_evidence_ledger import HISTORICAL_FILES
        # Exact genuine historical files allow the real ledger validator to
        # reach the attacked inventory, before any historical CPU subprocess.
        for rel in HISTORICAL_FILES.values():
            payload = (ROOT / rel).read_bytes()
            assert raw_sha(payload) == doc['files'][rel]['sha256']
            write(root, rel, payload)
        group = next(iter(doc['groups'].values()))
        group['records'].pop(next(iter(group['records'])))
    path.write_bytes(encoded(doc))
    assert integrity.validate_integrity(root, candidate)['level'] == 'integrity'
    script = '''import json, sys
from pathlib import Path
from tools import vulkan_build_receipt as receipts
canonical=Path(sys.argv[1]); root=Path(sys.argv[2]); boundary=sys.argv[3]
receipt=json.loads((canonical/'docs/vulkan_current_qualification.json').read_bytes())['build_receipt']
import pytorch_vulkan
receipts.verify_loaded(receipt,pytorch_vulkan._C.__file__,pytorch_vulkan.__file__)
from tools import vulkan_model_qualification as q, vulkan_epoch as epochs
from tools import vulkan_bootstrap_integrity as integrity
from tools import validate_vulkan_capabilities as capabilities
from tools import vulkan_evidence_ledger as ledger
candidate=integrity.load_candidate(root)
# Full structure/artifact bindings were exercised in the parent; these doubles
# isolate real current-file semantic leaves from synthetic epoch CPU replays.
q.validate_integrity=lambda *a: None
receipts.validate_receipt=lambda *a,**kw: None
receipts.verify_loaded=lambda *a: None
def select(*args,**kwargs):
    assert kwargs=={'release':True,'required':True}
    if boundary=='ledger': ledger.verify_ledger(root, frozen=False)
    return {}
epochs.eligible_records=select
try: q.validate_offline(root,candidate)
except ValueError as e:
    expected="entries[0].status: unknown value 'fabricated'" if boundary=='manifest' else 'record set differs from ledger'
    assert expected in str(e), str(e)
    print(json.dumps({'rejection':str(e),'loaded_extension':pytorch_vulkan._C.__file__}))
else: raise AssertionError('forged current authority accepted')
'''
    receipt = json.loads((ROOT / 'docs/vulkan_current_qualification.json').read_bytes())['build_receipt']
    build = Path(receipt['build_dir'])
    assert build.is_absolute() and build.is_dir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join((str(build), str(ROOT), str(ROOT / 'tests/python'))))
    result = REAL_RUN([sys.executable, '-c', script, str(ROOT), str(root), boundary],
                      env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    observation = json.loads(result.stdout)
    assert observation['loaded_extension'] == receipt['extension']['path']


def test_task4_budget_stop_restores_environment(strict_boundary, monkeypatch):
    p = strict_boundary
    clock = iter([0, 0, 241, 241])
    monkeypatch.setattr(p.qualification.time, 'monotonic', lambda: next(clock))
    with pytest.raises(ValueError, match='240 seconds; STOP'):
        p.qualification.validate_offline(p.root, p.candidate)
    assert os.environ['VULKAN_EVIDENCE_RELEASE'] == 'caller-value'
    assert 'epoch' not in p.events


@pytest.mark.parametrize('api,final_work', [
    ('offline', 'bindings'), ('live', 'mode'), ('offline', 'summary'), ('live', 'summary')])
@pytest.mark.parametrize('elapsed', [239.999, 240.0, 240.001])
def test_task4_fix1_final_total_budget_boundary(strict_boundary, monkeypatch, api, final_work, elapsed):
    """Deterministic clocks/fake autograd, NOT genuine gate timing evidence."""
    p = strict_boundary
    clock = {'now': 0.0}
    monkeypatch.setattr(p.qualification.time, 'monotonic', lambda: clock['now'])
    bound_modes = []
    original_binding = p.capture._document
    def binding(document, mode, epoch, dependencies):
        result = original_binding(document, mode, epoch, dependencies)
        bound_modes.append(mode)
        if final_work == 'bindings' and mode == 'sync': clock['now'] = elapsed
        return result
    monkeypatch.setattr(p.capture, '_document', binding)
    mode_calls = []
    def mode():
        mode_calls.append('checked')
        if final_work == 'mode' and len(mode_calls) == 2: clock['now'] = elapsed
        return 'async'
    monkeypatch.setattr(p.wrapper._C, 'execution_mode', mode)
    original_summary = p.qualification._summary
    def summary(*args):
        result = original_summary(*args)
        if final_work == 'summary': clock['now'] = elapsed
        return result
    monkeypatch.setattr(p.qualification, '_summary', summary)
    def run():
        if api == 'live': return p.qualification.qualify_live(p.root, p.candidate, 'async')
        return p.qualification.validate_offline(p.root, p.candidate)
    if elapsed >= 240:
        with pytest.raises(ValueError, match='240 seconds; STOP'):
            run()
    else:
        result = run()
        assert result['elapsed_seconds'] == elapsed
        assert result['level'] == api
    assert bound_modes == ['async', 'sync']
    assert p.events[:6] == ['receipt', 'wrapper', 'loaded', 'epoch', 'manifest-file', 'models']
    if api == 'live':
        assert p.events[-2:] == ['epoch-live', 'models-live']
        assert mode_calls == ['checked', 'checked']
    assert os.environ['VULKAN_EVIDENCE_RELEASE'] == 'caller-value'


def test_task4_schema2_integrity_cli_never_bootstraps(candidate_fixture):
    root, candidate = candidate_fixture
    git_dir = REAL_RUN(['git', 'rev-parse', '--absolute-git-dir'], cwd=ROOT,
                       capture_output=True, text=True, check=True).stdout.strip()
    program = '''import importlib.abc, pathlib, subprocess, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,*args):
        assert not name.startswith(('torch','pytorch_vulkan','composed_matmul_evidence','tools.vulkan_model_qualification','tools.vulkan_model_capture')),name
sys.meta_path.insert(0,Block())
from tools import validate_vulkan_bootstrap_provenance as v, vulkan_epoch
vulkan_epoch.validate_epoch=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('replay'))
real=subprocess.run
root=pathlib.Path(sys.argv[1]); gitdir=sys.argv[2]
# Preserve git's argument independently of CLI argv replacement.
def git(command,**kw):
    assert command[0]=='git'
    return real(['git','--git-dir='+gitdir,*command[1:]],**kw)
subprocess.run=git
v.ROOT=root
sys.argv=['validator','--provenance',str(root/v.SIDECAR),'--require-schema','2']
raise SystemExit(v.main())
'''
    result = REAL_RUN([sys.executable, '-c', program, str(root), git_dir],
                      env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1'),
                      capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['level'] == 'integrity'


def raw_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def record_sha(record):
    return raw_sha(json.dumps(record, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=True, allow_nan=False).encode())


def encoded(document):
    return (json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True,
                       allow_nan=False) + "\n").encode()


def write(root, relative, payload):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


@pytest.fixture(scope="session")
def original_objects():
    def git(*args):
        result = REAL_RUN(["git", *args], cwd=ROOT, capture_output=True)
        assert result.returncode == 0, (
            "git history unavailable; fetch required 44d2e83 history/deepen an affected "
            "shallow clone: " + result.stderr.decode())
        return result.stdout

    commit = git("rev-parse", "--verify", "44d2e83^{commit}").decode().strip()
    raw = git("show", f"{commit}:{SIDECAR}")
    assert raw_sha(raw) == ORIGIN_SHA
    sidecar = json.loads(raw)
    paths = set(sidecar["source_identity"]) | set(sidecar["outputs"])
    blobs = {p: git("show", f"{commit}:{p}") for p in paths}
    return {"commit": commit, "tree": git("rev-parse", f"{commit}^{{tree}}").decode().strip(),
            "raw": raw, "sidecar": sidecar, "blobs": blobs,
            "epoch_template": json.loads(git("show", "90461da:docs/vulkan_current_qualification.json")),
            "ledger_template": json.loads(git("show", "90461da:docs/vulkan_evidence_ledger.json")),
            "manifest_template": json.loads(git("show", "90461da:docs/vulkan_capabilities.json"))}


def _adapt_git(monkeypatch):
    """ONLY git is adapted: it answers from this repository's object store."""
    git_dir_result = REAL_RUN(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT,
                              capture_output=True, check=True)
    git_dir = git_dir_result.stdout.decode().strip()

    def run(command, **kwargs):
        assert command[0] == "git", "integrity must not probe external tools"
        return REAL_RUN(["git", f"--git-dir={git_dir}", *command[1:]], **kwargs)

    monkeypatch.setattr(integrity.subprocess, "run", run)


def _origin(root, monkeypatch, original_objects):
    """Original versioned objects, divergent live tree."""
    root.mkdir()
    for relative in original_objects["blobs"]:
        write(root, relative, b"synthetic divergent live content\n")
    _adapt_git(monkeypatch)
    return {**original_objects, "root": root}


@pytest.fixture
def origin_fixture(tmp_path, monkeypatch, original_objects):
    return _origin(tmp_path / "checkout", monkeypatch, original_objects)


def authenticate(fixture, raw=None, **kwargs):
    return integrity.authenticate_predecessor(
        fixture["root"], fixture["raw"] if raw is None else raw,
        origin_commit=fixture["commit"], **kwargs)


def test_original_git_authenticates_despite_live_divergence(origin_fixture):
    f = origin_fixture
    descriptor = authenticate(f)
    assert descriptor["sha256"] == ORIGIN_SHA
    assert descriptor["origin_commit"] == f["commit"]
    assert descriptor["origin_tree"] == f["tree"]
    assert descriptor["size"] == len(f["raw"])
    assert descriptor["path"] == f"docs/vulkan_bootstrap_archive/{ORIGIN_SHA}.json"
    assert descriptor["attempts"] == {}  # No raw-attempt claim without input.
    for group, old in (("controls", "source_identity"), ("outputs", "outputs")):
        assert set(descriptor[group]) == set(f["sidecar"][old])
        for path, facts in descriptor[group].items():
            assert facts["sha256"] == raw_sha(f["blobs"][path]) == f["sidecar"][old][path]
            assert len(facts["git_blob"]) == 40


@pytest.mark.parametrize("mutation", ["raw", "control", "output", "inventory"])
def test_predecessor_tampering_fails(origin_fixture, mutation):
    f = origin_fixture
    sidecar = copy.deepcopy(f["sidecar"])
    if mutation == "control":
        sidecar["source_identity"].pop(next(iter(sidecar["source_identity"])))
    elif mutation == "output":
        sidecar["outputs"].pop(next(iter(sidecar["outputs"])))
    elif mutation == "inventory":
        sidecar["captures"]["async"]["mse_record_ids"].pop()
    raw = f["raw"] + b" " if mutation == "raw" else encoded(sidecar)
    with pytest.raises(ValueError, match="(authentication mismatch|sidecar-to-git mismatch|fields|inventory)"):
        authenticate(f, raw)


@pytest.mark.parametrize("origin", ["44d2e83", "0" * 40])
def test_wrong_or_short_origin_fails(origin_fixture, origin):
    with pytest.raises(ValueError):
        integrity.authenticate_predecessor(origin_fixture["root"], origin_fixture["raw"],
                                           origin_commit=origin)


def test_missing_history_has_distinct_fetch_diagnostic(origin_fixture, monkeypatch):
    def missing(command, **kwargs):
        return subprocess.CompletedProcess(command, 128, b"", b"fatal: bad object")
    monkeypatch.setattr(integrity.subprocess, "run", missing)
    with pytest.raises(ValueError, match="git history unavailable.*fetch.*deepen"):
        authenticate(origin_fixture)


def restored_attempts(f):
    """Synthetic raw recovery copies with genuine historical wire representation.

    The recorded command/path is original; supplied directories are recovery
    locations, never new claims about where the old process executed.
    """
    result = {}
    for mode in ("async", "sync"):
        capture = f["sidecar"]["captures"][mode]
        mse_source = "docs/vulkan_coverage.json" if mode == "async" else "docs/vulkan_mse_sync_coverage.json"
        coverage = json.loads(f["blobs"][mse_source])
        mse = {key: coverage[key] for key in capture["mse_record_ids"]}
        models = json.loads(f["blobs"]["docs/vulkan_composed_matmul_coverage.json"])
        models["records"] = {key: models["records"][key] for key in capture["model_record_ids"]}
        attempt = f["root"].parent / (mode + "-synthetic-recovery")
        outputs = {"mse.json": encoded(mse), "models.json": encoded(models)}
        for name, payload in outputs.items():
            write(attempt, name, payload)
        receipt = {"schema_version": 1, "entry_point": "wrapper-first", "mode": mode,
                   **copy.deepcopy(capture), "source_identity": f["sidecar"]["source_identity"],
                   "extension": f["sidecar"]["extension"],
                   "outputs": {name: raw_sha(payload) for name, payload in outputs.items()}}
        write(attempt, "receipt.json", encoded(receipt))
        result[mode] = attempt
    return result


def test_restored_raw_attempts_authenticate_recorded_paths(origin_fixture):
    f = origin_fixture
    attempts = restored_attempts(f)
    descriptor = authenticate(f, attempts=attempts)
    for mode, path in attempts.items():
        facts = descriptor["attempts"][mode]
        assert facts["path"] == f["sidecar"]["captures"][mode]["command"][-1]
        assert facts["receipt_sha256"] == raw_sha((path / "receipt.json").read_bytes())
        assert facts["outputs"] == {n: raw_sha((path / n).read_bytes()) for n in ("mse.json", "models.json")}


def test_attempt_source_link_is_checked_before_sidecar_git_link(origin_fixture):
    f = origin_fixture
    attempts = restored_attempts(f)
    receipt_path = attempts["async"] / "receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    key = next(iter(receipt["source_identity"]))
    receipt["source_identity"][key] = "a" * 64
    receipt_path.write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="receipt-to-sidecar mismatch"):
        authenticate(f, attempts=attempts)
    sidecar = copy.deepcopy(f["sidecar"])
    sidecar["source_identity"][key] = "a" * 64
    # Make both receipts agree with the forged sidecar: only the second link fails.
    for path in attempts.values():
        receipt = json.loads((path / "receipt.json").read_bytes())
        receipt["source_identity"] = sidecar["source_identity"]
        (path / "receipt.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="sidecar-to-git mismatch"):
        authenticate(f, encoded(sidecar), attempts=attempts)


@pytest.mark.parametrize("mutation", ["missing", "argv", "output", "runtime", "inventory"])
def test_raw_attempt_corruptions_fail(origin_fixture, mutation):
    attempts = restored_attempts(origin_fixture)
    path = attempts["async"]
    receipt = json.loads((path / "receipt.json").read_bytes())
    if mutation == "missing":
        (path / "mse.json").unlink()
    elif mutation == "argv":
        receipt["command"][-1] = "/not-the-original-attempt"
    else:
        mse = json.loads((path / "mse.json").read_bytes())
        if mutation == "inventory":
            mse.pop(next(iter(mse)))
        elif mutation == "runtime":
            next(iter(mse.values()))["mse_autograd_evidence"]["runtime_identity"]["execution_mode"] = "sync"
        (path / "mse.json").write_bytes(encoded(mse) + b" ")
        if mutation != "output":
            receipt["outputs"]["mse.json"] = raw_sha((path / "mse.json").read_bytes())
    (path / "receipt.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError):
        authenticate(origin_fixture, attempts=attempts)


def epoch_identity(root, epoch):
    return {"path": "docs/vulkan_current_qualification.json",
            "sha256": raw_sha((root / "docs/vulkan_current_qualification.json").read_bytes()),
            "epoch_id": epoch["epoch_id"]}


def seal_model(root, candidate):
    envelope = candidate.envelope
    envelope["content_id"] = record_sha({k: v for k, v in envelope.items() if k != "content_id"})
    payload = encoded(envelope)
    path = "docs/vulkan_model_qualification/" + envelope["content_id"] + ".json"
    candidate.pointer["current"]["model"] = {"path": path, "sha256": raw_sha(payload),
                                               "content_id": envelope["content_id"]}
    write(root, path, payload)
    write(root, SIDECAR, encoded(candidate.pointer))


def refresh_model_selections(candidate):
    for mode, capture in candidate.envelope["captures"].items():
        selected = {k: v for k, v in candidate.envelope["document"]["records"].items() if k.endswith("." + mode)}
        capture["record_digests"] = {k: record_sha(v) for k, v in selected.items()}
        capture["outputs"] = {"models.json": raw_sha(encoded({"schema_version": 1, "records": selected}))}
        candidate.pointer["selections"][mode]["models"] = capture["record_digests"]


def seal_epoch(root, candidate, epoch):
    for bundle in epoch["modes"].values():
        bundle["digest"] = record_sha({k: v for k, v in bundle.items() if k != "digest"})
    preimage = {"environment": epoch["environment"], "receipt": epoch["build_receipt"]["digest"],
                "controls": {m: {f: b["controls"] for f, b in bundle["families"].items()}
                             for m, bundle in epoch["modes"].items()}}
    epoch["epoch_id"] = record_sha(preimage)
    write(root, "docs/vulkan_current_qualification.json", encoded(epoch))
    identity = epoch_identity(root, epoch)
    candidate.pointer["current"]["epoch"] = identity
    candidate.envelope["epoch"] = identity
    for capture in candidate.envelope["captures"].values():
        capture["epoch"] = identity
    seal_model(root, candidate)


@pytest.fixture(scope="session")
def built_candidate(tmp_path_factory, original_objects):
    """Build the candidate once per process, then keep a pristine copy of it.

    Building costs seconds of JSON encoding. The documents embed absolute paths,
    so every test reuses the same checkout path and gets its files restored.
    """
    base = tmp_path_factory.mktemp("candidate")
    live = base / "live"
    live.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        _, candidate = _build_candidate(_origin(live / "checkout", patch, original_objects))
    pristine = base / "pristine"
    shutil.copytree(live, pristine, symlinks=True)
    return live, pristine, pickle.dumps(candidate)


@pytest.fixture
def candidate_fixture(built_candidate, monkeypatch, original_objects):
    """A private view of the built candidate: clean files and a fresh object."""
    live, pristine, payload = built_candidate
    shutil.rmtree(live)
    shutil.copytree(pristine, live, symlinks=True)
    root = live / "checkout"
    _adapt_git(monkeypatch)
    return root, pickle.loads(payload)


def _build_candidate(f):
    """Full production-shaped payloads, SYNTHETIC artifacts/runtime, no execution.

    Known model source-path data comes from authenticated versioned model records,
    not imports of capture/semantic machinery. All digest expectations use local
    stdlib encoding, independent of production builders.
    """
    root = f["root"]
    predecessor = authenticate(f, attempts=restored_attempts(f))
    template = copy.deepcopy(f["epoch_template"])
    model_document = json.loads(f["blobs"]["docs/vulkan_composed_matmul_coverage.json"])
    source_paths = set(next(iter(model_document["records"].values()))["source_identity"])
    paths = set(template["build_receipt"]["inputs"]) | source_paths
    for bundle in template["modes"].values():
        for body in bundle["families"].values():
            paths.update(body["controls"])
    execution_paths = {"tools/capture_vulkan_model_evidence.py", "tools/vulkan_model_capture.py",
                       "tools/vulkan_build_receipt.py", "tools/vulkan_evidence_common.py"}
    paths |= execution_paths
    # Preflight checker source exists in this synthetic checkout but is NOT a
    # measured model dependency or an existing epoch family-control identity.
    paths |= {"tools/vulkan_epoch.py", "tools/vulkan_evidence_ledger.py",
              "tools/validate_vulkan_capabilities.py"}
    for path in paths:
        write(root, path, ("# SYNTHETIC fixture input, NOT executable evidence: " + path + "\n").encode())
    package = write(root, "tmp/synthetic-build/pytorch_vulkan/__init__.py",
                    (root / "python/pytorch_vulkan/__init__.py").read_bytes())
    extension = write(root, "tmp/synthetic-build/pytorch_vulkan/_C.synthetic.so",
                      b"SYNTHETIC NON-ELF artifact, NOT a backend")
    receipt = template["build_receipt"]
    receipt["source_root"] = str(root)
    receipt["build_dir"] = str(package.parent.parent)
    receipt["configure_command"] = ["cmake", "-S", str(root), "-B", receipt["build_dir"],
                                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_PYTHON_EXTENSION=ON"]
    receipt["build_command"] = ["cmake", "--build", receipt["build_dir"], "--target", "pytorch_vulkan_python", "-j2"]
    receipt["cache"]["CMAKE_HOME_DIRECTORY"] = str(root)
    receipt["inputs"] = hashes(root, build_closure(root))
    receipt["extension"] = {"path": str(extension), "sha256": raw_sha(extension.read_bytes()),
                            "size": extension.stat().st_size, "dynamic_dependencies": {}}
    receipt["package_source"] = {"path": str(package), "sha256": raw_sha(package.read_bytes()),
                                 "tree_sha256": raw_sha(package.read_bytes())}
    receipt["torch"]["version"] = "2.4.0+synthetic"
    receipt["torch"]["git_revision"] = "a" * 40  # Syntactic identity, NOT execution.
    receipt["digest"] = record_sha({k: v for k, v in receipt.items() if k != "digest"})
    template["environment"] = {key: "SYNTHETIC-not-executed-" + key for key in template["environment"]}
    template["environment"].update(pytorch_version=receipt["torch"]["version"],
                                   pytorch_git_revision=receipt["torch"]["git_revision"],
                                   device="vk:0", vulkan_api_version="1.3.0",
                                   vulkan_instance_version="1.3.0")
    dependencies = set(source_paths) | execution_paths
    for mode, bundle in template["modes"].items():
        bundle["receipt_digest"] = receipt["digest"]
        bundle["environment"] = template["environment"]
        bundle["runtime_identity"].update(template["environment"], execution_mode=mode,
                                            extension_path=str(extension), extension_sha256=raw_sha(extension.read_bytes()))
        for family, body in bundle["families"].items():
            body["controls"] = hashes(root, family_controls(root, controls_family(family)))
            for record in body["records"].values():
                # Maintain actual record representation, never manufacture just IDs.
                pin = PIN_KEYS.get(family)
                evidence = record.get(pin)
                if evidence:
                    evidence["runtime_identity"] = copy.deepcopy(bundle["runtime_identity"])
                    evidence["source_identity"] = hashes(root, evidence["source_identity"])
            body["record_digests"] = {key: record_sha(rec) for key, rec in body["records"].items()}
    for key, record in model_document["records"].items():
        mode = key.rsplit(".", 1)[1]
        record["runtime_identity"] = copy.deepcopy(template["modes"][mode]["runtime_identity"])
        record["source_identity"] = hashes(root, source_paths)
    epoch_ref = {"path": "docs/vulkan_current_qualification.json", "sha256": "0" * 64, "epoch_id": "0" * 64}
    deps = hashes(root, dependencies)
    captures = {}
    for mode in ("async", "sync"):
        output = root / ".superpowers/synthetic-model-attempts" / mode
        selected = {key: rec for key, rec in model_document["records"].items() if key.endswith("." + mode)}
        captures[mode] = {
            "schema_version": 1, "entry_point": "wrapper-first", "mode": mode, "device": "vk:0",
            "argv": [sys.executable, str(root / "tools/capture_vulkan_model_evidence.py"),
                     "--epoch", str(root / epoch_ref["path"]), "--mode", mode,
                     "--device", "vk:0", "--output", str(output)],
            "cwd": str(root), "interpreter": sys.executable,
            "requested_async_execution": "1" if mode == "async" else "0",
            "epoch": epoch_ref, "build_receipt_digest": receipt["digest"],
            "package": {"path": str(package), "sha256": raw_sha(package.read_bytes())},
            "extension": {"path": str(extension), "sha256": raw_sha(extension.read_bytes())},
            "environment": template["environment"],
            "runtime_identity": template["modes"][mode]["runtime_identity"],
            "dependencies_before": deps, "dependencies_after": deps,
            "outputs": {"models.json": raw_sha(encoded({"schema_version": 1, "records": selected}))},
            "record_digests": {key: record_sha(rec) for key, rec in selected.items()},
        }
    envelope = {"schema_version": 1, "content_id": "", "inventory": {"schema_version": 1,
                "scenario_ids": sorted(key.rsplit(".", 1)[0] for key in f["sidecar"]["captures"]["async"]["model_record_ids"])},
                "epoch": epoch_ref, "build_receipt_digest": receipt["digest"], "captures": captures,
                "document": model_document}
    pointer = {"schema_version": 2, "migration": {"schema_version": 1,
               "kind": "authenticated-bootstrap-model-envelope", "predecessor": predecessor,
               "divergence": {group: {path: {"before": facts["sha256"], "after": raw_sha((root / path).read_bytes())}
                                       for path, facts in predecessor[group].items()}
                              for group in ("controls", "outputs")}},
               "current": {"epoch": epoch_ref, "build_receipt_digest": receipt["digest"],
                           "model": {}, "controls": deps}, "selections": {},
               "publication_observations": {"schema_version": 1,
                   "ledger": {"path": "docs/vulkan_evidence_ledger.json", "sha256": "a" * 64},
                   "manifest": {"path": "docs/vulkan_capabilities.json", "sha256": "b" * 64}}}
    for mode in ("async", "sync"):
        pointer["selections"][mode] = {"mse": template["modes"][mode]["families"]["mse"]["record_digests"],
                                       "models": captures[mode]["record_digests"]}
    candidate = integrity.BootstrapCandidate(pointer, f["raw"], envelope)
    write(root, predecessor["path"], f["raw"])
    seal_epoch(root, candidate, template)
    # Real versioned wire structures, not authority in this synthetic checkout.
    # Their validity against a REAL tree is exclusively a Task-4 semantic gate.
    write(root, "docs/vulkan_evidence_ledger.json", encoded(f["ledger_template"]))
    write(root, "docs/vulkan_capabilities.json", encoded(f["manifest_template"]))
    return root, candidate


def test_candidate_standing_integrity_and_active_resolution(candidate_fixture):
    root, candidate = candidate_fixture
    summary = integrity.validate_integrity(root, candidate)
    assert summary["level"] == "integrity"
    assert summary["not_checked"] == ["installed_torch", "toolchain", "dynamic_dependencies", "cpu_replay", "live_mode"]
    assert summary["artifact"] == "verified"
    loaded = integrity.load_candidate(root)
    assert loaded == candidate
    assert integrity.resolve_active_model(root) == candidate.envelope["document"]
    for mode in ("async", "sync"):
        assert len(candidate.pointer["selections"][mode]["mse"]) == 90
        assert len(candidate.pointer["selections"][mode]["models"]) == 9


@pytest.mark.parametrize("where", ["pointer", "migration", "current", "observations", "envelope", "inventory", "capture"])
@pytest.mark.parametrize("bad", ["extra", "bool_version", "unknown_version"])
def test_exact_schema_rejects_unknown_fields_and_versions(candidate_fixture, where, bad):
    root, c = candidate_fixture
    targets = {"pointer": c.pointer, "migration": c.pointer["migration"], "current": c.pointer["current"],
               "observations": c.pointer["publication_observations"], "envelope": c.envelope,
               "inventory": c.envelope["inventory"], "capture": c.envelope["captures"]["async"]}
    target = targets[where]
    if bad == "extra" or where == "current":
        target["unexpected"] = True
    else:
        target["schema_version"] = True if bad == "bool_version" else 99
    seal_model(root, c)
    with pytest.raises(ValueError):
        integrity.validate_integrity(root, c)


@pytest.mark.parametrize("mutation", ["declared_mse", "modified_mse", "modified_model", "wrong_mode",
    "receipt_digest", "epoch_raw", "model_raw", "content_id", "build_input", "extension", "missing_extension",
    "package_bytes", "package_path", "attempt_package", "missing_scenario", "duplicate_scenario", "unsorted_scenario",
    "source_map", "dependencies", "missing_dependency", "unexpected_dependency", "before_after", "swapped_receipts", "requested_mode",
    "argv", "duplicate_attempt", "tree", "blob", "attempt_path", "attempt_outputs", "selection", "unsafe_path"])
def test_cross_document_forgery_fails_even_with_refreshed_outer_ids(candidate_fixture, mutation):
    root, c = candidate_fixture
    cap = c.envelope["captures"]["async"]
    epoch = json.loads((root / "docs/vulkan_current_qualification.json").read_bytes())
    if mutation in {"declared_mse", "modified_mse"}:
        body = epoch["modes"]["async"]["families"]["mse"]
        key = next(iter(body["records"]))
        if mutation == "declared_mse":
            body["records"].pop(key)
        else:
            body["records"][key]["parity"] = False
        seal_epoch(root, c, epoch)
    elif mutation == "modified_model":
        next(iter(c.envelope["document"]["records"].values()))["runtime_identity"]["driver"] = "changed payload"
    elif mutation == "wrong_mode":
        next(iter(c.envelope["document"]["records"].values()))["runtime_identity"]["execution_mode"] = "sync"
        refresh_model_selections(c)
    elif mutation == "receipt_digest":
        c.envelope["build_receipt_digest"] = "a" * 64
    elif mutation == "epoch_raw":
        with (root / "docs/vulkan_current_qualification.json").open("ab") as stream:
            stream.write(b" ")
    elif mutation == "model_raw":
        with (root / c.pointer["current"]["model"]["path"]).open("ab") as stream:
            stream.write(b" ")
        with pytest.raises(ValueError):
            integrity.load_candidate(root)
        return
    elif mutation == "content_id":
        c.envelope["content_id"] = "a" * 64
        with pytest.raises(ValueError):
            integrity.validate_integrity(root, c)
        return
    elif mutation == "build_input":
        (root / "src/vulkan_compute.cpp").write_bytes(b"changed build bytes")
    elif mutation in {"extension", "missing_extension", "package_bytes"}:
        path = Path(cap["package" if mutation == "package_bytes" else "extension"]["path"])
        if mutation == "missing_extension":
            path.unlink()
        else:
            path.write_bytes(b"changed artifact bytes")
    elif mutation == "package_path":
        receipt = epoch["build_receipt"]
        receipt["package_source"]["path"] = str(write(root, "wrong-package.py", Path(cap["package"]["path"]).read_bytes()))
        receipt["digest"] = record_sha({k: v for k, v in receipt.items() if k != "digest"})
        c.pointer["current"]["build_receipt_digest"] = c.envelope["build_receipt_digest"] = receipt["digest"]
        for bundle in epoch["modes"].values():
            bundle["receipt_digest"] = receipt["digest"]
        for capture in c.envelope["captures"].values():
            capture["build_receipt_digest"] = receipt["digest"]
            capture["package"]["path"] = receipt["package_source"]["path"]
        seal_epoch(root, c, epoch)
    elif mutation == "attempt_package":
        cap["package"]["sha256"] = "a" * 64
    elif mutation in {"missing_scenario", "duplicate_scenario", "unsorted_scenario"}:
        names = c.envelope["inventory"]["scenario_ids"]
        if mutation == "missing_scenario":
            names.pop()
        elif mutation == "duplicate_scenario":
            names.append(names[-1])
        else:
            names.reverse()
    elif mutation == "source_map":
        pins = next(iter(c.envelope["document"]["records"].values()))["source_identity"]
        pins.pop(next(iter(pins)))
        refresh_model_selections(c)
    elif mutation in {"dependencies", "missing_dependency"}:
        path = "tools/vulkan_model_capture.py"
        if mutation == "dependencies":
            (root / path).write_bytes(b"changed capture dependency")
        else:
            # Coordinated deletion from BOTH receipts and pointer must still fail.
            c.pointer["current"]["controls"].pop(path)
    elif mutation == "unexpected_dependency":
        path = "tools/not-a-version-1-execution-input.py"
        write(root, path, b"synthetic unexpected input")
        c.pointer["current"]["controls"][path] = raw_sha((root / path).read_bytes())
    elif mutation == "before_after":
        cap["dependencies_after"] = {**cap["dependencies_after"], "tools/extra.py": "a" * 64}
    elif mutation == "swapped_receipts":
        c.envelope["captures"]["async"], c.envelope["captures"]["sync"] = c.envelope["captures"]["sync"], cap
    elif mutation == "requested_mode":
        cap["requested_async_execution"] = "0"
    elif mutation == "argv":
        cap["argv"][1] = str(root / "tools/capture_vulkan_composed_evidence.py")
    elif mutation == "duplicate_attempt":
        cap["argv"][-1] = c.envelope["captures"]["sync"]["argv"][-1]
    elif mutation in {"tree", "blob", "attempt_path", "attempt_outputs"}:
        predecessor = c.pointer["migration"]["predecessor"]
        if mutation == "tree":
            predecessor["origin_tree"] = "a" * 40
        elif mutation == "blob":
            predecessor["sidecar_blob"] = "a" * 40
        elif mutation == "attempt_path":
            predecessor["attempts"]["async"]["path"] = "/wrong-history"
        else:
            predecessor["attempts"]["async"]["outputs"].pop("mse.json")
    elif mutation == "selection":
        c.pointer["selections"]["async"]["mse"] = {}
    elif mutation == "unsafe_path":
        c.pointer["current"]["epoch"]["path"] = "docs/../docs/vulkan_current_qualification.json"
    seal_model(root, c)
    with pytest.raises(ValueError):
        integrity.validate_integrity(root, c)


@pytest.mark.parametrize("mutation", ["path", "hash", "extra", "missing", "version"])
def test_malformed_publication_observations_fail(candidate_fixture, mutation):
    root, c = candidate_fixture
    observations = c.pointer["publication_observations"]
    if mutation == "path":
        observations["ledger"]["path"] = "docs/../docs/vulkan_evidence_ledger.json"
    elif mutation == "hash":
        observations["ledger"]["sha256"] = "A" * 64
    elif mutation == "extra":
        observations["manifest"]["extra"] = True
    elif mutation == "missing":
        observations.pop("manifest")
    else:
        observations["schema_version"] = True
    with pytest.raises(ValueError):
        integrity.validate_integrity(root, c)


def test_observations_and_administrative_divergence_are_not_freshness(candidate_fixture):
    root, c = candidate_fixture
    # Reserialize current observed JSON without changing its meaning. Task 4 owns
    # proving validity of real regenerated ledger/manifest semantics.
    for path in ("docs/vulkan_evidence_ledger.json", "docs/vulkan_capabilities.json"):
        before = json.loads((root / path).read_bytes())
        (root / path).write_text(json.dumps(before, separators=(",", ":")))
    for path in ("tools/run_vulkan_qualification.py", "tools/validate_vulkan_bootstrap_provenance.py"):
        (root / path).write_bytes(b"postpublication administrative edit")
    assert integrity.validate_integrity(root, c)["level"] == "integrity"
    assert integrity.resolve_active_model(root) == c.envelope["document"]


def test_standalone_import_boundary_and_present_artifacts(candidate_fixture, monkeypatch):
    root, c = candidate_fixture
    git_dir = REAL_RUN(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT,
                       capture_output=True, check=True).stdout.decode().strip()
    program = r'''
import importlib.abc, json, pathlib, subprocess, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in {'torch', 'pytorch_vulkan'}
                or fullname.startswith('tests.') or fullname in blocked_helpers
                or fullname in {'tools.validate_vulkan_capabilities', 'tools.vulkan_model_qualification',
                                'tools.vulkan_model_capture', 'tools.validate_vulkan_bootstrap_provenance'}):
            raise AssertionError('forbidden import: ' + fullname)
blocked_helpers = {p.stem for p in (pathlib.Path.cwd() / 'tests/python').glob('*.py')}
sys.meta_path.insert(0, Block())
from tools import vulkan_epoch, vulkan_evidence_ledger
def forbidden(*a, **kw):
    raise AssertionError('semantic validator called')
vulkan_epoch.validate_epoch = forbidden
vulkan_evidence_ledger.verify_ledger = forbidden
from tools import vulkan_bootstrap_integrity as integrity
real_run = subprocess.run
def git(command, **kwargs):
    assert command[0] == 'git', command
    return real_run(['git', '--git-dir=' + sys.argv[2], *command[1:]], **kwargs)
subprocess.run = git
root = pathlib.Path(sys.argv[1])
try:
    result = integrity.validate_integrity(root, integrity.load_candidate(root))
except ValueError as e:
    print(str(e))
    sys.exit(3)
print(json.dumps(result))
'''
    def child():
        return REAL_RUN([sys.executable, "-c", program, str(root), git_dir], cwd=ROOT,
                        capture_output=True, text=True)
    result = child()
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["not_checked"] == ["installed_torch", "toolchain", "dynamic_dependencies", "cpu_replay", "live_mode"]
    package = Path(c.envelope["captures"]["async"]["package"]["path"])
    package_bytes = package.read_bytes()
    package.write_bytes(b"corrupted package bytes")
    result = child()
    assert result.returncode == 3 and "recorded package bytes" in result.stdout
    package.write_bytes(package_bytes)
    Path(c.envelope["captures"]["async"]["extension"]["path"]).unlink()
    result = child()
    assert result.returncode == 3 and "extension artifact is missing" in result.stdout


def test_runtime_field_inventory_cannot_be_extended_with_null(candidate_fixture):
    root, c = candidate_fixture
    c.envelope["captures"]["async"]["runtime_identity"]["fabricated"] = None
    seal_model(root, c)
    with pytest.raises(ValueError, match="runtime"):
        integrity.validate_integrity(root, c)


def test_malformed_predecessor_is_a_validation_failure(candidate_fixture):
    root, c = candidate_fixture
    c.pointer["migration"]["predecessor"] = None
    with pytest.raises(ValueError):
        integrity.validate_integrity(root, c)


@pytest.mark.parametrize("mutation", ["bool_version", "bundle_version", "bundle_mode", "bundle_digest",
    "bundle_receipt", "family_inventory", "family_digest", "epoch_id", "environment", "extra_family"])
def test_epoch_structural_bindings_are_checked_beyond_raw_sha(candidate_fixture, mutation):
    root, c = candidate_fixture
    epoch = json.loads((root / "docs/vulkan_current_qualification.json").read_bytes())
    bundle = epoch["modes"]["async"]
    if mutation == "bool_version":
        epoch["schema_version"] = True
    elif mutation == "bundle_version":
        bundle["schema_version"] = True
    elif mutation == "bundle_mode":
        bundle["mode"] = "sync"
    elif mutation == "bundle_digest":
        bundle["digest"] = "a" * 64
    elif mutation == "bundle_receipt":
        bundle["receipt_digest"] = "a" * 64
    elif mutation == "family_inventory":
        body = bundle["families"]["mse"]
        body["inventory"].append(body["inventory"][-1])
    elif mutation == "family_digest":
        body = bundle["families"]["mse"]
        body["record_digests"][next(iter(body["record_digests"]))] = "a" * 64
    elif mutation == "epoch_id":
        epoch["epoch_id"] = "a" * 64
    elif mutation == "environment":
        bundle["runtime_identity"]["pytorch_version"] = "different-recorded-version"
    else:
        bundle["families"]["unexpected"] = {}
    if mutation != "bundle_digest":
        bundle["digest"] = record_sha({k: v for k, v in bundle.items() if k != "digest"})
    write(root, "docs/vulkan_current_qualification.json", encoded(epoch))
    ref = epoch_identity(root, epoch)
    c.pointer["current"]["epoch"] = c.envelope["epoch"] = ref
    for capture in c.envelope["captures"].values():
        capture["epoch"] = ref
    seal_model(root, c)
    with pytest.raises(ValueError):
        integrity.validate_integrity(root, c)


def test_informational_runtime_fields_do_not_create_false_freshness(candidate_fixture):
    root, c = candidate_fixture
    for capture in c.envelope["captures"].values():
        capture["runtime_identity"]["checkout_head"] = "c" * 40
        capture["runtime_identity"]["extension_path"] = "/recorded-informational-path"
    for record in c.envelope["document"]["records"].values():
        record["runtime_identity"]["checkout_head"] = "d" * 40
        record["runtime_identity"]["extension_path"] = "/independent-informational-path"
    refresh_model_selections(c)
    seal_model(root, c)
    assert integrity.validate_integrity(root, c)["level"] == "integrity"


@pytest.mark.parametrize("relative", ["docs/vulkan_bootstrap_archive", "docs/vulkan_model_qualification"])
def test_load_rejects_aliased_authority_paths(candidate_fixture, relative):
    root, c = candidate_fixture
    original = root / relative
    moved = original.with_name(original.name + "-owned-temp-moved")
    original.rename(moved)
    original.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        integrity.load_candidate(root)


def test_legacy_pointer_cannot_resolve_as_current(candidate_fixture):
    root, c = candidate_fixture
    write(root, SIDECAR, c.predecessor)
    with pytest.raises(ValueError):
        integrity.resolve_active_model(root)


def test_predecessor_descriptor_git_map_and_size_cannot_be_forged(candidate_fixture):
    root, c = candidate_fixture
    declared = c.pointer["migration"]["predecessor"]
    path = next(iter(declared["controls"]))
    original = declared["controls"][path]["git_blob"]
    declared["controls"][path]["git_blob"] = "a" * 40
    with pytest.raises(ValueError, match="authentication mismatch"):
        integrity.validate_integrity(root, c)
    declared["controls"][path]["git_blob"] = original
    declared["size"] = True
    with pytest.raises(ValueError, match="size"):
        integrity.validate_integrity(root, c)


def test_missing_required_git_blob_has_history_diagnostic(origin_fixture, monkeypatch):
    real_adapter = integrity.subprocess.run
    def missing_blob(command, **kwargs):
        if command[1:3] == ["cat-file", "blob"]:
            return subprocess.CompletedProcess(command, 128, b"", b"fatal: missing blob")
        return real_adapter(command, **kwargs)
    monkeypatch.setattr(integrity.subprocess, "run", missing_blob)
    with pytest.raises(ValueError, match="git history unavailable.*fetch.*deepen"):
        authenticate(origin_fixture)


def test_existing_wrong_full_commit_is_not_an_origin(origin_fixture):
    wrong = REAL_RUN(["git", "rev-parse", "--verify", "90461da^{commit}"], cwd=ROOT,
                     capture_output=True, check=True).stdout.decode().strip()
    with pytest.raises(ValueError, match="authentication mismatch: wrong original commit"):
        integrity.authenticate_predecessor(origin_fixture["root"], origin_fixture["raw"], origin_commit=wrong)


FAMILY_MODES_V1 = [("async", f) for f in ("g1", "g2", "mse", "conformance", "stock_linear", "reductions")]
FAMILY_MODES_V1 += [("sync", f) for f in ("g2", "mse", "graph_modes")]


@pytest.mark.parametrize("mode,family", FAMILY_MODES_V1)
@pytest.mark.parametrize("mutation", ["remove", "add", "rename"])
def test_fix1_epoch_inventories_reject_coordinated_resealed_changes(
        candidate_fixture, origin_fixture, mode, family, mutation):
    root, c = candidate_fixture
    epoch = json.loads((root / "docs/vulkan_current_qualification.json").read_bytes())
    body = epoch["modes"][mode]["families"][family]
    if family == "graph_modes":
        expected = ["matrix.graph.bmm.generated", "matrix.graph.mm.generated"]
    else:
        ledger_mode = "async" if family == "reductions" else mode
        # Independent expectation from the REAL original git ledger, not records
        # returned by an invented adapter or the implementation's helper.
        expected = sorted({key for group in origin_fixture["ledger_template"]["groups"].values()
                           if group["family"] == family and group["mode"] == ledger_mode
                           for key in group["records"]})
    assert body["inventory"] == expected
    first = next(iter(body["records"]))
    if mutation == "remove":
        body["records"].pop(first)
    elif mutation == "add":
        body["records"][first + ".invented"] = copy.deepcopy(body["records"][first])
    else:
        body["records"][first + ".renamed"] = body["records"].pop(first)
    body["inventory"] = sorted(body["records"])
    body["record_digests"] = {k: record_sha(v) for k, v in body["records"].items()}
    if family == "mse":
        c.pointer["selections"][mode]["mse"] = body["record_digests"]
    seal_epoch(root, c, epoch)
    with pytest.raises(ValueError, match="inventory"):
        integrity.validate_integrity(root, c)


def test_fix1_missing_inventory_git_history_fails_explicitly(candidate_fixture, monkeypatch):
    root, c = candidate_fixture
    real_adapter = integrity.subprocess.run
    def missing_inventory(command, **kwargs):
        if command[1:3] == ["rev-parse", "--verify"] and "90461da" in command[-1]:
            return subprocess.CompletedProcess(command, 128, b"", b"fatal: required inventory history missing")
        return real_adapter(command, **kwargs)
    monkeypatch.setattr(integrity.subprocess, "run", missing_inventory)
    with pytest.raises(ValueError, match="git history unavailable.*fetch.*90461da.*deepen"):
        integrity.validate_integrity(root, c)


def coordinated_runtime_attack(epoch, candidate, mutation):
    environments = [epoch["environment"]]
    runtimes = []
    for bundle in epoch["modes"].values():
        environments.append(bundle["environment"])
        runtimes.append(bundle["runtime_identity"])
        for family, body in bundle["families"].items():
            if family in PIN_KEYS:
                runtimes.extend(record[PIN_KEYS[family]]["runtime_identity"] for record in body["records"].values())
    for capture in candidate.envelope["captures"].values():
        environments.append(capture["environment"])
        runtimes.append(capture["runtime_identity"])
    runtimes.extend(record["runtime_identity"] for record in candidate.envelope["document"]["records"].values())
    changes = {"null": ("hardware", None), "nonstring": ("hardware", 7),
               "empty": ("driver", ""), "cpu": ("device", "cpu"),
               "bad_checkout": ("checkout_head", "not-a-git-id"),
               "nonstring_checkout": ("checkout_head", 1),
               "bad_torch_git": ("pytorch_git_revision", "not-a-git-id"),
               "null_torch_git": ("pytorch_git_revision", None),
               "bad_path": ("extension_path", "relative/extension.so"),
               "null_path": ("extension_path", None), "bad_mode": ("execution_mode", "cpu")}
    for runtime in runtimes:
        if mutation == "extra":
            runtime["coordinated_extra"] = None
        elif mutation.startswith("missing_"):
            key = mutation.removeprefix("missing_")
            runtime.pop(key, None)
        else:
            key, value = changes[mutation]
            runtime[key] = value
    if mutation == "missing_hardware":
        for environment in environments:
            environment["hardware"] = None  # Matches the old .get projection.
    elif mutation in changes and changes[mutation][0] in epoch["environment"]:
        key, value = changes[mutation]
        for environment in environments:
            environment[key] = value
    receipt = epoch["build_receipt"]
    receipt["torch"]["git_revision"] = epoch["environment"]["pytorch_git_revision"]
    receipt["digest"] = record_sha({k: v for k, v in receipt.items() if k != "digest"})
    candidate.pointer["current"]["build_receipt_digest"] = candidate.envelope["build_receipt_digest"] = receipt["digest"]
    for mode, bundle in epoch["modes"].items():
        bundle["receipt_digest"] = receipt["digest"]
        for body in bundle["families"].values():
            body["record_digests"] = {k: record_sha(v) for k, v in body["records"].items()}
        candidate.pointer["selections"][mode]["mse"] = bundle["families"]["mse"]["record_digests"]
    for capture in candidate.envelope["captures"].values():
        capture["build_receipt_digest"] = receipt["digest"]
    refresh_model_selections(candidate)


@pytest.mark.parametrize("mutation", ["extra", "missing_hardware", "null", "nonstring", "empty", "cpu",
    "missing_checkout_head", "bad_checkout", "nonstring_checkout", "bad_torch_git", "null_torch_git",
    "missing_extension_path", "bad_path", "null_path", "bad_mode"])
def test_fix1_runtime_schema_rejects_coordinated_resealed_changes(candidate_fixture, mutation):
    root, c = candidate_fixture
    epoch = json.loads((root / "docs/vulkan_current_qualification.json").read_bytes())
    coordinated_runtime_attack(epoch, c, mutation)
    seal_epoch(root, c, epoch)
    with pytest.raises(ValueError):
        integrity.validate_integrity(root, c)


def change_first_number(payload, *, type_only=False):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if type(value) is int or (not type_only and type(value) is float):
                payload[key] = float(value) if type_only else value + 0.125
                return True
            if change_first_number(value, type_only=type_only):
                return True
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            if type(value) is int or (not type_only and type(value) is float):
                payload[index] = float(value) if type_only else value + 0.125
                return True
            if change_first_number(value, type_only=type_only):
                return True
    return False


@pytest.mark.parametrize("mode", ["async", "sync"])
@pytest.mark.parametrize("output", ["mse.json", "models.json"])
@pytest.mark.parametrize("mutation", ["numerical", "source", "runtime", "numeric_type"])
def test_fix1_retained_payloads_cannot_be_replaced_and_receipt_rehashed(origin_fixture, mode, output, mutation):
    attempts = restored_attempts(origin_fixture)
    path = attempts[mode]
    document = json.loads((path / output).read_bytes())
    record = next(iter((document if output == "mse.json" else document["records"]).values()))
    evidence = record["mse_autograd_evidence"] if output == "mse.json" else record
    if mutation == "numerical":
        assert change_first_number(evidence["cpu"])
    elif mutation == "numeric_type":
        assert change_first_number(evidence["counters"], type_only=True)
    elif mutation == "source":
        evidence["source_identity"][next(iter(evidence["source_identity"]))] = "0" * 64
    else:
        evidence["runtime_identity"]["driver"] = "synthetic-forged-historical-driver"
    (path / output).write_bytes(encoded(document))
    receipt = json.loads((path / "receipt.json").read_bytes())
    receipt["outputs"][output] = raw_sha((path / output).read_bytes())
    (path / "receipt.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="historical.*payload"):
        authenticate(origin_fixture, attempts=attempts)


def test_fix1_retained_output_hashes_stay_exact_raw_bytes(origin_fixture):
    attempts = restored_attempts(origin_fixture)
    path = attempts["async"]
    original_raw = (path / "models.json").read_bytes()
    same_payload_different_bytes = b" \n" + json.dumps(json.loads(original_raw), separators=(",", ":")).encode()
    (path / "models.json").write_bytes(same_payload_different_bytes)
    receipt = json.loads((path / "receipt.json").read_bytes())
    receipt["outputs"]["models.json"] = raw_sha(same_payload_different_bytes)
    (path / "receipt.json").write_bytes(encoded(receipt))
    facts = authenticate(origin_fixture, attempts=attempts)["attempts"]["async"]
    assert facts["outputs"]["models.json"] == raw_sha(same_payload_different_bytes) != raw_sha(original_raw)


def test_fix1_preflight_checker_only_edits_are_not_model_freshness(candidate_fixture):
    root, c = candidate_fixture
    before = copy.deepcopy(c.pointer)
    assert integrity.validate_integrity(root, c)["level"] == "integrity"
    for path in ("tools/vulkan_epoch.py", "tools/vulkan_evidence_ledger.py",
                 "tools/validate_vulkan_capabilities.py"):
        assert path not in c.pointer["current"]["controls"]
        with (root / path).open("ab") as stream:
            stream.write(b"\n# synthetic checker-only edit, no measured helper changes\n")
        assert integrity.validate_integrity(root, c)["level"] == "integrity"
    assert c.pointer == before  # No rehashing/upgrading current authority to pass.


@pytest.mark.parametrize("path", ["tools/capture_vulkan_model_evidence.py", "tools/vulkan_model_capture.py",
    "tools/vulkan_evidence_common.py", "tools/vulkan_build_receipt.py", "tests/python/composed_matmul_cases.py"])
def test_fix1_measured_model_and_direct_helper_mutations_still_fail(candidate_fixture, path):
    root, c = candidate_fixture
    assert path in c.pointer["current"]["controls"]
    with (root / path).open("ab") as stream:
        stream.write(b"\n# synthetic true measured dependency edit\n")
    expected = "model execution dependencies" if path in {
        "tools/vulkan_model_capture.py", "tools/capture_vulkan_model_evidence.py"} else ".*"
    with pytest.raises(ValueError, match=expected):
        integrity.validate_integrity(root, c)


def test_fix1_unrelated_epoch_control_remains_independently_hard_bound(candidate_fixture):
    root, c = candidate_fixture
    path = "tests/python/mse_autograd_cases.py"
    assert path not in c.pointer["current"]["controls"]
    with (root / path).open("ab") as stream:
        stream.write(b"\n# synthetic unrelated MSE fixture change\n")
    with pytest.raises(ValueError, match="epoch family controls"):
        integrity.validate_integrity(root, c)


def test_fix1_coordinated_checker_freshness_pin_is_not_a_model_dependency(candidate_fixture):
    root, c = candidate_fixture
    path = "tools/vulkan_evidence_ledger.py"
    c.pointer["current"]["controls"][path] = raw_sha((root / path).read_bytes())
    seal_model(root, c)
    with pytest.raises(ValueError, match="execution dependency inventory"):
        integrity.validate_integrity(root, c)


@pytest.mark.parametrize("raw", [b'{"schema_version":2,"schema_version":1}',
                                b'{"x":{"a":1,"a":2}}', b'{"x":NaN}',
                                b'[]', b'\xff', b'{"x":Infinity}', b'{"x":1e9999}'])
def test_strict_json_rejects_ambiguous_input(raw):
    with pytest.raises(ValueError):
        integrity.strict_json(raw)


def test_content_id_is_not_raw_file_hash():
    body = {"schema_version": 1, "content_id": "", "records": {}}
    expected = hashlib.sha256(b'{"records":{},"schema_version":1}').hexdigest()
    body["content_id"] = integrity.content_id(body, "content_id")
    assert body["content_id"] == expected
    assert body["content_id"] != hashlib.sha256(integrity.encode_document(body)).hexdigest()
    assert integrity.encode_document({"z": "\u00e9", "a": 1}) == b'{\n  "a": 1,\n  "z": "\\u00e9"\n}\n'
    assert integrity.strict_json(integrity.encode_document(body)) == body
    with pytest.raises(ValueError):
        integrity.encode_document({"x": float("nan")})
