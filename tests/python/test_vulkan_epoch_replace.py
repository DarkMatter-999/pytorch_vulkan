"""CPU/tempfile-only tests of the explicit epoch replacement transaction."""

import hashlib
import json
import sys

import pytest

from tools import vulkan_epoch
from tools import vulkan_epoch_replace as replace


OLD = b'{"epoch_id":"old"}\n'
NEW = b'{"epoch_id":"new"}\n'


@pytest.fixture
def layout(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    current = docs / "vulkan_current_qualification.json"
    current.write_bytes(OLD)
    candidate = tmp_path / "candidate.json"
    candidate.write_bytes(NEW)
    history = docs / "vulkan_evidence_ledger.json"
    history.write_bytes(b"immutable history\n")
    calls = []

    def validate(root, epoch, *, release):
        assert root == tmp_path
        assert release is True
        assert epoch == {"epoch_id": "new"}
        calls.append(epoch)
        return {"epoch_id": "new"}

    monkeypatch.setattr(vulkan_epoch, "validate_epoch", validate)
    return tmp_path, current, candidate, docs / "vulkan_epoch_archive", history, calls


def install(layout):
    root, _, candidate, archive, _, _ = layout
    return replace.install_candidate(root, candidate,
                                     expected_current_sha256=hashlib.sha256(OLD).hexdigest(),
                                     archive_dir=archive)


def archived(layout):
    return layout[3] / f"old-{hashlib.sha256(OLD).hexdigest()}.json"


def assert_clean(layout, current=OLD):
    assert layout[1].read_bytes() == current
    assert layout[4].read_bytes() == b"immutable history\n"
    assert not (layout[0] / "docs/.vulkan_epoch_replace.lock").exists()
    assert not list((layout[0] / "docs").glob(".vulkan-epoch-*.tmp"))


def test_prepare_validates_before_exclusive_write(layout, monkeypatch):
    root, current, _, archive, _, calls = layout
    receipt = root / "receipt.json"
    async_path, sync_path = root / "async.json", root / "sync.json"
    receipt.write_text('{"digest":"receipt"}')
    async_path.write_text('{"environment":{},"families":{}}')
    sync_path.write_text('{"families":{}}')
    output = root / "prepared.json"
    actual_assemble = vulkan_epoch.assemble
    assembled = []

    def assemble(receipt_body, bundles):
        result = actual_assemble(receipt_body, bundles)
        assembled.append((receipt_body, bundles, result))
        return result

    def validate(root_arg, epoch, *, release):
        assert root_arg == root and release is True
        assert epoch == assembled[-1][2]
        calls.append(epoch)
        if len(calls) == 1:
            assert not output.exists()

    monkeypatch.setattr(vulkan_epoch, "assemble", assemble)
    monkeypatch.setattr(vulkan_epoch, "validate_epoch", validate)
    result = replace.prepare_candidate(root, receipt, async_path, sync_path, output)
    expected = (json.dumps(assembled[0][2], indent=1, sort_keys=True) + "\n").encode()
    assert output.read_bytes() == expected
    assert result["epoch_id"] == assembled[0][2]["epoch_id"]
    assert assembled[0][:2] == ({"digest": "receipt"}, {
        "async": {"environment": {}, "families": {}}, "sync": {"families": {}}})
    with pytest.raises((ValueError, OSError)):
        replace.prepare_candidate(root, receipt, async_path, sync_path, output)
    assert output.read_bytes() == expected
    assert current.read_bytes() == OLD and not archive.exists()


def test_install_archives_exact_bytes(layout):
    result = install(layout)
    assert archived(layout).read_bytes() == OLD
    assert_clean(layout, NEW)
    assert len(layout[5]) == 3
    assert result["old_epoch_id"] == "old"
    assert result["new_epoch_id"] == "new"
    assert result["old_sha256"] == hashlib.sha256(OLD).hexdigest()
    assert result["new_sha256"] == hashlib.sha256(NEW).hexdigest()
    assert result["archive_path"] == str(archived(layout))


@pytest.mark.parametrize("failure", ["validation", "archive", "replace", "post_validation"])
def test_install_failure_preserves_previous_epoch(layout, monkeypatch, failure):
    validate = vulkan_epoch.validate_epoch
    count = 0

    def failing_validate(*args, **kwargs):
        nonlocal count
        count += 1
        if failure == "validation" or (failure == "post_validation" and count == 3):
            raise ValueError("injected validation failure")
        return validate(*args, **kwargs)

    monkeypatch.setattr(vulkan_epoch, "validate_epoch", failing_validate)
    if failure == "archive":
        write = replace._write_exclusive

        def failing_write(path, data):
            if path.parent == layout[3]:
                raise OSError("injected archive failure")
            return write(path, data)

        monkeypatch.setattr(replace, "_write_exclusive", failing_write)
    if failure == "replace":
        def failing_replace(*args):
            raise OSError("injected rename failure")
        monkeypatch.setattr(replace.os, "replace", failing_replace)
    with pytest.raises((ValueError, OSError)):
        install(layout)
    assert_clean(layout)
    if archived(layout).exists():
        assert archived(layout).read_bytes() == OLD
    if failure in ("replace", "post_validation"):
        assert archived(layout).read_bytes() == OLD


@pytest.mark.parametrize("failure", ["stale", "collision", "preinstall_change", "candidate_change"])
def test_stale_current_and_archive_collision_reject(layout, monkeypatch, failure):
    root, current, candidate, archive, _, _ = layout
    expected = OLD
    if failure == "stale":
        current.write_bytes(b"changed")
        expected = b"changed"
    elif failure == "collision":
        archive.mkdir()
        archived(layout).write_bytes(b"unfamiliar archive")
    else:
        validate = vulkan_epoch.validate_epoch
        count = 0

        def changing_validate(*args, **kwargs):
            nonlocal count
            count += 1
            result = validate(*args, **kwargs)
            if count == 2:
                (current if failure == "preinstall_change" else candidate).write_bytes(b"changed")
            return result

        monkeypatch.setattr(vulkan_epoch, "validate_epoch", changing_validate)
        if failure == "preinstall_change":
            expected = b"changed"
    with pytest.raises((ValueError, OSError)):
        install(layout)
    assert_clean(layout, expected)
    if failure == "collision":
        assert archived(layout).read_bytes() == b"unfamiliar archive"


@pytest.mark.parametrize("kind", ["current", "candidate", "archive", "archive_target",
                                  "ancestor", "lock", "alias"])
def test_lock_and_symlink_reject(layout, kind):
    root, current, candidate, archive, _, _ = layout
    path = {"current": current, "candidate": candidate, "archive": archive}.get(kind)
    if path is not None:
        backing = root / "backing"
        if kind == "archive":
            backing.mkdir()
        else:
            backing.write_bytes(path.read_bytes())
            path.unlink()
        path.symlink_to(backing)
    elif kind == "archive_target":
        archive.mkdir()
        archived(layout).symlink_to(candidate)
    elif kind == "ancestor":
        real = root / "real-docs"
        (root / "docs").rename(real)
        (root / "docs").symlink_to(real, target_is_directory=True)
    elif kind == "lock":
        (root / "docs/.vulkan_epoch_replace.lock").write_bytes(b"other owner")
    elif kind == "alias":
        candidate.unlink()
        candidate.symlink_to(current)
    with pytest.raises((ValueError, OSError)):
        install(layout)
    assert current.read_bytes() == OLD
    if kind == "lock":
        assert (root / "docs/.vulkan_epoch_replace.lock").read_bytes() == b"other owner"


def test_post_install_concurrent_change_is_not_overwritten(layout, monkeypatch):
    validate = vulkan_epoch.validate_epoch
    count = 0

    def concurrent_validate(*args, **kwargs):
        nonlocal count
        count += 1
        result = validate(*args, **kwargs)
        if count == 3:
            layout[1].write_bytes(b"concurrent writer")
            raise ValueError("post-install failure")
        return result

    monkeypatch.setattr(vulkan_epoch, "validate_epoch", concurrent_validate)
    with pytest.raises(ValueError, match="recovery required") as error:
        install(layout)
    assert str(archived(layout)) in str(error.value)
    assert hashlib.sha256(OLD).hexdigest() in str(error.value)
    assert archived(layout).read_bytes() == OLD
    assert_clean(layout, b"concurrent writer")


def test_original_assembler_still_refuses_existing_epoch(layout, monkeypatch, capsys):
    monkeypatch.setattr(vulkan_epoch, "ROOT", layout[0])
    monkeypatch.setattr(sys, "argv", ["vulkan_epoch.py", "assemble", "--receipt", "absent",
                                    "--async-bundle", "absent", "--sync-bundle", "absent"])
    assert vulkan_epoch.main() == 1
    assert "explicit archive step" in capsys.readouterr().out
    assert_clean(layout)


@pytest.mark.parametrize("failure", ["same_id", "unsafe_id", "archive_location", "bad_sha"])
def test_invalid_install_contract_rejects_without_archive(layout, failure):
    root, current, candidate, archive, _, _ = layout
    expected = hashlib.sha256(OLD).hexdigest()
    if failure == "same_id":
        candidate.write_bytes(OLD)
    elif failure == "unsafe_id":
        current.write_bytes(b'{"epoch_id":"../old"}')
        expected = hashlib.sha256(current.read_bytes()).hexdigest()
    elif failure == "archive_location":
        archive = root / "elsewhere"
    elif failure == "bad_sha":
        expected = "not a hash"
    previous = current.read_bytes()
    with pytest.raises((ValueError, OSError)):
        replace.install_candidate(root, candidate, expected_current_sha256=expected, archive_dir=archive)
    assert_clean(layout, previous)
    assert not archive.exists()


@pytest.mark.parametrize("failure", ["validation", "input_symlink", "output_symlink", "ancestor"])
def test_prepare_failure_never_writes_current_or_archive(layout, monkeypatch, failure):
    root = layout[0]
    receipt, async_path, sync_path = (root / name for name in ("receipt", "async", "sync"))
    for path in (receipt, async_path, sync_path):
        path.write_bytes(b"{}")
    output = root / "prepared.json"
    monkeypatch.setattr(vulkan_epoch, "assemble", lambda receipt, bundles: {"epoch_id": "new"})
    if failure == "validation":
        def reject(*args, **kwargs):
            raise ValueError("not release valid")
        monkeypatch.setattr(vulkan_epoch, "validate_epoch", reject)
    elif failure == "input_symlink":
        receipt.unlink()
        receipt.symlink_to(async_path)
    elif failure == "output_symlink":
        output.symlink_to(layout[1])
    else:
        directory = root / "real-output"
        directory.mkdir()
        alias = root / "alias-output"
        alias.symlink_to(directory, target_is_directory=True)
        output = alias / "candidate.json"
    with pytest.raises((ValueError, OSError)):
        replace.prepare_candidate(root, receipt, async_path, sync_path, output)
    assert_clean(layout)
    assert not layout[3].exists()
    if failure != "output_symlink":
        assert not output.exists()


def test_partial_archive_is_retained_and_retry_fails_closed(layout, monkeypatch):
    write = replace._write_exclusive

    def partial_write(path, data):
        if path.parent == layout[3]:
            write(path, data[:5])
            raise OSError("injected partial archive")
        write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(replace, "_write_exclusive", partial_write)
        with pytest.raises(OSError, match="partial archive"):
            install(layout)
    assert_clean(layout)
    assert archived(layout).read_bytes() == OLD[:5]
    with pytest.raises(FileExistsError):
        install(layout)
    assert_clean(layout)
    assert archived(layout).read_bytes() == OLD[:5]


def test_post_install_directory_fsync_failure_rolls_back(layout, monkeypatch):
    sync = replace._fsync_directory
    injected = False

    def fail_after_rename(path):
        nonlocal injected
        if layout[1].read_bytes() == NEW and not injected:
            injected = True
            raise OSError("injected directory fsync")
        sync(path)

    monkeypatch.setattr(replace, "_fsync_directory", fail_after_rename)
    with pytest.raises(ValueError, match="previous epoch restored"):
        install(layout)
    assert injected
    assert_clean(layout)
    assert archived(layout).read_bytes() == OLD


def test_failed_rollback_reports_archive_and_keeps_installed_bytes(layout, monkeypatch):
    rename = replace.os.replace
    validate = vulkan_epoch.validate_epoch
    count = 0

    def fail_rollback(source, target):
        if layout[1].read_bytes() == NEW:
            raise OSError("injected rollback rename failure")
        rename(source, target)

    def fail_post(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 3:
            raise ValueError("injected post validation")
        return validate(*args, **kwargs)

    monkeypatch.setattr(replace.os, "replace", fail_rollback)
    monkeypatch.setattr(vulkan_epoch, "validate_epoch", fail_post)
    with pytest.raises(ValueError, match="recovery required") as error:
        install(layout)
    assert str(archived(layout)) in str(error.value)
    assert_clean(layout, NEW)
    assert archived(layout).read_bytes() == OLD


def test_real_release_validator_rejects_malformed_candidate(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    current = docs / "vulkan_current_qualification.json"
    current.write_bytes(OLD)
    candidate = tmp_path / "candidate.json"
    candidate.write_bytes(NEW)
    archive = docs / "vulkan_epoch_archive"
    with pytest.raises(vulkan_epoch.EpochError, match="unsupported shape"):
        replace.install_candidate(tmp_path, candidate,
                                  expected_current_sha256=hashlib.sha256(OLD).hexdigest(),
                                  archive_dir=archive)
    assert current.read_bytes() == OLD
    assert not archive.exists()
    assert not (docs / ".vulkan_epoch_replace.lock").exists()


def test_cli_prepare_install_and_actionable_failure(layout, monkeypatch, capsys):
    root, _, candidate, archive, _, _ = layout
    monkeypatch.setattr(replace, "ROOT", root)
    receipt, async_path, sync_path = (root / name for name in ("receipt", "async", "sync"))
    for path in (receipt, async_path, sync_path):
        path.write_bytes(b"{}")
    monkeypatch.setattr(vulkan_epoch, "assemble", lambda receipt, bundles: {"epoch_id": "new"})
    output = root / "prepared.json"
    monkeypatch.setattr(sys, "argv", ["replace", "prepare", "--receipt", str(receipt),
                                    "--async-bundle", str(async_path), "--sync-bundle", str(sync_path),
                                    "--out", str(output)])
    assert replace.main() == 0
    assert json.loads(capsys.readouterr().out)["epoch_id"] == "new"
    monkeypatch.setattr(sys, "argv", ["replace", "install", "--candidate", str(candidate),
                                    "--expected-current-sha256", hashlib.sha256(OLD).hexdigest(),
                                    "--archive-dir", str(archive)])
    assert replace.main() == 0
    assert json.loads(capsys.readouterr().out)["old_epoch_id"] == "old"
    assert replace.main() == 1
    assert "Stop and review current/lock/archive" in capsys.readouterr().err
    assert_clean(layout, NEW)


@pytest.mark.parametrize("reserved", ["current", "archive", "archive_subtree"])
def test_prepare_rejects_reserved_output_boundaries(layout, monkeypatch, reserved):
    root, current, _, archive, _, _ = layout
    current.unlink()
    archive.mkdir()
    nested = archive / "nested"
    nested.mkdir()
    output = {"current": current, "archive": archive / "unused.json",
              "archive_subtree": nested / "unused.json"}[reserved]
    inputs = [root / name for name in ("receipt", "async", "sync")]
    for path in inputs:
        path.write_bytes(b"{}")
    monkeypatch.setattr(vulkan_epoch, "assemble", lambda receipt, bundles: {"epoch_id": "new"})
    with pytest.raises(ValueError, match="reserved"):
        replace.prepare_candidate(root, *inputs, output)
    assert not output.exists()
    assert not current.exists()
    assert list(archive.iterdir()) == [nested]
    assert not list(nested.iterdir())
    assert layout[4].read_bytes() == b"immutable history\n"


@pytest.mark.parametrize("namespace", ["docs", "current", "archive"])
def test_prepare_rejects_symlinked_reserved_namespace(layout, monkeypatch, namespace):
    root, current, _, archive, _, _ = layout
    current.unlink()
    physical = root / "physical"
    physical.mkdir()
    output = physical / "unused.json"
    if namespace == "docs":
        (root / "docs").rename(root / "old-docs")
        (root / "docs").symlink_to(physical, target_is_directory=True)
        output = physical / current.name
    elif namespace == "current":
        current.symlink_to(output)
    else:
        archive.symlink_to(physical, target_is_directory=True)
    inputs = [root / name for name in ("receipt", "async", "sync")]
    for path in inputs:
        path.write_bytes(b"{}")
    monkeypatch.setattr(vulkan_epoch, "assemble", lambda receipt, bundles: {"epoch_id": "new"})
    with pytest.raises(ValueError, match="symlink"):
        replace.prepare_candidate(root, *inputs, output)
    assert not output.exists()


@pytest.mark.parametrize("primary", ["rollback_failure", "concurrent_change", "success"])
@pytest.mark.parametrize("cleanup", ["temporary_unlink", "lock_close", "lock_unlink", "lock_fsync"])
def test_cli_cleanup_preserves_transaction_diagnostics(layout, monkeypatch, capsys, primary, cleanup):
    root, current, candidate, archive, history, _ = layout
    lock = root / "docs/.vulkan_epoch_replace.lock"
    validate = vulkan_epoch.validate_epoch
    rename = replace.os.replace
    unlink = type(current).unlink
    close = replace.os.close
    sync = replace._fsync_directory
    calls = 0
    cleanup_injected = False

    def post_validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = validate(*args, **kwargs)
        if calls == 3 and primary != "success":
            if primary == "concurrent_change":
                current.write_bytes(b"concurrent writer")
            raise ValueError("primary post-validation failure")
        return result

    def fail_rollback(source, target):
        if primary == "rollback_failure" and current.read_bytes() == NEW:
            raise OSError("primary rollback failure")
        rename(source, target)

    def cleanup_unlink(path, *args, **kwargs):
        nonlocal cleanup_injected
        if ((cleanup == "temporary_unlink" and path.name.startswith(".vulkan-epoch-") and path.exists())
                or (cleanup == "lock_unlink" and path == lock)):
            cleanup_injected = True
            raise OSError(f"injected {cleanup}")
        return unlink(path, *args, **kwargs)

    def cleanup_close(fd):
        nonlocal cleanup_injected
        owned = lock.exists() and replace.os.fstat(fd).st_ino == lock.stat().st_ino
        close(fd)
        if cleanup == "lock_close" and owned:
            cleanup_injected = True
            raise OSError(f"injected {cleanup}")

    def cleanup_sync(path):
        nonlocal cleanup_injected
        if cleanup == "lock_fsync" and path == lock.parent and not lock.exists():
            cleanup_injected = True
            raise OSError(f"injected {cleanup}")
        sync(path)

    monkeypatch.setattr(vulkan_epoch, "validate_epoch", post_validate)
    monkeypatch.setattr(replace.os, "replace", fail_rollback)
    monkeypatch.setattr(type(current), "unlink", cleanup_unlink)
    monkeypatch.setattr(replace.os, "close", cleanup_close)
    monkeypatch.setattr(replace, "_fsync_directory", cleanup_sync)
    monkeypatch.setattr(replace, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["replace", "install", "--candidate", str(candidate),
                                    "--expected-current-sha256", hashlib.sha256(OLD).hexdigest(),
                                    "--archive-dir", str(archive)])
    assert replace.main() == 1
    captured = capsys.readouterr()
    assert cleanup_injected
    assert not captured.out
    assert f"injected {cleanup}" in captured.err
    assert str(archived(layout)) in captured.err
    assert hashlib.sha256(OLD).hexdigest() in captured.err
    if primary == "success":
        assert "installed and validated" in captured.err
    else:
        assert "recovery required" in captured.err
        assert "primary post-validation failure" in captured.err
        if primary == "rollback_failure":
            assert "primary rollback failure" in captured.err
        else:
            assert "current is no longer the exact installed bytes" in captured.err
    assert current.read_bytes() == (b"concurrent writer" if primary == "concurrent_change" else NEW)
    assert archived(layout).read_bytes() == OLD
    assert history.read_bytes() == b"immutable history\n"
    if cleanup != "lock_unlink":
        assert not lock.exists()
