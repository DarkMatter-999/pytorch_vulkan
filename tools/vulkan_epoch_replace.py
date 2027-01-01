#!/usr/bin/env python3
"""Explicit, offline prepare/install of a release-validated qualification epoch.

Install requires the exact current SHA256 and the fixed docs/vulkan_epoch_archive
directory. Archives are never reused or overwritten; a collision requires human
review, even after a failed install. An existing lock also requires human review.
The lock coordinates cooperating writers only: byte checks and symlink rejection
do not protect against a hostile, noncooperative filesystem writer. Archive-first
and atomic current-slot rename preserve a prior copy, not crash atomicity across
files. After an interruption, review the lock, current bytes and named archive;
never rebind archived evidence as fresh qualification.
Prepare refuses the current-slot and archive subtree, even when absent. Cleanup
failures retain transaction/recovery context and never report install success.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import vulkan_epoch  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _directories(path: Path) -> None:
    """Check supplied spelling, without resolving away symlink ancestors."""
    if ".." in path.parts:
        raise ValueError(f"parent traversal is not allowed: {path}")
    for directory in reversed((path, *path.parents)):
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError(f"not a non-symlink directory: {directory}")


def _write_exclusive(path: Path, data: bytes) -> None:
    _directories(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _regular_bytes(path: Path) -> bytes:
    _directories(path.parent)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"not a regular non-symlink file: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"not a regular non-symlink file: {path}")
        return stream.read()


def _fsync_directory(path: Path) -> None:
    _directories(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _epoch_id(epoch: dict) -> str:
    value = epoch.get("epoch_id") if isinstance(epoch, dict) else None
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
        raise ValueError("epoch_id must contain only A-Z, a-z, 0-9, '_' or '-'")
    return value


def _cleanup(actions, primary, transaction: dict) -> None:
    """Attempt all owned cleanup actions without masking transaction diagnostics."""
    failures = []
    for label, action in actions:
        try:
            action()
        except Exception as error:
            failures.append(f"{label}: {error}")
    if failures:
        message = (f"cleanup failures: {'; '.join(failures)}; "
                   f"transaction context: {json.dumps(transaction, sort_keys=True)}")
        if primary is None:
            raise ValueError(message)
        if isinstance(primary, Exception):
            raise ValueError(f"{primary}; {message}") from primary
        # Preserve interrupt/exit semantics as well as their cleanup diagnostics.
        primary.add_note(message)


@contextmanager
def _temporary(parent: Path, data: bytes, transaction: dict, *, prefix: str = ".vulkan-epoch-"):
    if (not isinstance(prefix, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", prefix) is None
            or prefix in (".", "..")):
        raise ValueError("temporary prefix must be a safe basename")
    _directories(parent)
    path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=prefix, suffix=".tmp",
                                         dir=parent, delete=False) as stream:
            path = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        yield path
    finally:
        # After rename this name is absent. Never remove archives/current here.
        if path is not None:
            _cleanup([(f"temporary unlink {path}", lambda: path.unlink(missing_ok=True))],
                     sys.exc_info()[1], transaction)


@contextmanager
def _lock(docs: Path, transaction: dict, *, name: str = ".vulkan_epoch_replace.lock"):
    if (not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None
            or name in (".", "..")):
        raise ValueError("lock name must be a safe basename")
    _directories(docs)
    path = docs / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    owned = os.fstat(fd)

    def unlink_owned():
        # Do not unlink a lock substituted by another writer.
        try:
            present = path.lstat()
        except FileNotFoundError:
            return
        if (present.st_dev, present.st_ino) == (owned.st_dev, owned.st_ino):
            path.unlink()

    try:
        os.write(fd, f"pid={os.getpid()}\n".encode())
        os.fsync(fd)
        _fsync_directory(docs)
        yield
    finally:
        _cleanup([("lock close", lambda: os.close(fd)),
                  (f"owned lock unlink {path}", unlink_owned),
                  (f"lock directory fsync {docs}", lambda: _fsync_directory(docs))],
                 sys.exc_info()[1], transaction)


def prepare_candidate(root: Path, receipt_path: Path, async_path: Path,
                      sync_path: Path, output: Path) -> dict:
    """Assemble and fully validate before exclusively writing a new candidate."""
    root, output = Path(root), Path(output)
    # Check supplied spelling before comparing boundaries; never resolve away a
    # symlink supplied by the caller. This guard also applies to absent targets.
    _directories(root)
    _directories(output.parent)
    if output.is_symlink():
        raise ValueError(f"candidate output must not be a symlink: {output}")
    current = vulkan_epoch.epoch_path(root).absolute()
    archive = current.parent / "vulkan_epoch_archive"
    # A preexisting alias in the reserved namespace must not let an otherwise
    # ordinary output path create current/archive bytes through that alias.
    if current.parent.exists() or current.parent.is_symlink():
        _directories(current.parent)
    if current.is_symlink() or archive.is_symlink():
        raise ValueError("reserved current/archive namespace must not contain symlinks")
    if output.absolute() == current or output.absolute().is_relative_to(archive):
        raise ValueError(f"candidate output is reserved for explicit installation/archive: {output}")
    receipt = json.loads(_regular_bytes(Path(receipt_path)))
    bundles = {"async": json.loads(_regular_bytes(Path(async_path))),
               "sync": json.loads(_regular_bytes(Path(sync_path)))}
    epoch = vulkan_epoch.assemble(receipt, bundles)
    vulkan_epoch.validate_epoch(Path(root), epoch, release=True)
    epoch_id = _epoch_id(epoch)
    data = (json.dumps(epoch, indent=1, sort_keys=True) + "\n").encode("utf-8")
    _write_exclusive(output, data)
    _fsync_directory(output.parent)
    return {"epoch_id": epoch_id, "candidate_path": str(output), "sha256": _sha(data)}


def install_candidate(root: Path, candidate_path: Path, *,
                      expected_current_sha256: str, archive_dir: Path) -> dict:
    """Archive authenticated raw old bytes, then explicitly replace the current slot.

    Every validation uses full release/history/external checks. A completed archive
    survives every later failure. Rollback is permitted only while the installed
    bytes remain exact; otherwise recovery requires human review, without clobber.
    """
    root, candidate_path, archive_dir = Path(root), Path(candidate_path), Path(archive_dir)
    current = vulkan_epoch.epoch_path(root)
    docs = current.parent
    _directories(docs)
    _directories(archive_dir.parent)
    if archive_dir.absolute() != (docs / "vulkan_epoch_archive").absolute():
        raise ValueError("archive directory must be root/docs/vulkan_epoch_archive")
    if re.fullmatch(r"[0-9a-f]{64}", expected_current_sha256) is None:
        raise ValueError("expected current SHA256 must be 64 lowercase hexadecimal characters")
    _directories(candidate_path.parent)
    if candidate_path.resolve() == current.resolve():
        raise ValueError("candidate must not be the current epoch path")

    transaction = {"current_path": str(current), "expected_current_sha256": expected_current_sha256,
                   "state": "installation not completed"}
    with _lock(docs, transaction):
        old = _regular_bytes(current)
        old_sha = _sha(old)
        if old_sha != expected_current_sha256:
            raise ValueError(f"current epoch SHA256 changed: expected {expected_current_sha256}, got {old_sha}")
        old_id = _epoch_id(json.loads(old))
        new = _regular_bytes(candidate_path)
        epoch = json.loads(new)
        new_id = _epoch_id(epoch)
        if old_id == new_id:
            raise ValueError("replacement requires a fresh epoch_id, not the current identity")
        vulkan_epoch.validate_epoch(root, epoch, release=True)

        if not archive_dir.exists() and not archive_dir.is_symlink():
            archive_dir.mkdir(mode=0o700)
            _fsync_directory(docs)
        _directories(archive_dir)
        archive = archive_dir / f"{old_id}-{old_sha}.json"
        _write_exclusive(archive, old)
        _fsync_directory(archive_dir)
        if _regular_bytes(archive) != old:
            raise ValueError(f"archive verification failed: {archive}; stop for human review")

        recovery = f"recovery required: verified archive {archive}, SHA256 {old_sha}"
        transaction.update(archive_path=str(archive), old_sha256=old_sha,
                           new_sha256=_sha(new), old_epoch_id=old_id, new_epoch_id=new_id,
                           state="archive verified; installation not completed")
        with (_temporary(docs, new, transaction) as install_temp,
              _temporary(docs, old, transaction) as rollback_temp):
            vulkan_epoch.validate_epoch(root, epoch, release=True)
            if _regular_bytes(candidate_path) != new:
                raise ValueError("candidate bytes changed before install; archive retained for review")
            if _regular_bytes(current) != old:
                raise ValueError("current bytes changed before install; archive retained for review")
            os.replace(install_temp, current)
            transaction["state"] = "current renamed; post-install validation pending"
            try:
                _fsync_directory(docs)
                installed = _regular_bytes(current)
                if installed != new:
                    raise ValueError("installed epoch differs from candidate")
                vulkan_epoch.validate_epoch(root, json.loads(installed), release=True)
                if _regular_bytes(current) != new:
                    raise ValueError("current bytes changed during post-install validation")
                transaction["state"] = "installed and validated; cleanup pending"
            except Exception as error:
                try:
                    if _regular_bytes(current) != new:
                        raise ValueError("current is no longer the exact installed bytes")
                    os.replace(rollback_temp, current)
                    _fsync_directory(docs)
                    if _regular_bytes(current) != old:
                        raise ValueError("rollback bytes could not be verified")
                except Exception as rollback_error:
                    transaction["state"] = "recovery required; automatic rollback refused or failed"
                    raise ValueError(f"{recovery}; automatic rollback refused or failed: {rollback_error}; "
                                     f"original failure: {error}") from rollback_error
                transaction["state"] = "install failed; previous epoch restored"
                raise ValueError(f"install failed; previous epoch restored; {recovery}; {error}") from error
        return {"old_epoch_id": old_id, "new_epoch_id": new_id,
                "old_sha256": old_sha, "new_sha256": _sha(new), "archive_path": str(archive)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--receipt", type=Path, required=True)
    prepare.add_argument("--async-bundle", type=Path, required=True)
    prepare.add_argument("--sync-bundle", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    install = sub.add_parser("install")
    install.add_argument("--candidate", type=Path, required=True)
    install.add_argument("--expected-current-sha256", required=True)
    install.add_argument("--archive-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = prepare_candidate(ROOT, args.receipt, args.async_bundle, args.sync_bundle, args.out)
        else:
            result = install_candidate(ROOT, args.candidate,
                                       expected_current_sha256=args.expected_current_sha256,
                                       archive_dir=args.archive_dir)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"epoch replacement failed: {error}. Stop and review current/lock/archive before retrying.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
