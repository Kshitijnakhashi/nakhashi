"""Standard-library persistence primitives for local, sequential batch jobs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def fingerprint(path: Path) -> dict[str, Any]:
    """Hash every byte; size/mtime stability guards concurrent modification.

    Modification times are recorded as evidence, but content comparisons use only
    size and SHA-256. Merely touching a file does not invalidate its processing.
    """
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError(f"File changed while fingerprinting: {path}")
    return {"policy": "sha256-full-v1", "size_bytes": after.st_size,
            "sha256": digest.hexdigest(), "mtime_ns": after.st_mtime_ns}


def same_content(first: dict | None, second: dict | None) -> bool:
    if first is None or second is None:
        return first is second
    return all(first.get(key) == second.get(key) for key in ("policy", "size_bytes", "sha256"))


def sync_directory(path: Path) -> None:
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def atomic_text(path: Path, text: str, *, replace: bool = True) -> None:
    """Flush/fsync a sibling temporary file and publish with os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        elif os.name == "nt":
            # Windows rename fails if the destination exists, without hard-link
            # privileges (which restricted Windows environments may not grant).
            os.rename(temporary, path)
        else:
            # A hard link publishes a closed file without a check/replace race.
            # Existing destinations fail atomically, including another writer's.
            os.link(temporary, path)
            Path(temporary).unlink()
        sync_directory(path.parent)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_json(path: Path, payload: Any) -> None:
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def contained(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid job-relative output path: {relative}")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Output escapes job directory: {relative}")
    return result


@contextmanager
def job_lock(root: Path):
    """OS advisory locking releases automatically on process exit/crash."""
    root.mkdir(parents=True, exist_ok=True)
    path = contained(root, ".batch.lock")
    with path.open("a+b") as stream:
        if not path.stat().st_size:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Batch job is already running: {root}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
