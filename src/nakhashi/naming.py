"""Rename files to unique 22-character alphanumeric UUIDs."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from nakhashi.io import PathLike

_BASE62_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_BASE = len(_BASE62_ALPHABET)  # 62
_UUID22_LEN = 22

_AUDIO_EXTENSIONS = frozenset(
    {
        ".wav",
        ".flac",
        ".mp3",
        ".ogg",
        ".opus",
        ".aiff",
        ".aif",
        ".au",
        ".caf",
        ".w64",
        ".rf64",
        ".m4a",
        ".aac",
        ".mp4",
        ".webm",
    }
)

_SKIP_FILENAMES = frozenset({"uuid_mapping.json", ".ds_store", "thumbs.db", "desktop.ini"})


@dataclass(frozen=True)
class RenameResult:
    """Record of a single file renamed (or planned) by Name_UUID."""

    original_path: Path
    new_path: Path
    uuid: str
    renamed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "original_path": str(self.original_path),
            "new_path": str(self.new_path),
            "uuid": self.uuid,
            "renamed": self.renamed,
        }


def generate_uuid22() -> str:
    """Generate a unique 22-character alphanumeric (Base62) encoding of a 128-bit UUIDv4."""
    num = uuid.uuid4().int
    chars: list[str] = []
    while num > 0:
        num, rem = divmod(num, _BASE)
        chars.append(_BASE62_ALPHABET[rem])
    encoded = "".join(reversed(chars))
    return encoded.rjust(_UUID22_LEN, "0")


def _normalize_extensions(extensions: Sequence[str] | None) -> set[str] | None:
    if extensions is None:
        return None
    normalized: set[str] = set()
    for ext in extensions:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        normalized.add(cleaned)
    return normalized


def _collect_targets(
    target: Path,
    *,
    recursive: bool,
    extensions: set[str] | None,
    audio_only: bool,
) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")

    iterator = target.rglob("*") if recursive else target.iterdir()
    files: list[Path] = []
    for item in sorted(iterator):
        if not item.is_file():
            continue
        if item.name.startswith(".") or item.name.lower() in _SKIP_FILENAMES:
            continue
        ext = item.suffix.lower()
        if extensions is not None and ext not in extensions:
            continue
        if audio_only and ext not in _AUDIO_EXTENSIONS:
            continue
        files.append(item)
    return files


def Name_UUID(
    path: PathLike,
    *,
    prefix: str = "",
    suffix: str = "",
    recursive: bool = False,
    extensions: Sequence[str] | None = None,
    audio_only: bool = False,
    dry_run: bool = False,
    save_mapping: bool = True,
    mapping_path: PathLike | None = None,
) -> list[RenameResult]:
    """Rename a file or all files in a directory to unique 22-character alphanumeric UUIDs.

    Preserves each file's original extension (e.g. ``clip.wav`` -> ``0aB9zK...22chars.wav``).

    Parameters
    ----------
    path : str | Path
        A single file path or a directory containing files to rename.
    prefix : str, default ""
        Optional prefix prepended before the 22-character UUID.
    suffix : str, default ""
        Optional suffix appended after the 22-character UUID (before the file extension).
    recursive : bool, default False
        When `path` is a directory, also rename files in subdirectories.
    extensions : Sequence[str] | None, default None
        Optional filter of file extensions to rename (e.g. ``[".wav", ".flac"]``).
    audio_only : bool, default False
        If True, only rename recognized audio files.
    dry_run : bool, default False
        Plan new UUID filenames without renaming files on disk.
    save_mapping : bool, default True
        Save a ``uuid_mapping.json`` file mapping original paths to new UUID paths (when not dry_run).
    mapping_path : str | Path | None, default None
        Custom path for the mapping JSON file. Defaults to ``uuid_mapping.json`` in the target directory.

    Returns
    -------
    list[RenameResult]
        List of rename records in deterministic sorted order.
    """
    target = Path(path)
    ext_filter = _normalize_extensions(extensions)
    files = _collect_targets(target, recursive=recursive, extensions=ext_filter, audio_only=audio_only)
    if not files:
        return []

    used_uuids: set[str] = set()
    used_destinations: set[Path] = set()
    results: list[RenameResult] = []

    for src in files:
        while True:
            uid = generate_uuid22()
            if uid in used_uuids:
                continue
            new_name = f"{prefix}{uid}{suffix}{src.suffix}"
            dst = src.with_name(new_name)
            if dst in used_destinations or dst.exists():
                continue
            used_uuids.add(uid)
            used_destinations.add(dst)
            break

        if not dry_run:
            src.rename(dst)

        results.append(
            RenameResult(
                original_path=src,
                new_path=dst,
                uuid=uid,
                renamed=not dry_run,
            )
        )

    if save_mapping and not dry_run:
        default_dir = target if target.is_dir() else target.parent
        map_file = Path(mapping_path) if mapping_path is not None else (default_dir / "uuid_mapping.json")
        map_file.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, object]] = []
        if map_file.is_file():
            try:
                loaded = json.loads(map_file.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except json.JSONDecodeError:
                existing = []
        existing.extend(r.to_dict() for r in results)
        map_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    return results
