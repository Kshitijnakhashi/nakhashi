"""Manifest loading and source lineage shared by dataset tools."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from nakhashi.io import PathLike

RecordInput = PathLike | Sequence[Mapping[str, Any]]
_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff", ".aif", ".caf", ".w64", ".rf64", ".au", ".m4a", ".aac", ".mp4", ".webm"}


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    inherited: dict[str, Any] = {}
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    elif path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            inherited = {key: payload[key] for key in ("source", "source_id", "track_id") if payload.get(key) is not None}
            rows = next((payload[key] for key in ("chunks", "records", "items", "data") if isinstance(payload.get(key), list)), None)
        else:
            rows = payload
    else:
        raise ValueError("Manifest must be CSV, JSON, or JSONL.")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Manifest must contain a list of record objects: {path}")
    return [{**inherited, **row} for row in rows]


def load_records(data: RecordInput, audio_dir: PathLike | None = None) -> list[dict[str, Any]]:
    """Resolve clip paths and retain captions, lineage and custom metadata.

    Directories discover chunk manifests/metadata recursively and include audio
    files not referenced by those manifests. Missing files raise an error.
    """
    entries: list[tuple[dict[str, Any], Path]] = []
    root = Path(audio_dir).resolve() if audio_dir is not None else None
    if isinstance(data, (str, Path)):
        path = Path(data).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir():
            manifests = sorted(p for p in path.rglob("*") if p.name in {"manifest.json", "metadata.csv", "metadata.json", "metadata.jsonl"})
            for manifest in manifests:
                entries.extend((row, manifest.parent) for row in _read_manifest(manifest))
            # Include originals alongside chunks so source links can join them.
            entries.extend(({"path": str(p)}, path) for p in sorted(path.rglob("*")) if p.is_file() and p.suffix.lower() in _AUDIO_SUFFIXES)
        elif path.suffix.lower() in _AUDIO_SUFFIXES:
            entries = [({"path": str(path)}, path.parent)]
        else:
            entries = [(row, path.parent) for row in _read_manifest(path)]
    else:
        entries = [(dict(row), Path.cwd()) for row in data]

    records: dict[Path, dict[str, Any]] = {}
    for row, base in entries:
        raw = next((row[key] for key in ("path", "audio_filepath", "audio_path", "audio", "file", "filepath", "filename") if row.get(key)), None)
        if raw is None:
            raise ValueError("Every dataset record must contain an audio path.")
        raw_path = Path(raw)
        candidates = [raw_path] if raw_path.is_absolute() else [folder / raw_path for folder in ([root] if root else []) + [base, Path.cwd()]]
        resolved = next((p.resolve() for p in candidates if p.is_file()), None)
        if resolved is None:
            raise FileNotFoundError(f"Audio file referenced by manifest is missing: {raw}")
        row["path"] = str(resolved)
        if row.get("source"):
            source = Path(row["source"])
            if not source.is_absolute():
                possible = [folder / source for folder in ([root] if root else []) + [base, Path.cwd()]]
                source = next((p for p in possible if p.exists()), possible[0])
            row["source"] = str(source.resolve())
        if resolved in records:
            # The raw directory scan adds no metadata and should not erase it.
            previous = records[resolved]
            for key, value in row.items():
                if key in previous and previous[key] not in (None, "") and value not in (None, "") and previous[key] != value:
                    raise ValueError(f"Conflicting metadata for {resolved}: {key}")
            records[resolved] = {**row, **previous}
        else:
            records[resolved] = row
    return [records[key] for key in sorted(records)]


def write_json_files(directory: PathLike, payloads: Mapping[str, Any]) -> None:
    """Write new reports only, rejecting existing destinations before writing."""
    destination = Path(directory)
    for name in payloads:
        if (destination / name).exists():
            raise FileExistsError(f"Output file already exists: {destination / name}")
    encoded = {name: json.dumps(value, indent=2, default=str, allow_nan=False) for name, value in payloads.items()}
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in encoded.items():
        with (destination / name).open("x", encoding="utf-8") as stream:
            stream.write(value)
