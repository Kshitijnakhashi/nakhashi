"""Match lossless audio files (.wav/.flac) against transcripts (.txt/.json/.csv/.jsonl)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote, urlparse

from nakhashi.io import PathLike

DEFAULT_ALLOWED_AUDIO_FORMATS: tuple[str, ...] = (".wav", ".flac")
_TRANSCRIPT_EXTENSIONS = frozenset({".txt", ".json", ".csv", ".jsonl"})

_IGNORED_FILENAMES = frozenset(
    {
        ".ds_store",
        "thumbs.db",
        "desktop.ini",
        "uuid_mapping.json",
        "manifest.json",
        "batch_state.json",
        "split_report.json",
    }
)

_ID_FIELDS = (
    "file",
    "filename",
    "audio_filepath",
    "audio_path",
    "path",
    "filepath",
    "audio",
    "id",
    "utt_id",
    "utterance_id",
    "clip_id",
    "name",
)

_TEXT_FIELDS = (
    "transcript",
    "text",
    "transcription",
    "caption",
    "sentence",
    "label",
    "utterance",
    "description",
)

_CONTAINER_LIST_KEYS = ("chunks", "records", "items", "data", "transcripts", "rows")
_SINGLE_CLIP_METADATA_KEYS = frozenset(
    {
        "text",
        "transcript",
        "transcription",
        "caption",
        "segments",
        "words",
        "language",
        "duration",
        "duration_sec",
        "sample_rate",
        "channels",
    }
)


@dataclass(frozen=True)
class MatchedPair:
    """A matched lossless audio file and its corresponding transcript entry."""

    key: str
    audio_path: Path
    transcript_source: str
    transcript_path: Path
    row_index: int | None = None
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "audio_path": str(self.audio_path),
            "transcript_source": self.transcript_source,
            "transcript_path": str(self.transcript_path),
            "row_index": self.row_index,
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class UnpairedTranscript:
    """A transcript entry that has no matching lossless audio file."""

    key: str
    source: str
    path: Path
    row_index: int | None = None
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "source": self.source,
            "path": str(self.path),
            "row_index": self.row_index,
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class EmptyTranscript:
    """A 0-byte or whitespace-only transcript flagged for review."""

    key: str
    source: str
    path: Path
    row_index: int | None = None
    reason: str = "empty_or_whitespace"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "source": self.source,
            "path": str(self.path),
            "row_index": self.row_index,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DuplicateStem:
    """Multiple files or rows sharing the same match key."""

    key: str
    side: str  # "audio" | "transcript"
    locations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "side": self.side,
            "locations": list(self.locations),
        }


@dataclass(frozen=True)
class MatchResult:
    """Summary of audio-to-transcript pairing, unpaired items, and quality flags."""

    audio_path: Path
    transcript_path: Path
    recursive: bool
    match_by_relative_path: bool
    allowed_formats: tuple[str, ...]
    total_audio: int
    total_transcripts: int
    matched_count: int
    matched: tuple[MatchedPair, ...]
    unpaired_audio: tuple[Path, ...]
    unpaired_transcripts: tuple[UnpairedTranscript, ...]
    empty_transcripts: tuple[EmptyTranscript, ...]
    invalid_audio_files: tuple[Path, ...]
    duplicate_audio_stems: tuple[DuplicateStem, ...]
    duplicate_transcript_stems: tuple[DuplicateStem, ...]
    warnings: tuple[str, ...]

    @property
    def all_matched(self) -> bool:
        return (
            len(self.unpaired_audio) == 0
            and len(self.unpaired_transcripts) == 0
            and len(self.empty_transcripts) == 0
            and len(self.invalid_audio_files) == 0
            and len(self.duplicate_audio_stems) == 0
            and len(self.duplicate_transcript_stems) == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_path": str(self.audio_path),
            "transcript_path": str(self.transcript_path),
            "recursive": self.recursive,
            "match_by_relative_path": self.match_by_relative_path,
            "allowed_formats": list(self.allowed_formats),
            "total_audio": self.total_audio,
            "total_transcripts": self.total_transcripts,
            "matched_count": self.matched_count,
            "unpaired_audio_count": len(self.unpaired_audio),
            "unpaired_transcript_count": len(self.unpaired_transcripts),
            "empty_transcript_count": len(self.empty_transcripts),
            "invalid_audio_count": len(self.invalid_audio_files),
            "duplicate_audio_stem_count": len(self.duplicate_audio_stems),
            "duplicate_transcript_stem_count": len(self.duplicate_transcript_stems),
            "all_matched": self.all_matched,
            "matched": [item.to_dict() for item in self.matched],
            "unpaired_audio": [str(p) for p in self.unpaired_audio],
            "unpaired_transcripts": [item.to_dict() for item in self.unpaired_transcripts],
            "empty_transcripts": [item.to_dict() for item in self.empty_transcripts],
            "invalid_audio_files": [str(p) for p in self.invalid_audio_files],
            "duplicate_audio_stems": [item.to_dict() for item in self.duplicate_audio_stems],
            "duplicate_transcript_stems": [item.to_dict() for item in self.duplicate_transcript_stems],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class _TranscriptEntry:
    key: str
    source: str
    path: Path
    row_index: int | None
    is_empty: bool
    empty_reason: str | None


def _normalize_formats(allowed_formats: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for ext in allowed_formats:
        item = ext.strip().lower()
        if not item:
            continue
        if not item.startswith("."):
            item = f".{item}"
        if item not in cleaned:
            cleaned.append(item)
    if not cleaned:
        raise ValueError("allowed_formats must contain at least one file extension.")
    return tuple(cleaned)


def _iter_files(target: Path, *, recursive: bool) -> list[Path]:
    if target.is_file():
        return [target]
    iterator = target.rglob("*") if recursive else target.iterdir()
    return sorted(p for p in iterator if p.is_file())


def _is_ignored(path: Path) -> bool:
    name = path.name.lower()
    return name in _IGNORED_FILENAMES or name.startswith("._")


def _extract_key_from_path(
    file_path: Path,
    root: Path,
    *,
    match_by_relative_path: bool,
    ignore_case: bool,
) -> str:
    if match_by_relative_path and root.is_dir():
        rel = file_path.relative_to(root).with_suffix("")
        key = rel.as_posix()
    else:
        key = file_path.stem
    return key.lower() if ignore_case else key


def _extract_key_from_identifier(
    raw: str,
    *,
    match_by_relative_path: bool,
    ignore_case: bool,
) -> str:
    value = raw.strip()
    if value.lower().startswith("file://"):
        parsed = urlparse(value)
        value = unquote(parsed.path)
        if len(value) >= 3 and value[0] == "/" and value[2] == ":":
            value = value[1:]
    # Normalize Windows and POSIX separators uniformly
    normalized = value.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts:
        return ""
    if match_by_relative_path:
        last = Path(parts[-1]).stem
        key = "/".join([*parts[:-1], last])
    else:
        key = Path(parts[-1]).stem
    return key.lower() if ignore_case else key


def _find_case_insensitive_key(row: dict[str, Any], candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(k).strip().lower(): k for k in row.keys() if k is not None}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _text_empty_reason(value: Any) -> str | None:
    if value is None:
        return "empty_text"
    if isinstance(value, str):
        if value == "":
            return "empty_text"
        if not value.strip():
            return "whitespace_only"
        return None
    if isinstance(value, (list, dict)):
        if len(value) == 0:
            return "empty_content"
        return None
    text = str(value)
    if not text.strip():
        return "whitespace_only"
    return None


def _check_file_bytes_empty(path: Path) -> tuple[str | None, str | None]:
    """Return (text, empty_reason). If empty_reason is set, file is 0-byte or whitespace-only."""
    if path.stat().st_size == 0:
        return "", "zero_byte_file"
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if raw == "":
        return raw, "zero_byte_file"
    if not raw.strip():
        return raw, "whitespace_only"
    return raw, None


def _parse_csv_transcript_file(
    path: Path,
    root: Path,
    *,
    match_by_relative_path: bool,
    ignore_case: bool,
) -> list[_TranscriptEntry]:
    raw, file_empty = _check_file_bytes_empty(path)
    if file_empty is not None:
        key = _extract_key_from_path(
            path, root, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
        )
        return [_TranscriptEntry(key=key, source=str(path), path=path, row_index=None, is_empty=True, empty_reason=file_empty)]

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    header_map = {name.strip().lower(): name for name in fieldnames if name is not None}
    id_col = next((header_map[c] for c in _ID_FIELDS if c in header_map), None)
    text_col = next((header_map[c] for c in _TEXT_FIELDS if c in header_map), None)

    if id_col is not None and rows:
        entries: list[_TranscriptEntry] = []
        for idx, row in enumerate(rows, start=2):
            raw_id = str(row.get(id_col) or "").strip()
            if not raw_id:
                continue
            key = _extract_key_from_identifier(
                raw_id, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
            )
            if not key:
                continue
            empty_reason = _text_empty_reason(row.get(text_col)) if text_col is not None else None
            entries.append(
                _TranscriptEntry(
                    key=key,
                    source=f"{path}:row {idx}",
                    path=path,
                    row_index=idx,
                    is_empty=empty_reason is not None,
                    empty_reason=empty_reason,
                )
            )
        if entries:
            return entries

    # Fallback: treat the CSV file itself as a per-file transcript keyed by its filename stem
    key = _extract_key_from_path(
        path, root, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
    )
    is_empty = False
    empty_reason: str | None = None
    if not rows:
        is_empty = True
        empty_reason = "empty_csv_rows"
    elif text_col is not None:
        if all(_text_empty_reason(r.get(text_col)) is not None for r in rows):
            is_empty = True
            empty_reason = "whitespace_only"
    elif all(all(not str(v or "").strip() for v in r.values()) for r in rows):
        is_empty = True
        empty_reason = "whitespace_only"
    return [
        _TranscriptEntry(
            key=key,
            source=str(path),
            path=path,
            row_index=None,
            is_empty=is_empty,
            empty_reason=empty_reason,
        )
    ]


def _extract_rows_entries(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    match_by_relative_path: bool,
    ignore_case: bool,
) -> list[_TranscriptEntry] | None:
    entries: list[_TranscriptEntry] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            return None
        id_col = _find_case_insensitive_key(row, _ID_FIELDS)
        if id_col is None:
            continue
        raw_id = str(row.get(id_col) or "").strip()
        if not raw_id:
            continue
        key = _extract_key_from_identifier(
            raw_id, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
        )
        if not key:
            continue
        text_col = _find_case_insensitive_key(row, _TEXT_FIELDS)
        empty_reason = _text_empty_reason(row.get(text_col)) if text_col is not None else None
        entries.append(
            _TranscriptEntry(
                key=key,
                source=f"{path}:item {idx}",
                path=path,
                row_index=idx,
                is_empty=empty_reason is not None,
                empty_reason=empty_reason,
            )
        )
    return entries if entries else None


def _parse_json_transcript_file(
    path: Path,
    root: Path,
    *,
    match_by_relative_path: bool,
    ignore_case: bool,
) -> list[_TranscriptEntry]:
    raw, file_empty = _check_file_bytes_empty(path)
    stem_key = _extract_key_from_path(
        path, root, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
    )
    if file_empty is not None:
        return [
            _TranscriptEntry(
                key=stem_key,
                source=str(path),
                path=path,
                row_index=None,
                is_empty=True,
                empty_reason=file_empty,
            )
        ]

    if path.suffix.lower() == ".jsonl":
        parsed_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        entries = _extract_rows_entries(
            parsed_rows, path, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
        )
        if entries is not None:
            return entries
        return [
            _TranscriptEntry(
                key=stem_key,
                source=str(path),
                path=path,
                row_index=None,
                is_empty=len(parsed_rows) == 0,
                empty_reason="empty_content" if len(parsed_rows) == 0 else None,
            )
        ]

    payload = json.loads(raw)

    # Case 1: JSON list of row dicts
    if isinstance(payload, list):
        if payload and all(isinstance(item, dict) for item in payload):
            entries = _extract_rows_entries(
                payload, path, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
            )
            if entries is not None:
                return entries
        empty_reason = "empty_content" if len(payload) == 0 else None
        return [
            _TranscriptEntry(
                key=stem_key,
                source=str(path),
                path=path,
                row_index=None,
                is_empty=empty_reason is not None,
                empty_reason=empty_reason,
            )
        ]

    # Case 2: JSON dict
    if isinstance(payload, dict):
        # 2a. Container dict wrapping a list of records
        for container_key in _CONTAINER_LIST_KEYS:
            nested = payload.get(container_key)
            if isinstance(nested, list) and nested and all(isinstance(item, dict) for item in nested):
                entries = _extract_rows_entries(
                    nested, path, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
                )
                if entries is not None:
                    return entries

        # 2b. Flat mapping dict { "clip_001.wav": "hello world", ... }
        lower_keys = {str(k).strip().lower() for k in payload.keys()}
        if (
            len(payload) > 0
            and not (lower_keys & _SINGLE_CLIP_METADATA_KEYS)
            and all(isinstance(v, (str, type(None))) for v in payload.values())
        ):
            entries = []
            for idx, (k, v) in enumerate(payload.items(), start=1):
                key = _extract_key_from_identifier(
                    str(k), match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
                )
                if not key:
                    continue
                empty_reason = _text_empty_reason(v)
                entries.append(
                    _TranscriptEntry(
                        key=key,
                        source=f"{path}:{k}",
                        path=path,
                        row_index=idx,
                        is_empty=empty_reason is not None,
                        empty_reason=empty_reason,
                    )
                )
            if entries:
                return entries

        # 2c. Single-clip transcript JSON (e.g. clip_001.json with {"text": "..."})
        if len(payload) == 0:
            empty_reason = "empty_content"
        else:
            text_col = _find_case_insensitive_key(payload, _TEXT_FIELDS)
            if text_col is not None:
                empty_reason = _text_empty_reason(payload.get(text_col))
            elif "segments" in lower_keys:
                segs = payload.get("segments")
                if isinstance(segs, list) and all(
                    isinstance(s, dict) and _text_empty_reason(s.get("text")) is not None for s in segs
                ):
                    empty_reason = "empty_text"
                else:
                    empty_reason = None
            else:
                empty_reason = None
        return [
            _TranscriptEntry(
                key=stem_key,
                source=str(path),
                path=path,
                row_index=None,
                is_empty=empty_reason is not None,
                empty_reason=empty_reason,
            )
        ]

    # Case 3: JSON string or primitive in a per-file transcript
    empty_reason = _text_empty_reason(payload)
    return [
        _TranscriptEntry(
            key=stem_key,
            source=str(path),
            path=path,
            row_index=None,
            is_empty=empty_reason is not None,
            empty_reason=empty_reason,
        )
    ]


def _collect_transcripts(
    transcript_path: Path,
    *,
    recursive: bool,
    match_by_relative_path: bool,
    ignore_case: bool,
) -> list[_TranscriptEntry]:
    files = _iter_files(transcript_path, recursive=recursive)
    entries: list[_TranscriptEntry] = []

    for f in files:
        if transcript_path.is_dir() and _is_ignored(f):
            continue
        ext = f.suffix.lower()
        if ext not in _TRANSCRIPT_EXTENSIONS:
            continue
        if ext == ".txt":
            _, empty_reason = _check_file_bytes_empty(f)
            key = _extract_key_from_path(
                f, transcript_path, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
            )
            entries.append(
                _TranscriptEntry(
                    key=key,
                    source=str(f),
                    path=f,
                    row_index=None,
                    is_empty=empty_reason is not None,
                    empty_reason=empty_reason,
                )
            )
        elif ext == ".csv":
            entries.extend(
                _parse_csv_transcript_file(
                    f, transcript_path, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
                )
            )
        elif ext in (".json", ".jsonl"):
            entries.extend(
                _parse_json_transcript_file(
                    f, transcript_path, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
                )
            )
    return entries


def _print_match_report(result: MatchResult) -> None:
    print(f"=== nakhashi matcher ===")
    print(f"Audio:       {result.audio_path}")
    print(f"Transcripts: {result.transcript_path}")
    mode = "relative path" if result.match_by_relative_path else "filename stem"
    print(
        f"Mode:        {mode} | recursive={result.recursive} | "
        f"allowed_formats={', '.join(result.allowed_formats)}"
    )
    print(
        f"Totals:      audio={result.total_audio} | transcripts={result.total_transcripts} | "
        f"matched={result.matched_count}"
    )
    print(
        f"Unpaired:    audio={len(result.unpaired_audio)} | "
        f"transcripts={len(result.unpaired_transcripts)} | "
        f"empty_transcripts={len(result.empty_transcripts)}"
    )

    if result.invalid_audio_files:
        print(f"\nInvalid audio files — formats not useful ({len(result.invalid_audio_files)}):")
        for p in result.invalid_audio_files:
            print(f"  [INVALID FORMAT] {p}")

    if result.unpaired_audio:
        print(f"\nUnpaired audio ({len(result.unpaired_audio)}):")
        for p in result.unpaired_audio:
            print(f"  {p}")

    if result.unpaired_transcripts:
        print(f"\nUnpaired transcripts ({len(result.unpaired_transcripts)}):")
        for t in result.unpaired_transcripts:
            empty_tag = " [EMPTY/WHITESPACE]" if t.is_empty else ""
            print(f"  {t.key}  ({t.source}){empty_tag}")

    if result.empty_transcripts:
        print(f"\nEmpty / whitespace-only transcripts ({len(result.empty_transcripts)}):")
        for e in result.empty_transcripts:
            print(f"  {e.key}  ({e.source}) [{e.reason}]")

    if result.duplicate_audio_stems or result.duplicate_transcript_stems:
        print("\nDuplicate stem collisions detected:")
        for dup in (*result.duplicate_audio_stems, *result.duplicate_transcript_stems):
            print(f"  [{dup.side}] '{dup.key}' ({len(dup.locations)} occurrences):")
            for loc in dup.locations:
                print(f"      - {loc}")

    if result.warnings:
        print("\nWarnings / Suggestions:")
        for w in result.warnings:
            print(f"  ! {w}")

    if result.all_matched:
        print("\nStatus: OK — all audio files and transcripts are cleanly paired.")


def matcher(
    audio_path: PathLike,
    transcript_path: PathLike,
    *,
    recursive: bool = True,
    allowed_formats: Sequence[str] = DEFAULT_ALLOWED_AUDIO_FORMATS,
    strict_formats: bool = True,
    match_by_relative_path: bool = False,
    ignore_case: bool = False,
    show: bool = True,
) -> MatchResult:
    """Match lossless audio files (.wav/.flac) against transcripts (.txt/.json/.csv/.jsonl).

    Compares audio files in ``audio_path`` against transcripts in ``transcript_path``
    ignoring file extensions (works with relative or absolute paths, recursively by default).

    - Rejects non-lossless audio formats (anything outside ``allowed_formats``, default
      ``.wav`` and ``.flac``) with ``ValueError("formats not useful: ...")`` when
      ``strict_formats=True``.
    - Supports per-file transcripts (``.txt``, ``.json``, ``.csv``) and multi-row
      manifest files (``.csv``, ``.json``, ``.jsonl``).
    - Flags 0-byte and whitespace-only transcripts.
    - Detects duplicate stem collisions across subdirectories and suggests either
      ``match_by_relative_path=True`` or assigning shared UUIDs to paired files
      (warning against running ``Name_UUID`` independently on already-paired folders).
    """
    a_root = Path(audio_path)
    t_root = Path(transcript_path)
    if not a_root.exists():
        raise FileNotFoundError(f"Audio path does not exist: {audio_path}")
    if not t_root.exists():
        raise FileNotFoundError(f"Transcript path does not exist: {transcript_path}")

    formats = _normalize_formats(allowed_formats)
    allowed_set = set(formats)

    # 1. Discover audio files and validate lossless-only formats
    valid_audio: list[Path] = []
    invalid_audio: list[Path] = []
    for f in _iter_files(a_root, recursive=recursive):
        if a_root.is_dir() and _is_ignored(f):
            continue
        if f.suffix.lower() in allowed_set:
            valid_audio.append(f)
        else:
            invalid_audio.append(f)

    if invalid_audio and strict_formats:
        bad_exts = sorted({p.suffix.lower() or "<no-ext>" for p in invalid_audio})
        sample = ", ".join(str(p) for p in invalid_audio[:5])
        more = f" (+{len(invalid_audio) - 5} more)" if len(invalid_audio) > 5 else ""
        raise ValueError(
            f"formats not useful: expected lossless {', '.join(formats)}, "
            f"found {', '.join(bad_exts)} in {len(invalid_audio)} file(s): {sample}{more}"
        )

    # 2. Discover transcript entries (.txt, .json, .csv, .jsonl)
    transcript_entries = _collect_transcripts(
        t_root,
        recursive=recursive,
        match_by_relative_path=match_by_relative_path,
        ignore_case=ignore_case,
    )

    # 3. Group by match key and detect duplicate stems
    audio_by_key: dict[str, list[Path]] = defaultdict(list)
    for f in valid_audio:
        key = _extract_key_from_path(
            f, a_root, match_by_relative_path=match_by_relative_path, ignore_case=ignore_case
        )
        audio_by_key[key].append(f)

    transcript_by_key: dict[str, list[_TranscriptEntry]] = defaultdict(list)
    for entry in transcript_entries:
        transcript_by_key[entry.key].append(entry)

    dup_audio = tuple(
        DuplicateStem(key=k, side="audio", locations=tuple(str(p) for p in paths))
        for k, paths in sorted(audio_by_key.items())
        if len(paths) > 1
    )
    dup_transcripts = tuple(
        DuplicateStem(key=k, side="transcript", locations=tuple(e.source for e in entries))
        for k, entries in sorted(transcript_by_key.items())
        if len(entries) > 1
    )

    # 4. Pair audio keys vs transcript keys
    audio_keys = set(audio_by_key.keys())
    transcript_keys = set(transcript_by_key.keys())

    matched_pairs: list[MatchedPair] = []
    for key in sorted(audio_keys & transcript_keys):
        # Only pair unambiguously when key is unique on both sides; still pair first if duplicated and warn
        a_file = audio_by_key[key][0]
        t_entry = transcript_by_key[key][0]
        matched_pairs.append(
            MatchedPair(
                key=key,
                audio_path=a_file,
                transcript_source=t_entry.source,
                transcript_path=t_entry.path,
                row_index=t_entry.row_index,
                is_empty=t_entry.is_empty,
            )
        )

    unpaired_audio: list[Path] = []
    for key in sorted(audio_keys - transcript_keys):
        unpaired_audio.extend(audio_by_key[key])

    unpaired_transcripts: list[UnpairedTranscript] = []
    for key in sorted(transcript_keys - audio_keys):
        for entry in transcript_by_key[key]:
            unpaired_transcripts.append(
                UnpairedTranscript(
                    key=entry.key,
                    source=entry.source,
                    path=entry.path,
                    row_index=entry.row_index,
                    is_empty=entry.is_empty,
                )
            )

    empty_transcripts = tuple(
        EmptyTranscript(
            key=entry.key,
            source=entry.source,
            path=entry.path,
            row_index=entry.row_index,
            reason=entry.empty_reason or "empty_or_whitespace",
        )
        for entry in transcript_entries
        if entry.is_empty
    )

    warnings: list[str] = []
    if invalid_audio:
        bad_exts = sorted({p.suffix.lower() or "<no-ext>" for p in invalid_audio})
        warnings.append(
            f"formats not useful: skipped {len(invalid_audio)} non-lossless file(s) ({', '.join(bad_exts)})."
        )
    if empty_transcripts:
        warnings.append(
            f"Found {len(empty_transcripts)} empty or whitespace-only transcript(s) — review before training."
        )
    if dup_audio or dup_transcripts:
        warnings.append(
            "Duplicate filenames/stems found across folders. Either pass match_by_relative_path=True "
            "(--by-relative-path) if subdirectories mirror each other, or assign a shared unique UUID "
            "(e.g. via nakhashi.generate_uuid22 / Name_UUID mapping) to each paired audio+transcript together "
            "(do NOT run Name_UUID separately on audio and transcript folders, as independent random UUIDs will break pairings)."
        )

    result = MatchResult(
        audio_path=a_root,
        transcript_path=t_root,
        recursive=recursive,
        match_by_relative_path=match_by_relative_path,
        allowed_formats=formats,
        total_audio=len(valid_audio),
        total_transcripts=len(transcript_entries),
        matched_count=len(matched_pairs),
        matched=tuple(matched_pairs),
        unpaired_audio=tuple(unpaired_audio),
        unpaired_transcripts=tuple(unpaired_transcripts),
        empty_transcripts=empty_transcripts,
        invalid_audio_files=tuple(invalid_audio),
        duplicate_audio_stems=dup_audio,
        duplicate_transcript_stems=dup_transcripts,
        warnings=tuple(warnings),
    )

    if show:
        _print_match_report(result)

    return result
