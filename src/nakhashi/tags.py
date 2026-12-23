"""Count bracketed paralinguistic tags ([laugh], [yawn], etc.) and SSML tags across transcripts."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nakhashi.io import PathLike

_TRANSCRIPT_EXTENSIONS = frozenset({".txt", ".csv", ".json", ".jsonl", ".xml", ".ssml"})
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

_TEXT_FIELDS = (
    "transcript",
    "text",
    "transcription",
    "caption",
    "sentence",
    "label",
    "utterance",
    "description",
    "ssml",
)
_CONTAINER_LIST_KEYS = ("chunks", "records", "items", "data", "transcripts", "rows")

# Bracketed tags like [laugh], [clear-throat], [yawn], [music], [speaker_1]
# Requires starting with a letter so numeric refs like [1] or timestamps [00:12] are ignored.
_BRACKET_TAG_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_\- :/]*)\]")

# Opening or self-closing XML/SSML tags (ignores closing tags </...> so pairs count once).
_XML_TAG_RE = re.compile(r"<(?!/)([A-Za-z][A-Za-z0-9_:\-]*)(\s[^<>]*)?/?>")

# W3C SSML 1.1 + standard TTS vendor SSML tag names
_SSML_TAG_NAMES = frozenset(
    {
        "speak",
        "break",
        "prosody",
        "emphasis",
        "say-as",
        "sub",
        "phoneme",
        "audio",
        "p",
        "s",
        "voice",
        "lang",
        "mark",
        "desc",
        "lexicon",
        "lookup",
        "meta",
        "metadata",
        "par",
        "seq",
        "media",
        "w",
        "token",
        "mstts:express-as",
        "mstts:silence",
        "mstts:backgroundaudio",
        "mstts:viseme",
        "amazon:effect",
        "amazon:emotion",
        "amazon:domain",
        "amazon:auto-breaths",
        "google:style",
    }
)
_SSML_PREFIXES = ("mstts:", "amazon:", "google:", "ssml:")


@dataclass(frozen=True)
class DataTagsResult:
    """Summary of paralinguistic bracketed tags and SSML tags found in transcripts."""

    source: Path
    recursive: bool
    case_sensitive: bool
    files_scanned: int
    files_with_tags: int
    transcripts_scanned: int
    transcripts_with_tags: int
    total_tags: int
    total_tag_types: int
    total_bracket_tags: int
    total_bracket_tag_types: int
    total_ssml_tags: int
    total_ssml_tag_types: int
    tag_counts: dict[str, int]
    bracket_tag_counts: dict[str, int]
    ssml_tag_counts: dict[str, int]
    ssml_examples: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "recursive": self.recursive,
            "case_sensitive": self.case_sensitive,
            "files_scanned": self.files_scanned,
            "files_with_tags": self.files_with_tags,
            "transcripts_scanned": self.transcripts_scanned,
            "transcripts_with_tags": self.transcripts_with_tags,
            "total_tags": self.total_tags,
            "total_tag_types": self.total_tag_types,
            "total_bracket_tags": self.total_bracket_tags,
            "total_bracket_tag_types": self.total_bracket_tag_types,
            "total_ssml_tags": self.total_ssml_tags,
            "total_ssml_tag_types": self.total_ssml_tag_types,
            "tag_counts": dict(self.tag_counts),
            "bracket_tag_counts": dict(self.bracket_tag_counts),
            "ssml_tag_counts": dict(self.ssml_tag_counts),
            "ssml_examples": {k: list(v) for k, v in self.ssml_examples.items()},
        }


def _iter_transcript_files(target: Path, *, recursive: bool) -> list[Path]:
    if target.is_file():
        return [target]
    iterator = target.rglob("*") if recursive else target.iterdir()
    files: list[Path] = []
    for p in sorted(iterator):
        if not p.is_file():
            continue
        name = p.name.lower()
        if name in _IGNORED_FILENAMES or name.startswith("._"):
            continue
        if p.suffix.lower() in _TRANSCRIPT_EXTENSIONS:
            files.append(p)
    return files


def _find_text_key(row: dict[str, Any]) -> str | None:
    lower_map = {str(k).strip().lower(): k for k in row.keys() if k is not None}
    for cand in _TEXT_FIELDS:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _extract_texts_from_json_payload(payload: Any) -> list[str]:
    if isinstance(payload, str):
        return [payload]
    if isinstance(payload, list):
        texts: list[str] = []
        for item in payload:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                key = _find_text_key(item)
                if key is not None and isinstance(item.get(key), str):
                    texts.append(item[key])
                elif isinstance(item.get("segments"), list):
                    texts.extend(
                        s["text"] for s in item["segments"] if isinstance(s, dict) and isinstance(s.get("text"), str)
                    )
        return texts
    if isinstance(payload, dict):
        for list_key in _CONTAINER_LIST_KEYS:
            nested = payload.get(list_key)
            if isinstance(nested, list):
                extracted = _extract_texts_from_json_payload(nested)
                if extracted:
                    return extracted
        text_key = _find_text_key(payload)
        if text_key is not None and isinstance(payload.get(text_key), str):
            return [payload[text_key]]
        if isinstance(payload.get("segments"), list):
            return [
                s["text"]
                for s in payload["segments"]
                if isinstance(s, dict) and isinstance(s.get("text"), str)
            ]
        # Flat mapping dict {"clip_1.wav": "[laugh] hello", ...}
        if payload and all(isinstance(v, (str, type(None))) for v in payload.values()):
            return [v for v in payload.values() if isinstance(v, str)]
    return []


def _extract_texts_from_file(path: Path) -> list[str]:
    ext = path.suffix.lower()
    if ext in (".txt", ".xml", ".ssml"):
        return [path.read_text(encoding="utf-8-sig", errors="replace")]
    if ext == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            header_map = {name.strip().lower(): name for name in fieldnames if name is not None}
            text_col = next((header_map[c] for c in _TEXT_FIELDS if c in header_map), None)
            rows = list(reader)
        if text_col is not None:
            return [str(r.get(text_col) or "") for r in rows]
        # Fallback: join all cell values per row if no known transcript column name
        return [" ".join(str(v or "") for v in r.values()) for r in rows]
    if ext == ".jsonl":
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        texts: list[str] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            texts.extend(_extract_texts_from_json_payload(json.loads(line)))
        return texts
    if ext == ".json":
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        if not raw.strip():
            return []
        return _extract_texts_from_json_payload(json.loads(raw))
    return []


def _is_ssml_tag(tag_name: str) -> bool:
    lower = tag_name.lower()
    return lower in _SSML_TAG_NAMES or lower.startswith(_SSML_PREFIXES)


def _sort_counts(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def _print_tags_report(result: DataTagsResult) -> None:
    print(f"=== nakhashi DataTags: {result.source} ===")
    print(
        f"Scanned:     {result.files_scanned} file(s) ({result.files_with_tags} with tags) | "
        f"{result.transcripts_scanned} transcript(s) ({result.transcripts_with_tags} with tags)"
    )
    print(
        f"Total Tags:  {result.total_tags} "
        f"(Bracketed: {result.total_bracket_tags} | SSML: {result.total_ssml_tags})"
    )
    print(
        f"Tag Types:   {result.total_tag_types} "
        f"(Bracketed: {result.total_bracket_tag_types} | SSML: {result.total_ssml_tag_types})"
    )

    if result.total_tags == 0:
        print("\nNo bracketed or SSML tags found.")
        return

    if result.bracket_tag_counts:
        print(f"\nBracketed Tags ({result.total_bracket_tag_types} types, {result.total_bracket_tags} instances):")
        width = max(len(k) for k in result.bracket_tag_counts)
        for tag, count in result.bracket_tag_counts.items():
            pct = 100.0 * count / result.total_tags
            print(f"  {tag:<{width}}  {count:>6}  ({pct:5.1f}%)")

    if result.ssml_tag_counts:
        print(f"\nSSML Tags ({result.total_ssml_tag_types} types, {result.total_ssml_tags} instances):")
        width = max(len(k) for k in result.ssml_tag_counts)
        for tag, count in result.ssml_tag_counts.items():
            pct = 100.0 * count / result.total_tags
            examples = result.ssml_examples.get(tag, ())
            ex_str = f"  e.g. {examples[0]}" if examples else ""
            print(f"  {tag:<{width}}  {count:>6}  ({pct:5.1f}%){ex_str}")


def DataTags(
    path: PathLike,
    *,
    recursive: bool = True,
    case_sensitive: bool = False,
    show: bool = True,
) -> DataTagsResult:
    """Count bracketed tags (e.g. ``[laugh]``, ``[clear-throat]``, ``[yawn]``) and SSML tags.

    Accepts a single transcript/manifest file (``.txt``, ``.csv``, ``.json``, ``.jsonl``,
    ``.xml``, ``.ssml``) or a directory (scanned recursively by default).

    Prints total tags, total tag types, and per-tag instance counts to the terminal
    (when ``show=True``) and returns a structured ``DataTagsResult``.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Transcript path does not exist: {path}")

    files = _iter_transcript_files(source, recursive=recursive)
    bracket_counter: Counter[str] = Counter()
    ssml_counter: Counter[str] = Counter()
    ssml_examples_map: dict[str, list[str]] = defaultdict(list)

    transcripts_scanned = 0
    transcripts_with_tags = 0
    files_with_tags = 0

    for f in files:
        texts = _extract_texts_from_file(f)
        file_has_tag = False
        for text in texts:
            transcripts_scanned += 1
            found_in_text = False

            for match in _BRACKET_TAG_RE.finditer(text):
                inner = " ".join(match.group(1).strip().split())
                if not inner:
                    continue
                norm = inner if case_sensitive else inner.lower()
                tag_key = f"[{norm}]"
                bracket_counter[tag_key] += 1
                found_in_text = True

            for match in _XML_TAG_RE.finditer(text):
                raw_name = match.group(1)
                if not _is_ssml_tag(raw_name):
                    continue
                norm_name = raw_name if case_sensitive else raw_name.lower()
                tag_key = f"<{norm_name}>"
                ssml_counter[tag_key] += 1
                raw_full = match.group(0).strip()
                if raw_full not in ssml_examples_map[tag_key] and len(ssml_examples_map[tag_key]) < 3:
                    ssml_examples_map[tag_key].append(raw_full)
                found_in_text = True

            if found_in_text:
                transcripts_with_tags += 1
                file_has_tag = True

        if file_has_tag:
            files_with_tags += 1

    combined = Counter(bracket_counter)
    combined.update(ssml_counter)

    bracket_sorted = _sort_counts(bracket_counter)
    ssml_sorted = _sort_counts(ssml_counter)
    combined_sorted = _sort_counts(combined)

    result = DataTagsResult(
        source=source,
        recursive=recursive,
        case_sensitive=case_sensitive,
        files_scanned=len(files),
        files_with_tags=files_with_tags,
        transcripts_scanned=transcripts_scanned,
        transcripts_with_tags=transcripts_with_tags,
        total_tags=sum(combined.values()),
        total_tag_types=len(combined),
        total_bracket_tags=sum(bracket_counter.values()),
        total_bracket_tag_types=len(bracket_counter),
        total_ssml_tags=sum(ssml_counter.values()),
        total_ssml_tag_types=len(ssml_counter),
        tag_counts=combined_sorted,
        bracket_tag_counts=bracket_sorted,
        ssml_tag_counts=ssml_sorted,
        ssml_examples={k: tuple(v) for k, v in ssml_examples_map.items()},
    )

    if show:
        _print_tags_report(result)

    return result
