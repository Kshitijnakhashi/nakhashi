"""Dataset statistics, deduplication, hallucination guard, and STS turn analyzer (`DataStats`)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from nakhashi.io import PathLike, load_audio, probe_audio
from nakhashi.timeparse import parse_timestamp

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

_MANIFEST_FILENAMES = ("manifest.json", "manifest.jsonl", "metadata.csv", "metadata.json", "metadata.jsonl")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NearDuplicatePair:
    """Pair of acoustically near-duplicate audio files."""

    path_a: Path
    path_b: Path
    similarity: float

    def to_dict(self) -> dict[str, object]:
        return {
            "path_a": str(self.path_a),
            "path_b": str(self.path_b),
            "similarity": round(self.similarity, 5),
        }


@dataclass(frozen=True)
class HallucinationFlag:
    """Flagged audio-transcript alignment or hallucination issue."""

    path: Path
    duration_sec: float
    transcript: str
    cps: float
    silence_pct: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "duration_sec": round(self.duration_sec, 4),
            "transcript": self.transcript,
            "cps": round(self.cps, 3),
            "silence_pct": round(self.silence_pct, 2) if self.silence_pct is not None else None,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class OverlapEvent:
    """An overlapping multi-speaker speech event."""

    start_sec: float
    end_sec: float
    duration_sec: float
    primary_speaker: str
    overlapping_speaker: str
    kind: str  # "backchannel" | "interruption"

    def to_dict(self) -> dict[str, object]:
        return {
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
            "duration_sec": round(self.duration_sec, 4),
            "primary_speaker": self.primary_speaker,
            "overlapping_speaker": self.overlapping_speaker,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class ContextWindow:
    """Sliding dialogue context window for STS training."""

    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    speakers: tuple[str, ...]
    num_turns: int
    has_overlap: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
            "duration_sec": round(self.duration_sec, 4),
            "speakers": list(self.speakers),
            "num_turns": self.num_turns,
            "has_overlap": self.has_overlap,
        }


@dataclass(frozen=True)
class TurnAnalysisResult:
    """STS conversational turn-taking, overlap, and context-window summary."""

    num_turns: int
    speakers: tuple[str, ...]
    mean_gap_ms: float
    median_gap_ms: float
    min_gap_ms: float
    max_gap_ms: float
    overlap_events: tuple[OverlapEvent, ...]
    backchannel_count: int
    interruption_count: int
    total_overlap_sec: float
    overlap_ratio: float
    context_windows: tuple[ContextWindow, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "num_turns": self.num_turns,
            "speakers": list(self.speakers),
            "mean_gap_ms": round(self.mean_gap_ms, 2),
            "median_gap_ms": round(self.median_gap_ms, 2),
            "min_gap_ms": round(self.min_gap_ms, 2),
            "max_gap_ms": round(self.max_gap_ms, 2),
            "backchannel_count": self.backchannel_count,
            "interruption_count": self.interruption_count,
            "total_overlap_sec": round(self.total_overlap_sec, 4),
            "overlap_ratio": round(self.overlap_ratio, 6),
            "overlap_events": [e.to_dict() for e in self.overlap_events],
            "context_windows": [w.to_dict() for w in self.context_windows],
        }


@dataclass(frozen=True)
class DataStatsResult:
    """Comprehensive dataset statistics, integrity, dedup, hallucination, and STS turn report."""

    source: Path
    total_files: int
    valid_audio_files: int
    corrupt_files: tuple[Path, ...]
    total_duration_sec: float
    total_hours: float
    min_duration_sec: float
    max_duration_sec: float
    mean_duration_sec: float
    median_duration_sec: float
    p95_duration_sec: float
    duration_buckets: dict[str, int]
    sample_rates: dict[int, int]
    channels: dict[int, int]
    formats: dict[str, int]
    mismatches: tuple[str, ...]
    # Manifest integrity
    manifest_path: Path | None
    manifest_rows: int
    missing_files: tuple[str, ...]
    orphan_files: tuple[Path, ...]
    empty_transcripts: tuple[str, ...]
    # Deduplication
    exact_duplicates: tuple[tuple[Path, ...], ...]
    near_duplicates: tuple[NearDuplicatePair, ...]
    # Hallucination / alignment guard
    hallucinations: tuple[HallucinationFlag, ...]
    # STS turn analyzer
    turn_analysis: TurnAnalysisResult | None

    def to_dict(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "total_files": self.total_files,
            "valid_audio_files": self.valid_audio_files,
            "corrupt_files": [str(p) for p in self.corrupt_files],
            "total_duration_sec": round(self.total_duration_sec, 4),
            "total_hours": round(self.total_hours, 6),
            "min_duration_sec": round(self.min_duration_sec, 4),
            "max_duration_sec": round(self.max_duration_sec, 4),
            "mean_duration_sec": round(self.mean_duration_sec, 4),
            "median_duration_sec": round(self.median_duration_sec, 4),
            "p95_duration_sec": round(self.p95_duration_sec, 4),
            "duration_buckets": dict(self.duration_buckets),
            "sample_rates": dict(self.sample_rates),
            "channels": dict(self.channels),
            "formats": dict(self.formats),
            "mismatches": list(self.mismatches),
            "manifest_path": str(self.manifest_path) if self.manifest_path is not None else None,
            "manifest_rows": self.manifest_rows,
            "missing_files": list(self.missing_files),
            "orphan_files": [str(p) for p in self.orphan_files],
            "empty_transcripts": list(self.empty_transcripts),
            "exact_duplicates": [[str(p) for p in grp] for grp in self.exact_duplicates],
            "near_duplicates": [p.to_dict() for p in self.near_duplicates],
            "hallucinations": [h.to_dict() for h in self.hallucinations],
            "turn_analysis": self.turn_analysis.to_dict() if self.turn_analysis is not None else None,
        }


# ---------------------------------------------------------------------------
# Manifest parsing helpers
# ---------------------------------------------------------------------------
def _load_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".csv":
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
        return rows
    if suffix == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [r for r in payload if isinstance(r, dict)]
        if isinstance(payload, dict):
            for key in ("chunks", "items", "records", "turns", "turn_structure", "data"):
                val = payload.get(key)
                if isinstance(val, list):
                    return [r for r in val if isinstance(r, dict)]
        raise ValueError(f"Unsupported JSON manifest structure in '{manifest_path}'.")
    raise ValueError(f"Unsupported manifest format '{manifest_path.suffix}'. Use .csv, .json, or .jsonl.")


def _pick_field(row: Mapping[str, Any], candidates: Sequence[str]) -> Any:
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for c in candidates:
        if c in lower_map:
            return lower_map[c]
    return None


def _resolve_audio_ref(raw_ref: str, base_dirs: Sequence[Path]) -> Path | None:
    p = Path(raw_ref)
    if p.is_file():
        return p.resolve()
    for base in base_dirs:
        cand = base / p
        if cand.is_file():
            return cand.resolve()
        cand_name = base / p.name
        if cand_name.is_file():
            return cand_name.resolve()
    return None


# ---------------------------------------------------------------------------
# Acoustic fingerprinting & deduplication
# ---------------------------------------------------------------------------
def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _acoustic_fingerprint(samples: np.ndarray, sample_rate: int, n_time_bins: int = 16, n_freq_bands: int = 8) -> np.ndarray:
    """Compute a compact L2-normalized log-spectral-envelope fingerprint (length = n_time_bins * n_freq_bands)."""
    mono = np.mean(samples, axis=1) if samples.ndim == 2 else samples
    n = mono.shape[0]
    if n < 64:
        return np.zeros(n_time_bins * n_freq_bands, dtype=np.float64)

    # Split waveform into n_time_bins equal segments and compute log-power in n_freq_bands
    edges = np.linspace(0, n, n_time_bins + 1, dtype=int)
    feats: list[np.ndarray] = []
    for i in range(n_time_bins):
        seg = mono[edges[i] : edges[i + 1]]
        if seg.shape[0] < 16:
            feats.append(np.zeros(n_freq_bands, dtype=np.float64))
            continue
        # Cap segment length for FFT speed
        if seg.shape[0] > 4096:
            seg = seg[:4096]
        win = np.hanning(seg.shape[0])
        mag = np.abs(np.fft.rfft(seg * win)) ** 2
        if mag.shape[0] < n_freq_bands:
            feats.append(np.zeros(n_freq_bands, dtype=np.float64))
            continue
        band_edges = np.geomspace(1, mag.shape[0], n_freq_bands + 1, dtype=int)
        band_vals = np.empty(n_freq_bands, dtype=np.float64)
        for b in range(n_freq_bands):
            lo, hi = band_edges[b], max(band_edges[b] + 1, band_edges[b + 1])
            band_vals[b] = math.log1p(float(np.mean(mag[lo:hi])) * 1e4)
        feats.append(band_vals)

    vec = np.concatenate(feats)
    # Zero-mean + L2 normalize so cosine similarity is gain-invariant
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec


def _find_duplicates(
    audio_entries: list[tuple[Path, float, np.ndarray | None]],
    *,
    dup_similarity: float,
) -> tuple[tuple[tuple[Path, ...], ...], tuple[NearDuplicatePair, ...]]:
    """Find exact byte duplicates and acoustically near-duplicate pairs."""
    # 1. Exact duplicates via SHA-256
    by_hash: dict[str, list[Path]] = {}
    for p, _, _ in audio_entries:
        digest = _file_sha256(p)
        by_hash.setdefault(digest, []).append(p)

    exact_groups = tuple(tuple(paths) for paths in by_hash.values() if len(paths) > 1)
    exact_member_pairs: set[tuple[Path, Path]] = set()
    for grp in exact_groups:
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                exact_member_pairs.add((grp[i], grp[j]))
                exact_member_pairs.add((grp[j], grp[i]))

    # 2. Near duplicates via cosine similarity of acoustic fingerprints (bucketed by duration ±5%)
    valid_fps = [(p, dur, fp) for p, dur, fp in audio_entries if fp is not None and float(np.linalg.norm(fp)) > 0.5]
    near_pairs: list[NearDuplicatePair] = []
    n = len(valid_fps)
    for i in range(n):
        p_a, dur_a, fp_a = valid_fps[i]
        for j in range(i + 1, n):
            p_b, dur_b, fp_b = valid_fps[j]
            if (p_a, p_b) in exact_member_pairs:
                continue
            max_dur = max(dur_a, dur_b, 1e-6)
            if abs(dur_a - dur_b) / max_dur > 0.08:
                continue
            sim = float(np.dot(fp_a, fp_b))
            if sim >= dup_similarity:
                near_pairs.append(NearDuplicatePair(path_a=p_a, path_b=p_b, similarity=sim))

    return exact_groups, tuple(near_pairs)


# ---------------------------------------------------------------------------
# Hallucination / alignment guard
# ---------------------------------------------------------------------------
def _has_repetition_loop(text: str, min_repeats: int = 4) -> bool:
    """Detect Whisper-style consecutive repeated words or n-gram loops."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    n = len(words)
    if n < min_repeats:
        return False

    for gram in range(1, min(7, n // min_repeats + 1)):
        for start in range(0, n - gram * min_repeats + 1):
            pattern = words[start : start + gram]
            count = 1
            pos = start + gram
            while pos + gram <= n and words[pos : pos + gram] == pattern:
                count += 1
                pos += gram
            if count >= min_repeats:
                return True

    # Also catch extreme low lexical diversity on long transcripts (>= 20 words, < 20% unique)
    if n >= 20 and (len(set(words)) / float(n)) < 0.20:
        return True
    return False


def _compute_silence_pct(samples: np.ndarray, sample_rate: int, silence_db: float = -45.0) -> float:
    total = samples.shape[0]
    if total == 0:
        return 100.0
    mono = np.mean(samples, axis=1) if samples.ndim == 2 else samples
    hop = max(1, round(sample_rate * 0.02))
    n_full = total // hop
    if n_full == 0:
        rms = np.array([math.sqrt(float(np.mean(mono ** 2)))], dtype=np.float64)
    else:
        rms = np.sqrt(np.mean(mono[: n_full * hop].reshape(n_full, hop) ** 2, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    return (1.0 - float(np.mean(rms_db >= silence_db))) * 100.0


# ---------------------------------------------------------------------------
# STS Turn-Taking & Overlap Analyzer
# ---------------------------------------------------------------------------
def _parse_turns_input(turns: PathLike | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    raw_rows: list[Mapping[str, Any]]
    if isinstance(turns, (str, Path)):
        raw_rows = _load_manifest_rows(Path(turns))
    else:
        raw_rows = list(turns)

    parsed: list[dict[str, Any]] = []
    for row in raw_rows:
        speaker = _pick_field(row, ("speaker", "speaker_id", "spk", "role", "channel"))
        start_raw = _pick_field(row, ("start", "start_sec", "start_time"))
        end_raw = _pick_field(row, ("end", "end_sec", "end_time"))
        if speaker is None or start_raw is None or end_raw is None:
            continue
        s = parse_timestamp(start_raw)
        e = parse_timestamp(end_raw)
        if e <= s:
            continue
        text = _pick_field(row, ("text", "transcript", "utterance"))
        parsed.append(
            {
                "speaker": str(speaker).strip(),
                "start": s,
                "end": e,
                "text": str(text) if text is not None else "",
            }
        )
    parsed.sort(key=lambda t: (t["start"], t["end"]))
    return parsed


def _analyze_turns(
    turns: list[dict[str, Any]],
    *,
    backchannel_max_sec: float = 1.2,
    window_turns: int = 4,
    window_stride: int = 2,
) -> TurnAnalysisResult | None:
    if not turns:
        return None

    speakers = tuple(sorted({t["speaker"] for t in turns}))
    gaps_ms: list[float] = []
    overlaps: list[OverlapEvent] = []
    overlap_intervals: list[tuple[float, float]] = []

    for i in range(1, len(turns)):
        prev = turns[i - 1]
        curr = turns[i]
        if curr["speaker"] != prev["speaker"]:
            gap_sec = curr["start"] - prev["end"]
            gaps_ms.append(gap_sec * 1000.0)

    # Pairwise overlap scan among different speakers
    n = len(turns)
    for i in range(n):
        a = turns[i]
        for j in range(i + 1, n):
            b = turns[j]
            if b["start"] >= a["end"]:
                break
            if b["speaker"] == a["speaker"]:
                continue
            ov_start = max(a["start"], b["start"])
            ov_end = min(a["end"], b["end"])
            if ov_end <= ov_start:
                continue
            ov_dur = ov_end - ov_start
            b_dur = b["end"] - b["start"]
            # Backchannel: short utterance wholly contained inside primary speaker's turn
            is_backchannel = b_dur <= backchannel_max_sec and b["end"] <= a["end"]
            kind = "backchannel" if is_backchannel else "interruption"
            overlaps.append(
                OverlapEvent(
                    start_sec=ov_start,
                    end_sec=ov_end,
                    duration_sec=ov_dur,
                    primary_speaker=a["speaker"],
                    overlapping_speaker=b["speaker"],
                    kind=kind,
                )
            )
            overlap_intervals.append((ov_start, ov_end))

    # Merge overlap intervals to avoid double-counting total overlap time
    merged_ov: list[tuple[float, float]] = []
    for s, e in sorted(overlap_intervals):
        if merged_ov and s <= merged_ov[-1][1]:
            merged_ov[-1] = (merged_ov[-1][0], max(merged_ov[-1][1], e))
        else:
            merged_ov.append((s, e))
    total_ov_sec = sum(e - s for s, e in merged_ov)

    session_start = min(t["start"] for t in turns)
    session_end = max(t["end"] for t in turns)
    total_span = max(session_end - session_start, 1e-6)
    overlap_ratio = total_ov_sec / total_span

    # Build sliding STS dialogue context windows
    w_size = max(1, window_turns)
    w_stride = max(1, window_stride)
    windows: list[ContextWindow] = []
    idx = 0
    w_num = 1
    while idx < n:
        slice_turns = turns[idx : idx + w_size]
        w_start = min(t["start"] for t in slice_turns)
        w_end = max(t["end"] for t in slice_turns)
        w_speakers = tuple(sorted({t["speaker"] for t in slice_turns}))
        has_ov = any(ov.start_sec < w_end and ov.end_sec > w_start for ov in overlaps)
        windows.append(
            ContextWindow(
                index=w_num,
                start_sec=w_start,
                end_sec=w_end,
                duration_sec=w_end - w_start,
                speakers=w_speakers,
                num_turns=len(slice_turns),
                has_overlap=has_ov,
            )
        )
        w_num += 1
        if idx + w_size >= n:
            break
        idx += w_stride

    if gaps_ms:
        arr_gaps = np.array(gaps_ms, dtype=np.float64)
        mean_gap = float(np.mean(arr_gaps))
        median_gap = float(np.median(arr_gaps))
        min_gap = float(np.min(arr_gaps))
        max_gap = float(np.max(arr_gaps))
    else:
        mean_gap = median_gap = min_gap = max_gap = 0.0

    return TurnAnalysisResult(
        num_turns=len(turns),
        speakers=speakers,
        mean_gap_ms=mean_gap,
        median_gap_ms=median_gap,
        min_gap_ms=min_gap,
        max_gap_ms=max_gap,
        overlap_events=tuple(overlaps),
        backchannel_count=sum(1 for o in overlaps if o.kind == "backchannel"),
        interruption_count=sum(1 for o in overlaps if o.kind == "interruption"),
        total_overlap_sec=total_ov_sec,
        overlap_ratio=overlap_ratio,
        context_windows=tuple(windows),
    )


# ---------------------------------------------------------------------------
# Pretty terminal report
# ---------------------------------------------------------------------------
def _print_datastats(res: DataStatsResult) -> None:
    print(f"=== nakhashi DataStats: {res.source} ===")
    print(
        f"Files: {res.valid_audio_files}/{res.total_files} valid"
        + (f" ({len(res.corrupt_files)} corrupt)" if res.corrupt_files else "")
        + f" | Total: {res.total_hours:.3f} hrs ({res.total_duration_sec:.1f}s)"
    )
    if res.valid_audio_files > 0:
        print(
            f"Duration: min={res.min_duration_sec:.2f}s | mean={res.mean_duration_sec:.2f}s | "
            f"median={res.median_duration_sec:.2f}s | p95={res.p95_duration_sec:.2f}s | max={res.max_duration_sec:.2f}s"
        )
        buckets_str = ", ".join(f"{k}={v}" for k, v in res.duration_buckets.items())
        print(f"Buckets: {buckets_str}")
        sr_str = ", ".join(f"{k}Hz:{v}" for k, v in sorted(res.sample_rates.items()))
        ch_str = ", ".join(f"{k}ch:{v}" for k, v in sorted(res.channels.items()))
        fmt_str = ", ".join(f"{k}:{v}" for k, v in sorted(res.formats.items()))
        print(f"Specs: SR=[{sr_str}] | CH=[{ch_str}] | FMT=[{fmt_str}]")

    if res.mismatches:
        print(f"Mismatches: {'; '.join(res.mismatches)}")

    if res.manifest_path is not None:
        print(
            f"Manifest ({res.manifest_path.name}): {res.manifest_rows} rows | "
            f"missing_audio={len(res.missing_files)} | orphan_audio={len(res.orphan_files)} | "
            f"empty_transcripts={len(res.empty_transcripts)}"
        )

    print(
        f"Dedup: exact_groups={len(res.exact_duplicates)} | near_duplicate_pairs={len(res.near_duplicates)}"
    )

    if res.manifest_path is not None or res.hallucinations:
        print(f"Hallucination Guard: {len(res.hallucinations)} suspect pair(s)")
        for h in res.hallucinations[:5]:
            print(f"  - {h.path.name} ({h.duration_sec:.2f}s, {h.cps:.1f} cps): {', '.join(h.reasons)}")

    if res.turn_analysis is not None:
        ta = res.turn_analysis
        print(
            f"STS Turns: {ta.num_turns} turns ({len(ta.speakers)} speakers) | "
            f"gap(mean={ta.mean_gap_ms:.0f}ms, med={ta.median_gap_ms:.0f}ms) | "
            f"overlaps={len(ta.overlap_events)} (backchannels={ta.backchannel_count}, "
            f"interruptions={ta.interruption_count}, {ta.overlap_ratio * 100:.1f}% time) | "
            f"context_windows={len(ta.context_windows)}"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def DataStats(
    path: PathLike,
    *,
    manifest: PathLike | None = None,
    audio_dir: PathLike | None = None,
    turns: PathLike | Sequence[Mapping[str, Any]] | None = None,
    recursive: bool = False,
    check_duplicates: bool = True,
    dup_similarity: float = 0.985,
    check_hallucinations: bool = True,
    min_cps: float = 2.5,
    max_cps: float = 28.0,
    silence_transcript_pct: float = 80.0,
    backchannel_max_sec: float = 1.2,
    window_turns: int = 4,
    window_stride: int = 2,
    show: bool = True,
) -> DataStatsResult:
    """Comprehensive TTS/STT/STS dataset inspector: stats, integrity, dedup, hallucination guard, and turn analysis.

    Parameters
    ----------
    path : str | Path
        Directory of audio files OR path to a manifest file (`.csv`, `.json`, `.jsonl`).
    manifest : str | Path | None, default None
        Optional explicit manifest path when `path` is an audio directory.
        If omitted, auto-detects `manifest.json` / `metadata.csv` / `metadata.jsonl` in `path`.
    audio_dir : str | Path | None, default None
        Optional audio folder to resolve relative paths when `path` is a manifest file.
    turns : str | Path | Sequence[Mapping] | None, default None
        Optional multi-speaker diarization file (`.json`/`.jsonl`/`.csv`) or list of turn dicts
        for STS turn-taking, overlap, backchannel/interruption, and context-window analysis.
        Also auto-runs if the manifest itself contains `speaker`, `start`, and `end` fields.
    recursive : bool, default False
        Recurse into subdirectories when scanning a folder.
    check_duplicates : bool, default True
        Run exact (SHA-256) and acoustic near-duplicate fingerprinting.
    dup_similarity : float, default 0.985
        Cosine similarity threshold in (0, 1] for flagging near-duplicate clips.
    check_hallucinations : bool, default True
        Run TTS/STT alignment & hallucination checks (CPS outliers, repetition loops, silence-heavy transcripts).
    min_cps, max_cps : float, default 2.5 / 28.0
        Expected characters-per-second range for valid speech-transcript alignment.
    silence_transcript_pct : float, default 80.0
        Flag clips with >= 10 transcript characters whose audio is at least this % silent.
    backchannel_max_sec : float, default 1.2
        Maximum duration (seconds) for a contained overlap to be classified as a backchannel.
    window_turns, window_stride : int, default 4 / 2
        Sliding dialogue context window size and stride (in turns) for STS turn analysis.
    show : bool, default True
        Print a formatted summary report to stdout.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Path not found: {source}")

    manifest_path: Path | None = Path(manifest) if manifest is not None else None
    folder_audio_files: list[Path] = []
    base_dirs: list[Path] = []

    if source.is_file():
        if source.suffix.lower() in {".csv", ".json", ".jsonl"}:
            manifest_path = source
            base_dirs.append(source.parent)
            if audio_dir is not None:
                ad = Path(audio_dir)
                base_dirs.insert(0, ad)
                if ad.is_dir():
                    it = ad.rglob("*") if recursive else ad.iterdir()
                    folder_audio_files = [p.resolve() for p in sorted(it) if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS]
        elif source.suffix.lower() in _AUDIO_EXTENSIONS:
            folder_audio_files = [source.resolve()]
            base_dirs.append(source.parent)
        else:
            raise ValueError(f"Unsupported file type: {source}")
    else:
        base_dirs.append(source)
        it = source.rglob("*") if recursive else source.iterdir()
        folder_audio_files = [p.resolve() for p in sorted(it) if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS]
        if manifest_path is None:
            for cand_name in _MANIFEST_FILENAMES:
                cand = source / cand_name
                if cand.is_file():
                    manifest_path = cand
                    break

    if manifest_path is not None and manifest_path.parent not in base_dirs:
        base_dirs.append(manifest_path.parent)

    # 1. Load & validate manifest if present
    manifest_rows: list[dict[str, Any]] = []
    missing_files: list[str] = []
    empty_transcripts: list[str] = []
    transcript_by_path: dict[Path, str] = {}
    referenced_paths: set[Path] = set()
    manifest_audio_files: list[Path] = []

    if manifest_path is not None:
        manifest_rows = _load_manifest_rows(manifest_path)
        for idx_row, row in enumerate(manifest_rows, 1):
            raw_path = _pick_field(
                row, ("path", "audio_filepath", "audio_path", "audio", "file", "filepath", "filename")
            )
            raw_text = _pick_field(row, ("text", "transcript", "transcription", "sentence", "utterance"))
            has_text_col = any(
                str(k).strip().lower() in {"text", "transcript", "transcription", "sentence", "utterance"}
                for k in row.keys()
            )
            row_id = str(raw_path) if raw_path is not None else f"row_{idx_row}"

            if raw_path is not None and str(raw_path).strip():
                resolved = _resolve_audio_ref(str(raw_path).strip(), base_dirs)
                if resolved is None:
                    missing_files.append(str(raw_path).strip())
                else:
                    referenced_paths.add(resolved)
                    manifest_audio_files.append(resolved)
                    if has_text_col:
                        txt = "" if raw_text is None else str(raw_text).strip()
                        if not txt:
                            empty_transcripts.append(row_id)
                        else:
                            transcript_by_path[resolved] = txt
            elif has_text_col:
                txt = "" if raw_text is None else str(raw_text).strip()
                if not txt:
                    empty_transcripts.append(row_id)

    # Determine full audio file set to inspect
    if folder_audio_files:
        all_audio_files = list(dict.fromkeys(folder_audio_files))
        orphan_files = tuple(p for p in all_audio_files if manifest_path is not None and referenced_paths and p not in referenced_paths)
    else:
        all_audio_files = list(dict.fromkeys(manifest_audio_files))
        orphan_files = ()

    # 2. Scan audio metadata, durations, fingerprints, and hallucination checks
    durations: list[float] = []
    sr_counter: Counter[int] = Counter()
    ch_counter: Counter[int] = Counter()
    fmt_counter: Counter[str] = Counter()
    corrupt_files: list[Path] = []
    fp_entries: list[tuple[Path, float, np.ndarray | None]] = []
    hallucinations: list[HallucinationFlag] = []

    need_samples = check_duplicates or (check_hallucinations and bool(transcript_by_path))

    for audio_path in all_audio_files:
        try:
            info = probe_audio(audio_path)
        except Exception:
            corrupt_files.append(audio_path)
            continue

        durations.append(info.duration)
        sr_counter[info.sample_rate] += 1
        ch_counter[info.channels] += 1
        fmt_counter[info.format] += 1

        samples_data = None
        if need_samples:
            try:
                samples_data = load_audio(audio_path)
            except Exception:
                corrupt_files.append(audio_path)
                continue

        fp: np.ndarray | None = None
        if check_duplicates and samples_data is not None:
            fp = _acoustic_fingerprint(samples_data.samples, samples_data.sample_rate)
        if check_duplicates:
            fp_entries.append((audio_path, info.duration, fp))

        if check_hallucinations and audio_path in transcript_by_path:
            text = transcript_by_path[audio_path]
            char_count = len(re.sub(r"\s+", "", text))
            cps = char_count / max(info.duration, 1e-6)
            reasons: list[str] = []
            if cps > max_cps:
                reasons.append(f"cps_too_high({cps:.1f}>{max_cps})")
            elif cps < min_cps and info.duration >= 1.0:
                reasons.append(f"cps_too_low({cps:.1f}<{min_cps})")
            if _has_repetition_loop(text):
                reasons.append("repetition_loop")
            sil_pct: float | None = None
            if samples_data is not None:
                sil_pct = _compute_silence_pct(samples_data.samples, samples_data.sample_rate)
                if char_count >= 10 and sil_pct >= silence_transcript_pct:
                    reasons.append(f"silence_heavy({sil_pct:.1f}%)")
            if reasons:
                hallucinations.append(
                    HallucinationFlag(
                        path=audio_path,
                        duration_sec=info.duration,
                        transcript=text,
                        cps=cps,
                        silence_pct=sil_pct,
                        reasons=tuple(reasons),
                    )
                )

    # Duration distribution stats
    total_dur = float(sum(durations))
    if durations:
        arr_d = np.array(durations, dtype=np.float64)
        min_d = float(np.min(arr_d))
        max_d = float(np.max(arr_d))
        mean_d = float(np.mean(arr_d))
        med_d = float(np.median(arr_d))
        p95_d = float(np.percentile(arr_d, 95))
    else:
        min_d = max_d = mean_d = med_d = p95_d = 0.0

    buckets = {
        "<2s": sum(1 for d in durations if d < 2.0),
        "2-10s": sum(1 for d in durations if 2.0 <= d < 10.0),
        "10-30s": sum(1 for d in durations if 10.0 <= d < 30.0),
        "30s-6m": sum(1 for d in durations if 30.0 <= d <= 360.0),
        ">6m": sum(1 for d in durations if d > 360.0),
    }

    mismatches: list[str] = []
    if len(sr_counter) > 1:
        mismatches.append(f"mixed_sample_rates({sorted(sr_counter.keys())})")
    if len(ch_counter) > 1:
        mismatches.append(f"mixed_channels({sorted(ch_counter.keys())})")
    if len(fmt_counter) > 1:
        mismatches.append(f"mixed_formats({sorted(fmt_counter.keys())})")

    # 3. Deduplication
    if check_duplicates and fp_entries:
        exact_dups, near_dups = _find_duplicates(fp_entries, dup_similarity=dup_similarity)
    else:
        exact_dups, near_dups = (), ()

    # 4. STS Turn Analyzer (explicit turns= or auto-detected multi-speaker manifest)
    turn_analysis: TurnAnalysisResult | None = None
    if turns is not None:
        parsed_turns = _parse_turns_input(turns)
        turn_analysis = _analyze_turns(
            parsed_turns,
            backchannel_max_sec=backchannel_max_sec,
            window_turns=window_turns,
            window_stride=window_stride,
        )
    elif manifest_rows:
        parsed_turns = _parse_turns_input(manifest_rows)
        if parsed_turns:
            turn_analysis = _analyze_turns(
                parsed_turns,
                backchannel_max_sec=backchannel_max_sec,
                window_turns=window_turns,
                window_stride=window_stride,
            )

    result = DataStatsResult(
        source=source,
        total_files=len(all_audio_files),
        valid_audio_files=len(durations),
        corrupt_files=tuple(corrupt_files),
        total_duration_sec=total_dur,
        total_hours=total_dur / 3600.0,
        min_duration_sec=min_d,
        max_duration_sec=max_d,
        mean_duration_sec=mean_d,
        median_duration_sec=med_d,
        p95_duration_sec=p95_d,
        duration_buckets=buckets,
        sample_rates=dict(sr_counter),
        channels=dict(ch_counter),
        formats=dict(fmt_counter),
        mismatches=tuple(mismatches),
        manifest_path=manifest_path,
        manifest_rows=len(manifest_rows),
        missing_files=tuple(missing_files),
        orphan_files=orphan_files,
        empty_transcripts=tuple(empty_transcripts),
        exact_duplicates=exact_dups,
        near_duplicates=near_dups,
        hallucinations=tuple(hallucinations),
        turn_analysis=turn_analysis,
    )

    if show:
        _print_datastats(result)
    return result
