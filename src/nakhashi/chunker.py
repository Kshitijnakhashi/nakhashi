"""Core audio chunking engine for nakhashi."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from nakhashi.enhance import enhance_speech
from nakhashi.io import (
    AudioData,
    PathLike,
    load_audio,
    resolve_output_format,
    save_audio,
)
from nakhashi.timeparse import (
    TimeRange,
    TimestampSpec,
    TimeValue,
    parse_duration,
    parse_timestamps,
)

ChunkMode = Literal["auto", "silence", "fixed", "timestamps"]
PadMode = Literal["context", "silence", "context_then_silence"]

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class ChunkResult:
    """Metadata for a single planned or exported audio chunk."""

    index: int
    start_sec: float
    end_sec: float
    padded_start_sec: float
    padded_end_sec: float
    start_sample: int
    end_sample: int
    duration_sec: float
    num_samples: int
    sample_rate: int
    channels: int
    pad_before_us: float
    pad_after_us: float
    label: str | None = None
    path: Path | None = None
    source: str | None = None
    source_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "start_sec": round(self.start_sec, 6),
            "end_sec": round(self.end_sec, 6),
            "padded_start_sec": round(self.padded_start_sec, 6),
            "padded_end_sec": round(self.padded_end_sec, 6),
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "duration_sec": round(self.duration_sec, 6),
            "num_samples": self.num_samples,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "pad_before_us": round(self.pad_before_us, 3),
            "pad_after_us": round(self.pad_after_us, 3),
            "label": self.label,
            "path": str(self.path.resolve()) if self.path is not None else None,
            "source": self.source,
            "source_id": self.source_id,
        }


# ---------------------------------------------------------------------------
# Pure-NumPy RMS energy & silence analysis
# ---------------------------------------------------------------------------
def _compute_frame_rms_db(samples: np.ndarray, sample_rate: int, frame_ms: float) -> tuple[np.ndarray, int]:
    """Compute per-frame RMS levels in dBFS across the full audio array."""
    hop_samples = max(1, round(sample_rate * frame_ms / 1000.0))
    # Mix channels by mean square energy (preserves energy accurately for stereo/mono)
    mono_sq = np.mean(samples ** 2, axis=1) if samples.ndim == 2 else samples ** 2

    n_total = mono_sq.shape[0]
    n_full = n_total // hop_samples
    frames_sq = mono_sq[: n_full * hop_samples].reshape(n_full, hop_samples)
    rms = np.sqrt(np.mean(frames_sq, axis=1))

    rem = n_total % hop_samples
    if rem > 0:
        tail_rms = math.sqrt(float(np.mean(mono_sq[n_full * hop_samples :])))
        rms = np.append(rms, tail_rms)

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    return rms_db, hop_samples


def _detect_speech_spans(
    rms_db: np.ndarray,
    hop_samples: int,
    sample_rate: int,
    total_samples: int,
    silence_db: float,
    min_silence_sec: float,
) -> list[tuple[int, int]]:
    """Return non-silent (speech/active) spans as (start_sample, end_sample)."""
    min_sil_frames = max(1, round(min_silence_sec * sample_rate / hop_samples))
    is_silent = rms_db < silence_db

    silences: list[tuple[int, int]] = []
    start_idx: int | None = None
    n_frames = len(is_silent)

    for i in range(n_frames + 1):
        quiet = bool(is_silent[i]) if i < n_frames else False
        if quiet and start_idx is None:
            start_idx = i
        elif not quiet and start_idx is not None:
            run_len = i - start_idx
            # Treat leading/trailing silence of any length or interior silence >= min_sil_frames as silence
            if run_len >= min_sil_frames or start_idx == 0 or i == n_frames:
                s_samp = min(start_idx * hop_samples, total_samples)
                e_samp = min(i * hop_samples, total_samples)
                if e_samp > s_samp:
                    silences.append((s_samp, e_samp))
            start_idx = None

    spans: list[tuple[int, int]] = []
    cursor = 0
    for s_start, s_end in silences:
        if s_start > cursor:
            spans.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if cursor < total_samples:
        spans.append((cursor, total_samples))

    return spans


def _find_quietest_split(
    rms_db: np.ndarray,
    hop_samples: int,
    lo_sample: int,
    hi_sample: int,
) -> int:
    """Find the lowest-energy sample boundary within [lo_sample, hi_sample]."""
    if hi_sample <= lo_sample:
        return lo_sample

    lo_frame = max(0, lo_sample // hop_samples)
    hi_frame = min(len(rms_db) - 1, hi_sample // hop_samples)
    if hi_frame < lo_frame:
        return (lo_sample + hi_sample) // 2

    best_rel = int(np.argmin(rms_db[lo_frame : hi_frame + 1]))
    best_frame = lo_frame + best_rel
    split_sample = best_frame * hop_samples + hop_samples // 2
    return max(lo_sample, min(hi_sample, split_sample))


# ---------------------------------------------------------------------------
# Segment planners
# ---------------------------------------------------------------------------
def _split_long_span(
    start: int,
    end: int,
    min_samples: int,
    cap_samples: int,
    rms_db: np.ndarray,
    hop_samples: int,
) -> list[tuple[int, int]]:
    """Split a continuous active span > cap_samples at the quietest energy dips."""
    pieces: list[tuple[int, int]] = []
    cur = start
    while end - cur > cap_samples:
        remaining = end - cur
        lo = cur + min_samples
        hi = cur + cap_samples
        # Avoid leaving a trailing fragment shorter than min_samples when possible
        if remaining >= 2 * min_samples:
            hi = min(hi, end - min_samples)
        if hi < lo:
            split_pt = cur + remaining // 2
        else:
            split_pt = _find_quietest_split(rms_db, hop_samples, lo, hi)
        pieces.append((cur, split_pt))
        cur = split_pt
    if end > cur:
        pieces.append((cur, end))
    return pieces


def _rebalance_tail(
    chunks: list[tuple[int, int]],
    min_samples: int,
    max_samples: int,
    rms_db: np.ndarray | None,
    hop_samples: int,
    *,
    drop_short: bool,
) -> list[tuple[int, int]]:
    """Ensure the final chunk respects min_samples when possible."""
    if not chunks:
        return chunks
    if len(chunks) == 1:
        if drop_short and (chunks[0][1] - chunks[0][0]) < min_samples:
            return []
        return chunks

    last_s, last_e = chunks[-1]
    if last_e - last_s >= min_samples:
        return chunks

    prev_s, prev_e = chunks[-2]
    # Option 1: merge tail into previous chunk if total fits in max_samples
    if last_e - prev_s <= max_samples:
        chunks[-2] = (prev_s, last_e)
        chunks.pop()
        return chunks

    if drop_short:
        chunks.pop()
        return chunks

    # Option 2: rebalance the boundary between the last two chunks so both >= min_samples
    if last_e - prev_s >= 2 * min_samples:
        lo = max(prev_s + min_samples, last_e - max_samples)
        hi = min(prev_s + max_samples, last_e - min_samples)
        if lo <= hi:
            if rms_db is not None:
                split_pt = _find_quietest_split(rms_db, hop_samples, lo, hi)
            else:
                split_pt = (lo + hi) // 2
            chunks[-2] = (prev_s, split_pt)
            chunks[-1] = (split_pt, last_e)

    return chunks


def _plan_silence_chunks(
    samples: np.ndarray,
    sample_rate: int,
    min_duration: float,
    max_duration: float,
    target_duration: float | None,
    silence_db: float,
    min_silence: float,
    frame_ms: float,
    drop_short: bool,
) -> list[tuple[int, int]]:
    total_samples = samples.shape[0]
    min_samples = max(1, round(min_duration * sample_rate))
    max_samples = max(min_samples, round(max_duration * sample_rate))
    cap_samples = (
        max(min_samples, min(max_samples, round(target_duration * sample_rate)))
        if target_duration is not None
        else max_samples
    )

    rms_db, hop_samples = _compute_frame_rms_db(samples, sample_rate, frame_ms)
    spans = _detect_speech_spans(rms_db, hop_samples, sample_rate, total_samples, silence_db, min_silence)

    if not spans:
        return []

    # First break any single active span exceeding cap_samples at quietest points
    bounded_spans: list[tuple[int, int]] = []
    for s, e in spans:
        if e - s > cap_samples:
            bounded_spans.extend(_split_long_span(s, e, min_samples, cap_samples, rms_db, hop_samples))
        else:
            bounded_spans.append((s, e))

    # Greedily group consecutive spans so chunks stay within [min_samples, cap_samples]
    chunks: list[tuple[int, int]] = []
    cur_s, cur_e = bounded_spans[0]
    for nxt_s, nxt_e in bounded_spans[1:]:
        combined_len = nxt_e - cur_s
        if combined_len <= cap_samples:
            cur_e = nxt_e
        else:
            chunks.append((cur_s, cur_e))
            cur_s, cur_e = nxt_s, nxt_e
    chunks.append((cur_s, cur_e))

    # If any interior chunk ended up shorter than min_samples (e.g. an isolated short utterance
    # surrounded by long silences), merge with neighbor if within max_samples, or drop if drop_short.
    cleaned: list[tuple[int, int]] = []
    for seg_s, seg_e in chunks:
        if (seg_e - seg_s) < min_samples and cleaned and (seg_e - cleaned[-1][0]) <= max_samples:
            cleaned[-1] = (cleaned[-1][0], seg_e)
        else:
            cleaned.append((seg_s, seg_e))

    cleaned = _rebalance_tail(cleaned, min_samples, max_samples, rms_db, hop_samples, drop_short=drop_short)

    if drop_short:
        cleaned = [(s, e) for s, e in cleaned if (e - s) >= min_samples]

    return cleaned


def _plan_fixed_chunks(
    total_samples: int,
    sample_rate: int,
    min_duration: float,
    max_duration: float,
    target_duration: float | None,
    overlap: float,
    drop_short: bool,
) -> list[tuple[int, int]]:
    min_samples = max(1, round(min_duration * sample_rate))
    max_samples = max(min_samples, round(max_duration * sample_rate))
    chunk_samples = (
        max(min_samples, min(max_samples, round(target_duration * sample_rate)))
        if target_duration is not None
        else max_samples
    )
    overlap_samples = max(0, round(overlap * sample_rate))
    if overlap_samples >= chunk_samples:
        raise ValueError(
            f"overlap ({overlap}s) must be strictly smaller than chunk length ({chunk_samples / sample_rate:.3f}s)."
        )
    step = chunk_samples - overlap_samples

    chunks: list[tuple[int, int]] = []
    pos = 0
    while pos < total_samples:
        end = min(total_samples, pos + chunk_samples)
        chunks.append((pos, end))
        if end >= total_samples:
            break
        pos += step

    if overlap_samples == 0:
        chunks = _rebalance_tail(chunks, min_samples, max_samples, None, 1, drop_short=drop_short)
    elif drop_short and len(chunks) > 1 and (chunks[-1][1] - chunks[-1][0]) < min_samples:
        chunks.pop()

    return chunks


# ---------------------------------------------------------------------------
# Sample-exact slicing, microsecond padding, and anti-click fade
# ---------------------------------------------------------------------------
def _apply_fade(clip: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply a smooth raised-cosine fade-in and fade-out to prevent edge clicks."""
    if fade_samples <= 0 or clip.shape[0] < 2:
        return clip
    n = min(fade_samples, clip.shape[0] // 2)
    if n <= 0:
        return clip
    out = clip.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n, dtype=np.float64)))
    out[:n] *= ramp[:, np.newaxis]
    out[-n:] *= ramp[::-1, np.newaxis]
    return out


def _extract_padded_clip(
    samples: np.ndarray,
    seg_start: int,
    seg_end: int,
    prev_end: int | None,
    next_start: int | None,
    pad_before_samples: int,
    pad_after_samples: int,
    pad_mode: PadMode,
    prevent_overlap: bool,
    fade_samples: int,
) -> tuple[np.ndarray, int, int, int, int]:
    """Slice [seg_start, seg_end) with exact sample padding and return clip + metrics."""
    total_samples = samples.shape[0]
    channels = samples.shape[1]

    # Bounds for context extension
    min_ctx = 0
    max_ctx = total_samples
    if prevent_overlap:
        if prev_end is not None and seg_start >= prev_end:
            min_ctx = prev_end + (seg_start - prev_end) // 2
        if next_start is not None and next_start >= seg_end:
            max_ctx = seg_end + (next_start - seg_end) // 2

    if pad_mode == "silence":
        ctx_start = seg_start
        ctx_end = seg_end
        sil_before = pad_before_samples
        sil_after = pad_after_samples
    elif pad_mode == "context":
        ctx_start = max(min_ctx, seg_start - pad_before_samples)
        ctx_end = min(max_ctx, seg_end + pad_after_samples)
        sil_before = 0
        sil_after = 0
    elif pad_mode == "context_then_silence":
        ctx_start = max(min_ctx, seg_start - pad_before_samples)
        ctx_end = min(max_ctx, seg_end + pad_after_samples)
        sil_before = max(0, pad_before_samples - (seg_start - ctx_start))
        sil_after = max(0, pad_after_samples - (ctx_end - seg_end))
    else:
        raise ValueError(f"Unknown pad_mode '{pad_mode}'. Use 'context', 'silence', or 'context_then_silence'.")

    core = samples[ctx_start:ctx_end]
    parts: list[np.ndarray] = []
    if sil_before > 0:
        parts.append(np.zeros((sil_before, channels), dtype=np.float64))
    parts.append(core)
    if sil_after > 0:
        parts.append(np.zeros((sil_after, channels), dtype=np.float64))

    clip = np.concatenate(parts, axis=0) if len(parts) > 1 else core.copy()
    clip = _apply_fade(clip, fade_samples)

    actual_pad_before = (seg_start - ctx_start) + sil_before
    actual_pad_after = (ctx_end - seg_end) + sil_after
    return clip, ctx_start, ctx_end, actual_pad_before, actual_pad_after


def _sanitize_label(label: str) -> str:
    cleaned = _SAFE_LABEL_RE.sub("_", label.strip()).strip("_")
    return cleaned or "clip"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def chunker(
    audio: PathLike | AudioData,
    output_dir: PathLike | None = None,
    *,
    min_duration: TimeValue = 2.0,
    max_duration: TimeValue = 360.0,
    target_duration: TimeValue | None = None,
    mode: ChunkMode = "auto",
    timestamps: TimestampSpec | None = None,
    enforce_bounds: bool = False,
    overlap: TimeValue = 0.0,
    pad_before: TimeValue = 0.0,
    pad_after: TimeValue = 0.0,
    pad_before_us: float | None = None,
    pad_after_us: float | None = None,
    pad_mode: PadMode = "context",
    prevent_overlap: bool = True,
    fade_us: float = 0.0,
    silence_db: float = -40.0,
    min_silence: TimeValue = 0.4,
    frame_ms: float = 20.0,
    enhance: bool = False,
    enhance_strength: float = 0.6,
    enhance_output: bool = False,
    drop_short: bool = False,
    output_format: str | None = None,
    prefix: str | None = None,
    source_id: str | None = None,
    manifest: bool = True,
    dry_run: bool = False,
) -> list[ChunkResult]:
    """Chunk an audio file by duration bounds, silence pauses, or explicit timestamps.

    Parameters
    ----------
    audio : str | Path | AudioData
        Path to an audio file (WAV, FLAC, MP3, OGG, Opus, AIFF, etc.) or an in-memory AudioData.
    output_dir : str | Path | None
        Directory where output chunks (and optional manifest.json) are saved.
        Defaults to `<input_stem>_chunks` next to the input file (required if `audio` is AudioData
        and `dry_run=False`).
    min_duration : float | str, default 2.0
        Minimum chunk duration in seconds (or unit string like "2s", "500ms").
    max_duration : float | str, default 360.0
        Maximum chunk duration in seconds (default 6 minutes, or e.g. "6m").
    target_duration : float | str | None, default None
        Optional preferred chunk length within [min_duration, max_duration].
    mode : {"auto", "silence", "fixed", "timestamps"}, default "auto"
        - "auto": Uses "timestamps" if `timestamps` is provided; otherwise silence-aware chunking
          with automatic fallback to fixed chunking if the whole file is silent.
        - "silence": Splits at low-energy pauses respecting [min_duration, max_duration].
        - "fixed": Uniform fixed-length chunks (with optional `overlap`).
        - "timestamps": Cuts strictly according to `timestamps`.
    timestamps : str | Path | Iterable | None
        Explicit cuts: comma string ("0:00-0:15, 0:20-1:05"), list of tuples/dicts/strings,
        or a path to a .csv/.json/.txt file.
    enforce_bounds : bool, default False
        In "timestamps" mode, filter out ranges shorter than `min_duration` and split ranges
        longer than `max_duration`. When False (default), user timestamps are honored verbatim.
    overlap : float | str, default 0.0
        Overlap between adjacent chunks in "fixed" mode.
    pad_before, pad_after : float | str, default 0.0
        Padding before/after each chunk in seconds or unit strings (e.g. "500us", "200ms").
    pad_before_us, pad_after_us : float | None, default None
        Explicit padding in microseconds (overrides `pad_before` / `pad_after` if provided).
    pad_mode : {"context", "silence", "context_then_silence"}, default "context"
        How padding is added around each chunk.
    prevent_overlap : bool, default True
        Cap context padding at half the gap to neighboring chunks so clips never bleed.
    fade_us : float, default 0.0
        Optional anti-click raised-cosine fade-in/out duration in microseconds (e.g. 2000 = 2ms).
    silence_db : float, default -40.0
        RMS threshold in dBFS below which audio is considered silent.
    min_silence : float | str, default 0.4
        Minimum silence duration to treat as a pause split candidate.
    frame_ms : float, default 20.0
        Frame hop size in milliseconds for RMS energy analysis.
    enhance : bool, default False
        Reduce noise before silence detection using native NumPy spectral gating.
        Chunk boundaries use enhanced audio; exported samples use the original audio.
    enhance_strength : float, default 0.6
        Noise suppression strength from 0 to 1 when ``enhance=True``.
    enhance_output : bool, default False
        Export enhanced samples as well. Requires ``enhance=True``. Enhancement
        preserves frame count, sample rate, channels, and sample alignment.
    drop_short : bool, default False
        Drop chunks shorter than `min_duration` if they cannot be merged or rebalanced.
    output_format : str | None, default None
        Output file format ("wav", "flac", "ogg", "mp3"). Defaults to preserving the input format.
    prefix : str | None, default None
        Filename prefix for written chunks. Defaults to the input file's stem (or "chunk").
    source_id : str | None, default None
        Original track/group identity for dataset splitting. Defaults to the
        resolved input file path. Supply this for in-memory audio or variants.
    manifest : bool, default True
        Write a `manifest.json` file in `output_dir` describing every chunk.
    dry_run : bool, default False
        Plan chunks and return `ChunkResult` objects without writing audio files to disk.
    """
    min_sec = parse_duration(min_duration)
    max_sec = parse_duration(max_duration)
    if min_sec <= 0:
        raise ValueError(f"min_duration must be > 0, got {min_duration!r}")
    if max_sec < min_sec:
        raise ValueError(f"max_duration ({max_sec}s) must be >= min_duration ({min_sec}s)")

    target_sec = parse_duration(target_duration) if target_duration is not None else None
    if target_sec is not None and not (min_sec <= target_sec <= max_sec):
        raise ValueError(
            f"target_duration ({target_sec}s) must lie within [min_duration={min_sec}s, max_duration={max_sec}s]"
        )

    overlap_sec = parse_duration(overlap)
    min_sil_sec = parse_duration(min_silence)
    if frame_ms <= 0:
        raise ValueError(f"frame_ms must be > 0, got {frame_ms}")
    if fade_us < 0:
        raise ValueError(f"fade_us cannot be negative, got {fade_us}")
    if enhance_output and not enhance:
        raise ValueError("enhance_output=True requires enhance=True.")

    eff_pad_before_us = float(pad_before_us) if pad_before_us is not None else parse_duration(pad_before) * 1_000_000.0
    eff_pad_after_us = float(pad_after_us) if pad_after_us is not None else parse_duration(pad_after) * 1_000_000.0
    if eff_pad_before_us < 0 or eff_pad_after_us < 0:
        raise ValueError("Padding values cannot be negative.")

    # Load audio
    source_path: Path | None = None
    if isinstance(audio, AudioData):
        data = audio
    else:
        source_path = Path(audio)
        data = load_audio(source_path)

    sr = data.sample_rate
    total_samples = data.num_frames
    if total_samples == 0:
        return []

    analysis_samples = data.samples
    export_samples = data.samples
    if enhance:
        enhanced = enhance_speech(data, strength=enhance_strength)
        analysis_samples = enhanced.samples
        if enhance_output:
            export_samples = enhanced.samples

    # Determine active mode
    resolved_mode: ChunkMode
    if timestamps is not None:
        resolved_mode = "timestamps"
    elif mode == "timestamps":
        raise ValueError("mode='timestamps' requires the `timestamps` parameter.")
    else:
        resolved_mode = mode

    # Plan segments as (start_sample, end_sample, label)
    planned: list[tuple[int, int, str | None]] = []

    if resolved_mode == "timestamps":
        ranges: list[TimeRange] = parse_timestamps(timestamps)  # type: ignore[arg-type]
        if not ranges:
            return []
        min_samples = max(1, round(min_sec * sr))
        max_samples = max(min_samples, round(max_sec * sr))
        for tr in ranges:
            s_samp = max(0, min(total_samples, round(tr.start * sr)))
            e_samp = max(0, min(total_samples, round(tr.end * sr)))
            if e_samp <= s_samp:
                continue
            if enforce_bounds:
                if e_samp - s_samp < min_samples:
                    continue
                if e_samp - s_samp > max_samples:
                    sub_chunks = _plan_fixed_chunks(
                        e_samp - s_samp, sr, min_sec, max_sec, target_sec, 0.0, drop_short
                    )
                    for idx_sub, (sub_s, sub_e) in enumerate(sub_chunks, 1):
                        sub_lbl = f"{tr.label}_{idx_sub}" if tr.label else None
                        planned.append((s_samp + sub_s, s_samp + sub_e, sub_lbl))
                    continue
            planned.append((s_samp, e_samp, tr.label))
    elif resolved_mode == "fixed":
        raw_chunks = _plan_fixed_chunks(total_samples, sr, min_sec, max_sec, target_sec, overlap_sec, drop_short)
        planned = [(s, e, None) for s, e in raw_chunks]
    elif resolved_mode in ("auto", "silence"):
        raw_chunks = _plan_silence_chunks(
            analysis_samples, sr, min_sec, max_sec, target_sec, silence_db, min_sil_sec, frame_ms, drop_short
        )
        if not raw_chunks and resolved_mode == "auto":
            raw_chunks = _plan_fixed_chunks(total_samples, sr, min_sec, max_sec, target_sec, overlap_sec, drop_short)
        planned = [(s, e, None) for s, e in raw_chunks]
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'auto', 'silence', 'fixed', or 'timestamps'.")

    if not planned:
        return []

    # Prepare output directory & naming
    out_dir: Path | None = None
    if not dry_run:
        if output_dir is not None:
            out_dir = Path(output_dir)
        elif source_path is not None:
            out_dir = source_path.parent / f"{source_path.stem}_chunks"
        else:
            raise ValueError("`output_dir` must be provided when passing in-memory AudioData with dry_run=False.")
        out_dir.mkdir(parents=True, exist_ok=True)

    file_prefix = prefix or (source_path.stem if source_path is not None else "chunk")
    ext, sf_format, sf_subtype = resolve_output_format(output_format, data.format, data.subtype)

    pad_before_samples = round(eff_pad_before_us * sr / 1_000_000.0)
    pad_after_samples = round(eff_pad_after_us * sr / 1_000_000.0)
    fade_samples = round(fade_us * sr / 1_000_000.0)
    pad_digits = max(3, len(str(len(planned))))

    # Sort neighbor lookups by start_sample so prevent_overlap works even on unordered timestamps
    order = sorted(range(len(planned)), key=lambda i: planned[i][0])
    neighbor_bounds: dict[int, tuple[int | None, int | None]] = {}
    for pos_in_order, orig_idx in enumerate(order):
        prev_end = planned[order[pos_in_order - 1]][1] if pos_in_order > 0 else None
        next_start = planned[order[pos_in_order + 1]][0] if pos_in_order + 1 < len(order) else None
        neighbor_bounds[orig_idx] = (prev_end, next_start)

    results: list[ChunkResult] = []
    for idx, (seg_s, seg_e, label) in enumerate(planned):
        prev_end, next_start = neighbor_bounds[idx]
        clip, ctx_s, ctx_e, act_before, act_after = _extract_padded_clip(
            export_samples,
            seg_s,
            seg_e,
            prev_end,
            next_start,
            pad_before_samples,
            pad_after_samples,
            pad_mode,
            prevent_overlap,
            fade_samples,
        )

        out_path: Path | None = None
        if not dry_run and out_dir is not None:
            num_str = str(idx + 1).zfill(pad_digits)
            suffix_label = f"_{_sanitize_label(label)}" if label else ""
            out_path = out_dir / f"{file_prefix}_{num_str}{suffix_label}{ext}"
            save_audio(out_path, clip, sr, fmt=sf_format, subtype=sf_subtype)

        results.append(
            ChunkResult(
                index=idx + 1,
                start_sec=seg_s / sr,
                end_sec=seg_e / sr,
                padded_start_sec=ctx_s / sr,
                padded_end_sec=ctx_e / sr,
                start_sample=seg_s,
                end_sample=seg_e,
                duration_sec=clip.shape[0] / sr,
                num_samples=int(clip.shape[0]),
                sample_rate=sr,
                channels=data.channels,
                pad_before_us=act_before * 1_000_000.0 / sr,
                pad_after_us=act_after * 1_000_000.0 / sr,
                label=label,
                path=out_path,
                source=str(source_path.resolve()) if source_path is not None else None,
                source_id=source_id or (str(source_path.resolve()) if source_path is not None else None),
            )
        )

    if manifest and not dry_run and out_dir is not None:
        manifest_payload = {
            "source": str(source_path.resolve()) if source_path is not None else None,
            "source_id": source_id or (str(source_path.resolve()) if source_path is not None else None),
            "mode": resolved_mode,
            "sample_rate": sr,
            "channels": data.channels,
            "total_duration_sec": round(total_samples / sr, 6),
            "num_chunks": len(results),
            "enhancement": {
                "enabled": enhance,
                "strength": enhance_strength if enhance else None,
                "export_enhanced": enhance_output,
            },
            "chunks": [r.to_dict() for r in results],
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest_payload, indent=2),
            encoding="utf-8",
        )

    return results
