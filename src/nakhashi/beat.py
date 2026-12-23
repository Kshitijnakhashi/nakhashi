"""Duration-bounded music clips using beat or supplied downbeat boundaries."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from nakhashi.chunker import ChunkResult, chunker
from nakhashi.io import AudioData, PathLike, load_audio
from nakhashi.music import detect_bpm
from nakhashi.records import write_json_files
from nakhashi.timeparse import TimeValue, parse_duration


@dataclass(frozen=True)
class BeatChunkResult:
    chunk: ChunkResult
    start_aligned: bool
    end_aligned: bool
    confidence: float | None
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {**self.chunk.to_dict(), "start_aligned": self.start_aligned,
                "end_aligned": self.end_aligned, "confidence": self.confidence,
                "fallback_reason": self.fallback_reason}


@dataclass(frozen=True)
class BeatChunkingResult:
    chunks: tuple[BeatChunkResult, ...]
    bpm: float | None
    rhythm_confidence: float | None
    alignment: str
    boundary_source: str
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return dict(chunks=[chunk.to_dict() for chunk in self.chunks], bpm=self.bpm,
                    rhythm_confidence=self.rhythm_confidence, alignment=self.alignment,
                    boundary_source=self.boundary_source, fallback_reason=self.fallback_reason)


def _partition(boundaries: list[int], minimum: int, maximum: int, target: int) -> list[tuple[int, int]] | None:
    """Find a complete bounded partition, preferring lengths close to target."""
    costs = [math.inf] * len(boundaries)
    previous = [-1] * len(boundaries)
    costs[0] = 0.0
    for right in range(1, len(boundaries)):
        low = bisect.bisect_left(boundaries, boundaries[right] - maximum)
        high = bisect.bisect_right(boundaries, boundaries[right] - minimum, 0, right)
        for left in range(low, high):
            duration = boundaries[right] - boundaries[left]
            cost = costs[left] + ((duration - target) / target) ** 2 + 0.05
            if cost < costs[right]:
                costs[right], previous[right] = cost, left
    if previous[-1] < 0:
        return None
    ranges = []
    index = len(boundaries) - 1
    while index:
        left = previous[index]
        ranges.append((boundaries[left], boundaries[index]))
        index = left
    return list(reversed(ranges))


def beat_chunker(
    audio: PathLike | AudioData,
    output_dir: PathLike | None = None,
    *,
    min_duration: TimeValue = 2.0,
    max_duration: TimeValue = 30.0,
    target_duration: TimeValue | None = None,
    min_confidence: float = 0.35,
    alignment: Literal["beat", "bar"] = "beat",
    downbeats: Sequence[TimeValue] | None = None,
    fallback: Literal["fixed", "error"] = "fixed",
    source_id: str | None = None,
    fade_us: float = 0.0,
    output_format: str = "wav",
    dry_run: bool = False,
) -> BeatChunkingResult:
    """Export complete, non-overlapping music clips within duration bounds.

    Internal boundaries follow estimated beats when a complete bounded partition
    exists. The first/last audio edges are retained even if they are off-beat.
    Weak rhythm or incompatible beat spacing triggers an explicit fixed fallback
    (or raises with fallback='error'). Impossible duration bounds always raise.

    Bar alignment requires supplied downbeats; beats alone do not identify bars.
    Estimated confidence is rhythmic evidence, not a correctness probability.
    Supplied downbeats have confidence=None. Output directories must be empty.
    """
    minimum, maximum = parse_duration(min_duration), parse_duration(max_duration)
    target = parse_duration(target_duration) if target_duration is not None else maximum
    if not all(math.isfinite(value) for value in (minimum, maximum, target)) or not 0 < minimum <= target <= maximum:
        raise ValueError("Durations must be finite and satisfy 0 < min <= target <= max.")
    if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1.")
    if alignment not in ("beat", "bar") or fallback not in ("fixed", "error"):
        raise ValueError("Use alignment='beat'/'bar' and fallback='fixed'/'error'.")
    if output_format.lower().lstrip(".") not in ("wav", "flac"):
        raise ValueError("Beat chunks require WAV or FLAC output to preserve exact sample durations.")
    if (alignment == "bar") != (downbeats is not None):
        raise ValueError("Bar alignment requires downbeats; supply them only with alignment='bar'.")
    data = audio if isinstance(audio, AudioData) else load_audio(audio)
    if not isinstance(data.sample_rate, (int, np.integer)) or data.sample_rate <= 0 or data.num_frames == 0:
        raise ValueError("Audio must contain samples at a positive integer sample rate.")
    if data.samples.ndim != 2 or data.samples.shape[1] == 0 or not np.isfinite(data.samples).all():
        raise ValueError("Audio samples must be a finite (frames, channels) array.")
    sr, total = data.sample_rate, data.num_frames
    lo = max(1, math.ceil(minimum * sr - 1e-9))
    hi = math.floor(maximum * sr + 1e-9)
    preferred = round(target * sr)
    if hi < lo or math.ceil(total / hi) > total // lo:
        raise ValueError("Audio duration cannot be completely partitioned within these duration bounds.")

    bpm = None
    confidence = None
    reason = None
    boundary_source = "provided_downbeats" if downbeats is not None else "estimated_beats"
    if downbeats is not None:
        times = [parse_duration(value) for value in downbeats]
        if any(not math.isfinite(value) or value > data.duration for value in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Downbeats must be finite, strictly increasing, and within the clip.")
        if not times:
            raise ValueError("downbeats must contain at least one timestamp.")
    else:
        tempo = detect_bpm(data, min_confidence=min_confidence)
        bpm, confidence = tempo.bpm, tempo.confidence
        times = list(tempo.beat_times_sec)
        if bpm is None or confidence < min_confidence or len(times) < 2:
            reason = "rhythm_unclear"
    rhythmic = {round(time * sr) for time in times if 0 <= time <= data.duration}
    boundaries = sorted(rhythmic | {0, total})
    ranges = _partition(boundaries, lo, hi, preferred) if reason is None else None
    if ranges is None:
        reason = reason or f"no_duration_bounded_{alignment}_partition"
        if fallback == "error":
            raise ValueError(f"Cannot align chunks: {reason}")
        minimum_count = math.ceil(total / hi)
        maximum_count = total // lo
        count = max(minimum_count, min(maximum_count, max(1, round(total / preferred))))
        size, remainder = divmod(total, count)
        cursor = 0
        ranges = []
        for index in range(count):
            end = cursor + size + (index < remainder)
            ranges.append((cursor, end))
            cursor = end
        boundary_source = "fixed_fallback"

    destination = Path(output_dir) if output_dir is not None else None
    if destination is None and not isinstance(audio, AudioData):
        source = Path(audio)
        destination = source.parent / f"{source.stem}_beat_chunks"
    if not dry_run:
        if destination is None:
            raise ValueError("output_dir is required for in-memory audio.")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError(f"Beat output directory must be empty: {destination}")
    exported = chunker(
        audio, destination, timestamps=[(start / sr, end / sr) for start, end in ranges],
        min_duration=minimum, max_duration=maximum, fade_us=fade_us,
        output_format=output_format, source_id=source_id, manifest=False, dry_run=dry_run,
    )
    result = BeatChunkingResult(
        tuple(BeatChunkResult(chunk, reason is None and start in rhythmic,
                              reason is None and end in rhythmic,
                              confidence if reason is None else 0.0, reason)
              for chunk, (start, end) in zip(exported, ranges)),
        bpm, confidence, alignment, boundary_source, reason,
    )
    if not dry_run and destination is not None:
        write_json_files(destination, {"manifest.json": result.to_dict()})
    return result
