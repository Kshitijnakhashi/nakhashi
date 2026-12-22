"""Silence-sense Voice Activity Detection (VAD) using Short-Time Energy and ZCR (`manmay`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import numpy as np

from nakhashi.io import AudioData, PathLike, load_audio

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


@dataclass(frozen=True)
class VoiceSegment:
    """An active speech segment detected by `manmay`."""

    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    mean_energy: float
    mean_energy_db: float
    mean_zcr: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "start_sec": round(self.start_sec, 6),
            "end_sec": round(self.end_sec, 6),
            "duration_sec": round(self.duration_sec, 6),
            "mean_energy": round(self.mean_energy, 8),
            "mean_energy_db": round(self.mean_energy_db, 3),
            "mean_zcr": round(self.mean_zcr, 6),
        }


@dataclass(frozen=True)
class VADResult:
    """Complete silence-sense VAD analysis returned by `manmay`."""

    path: Path | None
    sample_rate: int
    duration_sec: float
    voice_segments: tuple[VoiceSegment, ...]
    silence_segments: tuple[tuple[float, float], ...]
    speech_duration_sec: float
    silence_duration_sec: float
    speech_ratio: float
    silence_ratio: float
    energy_threshold_db: float
    zcr_threshold: float
    total_frames: int
    speech_frames: int

    def to_timestamps(self) -> list[tuple[float, float]]:
        """Return detected active voice intervals as `(start_sec, end_sec)` pairs for `chunker()`."""
        return [(seg.start_sec, seg.end_sec) for seg in self.voice_segments]

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path) if self.path is not None else None,
            "sample_rate": self.sample_rate,
            "duration_sec": round(self.duration_sec, 6),
            "num_voice_segments": len(self.voice_segments),
            "speech_duration_sec": round(self.speech_duration_sec, 6),
            "silence_duration_sec": round(self.silence_duration_sec, 6),
            "speech_ratio": round(self.speech_ratio, 6),
            "silence_ratio": round(self.silence_ratio, 6),
            "energy_threshold_db": round(self.energy_threshold_db, 3),
            "zcr_threshold": round(self.zcr_threshold, 6),
            "total_frames": self.total_frames,
            "speech_frames": self.speech_frames,
            "voice_segments": [seg.to_dict() for seg in self.voice_segments],
            "silence_segments": [[round(s, 6), round(e, 6)] for s, e in self.silence_segments],
        }


def _frame_signal(mono: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Slice 1D signal into overlapping frames of shape (num_frames, frame_len)."""
    n = mono.shape[0]
    if n == 0:
        return np.empty((0, frame_len), dtype=np.float64)
    if n < frame_len:
        padded = np.zeros(frame_len, dtype=np.float64)
        padded[:n] = mono
        return padded[np.newaxis, :]

    num_frames = 1 + (n - frame_len) // hop_len
    stride = mono.strides[0]
    view = np.lib.stride_tricks.as_strided(
        mono,
        shape=(num_frames, frame_len),
        strides=(hop_len * stride, stride),
    )
    return np.array(view, dtype=np.float64, copy=True)


def _compute_ste_and_zcr(
    mono: np.ndarray,
    sample_rate: int,
    frame_ms: float,
    hop_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute per-frame Short-Time Energy (linear & dB) and Zero Crossing Rate."""
    frame_len = max(16, round(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, round(sample_rate * hop_ms / 1000.0))
    frames = _frame_signal(mono, frame_len, hop_len)
    if frames.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, frame_len, hop_len

    # Short-Time Energy: mean squared amplitude per frame
    ste = np.mean(frames ** 2, axis=1)
    ste_db = 10.0 * np.log10(np.maximum(ste, 1e-12))

    # Zero Crossing Rate: fraction of adjacent sign changes per frame
    non_neg = frames >= 0.0
    crossings = np.sum(non_neg[:, 1:] != non_neg[:, :-1], axis=1)
    zcr = crossings.astype(np.float64) / float(frame_len - 1)

    return ste, ste_db, zcr, frame_len, hop_len


def _resolve_energy_threshold_db(
    ste_db: np.ndarray,
    *,
    energy_threshold: float | None,
    energy_db_threshold: float | None,
    min_energy_db: float,
    adaptive_margin_db: float,
) -> float:
    if energy_threshold is not None:
        return 10.0 * math.log10(max(energy_threshold, 1e-12))
    if energy_db_threshold is not None:
        return float(energy_db_threshold)

    # Adaptive silence-sense threshold anchored to the lower-percentile noise floor
    noise_floor_db = float(np.percentile(ste_db, 10))
    peak_db = float(np.max(ste_db))
    # If the clip is nearly uniform active speech (no silence floor), don't push threshold above speech
    if peak_db - noise_floor_db < adaptive_margin_db:
        return max(min_energy_db, peak_db - adaptive_margin_db)
    return max(min_energy_db, noise_floor_db + adaptive_margin_db)


def _smooth_and_extract_intervals(
    speech_mask: np.ndarray,
    hop_len: int,
    frame_len: int,
    sample_rate: int,
    duration_sec: float,
    min_silence_ms: float,
    min_speech_ms: float,
) -> list[tuple[int, int, float, float]]:
    """Extract frame-range & time intervals after gap-bridging and short-blip removal."""
    n = len(speech_mask)
    if n == 0 or not np.any(speech_mask):
        return []

    raw_runs: list[tuple[int, int]] = []
    start_idx: int | None = None
    for i in range(n + 1):
        active = bool(speech_mask[i]) if i < n else False
        if active and start_idx is None:
            start_idx = i
        elif not active and start_idx is not None:
            raw_runs.append((start_idx, i))  # [start_idx, end_idx) in frames
            start_idx = None

    # Merge runs separated by brief pauses < min_silence_ms
    min_sil_sec = min_silence_ms / 1000.0
    merged: list[tuple[int, int]] = [raw_runs[0]]
    for f_start, f_end in raw_runs[1:]:
        prev_s, prev_e = merged[-1]
        prev_end_sec = ((prev_e - 1) * hop_len + frame_len) / sample_rate
        curr_start_sec = (f_start * hop_len) / sample_rate
        if curr_start_sec - prev_end_sec < min_sil_sec:
            merged[-1] = (prev_s, f_end)
        else:
            merged.append((f_start, f_end))

    # Filter out short micro-blips < min_speech_ms
    min_speech_sec = min_speech_ms / 1000.0
    intervals: list[tuple[int, int, float, float]] = []
    for f_start, f_end in merged:
        s_sec = (f_start * hop_len) / sample_rate
        e_sec = min(duration_sec, ((f_end - 1) * hop_len + frame_len) / sample_rate)
        if e_sec - s_sec >= min_speech_sec:
            intervals.append((f_start, f_end, s_sec, e_sec))

    return intervals


def _complement_silences(
    voice_intervals: list[tuple[int, int, float, float]],
    duration_sec: float,
) -> tuple[tuple[float, float], ...]:
    if duration_sec <= 0:
        return ()
    if not voice_intervals:
        return ((0.0, duration_sec),)

    silences: list[tuple[float, float]] = []
    cursor = 0.0
    for _, _, s_sec, e_sec in voice_intervals:
        if s_sec > cursor + 1e-6:
            silences.append((cursor, s_sec))
        cursor = max(cursor, e_sec)
    if duration_sec > cursor + 1e-6:
        silences.append((cursor, duration_sec))
    return tuple(silences)


def _analyze_vad(
    data: AudioData,
    path: Path | None,
    *,
    frame_ms: float,
    hop_ms: float,
    energy_threshold: float | None,
    energy_db_threshold: float | None,
    min_energy_db: float,
    adaptive_margin_db: float,
    zcr_threshold: float,
    max_zcr: float,
    zcr_extend_ms: float,
    min_speech_ms: float,
    min_silence_ms: float,
) -> VADResult:
    if data.num_frames == 0:
        return VADResult(
            path=path,
            sample_rate=data.sample_rate,
            duration_sec=0.0,
            voice_segments=(),
            silence_segments=(),
            speech_duration_sec=0.0,
            silence_duration_sec=0.0,
            speech_ratio=0.0,
            silence_ratio=0.0,
            energy_threshold_db=min_energy_db,
            zcr_threshold=zcr_threshold,
            total_frames=0,
            speech_frames=0,
        )

    mono = np.mean(data.samples, axis=1) if data.samples.ndim == 2 else data.samples
    ste, ste_db, zcr, frame_len, hop_len = _compute_ste_and_zcr(mono, data.sample_rate, frame_ms, hop_ms)
    total_frames = int(len(ste))

    e_thresh_db = _resolve_energy_threshold_db(
        ste_db,
        energy_threshold=energy_threshold,
        energy_db_threshold=energy_db_threshold,
        min_energy_db=min_energy_db,
        adaptive_margin_db=adaptive_margin_db,
    )

    # Primary voiced/active speech detection via Short-Time Energy + ZCR upper guard
    core_speech = (ste_db >= e_thresh_db) & (zcr <= max_zcr)

    # Boundary extension for softer unvoiced speech (fricatives/plosives) via ZCR + soft energy floor
    speech_mask = core_speech.copy()
    extend_frames = max(0, round(zcr_extend_ms / hop_ms))
    if extend_frames > 0 and np.any(core_speech):
        soft_energy_db = e_thresh_db - 8.0
        unvoiced_candidate = (ste_db >= soft_energy_db) & (zcr >= zcr_threshold) & (zcr <= max_zcr)
        core_indices = np.flatnonzero(core_speech)
        # Expand left and right from active core speech into contiguous unvoiced candidates
        for idx in core_indices:
            for step in range(1, extend_frames + 1):
                left = idx - step
                if left < 0 or not unvoiced_candidate[left]:
                    break
                speech_mask[left] = True
            for step in range(1, extend_frames + 1):
                right = idx + step
                if right >= total_frames or not unvoiced_candidate[right]:
                    break
                speech_mask[right] = True

    intervals = _smooth_and_extract_intervals(
        speech_mask,
        hop_len,
        frame_len,
        data.sample_rate,
        data.duration,
        min_silence_ms,
        min_speech_ms,
    )

    voice_segments: list[VoiceSegment] = []
    final_frame_mask = np.zeros(total_frames, dtype=bool)
    for i, (f_start, f_end, s_sec, e_sec) in enumerate(intervals, 1):
        final_frame_mask[f_start:f_end] = True
        seg_ste = float(np.mean(ste[f_start:f_end]))
        seg_ste_db = 10.0 * math.log10(max(seg_ste, 1e-12))
        seg_zcr = float(np.mean(zcr[f_start:f_end]))
        voice_segments.append(
            VoiceSegment(
                index=i,
                start_sec=s_sec,
                end_sec=e_sec,
                duration_sec=e_sec - s_sec,
                mean_energy=seg_ste,
                mean_energy_db=seg_ste_db,
                mean_zcr=seg_zcr,
            )
        )

    silences = _complement_silences(intervals, data.duration)
    speech_dur = sum(seg.duration_sec for seg in voice_segments)
    silence_dur = max(0.0, data.duration - speech_dur)
    speech_ratio = speech_dur / data.duration if data.duration > 0 else 0.0
    silence_ratio = 1.0 - speech_ratio if data.duration > 0 else 0.0

    return VADResult(
        path=path,
        sample_rate=data.sample_rate,
        duration_sec=data.duration,
        voice_segments=tuple(voice_segments),
        silence_segments=silences,
        speech_duration_sec=speech_dur,
        silence_duration_sec=silence_dur,
        speech_ratio=speech_ratio,
        silence_ratio=silence_ratio,
        energy_threshold_db=e_thresh_db,
        zcr_threshold=zcr_threshold,
        total_frames=total_frames,
        speech_frames=int(np.sum(final_frame_mask)),
    )


def _print_vad_result(res: VADResult) -> None:
    name = res.path.name if res.path is not None else "audio"
    print(
        f"[{name}] {len(res.voice_segments)} active voice segment(s) | "
        f"speech={res.speech_duration_sec:.2f}s ({res.speech_ratio * 100:.1f}%) | "
        f"silence={res.silence_duration_sec:.2f}s ({res.silence_ratio * 100:.1f}%) | "
        f"energy_thresh={res.energy_threshold_db:.1f}dB"
    )
    for seg in res.voice_segments:
        print(
            f"  #{seg.index:02d}  {seg.start_sec:8.3f}s -> {seg.end_sec:8.3f}s "
            f"({seg.duration_sec:6.3f}s)  STE={seg.mean_energy_db:6.1f}dB  ZCR={seg.mean_zcr:.4f}"
        )


@overload
def manmay(
    audio: PathLike | AudioData,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    energy_threshold: float | None = None,
    energy_db_threshold: float | None = None,
    min_energy_db: float = -45.0,
    adaptive_margin_db: float = 10.0,
    zcr_threshold: float = 0.08,
    max_zcr: float = 0.65,
    zcr_extend_ms: float = 80.0,
    min_speech_ms: float = 150.0,
    min_silence_ms: float = 200.0,
    recursive: bool = False,
    show: bool = True,
) -> VADResult | list[VADResult]: ...


def manmay(
    audio: PathLike | AudioData,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    energy_threshold: float | None = None,
    energy_db_threshold: float | None = None,
    min_energy_db: float = -45.0,
    adaptive_margin_db: float = 10.0,
    zcr_threshold: float = 0.08,
    max_zcr: float = 0.65,
    zcr_extend_ms: float = 80.0,
    min_speech_ms: float = 150.0,
    min_silence_ms: float = 200.0,
    recursive: bool = False,
    show: bool = True,
) -> VADResult | list[VADResult]:
    """Silence-sense Voice Activity Detection (VAD) using Short-Time Energy (STE) and ZCR.

    Reads audio frames, computes frame-wise Short-Time Energy and Zero Crossing Rate,
    distinguishes speech from silence (including ZCR edge refinement for unvoiced speech),
    and returns active voice segments.

    Parameters
    ----------
    audio : str | Path | AudioData
        Audio file path, directory of audio files, or in-memory ``AudioData``.
    frame_ms : float, default 25.0
        Frame window duration in milliseconds.
    hop_ms : float, default 10.0
        Frame hop step in milliseconds.
    energy_threshold : float | None, default None
        Optional explicit linear Short-Time Energy threshold (mean squared amplitude).
        If omitted, uses `energy_db_threshold` or adaptive silence-floor sensing.
    energy_db_threshold : float | None, default None
        Optional explicit Short-Time Energy threshold in dBFS (e.g. -35.0).
    min_energy_db : float, default -45.0
        Minimum energy floor (dBFS) for adaptive mode so pure digital silence is never flagged.
    adaptive_margin_db : float, default 10.0
        Margin above the estimated noise floor (10th percentile STE) for adaptive mode.
    zcr_threshold : float, default 0.08
        ZCR threshold used to capture unvoiced speech boundaries (fricatives/plosives)
        adjacent to voiced speech.
    max_zcr : float, default 0.65
        Upper ZCR ceiling to reject broadband high-frequency hiss/noise.
    zcr_extend_ms : float, default 80.0
        Maximum edge expansion (ms) into neighboring unvoiced ZCR frames.
    min_speech_ms : float, default 150.0
        Minimum duration (ms) for an active voice segment (filters out brief clicks/blips).
    min_silence_ms : float, default 200.0
        Minimum silence gap (ms) required to split two adjacent speech segments.
    recursive : bool, default False
        When `audio` is a directory, recursively inspect subdirectories.
    show : bool, default True
        Print detected active voice segments summary to stdout.

    Returns
    -------
    VADResult | list[VADResult]
        A ``VADResult`` (with ``.voice_segments`` and ``.to_timestamps()``) for a file/AudioData,
        or a ``list[VADResult]`` for a directory.
    """
    if frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("frame_ms and hop_ms must be > 0.")
    if energy_threshold is not None and energy_threshold < 0:
        raise ValueError(f"energy_threshold cannot be negative: {energy_threshold}")
    if not (0.0 <= zcr_threshold <= 1.0) or not (0.0 <= max_zcr <= 1.0):
        raise ValueError("zcr_threshold and max_zcr must be within [0.0, 1.0].")
    if min_speech_ms < 0 or min_silence_ms < 0 or zcr_extend_ms < 0:
        raise ValueError("min_speech_ms, min_silence_ms, and zcr_extend_ms cannot be negative.")

    kwargs = dict(
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        energy_threshold=energy_threshold,
        energy_db_threshold=energy_db_threshold,
        min_energy_db=min_energy_db,
        adaptive_margin_db=adaptive_margin_db,
        zcr_threshold=zcr_threshold,
        max_zcr=max_zcr,
        zcr_extend_ms=zcr_extend_ms,
        min_speech_ms=min_speech_ms,
        min_silence_ms=min_silence_ms,
    )

    if isinstance(audio, AudioData):
        res = _analyze_vad(audio, None, **kwargs)
        if show:
            _print_vad_result(res)
        return res

    target = Path(audio)
    if target.is_file():
        res = _analyze_vad(load_audio(target), target, **kwargs)
        if show:
            _print_vad_result(res)
        return res

    if target.is_dir():
        iterator = target.rglob("*") if recursive else target.iterdir()
        audio_files = [p for p in sorted(iterator) if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS]
        results: list[VADResult] = []
        for f in audio_files:
            res = _analyze_vad(load_audio(f), f, **kwargs)
            results.append(res)
            if show:
                _print_vad_result(res)
        return results

    raise FileNotFoundError(f"Path not found: {target}")
