"""Opt-in pYIN speech F0 analysis with independent channels and explicit validity."""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nakhashi.audio_validation import channel_label, validated_audio
from nakhashi.io import AudioData, PathLike

_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass(frozen=True)
class MusicalNote:
    note: str
    octave: int
    cents: float

    @property
    def label(self) -> str:
        return f"{self.note}{self.octave}"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "label": self.label}


def frequency_to_note(frequency_hz: float, *, tuning_hz: float = 440.0) -> MusicalNote:
    """Nearest equal-tempered scientific note, A4=tuning_hz (default 440 Hz).

    Half-semitone ties round to the higher note, including B/C octave boundaries.
    Cents are signed relative to that nearest note. Speech labels are approximate.
    """
    frequency_hz = _finite_number(frequency_hz, "frequency_hz", positive=True)
    tuning_hz = _finite_number(tuning_hz, "tuning_hz", positive=True)
    midi = 69 + 12 * (math.log2(frequency_hz) - math.log2(tuning_hz))
    shifted = midi + 0.5
    # Remove log round-off at exact ties (tolerance < 1e-9 cents).
    if math.isclose(shifted, round(shifted), abs_tol=1e-12, rel_tol=0):
        shifted = float(round(shifted))
    nearest = math.floor(shifted)
    return MusicalNote(_NOTES[nearest % 12], nearest // 12 - 1, float(100 * (midi - nearest)))


@dataclass(frozen=True)
class PitchFrame:
    timestamp_sec: float
    start_sec: float
    end_sec: float
    f0_hz: float | None
    note: str | None
    octave: int | None
    cents: float | None
    voiced: bool
    voicing_probability: float | None
    accepted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "note_label": f"{self.note}{self.octave}" if self.note is not None else None,
                "rejection_reasons": list(self.rejection_reasons)}


@dataclass(frozen=True)
class PitchSummary:
    status: str
    reason: str | None
    frame_count: int
    voiced_frame_count: int
    accepted_frame_count: int
    voiced_frame_pct: float | None
    accepted_frame_pct: float | None
    median_f0_hz: float | None
    range_low_hz: float | None
    range_high_hz: float | None
    range_percentiles: tuple[float, float]
    note: str | None
    octave: int | None
    cents: float | None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "note_label": f"{self.note}{self.octave}" if self.note is not None else None,
                "percentage_denominator": "all analyzed full frames in this channel"}


@dataclass(frozen=True)
class PitchChannelResult:
    channel_index: int
    label: str
    frames: tuple[PitchFrame, ...]
    summary: PitchSummary
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"channel_index": self.channel_index, "label": self.label,
                "frames": [frame.to_dict() for frame in self.frames], "summary": self.summary.to_dict(),
                "warnings": list(self.warnings)}


@dataclass(frozen=True)
class SpeechPitchResult:
    source: Path | None
    sample_rate: int
    num_frames: int
    input_channels: int
    channels: tuple[PitchChannelResult, ...]
    configuration: dict[str, Any]
    backend: str = "librosa.pyin"
    backend_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"source": str(self.source) if self.source is not None else None, "sample_rate": self.sample_rate,
                "num_frames": self.num_frames, "input_channels": self.input_channels,
                "channels": [channel.to_dict() for channel in self.channels],
                "configuration": self.configuration, "backend": self.backend, "backend_version": self.backend_version,
                "voicing_probability_meaning": "probability of voicing, not probability that F0 is correct"}


def _load_pyin():
    try:
        import librosa
        return librosa.pyin, librosa.__version__
    except ImportError as exc:
        raise ImportError('speech_pitch requires the optional pitch extra: pip install "nakhashi[pitch]"') from exc
    except Exception as exc:
        raise RuntimeError(f"Cannot initialize the optional librosa pYIN backend: {exc}. Check the nakhashi[pitch] installation.") from exc


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _finite_number(value, name: str, *, positive: bool = False) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number.")
    return float(value)


def _select_channels(selection, count: int) -> list[int]:
    if selection is None or selection == "all":
        return list(range(count))
    if isinstance(selection, str):
        if selection in {"left", "right"}:
            if count != 2:
                raise ValueError("left/right selection requires stereo input.")
            return [0 if selection == "left" else 1]
        try:
            selection = int(selection)
        except ValueError as exc:
            raise ValueError("channel must be 'all', 'left', 'right', or a zero-based integer index.") from exc
    if isinstance(selection, (bool, np.bool_)) or not isinstance(selection, (int, np.integer)) or not 0 <= selection < count:
        raise ValueError(f"channel must be a zero-based index in [0, {count - 1}].")
    return [int(selection)]


def speech_pitch(
    audio: PathLike | os.PathLike[str] | AudioData,
    *,
    channel: int | str | None = None,
    fmin: float = 65.0,
    fmax: float = 500.0,
    frame_ms: float = 80.0,
    hop_ms: float = 10.0,
    frame_length: int | None = None,
    hop_length: int | None = None,
    min_voicing_probability: float = 0.5,
    silence_db: float = -60.0,
    tuning_hz: float = 440.0,
    min_accepted_frames: int = 3,
    range_percentiles: tuple[float, float] = (10.0, 90.0),
    include_cents: bool = True,
) -> SpeechPitchResult:
    """Estimate speech F0 with optional local pYIN, separately for each channel.

    Frames are unpadded (center=False); timestamps mark start + frame_length/2.
    Only complete frames are analyzed. Sample counts override millisecond timing.
    At least two periods of fmin must fit strictly inside a frame. Input samples
    and sample rate are unchanged. Stereo is never averaged or silently selected.

    Accepted frames require a voiced decision, finite in-range F0, sufficient
    voicing probability, and RMS above silence_db. Rejected F0/notes are None;
    voicing evidence remains. Probabilities describe voicing, not F0 correctness.
    Summaries need min_accepted_frames; ranges use 10th/90th percentiles by default.
    Empty/short input has no frames and a 'no_reliable_pitch' summary without
    loading pYIN. Noise, music, overlapping voices and octave errors limit accuracy.
    """
    data, samples, source = validated_audio(audio)
    rate = int(data.sample_rate)
    for name, value in (("fmin", fmin), ("fmax", fmax), ("frame_ms", frame_ms), ("hop_ms", hop_ms), ("tuning_hz", tuning_hz)):
        _finite_number(value, name, positive=True)
    if not fmin < fmax <= rate / 2:
        raise ValueError("Frequencies must satisfy 0 < fmin < fmax <= sample_rate/2 (Nyquist).")
    length = _positive_integer(frame_length, "frame_length") if frame_length is not None else max(1, round(rate * frame_ms / 1000))
    hop = _positive_integer(hop_length, "hop_length") if hop_length is not None else max(1, round(rate * hop_ms / 1000))
    if length < 4 or rate / fmin >= length // 2:
        raise ValueError(f"frame_length={length} is too short: more than two periods of fmin={fmin:g} Hz must fit at {rate} Hz. Increase frame_ms/frame_length or fmin.")
    if hop > length:
        raise ValueError("hop_length must not exceed frame_length.")
    min_voicing_probability = _finite_number(min_voicing_probability, "min_voicing_probability")
    silence_db = _finite_number(silence_db, "silence_db")
    if not 0 <= min_voicing_probability <= 1:
        raise ValueError("min_voicing_probability must be in [0,1] and silence_db must be finite.")
    minimum = _positive_integer(min_accepted_frames, "min_accepted_frames")
    if not isinstance(range_percentiles, (tuple, list, np.ndarray)) or len(range_percentiles) != 2:
        raise ValueError("range_percentiles must be two increasing values between 0 and 100.")
    percentiles = tuple(_finite_number(value, "range_percentiles") for value in range_percentiles)
    if not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError("range_percentiles must be two increasing values between 0 and 100.")
    if not isinstance(include_cents, (bool, np.bool_)):
        raise ValueError("include_cents must be True or False.")
    indices = _select_channels(channel, samples.shape[1])
    expected = max(0, 1 + (len(samples) - length) // hop)
    # pYIN's semitone transition window must fit inside the requested pitch range.
    # A narrow range otherwise fails in librosa's transition model construction.
    semitone_span = 12 * (math.log2(fmax) - math.log2(fmin))
    transition_rate = min(35.92, max(1e-12, math.floor(semitone_span) * rate / (12 * hop)))
    configuration = {"fmin": float(fmin), "fmax": float(fmax), "frame_length": length, "hop_length": hop,
                     "frame_ms": length * 1000 / rate, "hop_ms": hop * 1000 / rate, "center": False,
                     "timestamp_reference": "frame center; unpadded full frames only",
                     "unanalyzed_tail_samples": len(samples) - ((expected - 1) * hop + length) if expected else len(samples),
                     "min_voicing_probability": float(min_voicing_probability), "silence_db": float(silence_db),
                     "tuning_hz": float(tuning_hz), "min_accepted_frames": minimum,
                     "range_percentiles": list(percentiles), "include_cents": bool(include_cents)}
    configuration.update(pyin_resolution_semitones=0.1, max_transition_rate_octaves_per_sec=transition_rate)
    pyin, version = _load_pyin() if expected else (None, None)
    channels = []
    for index in indices:
        frames = []
        backend_warnings = []
        if expected:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    f0, voiced, probability = pyin(samples[:, index].copy(), sr=rate, fmin=fmin, fmax=fmax,
                                                   frame_length=length, hop_length=hop, center=False, fill_na=np.nan,
                                                   resolution=0.1, max_transition_rate=transition_rate)
                backend_warnings = list(dict.fromkeys(str(item.message) for item in caught))
                f0, voiced, probability = np.asarray(f0, dtype=float), np.asarray(voiced), np.asarray(probability, dtype=float)
                if any(array.shape != (expected,) for array in (f0, voiced, probability)) or voiced.dtype.kind != "b":
                    raise ValueError("Backend returned inconsistent frame counts or invalid voicing flags.")
            except Exception as exc:
                raise RuntimeError(f"librosa.pyin failed for channel {index} (sample_rate={rate}, frame_length={length}, hop_length={hop}, fmin={fmin}, fmax={fmax}): {exc}") from exc
            for frame_index in range(expected):
                start = frame_index * hop
                window = samples[start:start + length, index]
                # Scale RMS computation to avoid overflow for finite FLOAT/DOUBLE PCM.
                peak = float(np.max(np.abs(window)))
                energy_db = (20 * math.log10(peak) + 10 * math.log10(float(np.mean((window / peak) ** 2)))) if peak else -240.0
                prob = float(probability[frame_index]) if np.isfinite(probability[frame_index]) and 0 <= probability[frame_index] <= 1 else None
                value = float(f0[frame_index])
                reasons = []
                if not voiced[frame_index]:
                    reasons.append("unvoiced")
                if prob is None:
                    reasons.append("invalid_voicing_probability")
                elif prob < min_voicing_probability:
                    reasons.append("below_voicing_probability_threshold")
                if not math.isfinite(value) or value <= 0:
                    reasons.append("unavailable_or_invalid_f0")
                elif not fmin <= value <= fmax:
                    reasons.append("outside_frequency_range")
                if energy_db < silence_db:
                    reasons.append("below_energy_threshold")
                accepted = not reasons
                musical = frequency_to_note(value, tuning_hz=tuning_hz) if accepted else None
                frames.append(PitchFrame((start + length / 2) / rate, start / rate, (start + length) / rate,
                                         value if accepted else None, musical.note if musical else None,
                                         musical.octave if musical else None, musical.cents if musical and include_cents else None,
                                         bool(voiced[frame_index]), prob, accepted, tuple(reasons)))
        accepted = [frame.f0_hz for frame in frames if frame.accepted]
        usable = len(accepted) >= minimum
        median = float(np.median(accepted)) if usable else None
        low, high = map(float, np.percentile(accepted, percentiles)) if usable else (None, None)
        musical = frequency_to_note(median, tuning_hz=tuning_hz) if median is not None else None
        voiced_count = sum(frame.voiced for frame in frames)
        reason = None if usable else "empty_audio" if not len(samples) else "recording_shorter_than_frame" if not frames else "insufficient_accepted_frames"
        summary = PitchSummary("ok" if usable else "no_reliable_pitch", reason, len(frames), voiced_count, len(accepted),
                               100 * voiced_count / len(frames) if frames else None,
                               100 * len(accepted) / len(frames) if frames else None,
                               median, low, high, percentiles, musical.note if musical else None,
                               musical.octave if musical else None, musical.cents if musical and include_cents else None)
        channels.append(PitchChannelResult(index, channel_label(index, samples.shape[1]), tuple(frames), summary, tuple(backend_warnings)))
    return SpeechPitchResult(source, rate, len(samples), samples.shape[1], tuple(channels), configuration, backend_version=version)
