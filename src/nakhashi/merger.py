"""Merge (mix) two audio tracks with independent dB/volume controls and clip protection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nakhashi.io import AudioData, PathLike, load_audio, resolve_output_format, save_audio

LengthMode = Literal["longest", "shortest", "first", "second"]


@dataclass(frozen=True)
class MergeResult:
    """Result of mixing two audio tracks with `merger`."""

    audio: AudioData
    output_path: Path | None
    sample_rate: int
    channels: int
    num_frames: int
    duration_sec: float
    gain_a_db: float
    gain_b_db: float
    scale_a: float
    scale_b: float
    length_mode: str
    offset_b_sec: float
    peak_before_limit: float
    peak_after_limit: float
    clipping_prevented: bool
    auto_attenuation_db: float
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "num_frames": self.num_frames,
            "duration_sec": round(self.duration_sec, 6),
            "gain_a_db": round(self.gain_a_db, 4) if math.isfinite(self.gain_a_db) else None,
            "gain_b_db": round(self.gain_b_db, 4) if math.isfinite(self.gain_b_db) else None,
            "scale_a": round(self.scale_a, 6),
            "scale_b": round(self.scale_b, 6),
            "length_mode": self.length_mode,
            "offset_b_sec": round(self.offset_b_sec, 6),
            "peak_before_limit": round(self.peak_before_limit, 6),
            "peak_after_limit": round(self.peak_after_limit, 6),
            "clipping_prevented": self.clipping_prevented,
            "auto_attenuation_db": round(self.auto_attenuation_db, 4),
            "warnings": list(self.warnings),
        }


def _to_2d_float64(data: AudioData, label: str) -> np.ndarray:
    if not isinstance(data.sample_rate, (int, np.integer)) or data.sample_rate <= 0:
        raise ValueError(f"{label} sample_rate must be a positive integer.")
    samples = np.asarray(data.samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]
    if samples.ndim != 2 or samples.shape[1] == 0:
        raise ValueError(f"{label} samples must have shape (frames, channels).")
    if not np.isfinite(samples).all():
        raise ValueError(f"{label} samples must contain only finite values.")
    return samples


def _resolve_scale_and_db(gain_db: float, volume: float | None, label: str) -> tuple[float, float]:
    if not math.isfinite(gain_db):
        raise ValueError(f"gain_{label}_db must be finite.")
    if volume is not None:
        if not math.isfinite(volume) or volume < 0.0:
            raise ValueError(f"volume_{label} must be a finite non-negative number.")
        if gain_db != 0.0:
            raise ValueError(f"Specify either gain_{label}_db or volume_{label}, not both.")
        db = -math.inf if volume == 0.0 else 20.0 * math.log10(volume)
        return float(volume), db
    return float(10.0 ** (gain_db / 20.0)), float(gain_db)


def _resample_fft(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Bandlimited pure-NumPy FFT resampling for matching sample rates."""
    if src_sr == dst_sr or samples.shape[0] == 0:
        return samples
    n_src, n_ch = samples.shape
    n_dst = max(1, int(round(n_src * (dst_sr / src_sr))))
    spec = np.fft.rfft(samples, axis=0)
    dst_bins = n_dst // 2 + 1
    out_spec = np.zeros((dst_bins, n_ch), dtype=np.complex128)
    copy_bins = min(spec.shape[0], dst_bins)
    out_spec[:copy_bins] = spec[:copy_bins]
    # Preserve Nyquist energy when truncating/expanding an even-length transform
    if n_src % 2 == 0 and n_dst > n_src and copy_bins == spec.shape[0]:
        out_spec[copy_bins - 1] *= 0.5
    resampled = np.fft.irfft(out_spec, n=n_dst, axis=0) * (n_dst / n_src)
    return resampled


def _align_channels(
    a: np.ndarray, b: np.ndarray, warnings: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    ch_a, ch_b = a.shape[1], b.shape[1]
    if ch_a == ch_b:
        return a, b
    if ch_a == 1 and ch_b > 1:
        warnings.append(f"Upmixed track_a from mono to {ch_b} channels to match track_b.")
        return np.repeat(a, ch_b, axis=1), b
    if ch_b == 1 and ch_a > 1:
        warnings.append(f"Upmixed track_b from mono to {ch_a} channels to match track_a.")
        return a, np.repeat(b, ch_a, axis=1)
    raise ValueError(
        f"Incompatible channel counts ({ch_a} vs {ch_b}); mix matching channel counts or mono+multichannel."
    )


def merger(
    track_a: PathLike | AudioData,
    track_b: PathLike | AudioData,
    output_path: PathLike | None = None,
    *,
    gain_a_db: float = 0.0,
    gain_b_db: float = 0.0,
    volume_a: float | None = None,
    volume_b: float | None = None,
    length_mode: LengthMode = "longest",
    offset_b_sec: float = 0.0,
    allow_resample: bool = True,
    prevent_clipping: bool = True,
    peak_limit_db: float = -0.1,
    output_format: str | None = None,
    subtype: str | None = None,
    overwrite: bool = False,
) -> MergeResult:
    """Merge (mix) two audio tracks into a single track with independent volume/dB control.

    This is the inverse of stem separation: combine vocals + instrumental, speech +
    background bed, or any two recordings with per-track decibel (`gain_a_db`,
    `gain_b_db`) or linear volume (`volume_a`, `volume_b`) controls.

    Parameters
    ----------
    track_a, track_b:
        Paths to audio files or in-memory ``AudioData`` objects.
    output_path:
        Optional path to export the mixed audio (`.wav`, `.flac`, `.ogg`, `.mp3`).
    gain_a_db, gain_b_db:
        Per-track gain adjustment in decibels (e.g. ``-6.0`` halves amplitude, ``+3.0`` boosts).
    volume_a, volume_b:
        Optional linear volume multiplier (``>= 0.0``, e.g. ``0.5`` = 50%, ``0.0`` = mute).
        Mutually exclusive with a non-zero ``gain_*_db`` for the same track.
    length_mode:
        How to align differing durations: ``"longest"`` (default, zero-pads shorter),
        ``"shortest"``, ``"first"`` (match track_a), or ``"second"`` (match track_b).
    offset_b_sec:
        Non-negative delay in seconds before ``track_b`` starts in the mix.
    allow_resample:
        When ``True`` (default), automatically resamples ``track_b`` to ``track_a``'s
        sample rate if they differ (recording a warning). When ``False``, raises ``ValueError``.
    prevent_clipping:
        When ``True`` (default), uniformly attenuates the summed mix if its peak exceeds
        ``peak_limit_db`` (preserving the relative volume balance between both tracks).
    peak_limit_db:
        Maximum allowed peak level in dBFS when ``prevent_clipping=True`` (default: ``-0.1``).
    overwrite:
        When ``False`` (default), refuses to overwrite an existing ``output_path``.
    """
    if length_mode not in ("longest", "shortest", "first", "second"):
        raise ValueError(f"Unsupported length_mode {length_mode!r}; use 'longest', 'shortest', 'first', or 'second'.")
    if not math.isfinite(offset_b_sec) or offset_b_sec < 0.0:
        raise ValueError("offset_b_sec must be a finite non-negative number.")
    if not math.isfinite(peak_limit_db) or peak_limit_db > 0.0:
        raise ValueError("peak_limit_db must be a finite number <= 0.0 dBFS.")

    scale_a, eff_gain_a_db = _resolve_scale_and_db(gain_a_db, volume_a, "a")
    scale_b, eff_gain_b_db = _resolve_scale_and_db(gain_b_db, volume_b, "b")

    dest = Path(output_path) if output_path is not None else None
    if dest is not None:
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists: {dest} (pass overwrite=True to replace)")
        for src in (track_a, track_b):
            if not isinstance(src, AudioData) and Path(src).exists() and dest.resolve() == Path(src).resolve():
                raise ValueError("output_path must be different from both input track paths.")

    data_a = track_a if isinstance(track_a, AudioData) else load_audio(track_a)
    data_b = track_b if isinstance(track_b, AudioData) else load_audio(track_b)

    samples_a = _to_2d_float64(data_a, "track_a")
    samples_b = _to_2d_float64(data_b, "track_b")
    sr = int(data_a.sample_rate)
    warnings: list[str] = []

    if data_b.sample_rate != sr:
        if not allow_resample:
            raise ValueError(
                f"Sample rate mismatch: track_a is {sr} Hz, track_b is {data_b.sample_rate} Hz "
                f"(pass allow_resample=True to resample track_b automatically)."
            )
        samples_b = _resample_fft(samples_b, int(data_b.sample_rate), sr)
        warnings.append(f"Resampled track_b from {data_b.sample_rate} Hz to {sr} Hz.")

    samples_a, samples_b = _align_channels(samples_a, samples_b, warnings)
    channels = samples_a.shape[1]

    offset_samples = int(round(offset_b_sec * sr))
    len_a = samples_a.shape[0]
    len_b_total = offset_samples + samples_b.shape[0]

    if length_mode == "longest":
        out_len = max(len_a, len_b_total)
    elif length_mode == "shortest":
        out_len = min(len_a, len_b_total)
    elif length_mode == "first":
        out_len = len_a
    else:
        out_len = len_b_total

    mixed = np.zeros((out_len, channels), dtype=np.float64)

    take_a = min(len_a, out_len)
    if take_a > 0:
        mixed[:take_a] += samples_a[:take_a] * scale_a

    if offset_samples < out_len:
        take_b = min(samples_b.shape[0], out_len - offset_samples)
        if take_b > 0:
            mixed[offset_samples : offset_samples + take_b] += samples_b[:take_b] * scale_b

    peak_before = float(np.max(np.abs(mixed))) if out_len > 0 else 0.0
    target_peak = float(10.0 ** (peak_limit_db / 20.0))
    clipping_prevented = False
    auto_attenuation_db = 0.0

    if prevent_clipping and peak_before > target_peak:
        factor = target_peak / peak_before
        mixed *= factor
        clipping_prevented = True
        auto_attenuation_db = 20.0 * math.log10(factor)
        warnings.append(
            f"Mix peak ({peak_before:.3f}) exceeded {peak_limit_db:.2f} dBFS; "
            f"attenuated uniformly by {auto_attenuation_db:.2f} dB to prevent clipping."
        )
    elif not prevent_clipping and peak_before > 1.0:
        warnings.append(
            f"Mix peak ({peak_before:.3f}) exceeds 0 dBFS and prevent_clipping=False; output may clip."
        )

    peak_after = float(np.max(np.abs(mixed))) if out_len > 0 else 0.0

    out_fmt = output_format
    out_subtype = subtype
    if dest is not None:
        ext, resolved_fmt, resolved_subtype = resolve_output_format(
            out_fmt or dest.suffix or ".wav", data_a.format, data_a.subtype
        )
        if out_subtype is not None:
            resolved_subtype = out_subtype
        save_audio(dest, mixed, sr, fmt=resolved_fmt, subtype=resolved_subtype)
        result_audio = AudioData(
            samples=mixed,
            sample_rate=sr,
            format=resolved_fmt,
            subtype=resolved_subtype,
        )
    else:
        result_audio = AudioData(
            samples=mixed,
            sample_rate=sr,
            format=data_a.format,
            subtype=data_a.subtype,
        )

    return MergeResult(
        audio=result_audio,
        output_path=dest,
        sample_rate=sr,
        channels=channels,
        num_frames=out_len,
        duration_sec=out_len / sr if sr > 0 else 0.0,
        gain_a_db=eff_gain_a_db,
        gain_b_db=eff_gain_b_db,
        scale_a=scale_a,
        scale_b=scale_b,
        length_mode=length_mode,
        offset_b_sec=offset_b_sec,
        peak_before_limit=peak_before,
        peak_after_limit=peak_after,
        clipping_prevented=clipping_prevented,
        auto_attenuation_db=auto_attenuation_db,
        warnings=tuple(warnings),
    )
