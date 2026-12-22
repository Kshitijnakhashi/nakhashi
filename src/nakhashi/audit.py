"""Audio file format + HealthCheck auditing for nakhashi."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import numpy as np

from nakhashi.io import PathLike, load_audio, probe_audio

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

# Map libsndfile subtype names to PCM bit depth (None = lossy / compressed)
_SUBTYPE_BITS: dict[str, int | None] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "ULAW": 8,
    "ALAW": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
    "IMA_ADPCM": 4,
    "MS_ADPCM": 4,
    "VORBIS": None,
    "OPUS": None,
    "MPEG_LAYER_I": None,
    "MPEG_LAYER_II": None,
    "MPEG_LAYER_III": None,
    "ALAC_16": 16,
    "ALAC_20": 20,
    "ALAC_24": 24,
    "ALAC_32": 32,
}


def _format_channels(channels: int, *, dual_mono: bool = False) -> str:
    if channels == 1:
        return "Mono_channel"
    if channels == 2:
        return "Stereo_channel(dual-mono)" if dual_mono else "Stereo_channel"
    return f"{channels}_channel"


def _format_frequency(sample_rate: int) -> str:
    if sample_rate >= 1000:
        khz = sample_rate / 1000.0
        if khz.is_integer():
            return f"{int(khz)}khz"
        formatted = f"{khz:.2f}".rstrip("0").rstrip(".")
        return f"{formatted}khz"
    return f"{sample_rate}hz"


def _resolve_bit_depth(subtype: str | None) -> int | None:
    if not subtype:
        return None
    key = subtype.strip().upper()
    if key in _SUBTYPE_BITS:
        return _SUBTYPE_BITS[key]
    for token in ("64", "32", "24", "20", "16", "8"):
        if key.endswith(f"_{token}") or key == token:
            return int(token)
    return None


def _format_bit_depth(bit_depth: int | None) -> str:
    return f"{bit_depth}bit" if bit_depth is not None else "lossy"


def _detect_flat_top_mask(samples: np.ndarray, *, min_run: int = 4, tol: float = 1e-5) -> np.ndarray:
    """Return boolean mask of samples belonging to flat-top clipped plateaus (even below 0 dBFS)."""
    arr = samples if samples.ndim == 2 else samples[:, np.newaxis]
    n_frames, n_ch = arr.shape
    mask = np.zeros((n_frames, n_ch), dtype=bool)
    if n_frames < min_run:
        return mask

    peak_amp = float(np.max(np.abs(arr)))
    if peak_amp < 0.05:
        return mask

    near_peak_thresh = 0.90 * peak_amp
    for ch in range(n_ch):
        col = arr[:, ch]
        near_peak = np.abs(col) >= near_peak_thresh
        same_as_prev = np.abs(np.diff(col)) <= tol
        flat_step = same_as_prev & near_peak[1:] & near_peak[:-1]
        if not np.any(flat_step):
            continue

        # Pad transitions to find contiguous runs of length >= (min_run - 1) in flat_step
        padded = np.concatenate(([False], flat_step, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
        for s_idx, e_idx in edges:
            if (e_idx - s_idx) >= (min_run - 1):
                mask[s_idx : e_idx + 1, ch] = True

    return mask


def _analyze_health(
    samples: np.ndarray,
    sample_rate: int,
    *,
    clip_threshold: float,
    silence_db: float,
    frame_ms: float = 20.0,
) -> tuple[float, float, float, float, float, int | None, bool, bool]:
    """Compute (total_clip_pct, hard_clip_pct, flat_top_pct, silence_pct, snr_db, effective_sr, is_upsampled, is_dual_mono)."""
    total_frames = samples.shape[0]
    channels = samples.shape[1] if samples.ndim == 2 else 1
    if total_frames == 0 or sample_rate <= 0:
        return 0.0, 0.0, 0.0, 100.0, 0.0, None, False, False

    # 1. Dual-mono check (only meaningful for 2-channel stereo with non-zero audio)
    is_dual_mono = False
    peak_amp = float(np.max(np.abs(samples)))
    if channels == 2 and peak_amp > 1e-6:
        max_diff = float(np.max(np.abs(samples[:, 0] - samples[:, 1])))
        diff_db = 20.0 * math.log10(max(max_diff / peak_amp, 1e-12))
        is_dual_mono = diff_db < -80.0

    # 2. Clipping percentage: full-scale hard clipping (|x| >= clip_threshold) + flat-top plateau clipping
    arr2d = samples if samples.ndim == 2 else samples[:, np.newaxis]
    hard_mask = np.abs(arr2d) >= clip_threshold
    flat_mask = _detect_flat_top_mask(arr2d)
    flat_only_mask = flat_mask & (~hard_mask)
    total_clip_mask = hard_mask | flat_mask

    total_elems = float(arr2d.size)
    hard_clip_pct = (int(np.sum(hard_mask)) / total_elems) * 100.0
    flat_top_pct = (int(np.sum(flat_only_mask)) / total_elems) * 100.0
    clipping_pct = (int(np.sum(total_clip_mask)) / total_elems) * 100.0

    # 3. Frame-level RMS for silence % and SNR estimation
    mono = np.mean(samples, axis=1) if samples.ndim == 2 else samples
    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_full = total_frames // hop
    if n_full > 0:
        blocks = mono[: n_full * hop].reshape(n_full, hop)
        rms = np.sqrt(np.mean(blocks ** 2, axis=1))
        rem = total_frames % hop
        if rem > 0:
            rms = np.append(rms, math.sqrt(float(np.mean(mono[n_full * hop :] ** 2))))
    else:
        rms = np.array([math.sqrt(float(np.mean(mono ** 2)))], dtype=np.float64)

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    active_mask = rms_db >= silence_db
    silence_pct = (1.0 - float(np.mean(active_mask))) * 100.0

    if not np.any(active_mask):
        return clipping_pct, hard_clip_pct, flat_top_pct, silence_pct, 0.0, None, False, is_dual_mono

    # 4. FFT power spectrum across active frames -> true effective bandwidth & spectral SNR fallback
    fft_frame_len = max(64, min(total_frames, round(sample_rate * 0.04)))  # 40 ms window
    fft_hop = max(1, fft_frame_len // 2)
    n_fft_frames = max(1, 1 + (total_frames - fft_frame_len) // fft_hop)
    if total_frames < fft_frame_len:
        padded = np.zeros((1, fft_frame_len), dtype=np.float64)
        padded[0, :total_frames] = mono
        fft_frames = padded
    else:
        stride = mono.strides[0]
        fft_frames = np.lib.stride_tricks.as_strided(
            mono,
            shape=(n_fft_frames, fft_frame_len),
            strides=(fft_hop * stride, stride),
        )
        # Keep only active FFT frames
        f_rms_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(fft_frames ** 2, axis=1)), 1e-12))
        act_fft = fft_frames[f_rms_db >= silence_db]
        fft_frames = act_fft if act_fft.shape[0] > 0 else fft_frames

    # Cap sampled frames for speed on very long recordings (evenly spaced up to 400 frames)
    if fft_frames.shape[0] > 400:
        idx = np.linspace(0, fft_frames.shape[0] - 1, 400, dtype=int)
        fft_frames = fft_frames[idx]

    n_fft = 1 << (fft_frame_len - 1).bit_length()
    window = np.hanning(fft_frame_len)
    spec_power = np.mean(np.abs(np.fft.rfft(fft_frames * window[np.newaxis, :], n=n_fft, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # Effective bandwidth: highest frequency within -50 dB of peak bin power (ignoring DC bin 0)
    ac_power = spec_power[1:] if len(spec_power) > 1 else spec_power
    ac_freqs = freqs[1:] if len(freqs) > 1 else freqs
    peak_pow = float(np.max(ac_power)) if len(ac_power) > 0 else 0.0
    if peak_pow > 1e-18:
        cutoff_thresh = peak_pow * 1e-5  # -50 dB below peak spectral bin
        significant = np.flatnonzero(ac_power >= cutoff_thresh)
        max_freq = float(ac_freqs[significant[-1]]) if len(significant) > 0 else 0.0
        # Snap near-Nyquist (> 92% of Nyquist) cleanly to declared sample_rate
        nyquist = sample_rate / 2.0
        if max_freq >= 0.92 * nyquist:
            effective_sr = sample_rate
        else:
            effective_sr = min(sample_rate, int(round(max_freq * 2.0)))
    else:
        effective_sr = None

    # Flag as upsampled when a high-rate file (>= 16 kHz) has spectral cutoff below 75% of Nyquist
    is_upsampled = bool(
        effective_sr is not None and sample_rate >= 16000 and effective_sr < int(0.75 * sample_rate)
    )

    # 5. SNR estimation (dB): use frame dynamic range when quiet floor exists, else spectral SNR
    sig_db = float(np.percentile(rms_db, 90))
    noise_db = float(np.percentile(rms_db, 10))
    if sig_db - noise_db >= 3.0:
        snr_db = min(60.0, max(0.0, sig_db - noise_db))
    else:
        # Continuous signal without silent pauses: compare total signal power to median spectral noise floor
        med_pow = float(np.median(ac_power)) if len(ac_power) > 0 else 0.0
        if med_pow <= 1e-18:
            snr_db = 60.0
        else:
            total_pow = float(np.sum(ac_power))
            noise_est = med_pow * len(ac_power)
            signal_est = max(total_pow - noise_est, 1e-18)
            snr_db = min(60.0, max(0.0, 10.0 * math.log10(signal_est / max(noise_est, 1e-18))))

    return clipping_pct, hard_clip_pct, flat_top_pct, silence_pct, snr_db, effective_sr, is_upsampled, is_dual_mono


@dataclass(frozen=True)
class AuditResult:
    """Format + HealthCheck audit summary for a single audio file."""

    path: Path
    channels: int
    channel_type: str
    sample_rate: int
    bit_depth: int | None
    duration_sec: float
    format: str
    subtype: str | None
    format_tag: str
    clipping_pct: float | None = None
    hard_clip_pct: float | None = None
    flat_top_clip_pct: float | None = None
    clip_type: str = "none"
    silence_pct: float | None = None
    snr_db: float | None = None
    effective_sample_rate: int | None = None
    is_upsampled: bool = False
    is_dual_mono: bool = False
    warnings: tuple[str, ...] = ()
    status: str = "OK"
    summary: str = ""

    def __str__(self) -> str:
        return self.summary

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "channels": self.channels,
            "channel_type": self.channel_type,
            "sample_rate": self.sample_rate,
            "bit_depth": self.bit_depth,
            "duration_sec": round(self.duration_sec, 6),
            "format": self.format,
            "subtype": self.subtype,
            "format_tag": self.format_tag,
            "clipping_pct": round(self.clipping_pct, 4) if self.clipping_pct is not None else None,
            "hard_clip_pct": round(self.hard_clip_pct, 4) if self.hard_clip_pct is not None else None,
            "flat_top_clip_pct": round(self.flat_top_clip_pct, 4) if self.flat_top_clip_pct is not None else None,
            "clip_type": self.clip_type,
            "silence_pct": round(self.silence_pct, 2) if self.silence_pct is not None else None,
            "snr_db": round(self.snr_db, 2) if self.snr_db is not None else None,
            "effective_sample_rate": self.effective_sample_rate,
            "is_upsampled": self.is_upsampled,
            "is_dual_mono": self.is_dual_mono,
            "warnings": list(self.warnings),
            "status": self.status,
            "summary": self.summary,
        }


def _audit_single_file(
    file_path: Path,
    *,
    health_check: bool,
    clip_threshold: float,
    silence_db: float,
    low_snr_db: float,
) -> AuditResult:
    info = probe_audio(file_path)
    bit_depth = _resolve_bit_depth(info.subtype)
    freq_label = _format_frequency(info.sample_rate)
    bit_label = _format_bit_depth(bit_depth)

    if not health_check:
        channel_label = _format_channels(info.channels)
        channel_type = "Mono" if info.channels == 1 else ("Stereo" if info.channels == 2 else f"{info.channels}ch")
        format_tag = f"{channel_label}-{freq_label}-{bit_label}"
        return AuditResult(
            path=info.path,
            channels=info.channels,
            channel_type=channel_type,
            sample_rate=info.sample_rate,
            bit_depth=bit_depth,
            duration_sec=info.duration,
            format=info.format,
            subtype=info.subtype,
            format_tag=format_tag,
            summary=format_tag,
        )

    data = load_audio(file_path)
    (
        clipping_pct,
        hard_clip_pct,
        flat_top_pct,
        silence_pct,
        snr_db,
        eff_sr,
        is_upsampled,
        is_dual_mono,
    ) = _analyze_health(
        data.samples,
        data.sample_rate,
        clip_threshold=clip_threshold,
        silence_db=silence_db,
    )

    channel_label = _format_channels(info.channels, dual_mono=is_dual_mono)
    if info.channels == 1:
        channel_type = "Mono"
    elif info.channels == 2:
        channel_type = "Stereo(dual-mono)" if is_dual_mono else "Stereo"
    else:
        channel_type = f"{info.channels}ch"

    format_tag = f"{channel_label}-{freq_label}-{bit_label}"

    has_hard_clip = hard_clip_pct >= 0.5
    has_flat_clip = flat_top_pct >= 0.5
    if has_hard_clip and has_flat_clip:
        clip_type = "hard+flat-top"
    elif has_hard_clip:
        clip_type = "hard"
    elif has_flat_clip:
        clip_type = "flat-top"
    else:
        clip_type = "none"

    warnings: list[str] = []
    if has_hard_clip and has_flat_clip:
        warnings.append("clipping")
    elif has_hard_clip:
        warnings.append("clipping")
    elif has_flat_clip:
        warnings.append("flat_top_clipping")
    if silence_pct >= 95.0:
        warnings.append("silent")
    elif snr_db < low_snr_db:
        warnings.append("low_snr")
    if is_upsampled:
        warnings.append("upsampled")
    if is_dual_mono:
        warnings.append("dual_mono")

    status = f"WARN({','.join(warnings)})" if warnings else "OK"
    clip_str = f"{clipping_pct:.2f}%({clip_type})" if clip_type != "none" else f"{clipping_pct:.2f}%"
    eff_sr_str = (
        f"{_format_frequency(eff_sr)}(upsampled)"
        if (eff_sr is not None and is_upsampled)
        else (_format_frequency(eff_sr) if eff_sr is not None else "N/A")
    )

    summary = (
        f"{format_tag} | clip={clip_str} | silence={silence_pct:.1f}% | "
        f"snr={snr_db:.1f}dB | eff_sr={eff_sr_str} | status={status}"
    )

    return AuditResult(
        path=info.path,
        channels=info.channels,
        channel_type=channel_type,
        sample_rate=info.sample_rate,
        bit_depth=bit_depth,
        duration_sec=info.duration,
        format=info.format,
        subtype=info.subtype,
        format_tag=format_tag,
        clipping_pct=clipping_pct,
        hard_clip_pct=hard_clip_pct,
        flat_top_clip_pct=flat_top_pct,
        clip_type=clip_type,
        silence_pct=silence_pct,
        snr_db=snr_db,
        effective_sample_rate=eff_sr,
        is_upsampled=is_upsampled,
        is_dual_mono=is_dual_mono,
        warnings=tuple(warnings),
        status=status,
        summary=summary,
    )


@overload
def AudioAudit(
    path: PathLike,
    *,
    health_check: bool = True,
    clip_threshold: float = 0.999,
    silence_db: float = -45.0,
    low_snr_db: float = 15.0,
    only_clipped: bool = False,
    only_warnings: bool = False,
    recursive: bool = False,
    show: bool = True,
) -> AuditResult | list[AuditResult]: ...


def AudioAudit(
    path: PathLike,
    *,
    health_check: bool = True,
    clip_threshold: float = 0.999,
    silence_db: float = -45.0,
    low_snr_db: float = 15.0,
    only_clipped: bool = False,
    only_warnings: bool = False,
    recursive: bool = False,
    show: bool = True,
) -> AuditResult | list[AuditResult]:
    """Audit audio format and HealthCheck metrics, printing everything in one line.

    Reports channel type (Mono/Stereo/dual-mono), frequency, bit depth, clipping %
    (both full-scale hard clipping and lowered-volume flat-top plateaus), silence %,
    estimated SNR (dB), effective bandwidth/sample rate (upsample check), and overall
    health status in a single line:

        ``Mono_channel-24khz-24bit | clip=0.00% | silence=12.4% | snr=28.5dB | eff_sr=24khz | status=OK``

    Parameters
    ----------
    path : str | Path
        Path to a single audio file or a directory containing audio files.
    health_check : bool, default True
        Run full HealthCheck (clipping, silence %, SNR, effective sample rate, dual-mono).
        Set False for header-only format output (`Mono_channel-24khz-24bit`).
    clip_threshold : float, default 0.999
        Absolute normalized sample amplitude above which a sample counts as full-scale clipped.
    silence_db : float, default -45.0
        Frame RMS threshold (dBFS) below which a frame counts as silent.
    low_snr_db : float, default 15.0
        Minimum SNR (dB) before flagging a ``low_snr`` warning.
    only_clipped : bool, default False
        When auditing a directory, return/print only files with hard or flat-top clipping.
    only_warnings : bool, default False
        When auditing a directory, return/print only files with any health warning.
    recursive : bool, default False
        When `path` is a directory, recursively inspect audio files in subdirectories.
    show : bool, default True
        Print the single-line audit summary to stdout.

    Returns
    -------
    AuditResult | list[AuditResult]
        An ``AuditResult`` for a single file, or a ``list[AuditResult]`` for a directory.
    """
    target = Path(path)
    if target.is_file():
        result = _audit_single_file(
            target,
            health_check=health_check,
            clip_threshold=clip_threshold,
            silence_db=silence_db,
            low_snr_db=low_snr_db,
        )
        if show:
            print(result.summary)
        return result

    if target.is_dir():
        iterator = target.rglob("*") if recursive else target.iterdir()
        audio_files = [p for p in sorted(iterator) if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS]
        results: list[AuditResult] = []
        for f in audio_files:
            res = _audit_single_file(
                f,
                health_check=health_check,
                clip_threshold=clip_threshold,
                silence_db=silence_db,
                low_snr_db=low_snr_db,
            )
            if only_clipped and res.clip_type == "none":
                continue
            if only_warnings and not res.warnings:
                continue
            results.append(res)
            if show:
                print(f"{f.name}: {res.summary}")
        return results

    raise FileNotFoundError(f"Path not found: {target}")
