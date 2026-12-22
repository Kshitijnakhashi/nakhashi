"""Frame-level FFT spectral centroid, ZCR, and BPM music detector for nakhashi."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import numpy as np

from nakhashi.io import AudioData, PathLike, load_audio

MatchMode = Literal["all", "any"]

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
class BPMResult:
    """Tempo / BPM estimation result from onset-strength autocorrelation."""

    bpm: float | None
    confidence: float
    beat_times_sec: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "bpm": round(self.bpm, 2) if self.bpm is not None else None,
            "confidence": round(self.confidence, 4),
            "beat_count": len(self.beat_times_sec),
            "beat_times_sec": [round(t, 4) for t in self.beat_times_sec],
        }


@dataclass(frozen=True)
class MusicDetectionResult:
    """Result of frame-based FFT spectral centroid, ZCR, and BPM music detection."""

    path: Path | None
    music_detected: bool
    mean_centroid_hz: float
    max_centroid_hz: float
    mean_zcr: float
    max_zcr: float
    music_frame_ratio: float
    active_frames: int
    music_frames: int
    total_frames: int
    music_segments: tuple[tuple[float, float], ...]
    centroid_threshold_hz: float
    zcr_threshold: float
    bpm: float | None = None
    tempo_confidence: float = 0.0
    beat_times_sec: tuple[float, ...] = ()
    detection_reason: str = "none"

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path) if self.path is not None else None,
            "music_detected": self.music_detected,
            "detection_reason": self.detection_reason,
            "bpm": round(self.bpm, 2) if self.bpm is not None else None,
            "tempo_confidence": round(self.tempo_confidence, 4),
            "beat_count": len(self.beat_times_sec),
            "beat_times_sec": [round(t, 4) for t in self.beat_times_sec],
            "mean_centroid_hz": round(self.mean_centroid_hz, 3),
            "max_centroid_hz": round(self.max_centroid_hz, 3),
            "mean_zcr": round(self.mean_zcr, 6),
            "max_zcr": round(self.max_zcr, 6),
            "music_frame_ratio": round(self.music_frame_ratio, 6),
            "active_frames": self.active_frames,
            "music_frames": self.music_frames,
            "total_frames": self.total_frames,
            "music_segments": [[round(s, 4), round(e, 4)] for s, e in self.music_segments],
            "centroid_threshold_hz": self.centroid_threshold_hz,
            "zcr_threshold": self.zcr_threshold,
        }


def _frame_signal(mono: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Slice 1D signal into overlapping 2D frames of shape (num_frames, frame_len)."""
    n = mono.shape[0]
    if n == 0:
        return np.empty((0, frame_len), dtype=np.float64)
    if n < frame_len:
        padded = np.zeros(frame_len, dtype=np.float64)
        padded[:n] = mono
        return padded[np.newaxis, :]

    num_frames = 1 + (n - frame_len) // hop_len
    stride = mono.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        mono,
        shape=(num_frames, frame_len),
        strides=(hop_len * stride, stride),
    )
    return np.array(frames, dtype=np.float64, copy=True)


def _compute_frame_features(
    mono: np.ndarray,
    sample_rate: int,
    frame_ms: float,
    hop_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute per-frame RMS (dBFS), FFT spectral centroid (Hz), and zero crossing rate."""
    frame_len = max(16, round(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, round(sample_rate * hop_ms / 1000.0))
    frames = _frame_signal(mono, frame_len, hop_len)
    if frames.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, frame_len, hop_len

    # 1. Per-frame RMS in dBFS
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))

    # 2. Zero Crossing Rate (ZCR): fraction of adjacent sample sign changes in each frame
    non_neg = frames >= 0.0
    crossings = np.sum(non_neg[:, 1:] != non_neg[:, :-1], axis=1)
    zcr = crossings.astype(np.float64) / float(frame_len - 1)

    # 3. FFT magnitude spectrum (Hann-windowed, next power-of-2 FFT size) -> Spectral Centroid (Hz)
    n_fft = 1 << (frame_len - 1).bit_length()
    window = np.hanning(frame_len)
    windowed = frames * window[np.newaxis, :]
    mag = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    mag_sum = np.sum(mag, axis=1)
    centroid_hz = np.where(
        mag_sum > 1e-12,
        (mag @ freqs) / np.maximum(mag_sum, 1e-12),
        0.0,
    )

    return rms_db, centroid_hz, zcr, frame_len, hop_len


def _estimate_bpm_from_mono(
    mono: np.ndarray,
    sample_rate: int,
    *,
    min_bpm: float = 60.0,
    max_bpm: float = 200.0,
    min_confidence: float = 0.20,
    silence_db: float = -45.0,
) -> BPMResult:
    """Estimate tempo (BPM), rhythmic confidence, and beat timestamps using spectral-flux autocorrelation."""
    frame_len = max(64, round(sample_rate * 0.04))  # 40 ms FFT window
    hop_len = max(16, round(sample_rate * 0.01))    # 10 ms hop -> ~100 Hz onset resolution
    onset_fps = sample_rate / float(hop_len)

    frames = _frame_signal(mono, frame_len, hop_len)
    n_frames = frames.shape[0]
    lag_min = max(2, int(round(60.0 * onset_fps / max_bpm)))
    lag_max = int(round(60.0 * onset_fps / min_bpm))

    # Need enough audio for at least ~2 beats at the searched tempo
    if n_frames < lag_min * 2 + 4:
        return BPMResult(bpm=None, confidence=0.0, beat_times_sec=())

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    if not np.any(rms_db >= silence_db):
        return BPMResult(bpm=None, confidence=0.0, beat_times_sec=())

    # 1. Log-compressed spectral flux onset envelope
    n_fft = 1 << (frame_len - 1).bit_length()
    window = np.hanning(frame_len)
    mag = np.abs(np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=1))
    log_mag = np.log1p(10.0 * mag)

    diff = np.diff(log_mag, axis=0, prepend=log_mag[:1])
    flux = np.sum(np.maximum(0.0, diff), axis=1)
    # Ignore initial ramp-in artifact at frame 0
    flux[0] = 0.0

    # Local adaptive baseline subtraction (0.5 s moving average) so steady tones collapse to ~0
    win_ma = max(5, int(round(0.5 * onset_fps)))
    kernel = np.ones(win_ma, dtype=np.float64) / float(win_ma)
    local_avg = np.convolve(flux, kernel, mode="same")
    onset = np.maximum(0.0, flux - local_avg)

    energy0 = float(np.dot(onset, onset))
    if energy0 <= 1e-10:
        return BPMResult(bpm=None, confidence=0.0, beat_times_sec=())

    # 2. Normalized autocorrelation via FFT (O(N log N))
    ac_fft_len = 1 << (2 * n_frames - 1).bit_length()
    spec = np.fft.rfft(onset, n=ac_fft_len)
    ac_full = np.fft.irfft(spec * np.conj(spec), n=ac_fft_len)[:n_frames]
    ac = ac_full / energy0

    # Compensate finite-length triangular taper so longer lags aren't unfairly penalized
    lags_all = np.arange(n_frames, dtype=np.float64)
    overlap_scale = np.maximum(1.0, n_frames - lags_all) / float(n_frames)
    ac_unbiased = np.clip(ac / np.maximum(overlap_scale, 0.25), 0.0, 1.0)

    hi_lag = min(lag_max, n_frames // 2)
    if hi_lag <= lag_min:
        return BPMResult(bpm=None, confidence=0.0, beat_times_sec=())

    cand_lags = np.arange(lag_min, hi_lag + 1)
    cand_bpms = 60.0 * onset_fps / cand_lags
    raw_scores = ac_unbiased[cand_lags]

    # Gentle perceptual tempo prior centered at 120 BPM to resolve exact 2x/0.5x octave ties
    prior = np.exp(-0.5 * (np.log2(cand_bpms / 120.0) / 1.1) ** 2)
    weighted = raw_scores * (0.75 + 0.25 * prior)

    best_rel = int(np.argmax(weighted))
    best_lag_idx = int(cand_lags[best_rel])
    confidence = float(raw_scores[best_rel])

    if confidence < min_confidence:
        return BPMResult(bpm=None, confidence=confidence, beat_times_sec=())

    # Parabolic peak refinement around best_lag_idx for sub-frame BPM accuracy
    refined_lag = float(best_lag_idx)
    if 1 <= best_lag_idx < n_frames - 1:
        y_l = float(ac_unbiased[best_lag_idx - 1])
        y_c = float(ac_unbiased[best_lag_idx])
        y_r = float(ac_unbiased[best_lag_idx + 1])
        denom = y_l - 2.0 * y_c + y_r
        if abs(denom) > 1e-12:
            delta = 0.5 * (y_l - y_r) / denom
            if -0.5 <= delta <= 0.5:
                refined_lag = best_lag_idx + delta

    bpm = 60.0 * onset_fps / refined_lag

    # 3. Track beat timestamps by phase-locking to the strongest periodic grid and snapping locally
    period = max(1, int(round(refined_lag)))
    best_phase = 0
    best_phase_score = -1.0
    for phase in range(min(period, n_frames)):
        grid_idx = np.arange(phase, n_frames, period)
        score = float(np.sum(onset[grid_idx]))
        if score > best_phase_score:
            best_phase_score = score
            best_phase = phase

    beats: list[float] = []
    pos = float(best_phase)
    search_rad = max(1, int(round(0.18 * refined_lag)))
    onset_thresh = float(np.max(onset)) * 0.15
    while pos < n_frames:
        c = int(round(pos))
        lo = max(0, c - search_rad)
        hi = min(n_frames, c + search_rad + 1)
        local_idx = lo + int(np.argmax(onset[lo:hi]))
        if onset[local_idx] >= onset_thresh:
            beat_t = (local_idx * hop_len) / float(sample_rate)
            if not beats or (beat_t - beats[-1]) >= 0.5 * (60.0 / bpm):
                beats.append(beat_t)
        pos += refined_lag

    return BPMResult(bpm=bpm, confidence=confidence, beat_times_sec=tuple(beats))


def detect_bpm(
    audio: PathLike | AudioData,
    *,
    min_bpm: float = 60.0,
    max_bpm: float = 200.0,
    min_confidence: float = 0.20,
    silence_db: float = -45.0,
) -> BPMResult:
    """Estimate BPM (tempo), rhythmic confidence, and beat timestamps for an audio file or AudioData."""
    if min_bpm <= 0 or max_bpm <= min_bpm:
        raise ValueError(f"Invalid BPM range: min_bpm={min_bpm}, max_bpm={max_bpm}")
    data = audio if isinstance(audio, AudioData) else load_audio(audio)
    if data.num_frames == 0:
        return BPMResult(bpm=None, confidence=0.0, beat_times_sec=())
    mono = np.mean(data.samples, axis=1) if data.samples.ndim == 2 else data.samples
    return _estimate_bpm_from_mono(
        mono,
        data.sample_rate,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        min_confidence=min_confidence,
        silence_db=silence_db,
    )


def _extract_segments(
    flags: np.ndarray,
    hop_len: int,
    frame_len: int,
    sample_rate: int,
    duration_sec: float,
) -> tuple[tuple[float, float], ...]:
    """Convert boolean frame flags into contiguous (start_sec, end_sec) segments."""
    segments: list[tuple[float, float]] = []
    start_idx: int | None = None
    n = len(flags)
    for i in range(n + 1):
        active = bool(flags[i]) if i < n else False
        if active and start_idx is None:
            start_idx = i
        elif not active and start_idx is not None:
            s_sec = (start_idx * hop_len) / sample_rate
            e_sec = min(duration_sec, ((i - 1) * hop_len + frame_len) / sample_rate)
            segments.append((s_sec, e_sec))
            start_idx = None
    return tuple(segments)


def _analyze_audio_data(
    data: AudioData,
    path: Path | None,
    *,
    centroid_threshold: float,
    zcr_threshold: float,
    min_music_ratio: float,
    match: MatchMode,
    frame_ms: float,
    hop_ms: float,
    silence_db: float,
    use_bpm: bool,
    min_bpm: float,
    max_bpm: float,
    bpm_confidence_threshold: float,
) -> MusicDetectionResult:
    if data.num_frames == 0:
        return MusicDetectionResult(
            path=path,
            music_detected=False,
            mean_centroid_hz=0.0,
            max_centroid_hz=0.0,
            mean_zcr=0.0,
            max_zcr=0.0,
            music_frame_ratio=0.0,
            active_frames=0,
            music_frames=0,
            total_frames=0,
            music_segments=(),
            centroid_threshold_hz=centroid_threshold,
            zcr_threshold=zcr_threshold,
        )

    mono = np.mean(data.samples, axis=1) if data.samples.ndim == 2 else data.samples
    rms_db, centroid_hz, zcr, frame_len, hop_len = _compute_frame_features(
        mono, data.sample_rate, frame_ms, hop_ms
    )

    total_frames = int(len(rms_db))
    active_mask = rms_db >= silence_db
    active_frames = int(np.sum(active_mask))

    if active_frames == 0:
        return MusicDetectionResult(
            path=path,
            music_detected=False,
            mean_centroid_hz=0.0,
            max_centroid_hz=0.0,
            mean_zcr=0.0,
            max_zcr=0.0,
            music_frame_ratio=0.0,
            active_frames=0,
            music_frames=0,
            total_frames=total_frames,
            music_segments=(),
            centroid_threshold_hz=centroid_threshold,
            zcr_threshold=zcr_threshold,
        )

    centroid_cross = centroid_hz >= centroid_threshold
    zcr_cross = zcr >= zcr_threshold
    if match == "all":
        frame_music = active_mask & centroid_cross & zcr_cross
    elif match == "any":
        frame_music = active_mask & (centroid_cross | zcr_cross)
    else:
        raise ValueError(f"Unknown match mode '{match}'. Use 'all' or 'any'.")

    music_frames = int(np.sum(frame_music))
    music_ratio = music_frames / float(active_frames)
    spectral_detected = music_ratio >= min_music_ratio

    # BPM / rhythmic periodicity analysis
    bpm_res = (
        _estimate_bpm_from_mono(
            mono,
            data.sample_rate,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            min_confidence=0.20,
            silence_db=silence_db,
        )
        if use_bpm
        else BPMResult(bpm=None, confidence=0.0, beat_times_sec=())
    )

    rhythm_detected = bool(
        use_bpm
        and bpm_res.bpm is not None
        and bpm_res.confidence >= bpm_confidence_threshold
        and len(bpm_res.beat_times_sec) >= 4
    )

    detected = spectral_detected or rhythm_detected
    if spectral_detected and rhythm_detected:
        reason = "spectral_zcr+rhythm_bpm"
    elif spectral_detected:
        reason = "spectral_zcr"
    elif rhythm_detected:
        reason = "rhythm_bpm"
    else:
        reason = "none"

    active_centroids = centroid_hz[active_mask]
    active_zcrs = zcr[active_mask]
    segments = _extract_segments(frame_music, hop_len, frame_len, data.sample_rate, data.duration)
    # If detected via steady rhythm on a bass-heavy/mellow track, expose full beat span as segment
    if not segments and rhythm_detected and bpm_res.beat_times_sec:
        segments = ((bpm_res.beat_times_sec[0], bpm_res.beat_times_sec[-1]),)

    return MusicDetectionResult(
        path=path,
        music_detected=detected,
        mean_centroid_hz=float(np.mean(active_centroids)),
        max_centroid_hz=float(np.max(active_centroids)),
        mean_zcr=float(np.mean(active_zcrs)),
        max_zcr=float(np.max(active_zcrs)),
        music_frame_ratio=music_ratio,
        active_frames=active_frames,
        music_frames=music_frames,
        total_frames=total_frames,
        music_segments=segments,
        centroid_threshold_hz=centroid_threshold,
        zcr_threshold=zcr_threshold,
        bpm=bpm_res.bpm,
        tempo_confidence=bpm_res.confidence,
        beat_times_sec=bpm_res.beat_times_sec,
        detection_reason=reason,
    )


def _format_music_status(res: MusicDetectionResult) -> str:
    if res.music_detected:
        if res.bpm is not None:
            return f"music detected ({res.bpm:.1f} BPM)"
        return "music detected"
    return "no music detected"


@overload
def musicdetector(
    audio: PathLike | AudioData,
    *,
    centroid_threshold: float = 1500.0,
    zcr_threshold: float = 0.08,
    min_music_ratio: float = 0.25,
    match: MatchMode = "all",
    frame_ms: float = 40.0,
    hop_ms: float = 20.0,
    silence_db: float = -45.0,
    use_bpm: bool = True,
    min_bpm: float = 60.0,
    max_bpm: float = 200.0,
    bpm_confidence_threshold: float = 0.35,
    recursive: bool = False,
    show: bool = True,
) -> MusicDetectionResult | list[MusicDetectionResult]: ...


def musicdetector(
    audio: PathLike | AudioData,
    *,
    centroid_threshold: float = 1500.0,
    zcr_threshold: float = 0.08,
    min_music_ratio: float = 0.25,
    match: MatchMode = "all",
    frame_ms: float = 40.0,
    hop_ms: float = 20.0,
    silence_db: float = -45.0,
    use_bpm: bool = True,
    min_bpm: float = 60.0,
    max_bpm: float = 200.0,
    bpm_confidence_threshold: float = 0.35,
    recursive: bool = False,
    show: bool = True,
) -> MusicDetectionResult | list[MusicDetectionResult]:
    """Detect music in audio frames using FFT spectral centroid, ZCR, and BPM rhythm analysis.

    Prints ``"music detected"`` (with estimated BPM when a steady beat is found) when
    either the spectral centroid + ZCR features cross thresholds or a strong periodic
    musical rhythm is detected.

    Parameters
    ----------
    audio : str | Path | AudioData
        Audio file path, directory of audio files, or in-memory ``AudioData``.
    centroid_threshold : float, default 1500.0
        Spectral centroid threshold in Hz.
    zcr_threshold : float, default 0.08
        Zero crossing rate threshold (fraction of sign changes per frame, in [0.0, 1.0]).
    min_music_ratio : float, default 0.25
        Minimum fraction of active frames that must cross centroid/ZCR thresholds.
    match : {"all", "any"}, default "all"
        Whether a frame must cross *both* spectral centroid and ZCR thresholds ("all")
        or *either* threshold ("any").
    frame_ms : float, default 40.0
        Analysis frame length in milliseconds.
    hop_ms : float, default 20.0
        Frame hop step in milliseconds.
    silence_db : float, default -45.0
        Frames below this RMS dBFS level are treated as silence and excluded from scoring.
    use_bpm : bool, default True
        Run onset-strength autocorrelation BPM detector and include strong rhythmic pulse
        as an additional music indicator (catches bass-heavy / mellow music too).
    min_bpm, max_bpm : float, default 60.0 / 200.0
        Tempo search range in beats per minute.
    bpm_confidence_threshold : float, default 0.35
        Minimum rhythmic autocorrelation confidence in [0, 1] required to trigger rhythm-based
        music detection.
    recursive : bool, default False
        When `audio` is a directory, recursively scan subdirectories.
    show : bool, default True
        Print ``"music detected"`` (or ``"music detected (120.0 BPM)"`` / ``"no music detected"``).

    Returns
    -------
    MusicDetectionResult | list[MusicDetectionResult]
        Single result for a file/AudioData, or a list of results for a directory.
    """
    if frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("frame_ms and hop_ms must be > 0.")
    if centroid_threshold < 0:
        raise ValueError(f"centroid_threshold cannot be negative: {centroid_threshold}")
    if not (0.0 <= zcr_threshold <= 1.0):
        raise ValueError(f"zcr_threshold must be between 0.0 and 1.0, got {zcr_threshold}")
    if not (0.0 < min_music_ratio <= 1.0) or math.isnan(min_music_ratio):
        raise ValueError(f"min_music_ratio must be in (0.0, 1.0], got {min_music_ratio}")
    if min_bpm <= 0 or max_bpm <= min_bpm:
        raise ValueError(f"Invalid BPM range: min_bpm={min_bpm}, max_bpm={max_bpm}")
    if not (0.0 <= bpm_confidence_threshold <= 1.0):
        raise ValueError(f"bpm_confidence_threshold must be in [0.0, 1.0], got {bpm_confidence_threshold}")

    kwargs = dict(
        centroid_threshold=centroid_threshold,
        zcr_threshold=zcr_threshold,
        min_music_ratio=min_music_ratio,
        match=match,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        silence_db=silence_db,
        use_bpm=use_bpm,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        bpm_confidence_threshold=bpm_confidence_threshold,
    )

    if isinstance(audio, AudioData):
        res = _analyze_audio_data(audio, None, **kwargs)
        if show:
            print(_format_music_status(res))
        return res

    target = Path(audio)
    if target.is_file():
        data = load_audio(target)
        res = _analyze_audio_data(data, target, **kwargs)
        if show:
            print(_format_music_status(res))
        return res

    if target.is_dir():
        iterator = target.rglob("*") if recursive else target.iterdir()
        audio_files = [p for p in sorted(iterator) if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS]
        results: list[MusicDetectionResult] = []
        for f in audio_files:
            data = load_audio(f)
            res = _analyze_audio_data(data, f, **kwargs)
            results.append(res)
            if show:
                print(f"{f.name}: {_format_music_status(res)}")
        return results

    raise FileNotFoundError(f"Path not found: {target}")
