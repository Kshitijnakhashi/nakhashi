"""Tests for nakhashi.musicdetector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nakhashi import AudioData, BPMResult, MusicDetectionResult, detect_bpm, musicdetector


def _make_signal(freqs: list[float], duration: float = 2.0, sr: int = 24000, amp: float = 0.4) -> np.ndarray:
    t = np.arange(round(duration * sr), dtype=np.float64) / sr
    sig = np.zeros_like(t)
    for f in freqs:
        sig += (amp / len(freqs)) * np.sin(2.0 * np.pi * f * t)
    return sig[:, np.newaxis]


def test_musicdetector_detects_bright_harmonic_audio_and_prints(tmp_path: Path, capsys) -> None:
    sr = 24000
    # 3000 Hz tone -> centroid ~3000 Hz (> 1500), ZCR ~ 2 * 3000 / 24000 = 0.25 (> 0.08)
    wav = tmp_path / "music.wav"
    sig = _make_signal([2500.0, 3500.0], duration=1.5, sr=sr)
    sf.write(str(wav), sig[:, 0], sr, format="WAV", subtype="PCM_24")

    res = musicdetector(wav)
    assert isinstance(res, MusicDetectionResult)
    assert res.music_detected is True
    assert 2700.0 <= res.mean_centroid_hz <= 3300.0
    assert res.mean_zcr > 0.15
    assert res.music_frame_ratio == pytest.approx(1.0)
    assert len(res.music_segments) == 1
    assert capsys.readouterr().out.strip() == "music detected"


def test_musicdetector_low_speech_like_signal_not_flagged(tmp_path: Path, capsys) -> None:
    sr = 24000
    # Low fundamental + formant harmonics (~200 Hz, 400 Hz -> centroid ~300 Hz, ZCR ~0.02)
    wav = tmp_path / "speech.wav"
    sig = _make_signal([200.0, 400.0], duration=1.5, sr=sr)
    sf.write(str(wav), sig[:, 0], sr, format="WAV", subtype="PCM_24")

    res = musicdetector(wav)
    assert isinstance(res, MusicDetectionResult)
    assert res.music_detected is False
    assert res.mean_centroid_hz < 500.0
    assert res.mean_zcr < 0.05
    assert res.music_segments == ()
    assert capsys.readouterr().out.strip() == "no music detected"


def test_musicdetector_silence_not_flagged() -> None:
    sr = 16000
    silent = AudioData(samples=np.zeros((sr, 1), dtype=np.float64), sample_rate=sr)
    res = musicdetector(silent, show=False)
    assert isinstance(res, MusicDetectionResult)
    assert res.music_detected is False
    assert res.active_frames == 0


def test_musicdetector_match_any_and_custom_thresholds() -> None:
    sr = 24000
    # 1800 Hz sine: centroid ~1800 Hz, ZCR ~0.15
    data = AudioData(samples=_make_signal([1800.0], duration=1.0, sr=sr), sample_rate=sr)

    # With zcr_threshold=0.50: match='all' fails, match='any' succeeds via centroid
    res_all = musicdetector(data, centroid_threshold=1500.0, zcr_threshold=0.50, match="all", show=False)
    res_any = musicdetector(data, centroid_threshold=1500.0, zcr_threshold=0.50, match="any", show=False)
    assert isinstance(res_all, MusicDetectionResult)
    assert isinstance(res_any, MusicDetectionResult)
    assert res_all.music_detected is False
    assert res_any.music_detected is True


def _make_beat_track(
    bpm: float,
    duration: float = 6.0,
    sr: int = 24000,
    freqs: tuple[float, ...] = (120.0, 240.0),
    decay_sec: float = 0.08,
) -> np.ndarray:
    """Synthesize a clean percussive/chord pulse train at an exact BPM."""
    n = round(duration * sr)
    sig = np.zeros(n, dtype=np.float64)
    period = 60.0 / bpm
    hit_len = round(min(period * 0.6, decay_sec * 4.0) * sr)
    t_hit = np.arange(hit_len, dtype=np.float64) / sr
    env = np.exp(-t_hit / decay_sec)
    hit = sum(np.sin(2.0 * np.pi * f * t_hit) for f in freqs) / len(freqs)
    hit = hit * env * 0.7

    t_pos = 0.1
    while t_pos < duration:
        idx = round(t_pos * sr)
        end = min(n, idx + hit_len)
        sig[idx:end] += hit[: end - idx]
        t_pos += period
    return sig[:, np.newaxis]


def test_detect_bpm_accuracy_at_120_and_140_bpm() -> None:
    sr = 24000
    track_120 = AudioData(samples=_make_beat_track(120.0, duration=6.0, sr=sr), sample_rate=sr)
    res_120 = detect_bpm(track_120)
    assert isinstance(res_120, BPMResult)
    assert res_120.bpm is not None
    assert abs(res_120.bpm - 120.0) <= 3.0
    assert res_120.confidence >= 0.4
    assert len(res_120.beat_times_sec) >= 8

    track_140 = AudioData(samples=_make_beat_track(140.0, duration=6.0, sr=sr), sample_rate=sr)
    res_140 = detect_bpm(track_140)
    assert res_140.bpm is not None
    assert abs(res_140.bpm - 140.0) <= 3.5


def test_musicdetector_catches_bass_heavy_rhythmic_music_via_bpm(tmp_path: Path, capsys) -> None:
    sr = 24000
    # Bass-only 120 BPM groove: centroid < 400 Hz, ZCR < 0.03, yet steady 120 BPM rhythm!
    wav = tmp_path / "bass_groove.wav"
    sig = _make_beat_track(120.0, duration=6.0, sr=sr, freqs=(100.0, 200.0))
    sf.write(str(wav), sig[:, 0], sr, format="WAV", subtype="PCM_24")

    res = musicdetector(wav)
    assert isinstance(res, MusicDetectionResult)
    assert res.music_detected is True
    assert res.detection_reason == "rhythm_bpm"
    assert res.bpm is not None and abs(res.bpm - 120.0) <= 3.0
    assert len(res.beat_times_sec) >= 8

    out = capsys.readouterr().out.strip()
    assert out.startswith("music detected (") and out.endswith(" BPM)")

    # Disabling BPM should NOT detect this bass-only track via spectral/ZCR alone
    res_no_bpm = musicdetector(wav, use_bpm=False, show=False)
    assert isinstance(res_no_bpm, MusicDetectionResult)
    assert res_no_bpm.music_detected is False


def test_musicdetector_irregular_speech_bursts_not_flagged_by_bpm() -> None:
    sr = 24000
    n = 6 * sr
    sig = np.zeros(n, dtype=np.float64)
    # Irregularly spaced low-frequency syllable bursts (not rhythmic)
    starts = [0.15, 0.62, 1.48, 1.81, 2.95, 3.33, 4.72, 5.29]
    lengths = [0.22, 0.35, 0.18, 0.45, 0.25, 0.30, 0.20, 0.38]
    for s, d in zip(starts, lengths):
        i0 = round(s * sr)
        i1 = min(n, round((s + d) * sr))
        t = np.arange(i1 - i0, dtype=np.float64) / sr
        sig[i0:i1] = 0.4 * np.sin(2.0 * np.pi * 210.0 * t)

    data = AudioData(samples=sig[:, np.newaxis], sample_rate=sr)
    res = musicdetector(data, show=False)
    assert isinstance(res, MusicDetectionResult)
    assert res.music_detected is False


def test_musicdetector_directory(tmp_path: Path, capsys) -> None:
    sr = 24000
    sf.write(str(tmp_path / "a_music.wav"), _make_signal([3000.0], 1.0, sr)[:, 0], sr)
    sf.write(str(tmp_path / "b_speech.wav"), _make_signal([220.0], 1.0, sr)[:, 0], sr)

    results = musicdetector(tmp_path)
    assert isinstance(results, list)
    assert [r.music_detected for r in results] == [True, False]
    out = capsys.readouterr().out
    assert "a_music.wav: music detected" in out
    assert "b_speech.wav: no music detected" in out
