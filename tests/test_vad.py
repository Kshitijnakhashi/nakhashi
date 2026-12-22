"""Tests for nakhashi.manmay (silence-sense STE + ZCR VAD)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nakhashi import AudioData, VADResult, chunker, manmay


def _voice_burst(duration: float, sr: int = 16000, freq: float = 220.0, amp: float = 0.4) -> np.ndarray:
    t = np.arange(round(duration * sr), dtype=np.float64) / sr
    # Mix fundamental + 2nd harmonic to simulate voiced speech
    sig = amp * (0.7 * np.sin(2.0 * np.pi * freq * t) + 0.3 * np.sin(2.0 * np.pi * (2 * freq) * t))
    return sig[:, np.newaxis]


def _silence(duration: float, sr: int = 16000) -> np.ndarray:
    return np.zeros((round(duration * sr), 1), dtype=np.float64)


def test_manmay_detects_active_voice_segments_and_silences(tmp_path: Path, capsys) -> None:
    sr = 16000
    # 0.5s silence | 1.0s speech | 0.6s silence | 1.2s speech | 0.5s silence
    audio = np.concatenate(
        [
            _silence(0.5, sr),
            _voice_burst(1.0, sr),
            _silence(0.6, sr),
            _voice_burst(1.2, sr),
            _silence(0.5, sr),
        ],
        axis=0,
    )
    wav = tmp_path / "dialog.wav"
    sf.write(str(wav), audio[:, 0], sr, format="WAV", subtype="PCM_16")

    res = manmay(wav)
    assert isinstance(res, VADResult)
    assert len(res.voice_segments) == 2

    s1, s2 = res.voice_segments
    assert s1.start_sec == pytest.approx(0.5, abs=0.05)
    assert s1.end_sec == pytest.approx(1.5, abs=0.05)
    assert s2.start_sec == pytest.approx(2.1, abs=0.05)
    assert s2.end_sec == pytest.approx(3.3, abs=0.05)
    assert s1.mean_energy > 0.0
    assert 0.0 < s1.mean_zcr < 0.2
    assert len(res.silence_segments) == 3
    assert 0.5 < res.speech_ratio < 0.7

    out = capsys.readouterr().out
    assert "2 active voice segment(s)" in out


def test_manmay_pure_silence_returns_no_voice_segments() -> None:
    sr = 16000
    data = AudioData(samples=_silence(2.0, sr), sample_rate=sr)
    res = manmay(data, show=False)
    assert isinstance(res, VADResult)
    assert res.voice_segments == ()
    assert res.speech_frames == 0
    assert res.speech_ratio == 0.0
    assert res.silence_ratio == pytest.approx(1.0)


def test_manmay_bridges_short_pauses_and_drops_blips() -> None:
    sr = 16000
    # Tiny 40ms click blip (should be dropped) + 0.5s silence + speech with 80ms internal pause (should merge)
    audio = np.concatenate(
        [
            _silence(0.3, sr),
            _voice_burst(0.04, sr),  # short blip < 150ms
            _silence(0.5, sr),
            _voice_burst(0.6, sr),
            _silence(0.08, sr),      # brief pause < 200ms
            _voice_burst(0.6, sr),
            _silence(0.3, sr),
        ],
        axis=0,
    )
    data = AudioData(samples=audio, sample_rate=sr)
    res = manmay(data, min_speech_ms=150.0, min_silence_ms=200.0, show=False)
    assert isinstance(res, VADResult)
    assert len(res.voice_segments) == 1
    assert res.voice_segments[0].duration_sec == pytest.approx(1.28, abs=0.08)


def test_manmay_zcr_extends_unvoiced_fricative_edge() -> None:
    sr = 16000
    # Voiced speech (-15 dB) preceded by a softer unvoiced fricative (~2500 Hz, high ZCR, -20 dB)
    t_fric = np.arange(round(0.06 * sr), dtype=np.float64) / sr
    fricative = (0.08 * np.sin(2.0 * np.pi * 2500.0 * t_fric))[:, np.newaxis]
    audio = np.concatenate(
        [_silence(0.4, sr), fricative, _voice_burst(0.8, sr, amp=0.4), _silence(0.4, sr)],
        axis=0,
    )
    data = AudioData(samples=audio, sample_rate=sr)

    # Energy threshold set at -18 dB (above fricative ~-25 dB, below voiced ~-15 dB)
    res_no_ext = manmay(data, energy_db_threshold=-18.0, zcr_extend_ms=0.0, show=False)
    res_with_ext = manmay(data, energy_db_threshold=-18.0, zcr_threshold=0.10, zcr_extend_ms=80.0, show=False)
    assert isinstance(res_no_ext, VADResult)
    assert isinstance(res_with_ext, VADResult)
    assert res_with_ext.voice_segments[0].start_sec < res_no_ext.voice_segments[0].start_sec


def test_manmay_composes_with_chunker(tmp_path: Path) -> None:
    sr = 16000
    audio = np.concatenate(
        [_silence(0.4, sr), _voice_burst(1.0, sr), _silence(0.5, sr), _voice_burst(1.0, sr), _silence(0.4, sr)],
        axis=0,
    )
    wav = tmp_path / "talk.wav"
    sf.write(str(wav), audio[:, 0], sr, format="WAV", subtype="PCM_16")

    vad = manmay(wav, show=False)
    assert isinstance(vad, VADResult)
    clips = chunker(wav, tmp_path / "voice_clips", timestamps=vad.to_timestamps(), pad_before_us=500, pad_after_us=500)
    assert len(clips) == 2
    assert all(c.path is not None and c.path.is_file() for c in clips)
