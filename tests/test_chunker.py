"""Tests for nakhashi.chunker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nakhashi import AudioData, chunker, load_audio


def _sine(duration: float, sr: int = 48000, freq: float = 440.0, amp: float = 0.5, channels: int = 1) -> np.ndarray:
    n = round(duration * sr)
    t = np.arange(n, dtype=np.float64) / sr
    wave = amp * np.sin(2.0 * np.pi * freq * t)
    if channels == 1:
        return wave[:, np.newaxis]
    return np.column_stack([wave * (1.0 if ch == 0 else 0.7) for ch in range(channels)])


def _silence(duration: float, sr: int = 48000, channels: int = 1) -> np.ndarray:
    return np.zeros((round(duration * sr), channels), dtype=np.float64)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    data = samples[:, 0] if samples.ndim == 2 and samples.shape[1] == 1 else samples
    sf.write(str(path), data, sr, format="WAV", subtype="PCM_24")
    return path


def test_silence_aware_chunking_respects_min_max(tmp_path: Path) -> None:
    sr = 16000
    # 3 distinct utterances separated by 1.0s silences: 3s, 3s, 3s
    audio = np.concatenate(
        [
            _silence(0.5, sr),
            _sine(3.0, sr),
            _silence(1.0, sr),
            _sine(3.0, sr),
            _silence(1.0, sr),
            _sine(3.0, sr),
            _silence(0.5, sr),
        ],
        axis=0,
    )
    src = _write_wav(tmp_path / "speech.wav", audio, sr)
    out = tmp_path / "chunks"

    results = chunker(src, out, min_duration=2.0, max_duration=5.0, min_silence=0.4)
    assert len(results) == 3
    for r in results:
        assert 2.0 <= r.duration_sec <= 5.0
        assert r.path is not None and r.path.is_file()

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_chunks"] == 3
    assert manifest["sample_rate"] == sr


def test_long_continuous_audio_splits_at_quietest_dip(tmp_path: Path) -> None:
    sr = 16000
    # 10s continuous tone with a quiet dip (-25 dB, still above -40 dB silence) at t=5.0s
    a = _sine(4.8, sr, amp=0.5)
    dip = _sine(0.4, sr, amp=0.05)  # quietest point around 5.0s
    b = _sine(4.8, sr, amp=0.5)
    src = _write_wav(tmp_path / "continuous.wav", np.concatenate([a, dip, b], axis=0), sr)

    results = chunker(src, min_duration=2.0, max_duration=6.0, dry_run=True)
    assert len(results) == 2
    assert 4.7 <= results[0].end_sec <= 5.3
    assert all(2.0 <= r.duration_sec <= 6.0 for r in results)


def test_fixed_mode_with_overlap_and_tail_rebalance(tmp_path: Path) -> None:
    sr = 16000
    src = _write_wav(tmp_path / "fixed.wav", _sine(11.0, sr), sr)

    # Without overlap: 11s with target=5s -> 5s + 5s + 1s tail -> tail (<2s) rebalanced!
    res = chunker(src, mode="fixed", min_duration=2.0, max_duration=6.0, target_duration=5.0, dry_run=True)
    assert len(res) == 2  # 5s + 6s merged cleanly within max_duration=6s
    assert all(2.0 <= r.duration_sec <= 6.0 for r in res)

    # With overlap: 10s audio, target=4s, overlap=1s -> starts at 0, 3, 6
    src2 = _write_wav(tmp_path / "fixed_ov.wav", _sine(10.0, sr), sr)
    res_ov = chunker(
        src2, mode="fixed", min_duration=2.0, max_duration=6.0, target_duration=4.0, overlap=1.0, dry_run=True
    )
    assert [round(r.start_sec, 3) for r in res_ov] == [0.0, 3.0, 6.0]
    assert [round(r.end_sec, 3) for r in res_ov] == [4.0, 7.0, 10.0]


def test_timestamps_mode_with_microsecond_padding_and_fade(tmp_path: Path) -> None:
    sr = 48000  # 1 sample = 20.833... us -> 500 us = exact 24 samples
    audio = _sine(10.0, sr, amp=0.8)
    src = _write_wav(tmp_path / "session.wav", audio, sr)
    out = tmp_path / "ts_chunks"

    results = chunker(
        src,
        out,
        timestamps="0:01-0:03|first, 0:05-0:07.5|second",
        pad_before_us=500,
        pad_after_us=500,
        pad_mode="context",
        fade_us=2000,  # 2 ms = 96 samples
    )

    assert len(results) == 2
    r0, r1 = results
    assert r0.label == "first"
    assert r1.label == "second"
    assert r0.path is not None and r0.path.name == "session_001_first.wav"
    assert r1.path is not None and r1.path.name == "session_002_second.wav"

    # 2.0s = 96,000 samples + 24 before + 24 after = 96,048 samples exact!
    assert r0.num_samples == 96_048
    assert r0.pad_before_us == pytest.approx(500.0)
    assert r0.pad_after_us == pytest.approx(500.0)

    # Verify written file length and anti-click fade starts/ends at 0.0
    loaded = load_audio(r0.path)
    assert loaded.num_frames == 96_048
    assert abs(loaded.samples[0, 0]) < 1e-6
    assert abs(loaded.samples[-1, 0]) < 1e-6


def test_padding_modes_and_prevent_overlap(tmp_path: Path) -> None:
    sr = 48000
    data = AudioData(samples=_sine(5.0, sr), sample_rate=sr)

    # Clip starting at 0.0 with context_then_silence should zero-pad the missing 500us before 0.0
    res = chunker(
        data,
        timestamps=[(0.0, 1.0)],
        pad_before_us=500,
        pad_after_us=500,
        pad_mode="context_then_silence",
        dry_run=True,
    )
    assert len(res) == 1
    assert res[0].num_samples == 48_000 + 24 + 24
    assert res[0].padded_start_sec == 0.0

    # Two segments separated by 100ms gap; requesting 100ms pad with prevent_overlap=True caps at 50ms each
    res_no_ov = chunker(
        data,
        timestamps=[(1.0, 2.0), (2.1, 3.0)],
        pad_before="100ms",
        pad_after="100ms",
        pad_mode="context",
        prevent_overlap=True,
        dry_run=True,
    )
    assert res_no_ov[0].padded_end_sec == pytest.approx(2.05)
    assert res_no_ov[1].padded_start_sec == pytest.approx(2.05)


def test_multi_format_flac_and_stereo_preservation(tmp_path: Path) -> None:
    sr = 24000
    stereo = _sine(6.0, sr, channels=2)
    flac_in = tmp_path / "stereo.flac"
    sf.write(str(flac_in), stereo, sr, format="FLAC", subtype="PCM_24")

    out = tmp_path / "flac_chunks"
    results = chunker(flac_in, out, timestamps="0:00-0:02.5, 0:03-0:05.5")
    assert len(results) == 2
    assert results[0].path is not None and results[0].path.suffix == ".flac"

    reloaded = load_audio(results[0].path)
    assert reloaded.sample_rate == sr
    assert reloaded.channels == 2
    assert reloaded.num_frames == round(2.5 * sr)


def test_timestamps_enforce_bounds(tmp_path: Path) -> None:
    sr = 16000
    data = AudioData(samples=_sine(12.0, sr), sample_rate=sr)
    # 0.5s range gets filtered out; 7.0s range gets split under max_duration=4.0s
    res = chunker(
        data,
        timestamps=[(0.0, 0.5), (1.0, 8.0)],
        min_duration=2.0,
        max_duration=4.0,
        enforce_bounds=True,
        dry_run=True,
    )
    assert len(res) == 2
    assert all(2.0 <= r.duration_sec <= 4.0 for r in res)
