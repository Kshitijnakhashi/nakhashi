"""Tests for nakhashi.merger (two-track audio mixing with dB/volume control)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nakhashi import AudioData, MergeResult, merger
from nakhashi.cli import main as cli_main


def _sine(sr: int, dur: float, freq: float, amp: float = 0.25, channels: int = 1) -> np.ndarray:
    t = np.arange(int(round(sr * dur)), dtype=np.float64) / sr
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    if channels == 1:
        return sig[:, np.newaxis]
    return np.repeat(sig[:, np.newaxis], channels, axis=1)


def test_merger_exact_db_and_volume_mixing(tmp_path: Path):
    sr = 16000
    a = AudioData(_sine(sr, 1.0, 220.0, amp=0.4), sr)
    b = AudioData(_sine(sr, 1.0, 440.0, amp=0.4), sr)

    # -6.0206 dB halves amplitude
    out_wav = tmp_path / "mixed.wav"
    res = merger(a, b, out_wav, gain_a_db=0.0, gain_b_db=-6.020599913279624, prevent_clipping=False)
    assert isinstance(res, MergeResult)
    assert out_wav.exists()
    assert res.sample_rate == sr
    assert res.channels == 1
    assert res.num_frames == sr
    expected = a.samples * 1.0 + b.samples * 0.5
    assert np.allclose(res.audio.samples, expected, atol=1e-6)

    # Linear volume multiplier check (mute track B with volume_b=0.0)
    res_vol = merger(a, b, volume_a=0.5, volume_b=0.0, prevent_clipping=False)
    assert np.allclose(res_vol.audio.samples, a.samples * 0.5, atol=1e-12)
    assert res_vol.scale_b == 0.0
    assert math.isinf(res_vol.gain_b_db) and res_vol.gain_b_db < 0


def test_merger_prevents_clipping_and_preserves_balance(tmp_path: Path):
    sr = 16000
    a = AudioData(np.full((1000, 1), 0.8, dtype=np.float64), sr)
    b = AudioData(np.full((1000, 1), 0.8, dtype=np.float64), sr)

    res = merger(a, b, prevent_clipping=True, peak_limit_db=-0.5)
    assert res.clipping_prevented is True
    assert res.peak_before_limit == pytest.approx(1.6, rel=1e-5)
    expected_peak = 10.0 ** (-0.5 / 20.0)
    assert res.peak_after_limit == pytest.approx(expected_peak, rel=1e-5)
    assert res.auto_attenuation_db < 0.0
    assert any("prevent clipping" in w for w in res.warnings)


def test_merger_handles_lengths_offset_channels_and_resampling(tmp_path: Path):
    # Track A: 1.0s mono @ 16kHz; Track B: 0.5s stereo @ 8kHz
    a_path = tmp_path / "a.wav"
    b_path = tmp_path / "b.flac"
    sf.write(a_path, _sine(16000, 1.0, 300.0, amp=0.2, channels=1), 16000, subtype="PCM_16")
    sf.write(b_path, _sine(8000, 0.5, 600.0, amp=0.2, channels=2), 8000, subtype="PCM_16")

    out_path = tmp_path / "combined.flac"
    res = merger(a_path, b_path, out_path, offset_b_sec=0.75, length_mode="longest")
    assert out_path.exists()
    assert res.sample_rate == 16000
    assert res.channels == 2  # mono A upmixed to stereo
    assert res.duration_sec == pytest.approx(1.25, abs=0.01)
    assert any("Resampled track_b" in w for w in res.warnings)
    assert any("Upmixed track_a" in w for w in res.warnings)

    # Shortest mode
    res_short = merger(a_path, b_path, length_mode="shortest")
    assert res_short.duration_sec == pytest.approx(0.5, abs=0.01)

    # Disallow resample raises ValueError
    with pytest.raises(ValueError, match="Sample rate mismatch"):
        merger(a_path, b_path, allow_resample=False)


def test_merger_validation_and_overwrite_protection(tmp_path: Path):
    sr = 16000
    a_path = tmp_path / "a.wav"
    b_path = tmp_path / "b.wav"
    out_path = tmp_path / "out.wav"
    sf.write(a_path, _sine(sr, 0.2, 200.0), sr)
    sf.write(b_path, _sine(sr, 0.2, 400.0), sr)

    merger(a_path, b_path, out_path)
    with pytest.raises(FileExistsError):
        merger(a_path, b_path, out_path)

    # Overwrite allowed explicitly
    res = merger(a_path, b_path, out_path, overwrite=True)
    assert res.output_path == out_path

    # Cannot combine non-zero gain_db and volume for same track
    with pytest.raises(ValueError, match="not both"):
        merger(a_path, b_path, gain_a_db=-3.0, volume_a=0.5)


def test_merger_cli(tmp_path: Path, capsys):
    sr = 16000
    a_path = tmp_path / "vocals.wav"
    b_path = tmp_path / "inst.wav"
    out_path = tmp_path / "mix.wav"
    sf.write(a_path, _sine(sr, 0.5, 250.0, amp=0.3), sr)
    sf.write(b_path, _sine(sr, 0.5, 500.0, amp=0.3), sr)

    rc = cli_main([
        "merger", str(a_path), str(b_path), "-o", str(out_path),
        "--gain-a-db", "0", "--gain-b-db", "-6", "--json",
    ])
    assert rc == 0
    assert out_path.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_rate"] == sr
    assert payload["gain_b_db"] == pytest.approx(-6.0)
