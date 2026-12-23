"""Speech noise reduction and original/enhanced chunk export checks."""

from __future__ import annotations

import builtins
import importlib
import json

import numpy as np
import pytest

from nakhashi import AudioData, chunker, enhance_speech, load_audio, save_audio
from nakhashi.cli import main


@pytest.mark.parametrize("sample_rate,channels", [(8000, 1), (16000, 2), (48000, 1)])
def test_noise_reduction_preserves_timing_channels_and_input(sample_rate, channels):
    rng = np.random.default_rng(23)
    t = np.arange(sample_rate * 2) / sample_rate
    voice = 0.3 * np.sin(2 * np.pi * 200 * t)
    active = (t >= 0.5) & (t < 1.5)
    voice *= active
    noise = rng.normal(0, 0.03, (len(t), channels))
    samples = voice[:, None] + noise
    original = samples.copy()
    data = AudioData(samples=samples, sample_rate=sample_rate)
    profile = AudioData(samples=noise[:sample_rate // 2], sample_rate=sample_rate)

    cleaned = enhance_speech(data, noise_profile=profile)

    assert cleaned.samples.shape == original.shape
    assert cleaned.sample_rate == sample_rate
    assert np.isfinite(cleaned.samples).all()
    np.testing.assert_array_equal(data.samples, original)
    # A known noise-only region should become quieter; speech must remain.
    quiet = t < 0.4
    assert np.mean(cleaned.samples[quiet] ** 2) < np.mean(original[quiet] ** 2) * 0.75
    assert np.corrcoef(cleaned.samples[active, 0], voice[active])[0, 1] > 0.95
    # Check local alignment, rather than assuming equal frame counts imply no delay.
    reference = voice[sample_rate // 2:sample_rate * 3 // 2]
    start = sample_rate // 2
    scores = [
        np.dot(reference, cleaned.samples[start + lag:start + lag + len(reference), 0])
        for lag in range(-8, 9)
    ]
    assert int(np.argmax(scores)) - 8 == 0


def test_nonstationary_short_and_silent_audio():
    rng = np.random.default_rng(3)
    for frames in (1, 100, 16000):
        data = AudioData(samples=rng.normal(0, 0.1, (frames, 2)), sample_rate=16000)
        cleaned = enhance_speech(data)
        assert cleaned.samples.shape == data.samples.shape
        assert np.isfinite(cleaned.samples).all()
    silent = AudioData(samples=np.zeros((16000, 1)), sample_rate=16000)
    np.testing.assert_array_equal(enhance_speech(silent).samples, silent.samples)


def test_native_enhancement_and_zero_strength(monkeypatch):
    original_import = builtins.__import__

    def without_backend(name, *args, **kwargs):
        if name == "noisereduce":
            raise ImportError("backend unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_backend)
    data = AudioData(samples=np.full((100, 1), 0.2), sample_rate=16000)
    assert np.isfinite(enhance_speech(data).samples).all()
    copied = enhance_speech(data, strength=0)
    np.testing.assert_array_equal(copied.samples, data.samples)
    assert not np.shares_memory(copied.samples, data.samples)


def test_silent_stereo_channel_is_preserved():
    rng = np.random.default_rng(17)
    samples = np.column_stack([np.zeros(16000), rng.normal(0, 0.1, 16000)])
    cleaned = enhance_speech(AudioData(samples=samples, sample_rate=16000))
    assert cleaned.samples.shape == samples.shape
    assert np.isfinite(cleaned.samples).all()
    np.testing.assert_array_equal(cleaned.samples[:, 0], samples[:, 0])
    assert np.any(cleaned.samples[:, 1])


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_strength(strength):
    data = AudioData(samples=np.ones((10, 1)), sample_rate=16000)
    with pytest.raises(ValueError, match="strength"):
        enhance_speech(data, strength=strength)


def test_invalid_noise_profile_and_nonfinite_audio():
    data = AudioData(samples=np.ones((100, 1)), sample_rate=16000)
    mismatched = AudioData(samples=np.ones((100, 2)), sample_rate=16000)
    with pytest.raises(ValueError, match="noise_profile must match"):
        enhance_speech(data, noise_profile=mismatched)
    with pytest.raises(ValueError, match="finite"):
        enhance_speech(AudioData(samples=np.array([[np.nan]]), sample_rate=16000))


def test_lossless_output_and_overwrite_protection(tmp_path):
    rng = np.random.default_rng(9)
    data = AudioData(samples=rng.normal(0, 0.1, (16000, 1)), sample_rate=16000)
    source = save_audio(tmp_path / "source.wav", data.samples, data.sample_rate)
    source_bytes = source.read_bytes()
    output = tmp_path / "enhanced.flac"
    result = enhance_speech(source, output)
    assert load_audio(output).num_frames == result.num_frames == data.num_frames
    with pytest.raises(FileExistsError):
        enhance_speech(source, output)
    with pytest.raises(ValueError, match="different"):
        enhance_speech(source, source)
    with pytest.raises(ValueError, match="WAV or FLAC"):
        enhance_speech(source, tmp_path / "enhanced.mp3")
    assert source.read_bytes() == source_bytes


def test_chunk_boundaries_use_enhancement_and_export_selection(tmp_path, monkeypatch):
    # Original noise is above the chunker's silence threshold; the fake cleaner
    # exposes a known pause so we can check analysis/export routing exactly.
    chunk_module = importlib.import_module("nakhashi.chunker")
    sr = 1000
    original = np.full((4000, 1), 0.03)
    original[500:1500] = 0.3
    original[2500:3500] = 0.4
    cleaned = original.copy()
    cleaned[:500] = 0
    cleaned[1500:2500] = 0
    cleaned[3500:] = 0
    cleaned[500:1500] *= 0.5
    cleaned[2500:3500] *= 0.5
    data = AudioData(samples=original, sample_rate=sr)
    monkeypatch.setattr(
        chunk_module, "enhance_speech",
        lambda audio, **kwargs: AudioData(samples=cleaned, sample_rate=sr),
    )

    for export_enhanced in (False, True):
        destination = tmp_path / str(export_enhanced)
        results = chunker(
            data, destination, enhance=True, enhance_output=export_enhanced,
            mode="silence", min_duration=0.5, max_duration=1.5,
        )
        assert [(r.start_sec, r.end_sec) for r in results] == [(0.5, 1.5), (2.5, 3.5)]
        expected = cleaned if export_enhanced else original
        for result in results:
            np.testing.assert_allclose(
                load_audio(result.path).samples,
                expected[result.start_sample:result.end_sample], atol=2e-7,
            )
        manifest = json.loads((destination / "manifest.json").read_text())
        assert manifest["enhancement"]["export_enhanced"] is export_enhanced
    np.testing.assert_array_equal(data.samples, original)
    with pytest.raises(ValueError, match="requires enhance"):
        chunker(data, enhance_output=True, dry_run=True)


def test_cli_enhancement_and_chunker(tmp_path, capsys):
    rng = np.random.default_rng(4)
    source = save_audio(tmp_path / "source.wav", rng.normal(0, 0.1, (16000, 1)), 16000)
    destination = tmp_path / "cleaned.wav"
    assert main(["enhance-speech", str(source), "-o", str(destination)]) == 0
    assert "Enhanced" in capsys.readouterr().out
    assert load_audio(destination).num_frames == 16000
    assert main(["enhance-speech", str(source), "-o", str(destination)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main([
        "chunker", str(source), "--enhance", "--enhance-output",
        "--min", "0.1s", "--max", "1s", "--dry-run", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)
