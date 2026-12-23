"""Duration constraints, rhythmic alignment, fallback and exported lineage."""

import importlib
import json

import numpy as np
import pytest

from nakhashi import AudioData, BPMResult, beat_chunker, dataset_split, load_audio, save_audio


def _audio(duration=6, sample_rate=8000):
    return AudioData(np.random.default_rng(6).normal(0, 0.1, (round(duration * sample_rate), 1)), sample_rate)


def test_detected_beats_partition_and_preserve_complete_audio(tmp_path, monkeypatch):
    module = importlib.import_module("nakhashi.beat")
    monkeypatch.setattr(module, "detect_bpm", lambda *a, **k: BPMResult(120, 0.9, tuple(np.arange(0, 6.01, 0.5))))
    source_data = _audio()
    source = save_audio(tmp_path / "song.wav", source_data.samples, source_data.sample_rate)
    output = tmp_path / "beats"
    report = beat_chunker(source, output, min_duration=1.5, max_duration=2.5, target_duration=2)
    assert report.fallback_reason is None
    assert len(report.chunks) == 3
    assert all(item.start_aligned and item.end_aligned for item in report.chunks)
    assert all(item.confidence == 0.9 for item in report.chunks)
    rebuilt = np.concatenate([load_audio(item.chunk.path).samples for item in report.chunks])
    np.testing.assert_array_equal(rebuilt, load_audio(source).samples)
    assert json.loads((output / "manifest.json").read_text())["boundary_source"] == "estimated_beats"
    assert dataset_split(output, detect_near_duplicates=False).group_count == 1
    with pytest.raises(FileExistsError):
        beat_chunker(source, output, max_duration=2)


def test_silence_fallback_has_bounds_and_reports_reason():
    data = AudioData(np.zeros((7 * 8000, 1)), 8000)
    report = beat_chunker(data, min_duration=2, max_duration=3, dry_run=True)
    assert report.fallback_reason == "rhythm_unclear"
    assert report.boundary_source == "fixed_fallback"
    assert all(2 <= item.chunk.duration_sec <= 3 for item in report.chunks)
    assert sum(item.chunk.num_samples for item in report.chunks) == data.num_frames
    assert all(not item.start_aligned and not item.end_aligned for item in report.chunks)
    with pytest.raises(ValueError, match="rhythm_unclear"):
        beat_chunker(data, min_duration=2, max_duration=3, fallback="error", dry_run=True)


def test_real_rhythm_detector_drives_music_boundaries():
    sr = 8000
    samples = np.zeros((sr * 6, 1))
    time = np.arange(round(0.25 * sr)) / sr
    hit = 0.6 * np.sin(2 * np.pi * 120 * time) * np.exp(-time / 0.08)
    for onset in np.arange(0.1, 6, 0.5):
        start = round(onset * sr)
        length = min(len(hit), len(samples) - start)
        samples[start:start + length, 0] += hit[:length]
    result = beat_chunker(AudioData(samples, sr), min_duration=1.5, max_duration=2.5, dry_run=True)
    assert result.bpm == pytest.approx(120, abs=3)
    assert result.fallback_reason is None
    assert all(item.end_aligned for item in result.chunks[:-1])
    assert all(1.5 <= item.chunk.duration_sec <= 2.5 for item in result.chunks)


def test_sparse_downbeats_use_explicit_fallback():
    report = beat_chunker(_audio(), min_duration=2, max_duration=3, alignment="bar", downbeats=[0, 5], dry_run=True)
    assert report.fallback_reason == "no_duration_bounded_bar_partition"
    with pytest.raises(ValueError, match="requires downbeats"):
        beat_chunker(_audio(), alignment="bar", dry_run=True)


def test_supplied_downbeats_have_unknown_confidence_and_keep_edges():
    report = beat_chunker(_audio(), min_duration=1.5, max_duration=2.5, alignment="bar", downbeats=[0.1, 2, 4], dry_run=True)
    assert report.boundary_source == "provided_downbeats"
    assert report.rhythm_confidence is None
    assert report.chunks[0].start_aligned is False
    assert report.chunks[-1].end_aligned is False
    assert all(item.confidence is None for item in report.chunks)
    assert [(item.chunk.start_sec, item.chunk.end_sec) for item in report.chunks] == [(0, 2), (2, 4), (4, 6)]


@pytest.mark.parametrize("downbeats", [[2, 1], [float("inf")], [7], []])
def test_invalid_downbeats(downbeats):
    with pytest.raises(ValueError):
        beat_chunker(_audio(), alignment="bar", downbeats=downbeats, dry_run=True)


def test_impossible_duration_bounds_and_empty_audio():
    with pytest.raises(ValueError, match="cannot be completely"):
        beat_chunker(_audio(7), min_duration=4, max_duration=6, dry_run=True)
    with pytest.raises(ValueError):
        beat_chunker(_audio(0), dry_run=True)
    with pytest.raises(ValueError, match="WAV or FLAC"):
        beat_chunker(_audio(), output_format="mp3", dry_run=True)
