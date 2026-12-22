"""Tests for nakhashi.DataStats (stats, integrity, dedup, hallucination guard, STS turns)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nakhashi import DataStats, DataStatsResult


def _tone(duration: float, sr: int = 16000, freqs: tuple[float, ...] = (300.0, 900.0), amp: float = 0.4) -> np.ndarray:
    t = np.arange(round(duration * sr), dtype=np.float64) / sr
    # Modulate amplitude across time so distinct clips have unique temporal-spectral envelopes
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (0.7 * len(freqs)) * t)
    sig = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) / len(freqs)
    return sig * env * amp


def test_datastats_folder_stats_mismatches_and_dedup(tmp_path: Path, capsys) -> None:
    # 1. Exact duplicate pair (clip1 + clip1_copy)
    sig1 = _tone(3.0, sr=16000, freqs=(250.0, 700.0, 1400.0), amp=0.5)
    f1 = tmp_path / "clip1.wav"
    f1_exact = tmp_path / "clip1_copy.wav"
    sf.write(str(f1), sig1, 16000, format="WAV", subtype="PCM_16")
    f1_exact.write_bytes(f1.read_bytes())

    # 2. Near-duplicate of clip1 (0.6x quieter + tiny noise, saved at same length)
    rng = np.random.default_rng(42)
    sig1_near = sig1 * 0.6 + rng.normal(0.0, 0.002, size=sig1.shape)
    f1_near = tmp_path / "clip1_near.wav"
    sf.write(str(f1_near), sig1_near, 16000, format="WAV", subtype="PCM_16")

    # 3. Distinct clip with different SR, channels, and format -> triggers mismatch warnings
    sig2 = _tone(5.0, sr=24000, freqs=(1200.0, 3100.0), amp=0.4)
    f2 = tmp_path / "clip2_stereo.flac"
    sf.write(str(f2), np.column_stack([sig2, sig2 * 0.8]), 24000, format="FLAC", subtype="PCM_24")

    res = DataStats(tmp_path)
    assert isinstance(res, DataStatsResult)
    assert res.valid_audio_files == 4
    assert res.total_duration_sec == pytest.approx(14.0, abs=0.05)
    assert res.total_hours == pytest.approx(14.0 / 3600.0, abs=1e-4)
    assert res.duration_buckets["2-10s"] == 4

    # Mixed SR, channels, formats
    assert any("mixed_sample_rates" in m for m in res.mismatches)
    assert any("mixed_channels" in m for m in res.mismatches)
    assert any("mixed_formats" in m for m in res.mismatches)

    # Exact duplicate group & near-duplicate pair detected
    assert len(res.exact_duplicates) == 1
    assert {p.name for p in res.exact_duplicates[0]} == {"clip1.wav", "clip1_copy.wav"}
    assert len(res.near_duplicates) >= 1
    near_names = {(p.path_a.name, p.path_b.name) for p in res.near_duplicates}
    assert any("clip1_near.wav" in pair for pair in near_names)

    out = capsys.readouterr().out
    assert "nakhashi DataStats" in out
    assert "Dedup:" in out


def test_datastats_manifest_integrity_and_hallucination_guard(tmp_path: Path) -> None:
    sr = 16000
    # Good clip: 3s, ~35 chars (~11.7 cps)
    f_good = tmp_path / "good.wav"
    sf.write(str(f_good), _tone(3.0, sr), sr)

    # Repetition loop hallucination
    f_loop = tmp_path / "loop.wav"
    sf.write(str(f_loop), _tone(4.0, sr, freqs=(400.0, 1200.0)), sr)

    # Silence-heavy transcript hallucination (2s silence with real text)
    f_sil = tmp_path / "silent_halluc.wav"
    sf.write(str(f_sil), np.zeros(2 * sr), sr)

    # Empty transcript
    f_empty = tmp_path / "empty_txt.wav"
    sf.write(str(f_empty), _tone(2.5, sr, freqs=(600.0,)), sr)

    # Orphan audio not listed in CSV
    f_orphan = tmp_path / "orphan.wav"
    sf.write(str(f_orphan), _tone(2.0, sr, freqs=(800.0,)), sr)

    manifest = tmp_path / "metadata.csv"
    manifest.write_text(
        "path,transcript\n"
        "good.wav,Hello everyone welcome to the audio test.\n"
        "loop.wav,thank you thank you thank you thank you thank you\n"
        "silent_halluc.wav,This audio is completely silent but transcribed.\n"
        "empty_txt.wav,\n"
        "missing_file.wav,This file does not exist on disk.\n",
        encoding="utf-8",
    )

    res = DataStats(tmp_path, check_duplicates=False, show=False)
    assert res.manifest_path == manifest
    assert res.manifest_rows == 5
    assert res.missing_files == ("missing_file.wav",)
    assert [p.name for p in res.orphan_files] == ["orphan.wav"]
    assert res.empty_transcripts == ("empty_txt.wav",)

    flagged = {h.path.name: h.reasons for h in res.hallucinations}
    assert "good.wav" not in flagged
    assert "loop.wav" in flagged and "repetition_loop" in flagged["loop.wav"]
    assert "silent_halluc.wav" in flagged and any(r.startswith("silence_heavy") for r in flagged["silent_halluc.wav"])


def test_datastats_sts_turn_analyzer(tmp_path: Path) -> None:
    sr = 16000
    f = tmp_path / "conv.wav"
    sf.write(str(f), _tone(10.0, sr), sr)

    turns_file = tmp_path / "turns.json"
    turns_file.write_text(
        json.dumps([
            {"speaker": "SPK_A", "start": 0.0, "end": 4.0, "text": "So we are deploying the service today."},
            # Backchannel: short (0.6s) contained inside SPK_A's turn
            {"speaker": "SPK_B", "start": 1.5, "end": 2.1, "text": "mm-hmm"},
            # Competitive interruption: starts at 3.5s before SPK_A ends at 4.0s and continues to 6.5s
            {"speaker": "SPK_B", "start": 3.5, "end": 6.5, "text": "Wait, hold on, check the migration first!"},
            # Normal clean turn after 0.5s pause
            {"speaker": "SPK_A", "start": 7.0, "end": 9.5, "text": "Good catch, let us verify it now."},
        ]),
        encoding="utf-8",
    )

    res = DataStats(tmp_path, turns=turns_file, check_duplicates=False, show=False)
    assert res.turn_analysis is not None
    ta = res.turn_analysis
    assert ta.num_turns == 4
    assert ta.speakers == ("SPK_A", "SPK_B")
    assert ta.backchannel_count == 1
    assert ta.interruption_count == 1
    assert len(ta.overlap_events) == 2
    assert ta.total_overlap_sec == pytest.approx(1.1, abs=1e-4)  # 0.6s + 0.5s
    assert len(ta.context_windows) >= 1
    assert ta.context_windows[0].has_overlap is True
