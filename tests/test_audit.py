"""Tests for nakhashi.AudioAudit (format + HealthCheck in one line)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nakhashi import AudioAudit, AuditResult


def _broadband_tone(sr: int, duration: float = 1.0, max_freq: float | None = None, amp: float = 0.4) -> np.ndarray:
    """Create a clean multi-harmonic signal spanning up to max_freq (default near Nyquist)."""
    t = np.arange(round(duration * sr), dtype=np.float64) / sr
    nyq = sr / 2.0
    top = max_freq if max_freq is not None else nyq * 0.96
    freqs = np.linspace(300.0, top, 12)
    sig = np.sum([np.sin(2.0 * np.pi * f * t) for f in freqs], axis=0)
    sig = (sig / np.max(np.abs(sig))) * amp
    return sig


def test_audio_audit_healthy_mono_24khz_24bit_one_line(tmp_path: Path, capsys) -> None:
    sr = 24000
    sig = _broadband_tone(sr, duration=1.0)
    f = tmp_path / "voice.wav"
    sf.write(str(f), sig, sr, format="WAV", subtype="PCM_24")

    res = AudioAudit(f)
    assert isinstance(res, AuditResult)
    assert res.format_tag == "Mono_channel-24khz-24bit"
    assert res.channels == 1
    assert res.sample_rate == 24000
    assert res.bit_depth == 24
    assert res.clipping_pct == pytest.approx(0.0)
    assert res.silence_pct == pytest.approx(0.0)
    assert res.snr_db is not None and res.snr_db > 20.0
    assert res.effective_sample_rate == 24000
    assert res.is_upsampled is False
    assert res.is_dual_mono is False
    assert res.status == "OK"

    out_lines = capsys.readouterr().out.strip().splitlines()
    assert len(out_lines) == 1
    assert out_lines[0].startswith("Mono_channel-24khz-24bit | clip=0.00% | silence=0.0% |")
    assert "eff_sr=24khz | status=OK" in out_lines[0]


def test_audio_audit_detects_clipping(tmp_path: Path, capsys) -> None:
    sr = 48000
    sig = _broadband_tone(sr, duration=1.0, amp=2.2)
    sig = np.clip(sig, -1.0, 1.0)
    f = tmp_path / "clipped.wav"
    sf.write(str(f), sig, sr, format="WAV", subtype="PCM_16")

    res = AudioAudit(f)
    assert isinstance(res, AuditResult)
    assert res.clipping_pct is not None and res.clipping_pct > 5.0
    assert res.clip_type == "hard"
    assert "clipping" in res.warnings
    assert res.status.startswith("WARN(")

    line = capsys.readouterr().out.strip()
    assert "\n" not in line
    assert "(hard)" in line and "clipping" in line


def test_audio_audit_detects_flat_top_clipping_below_zero_dbfs(tmp_path: Path, capsys) -> None:
    sr = 48000
    # Clipped at +/-1.0 first, then attenuated to 0.6 (-4.4 dBFS) -> hard_clip_pct=0, flat-top > 5%!
    t = np.arange(sr, dtype=np.float64) / sr
    sig = np.clip(2.0 * np.sin(2.0 * np.pi * 400.0 * t), -1.0, 1.0) * 0.6
    f_flat = tmp_path / "preclipped_lowered.wav"
    sf.write(str(f_flat), sig, sr, format="WAV", subtype="PCM_24")

    # Also drop a clean file in the same folder to test only_clipped=True filtering
    f_clean = tmp_path / "clean.wav"
    sf.write(str(f_clean), _broadband_tone(sr, 0.5), sr, format="WAV", subtype="PCM_24")

    res = AudioAudit(f_flat)
    assert isinstance(res, AuditResult)
    assert res.hard_clip_pct == pytest.approx(0.0)
    assert res.flat_top_clip_pct is not None and res.flat_top_clip_pct > 5.0
    assert res.clip_type == "flat-top"
    assert "flat_top_clipping" in res.warnings

    line = capsys.readouterr().out.strip()
    assert "\n" not in line
    assert "(flat-top)" in line and "flat_top_clipping" in line

    only_bad = AudioAudit(tmp_path, only_clipped=True, show=False)
    assert isinstance(only_bad, list)
    assert [r.path.name for r in only_bad] == ["preclipped_lowered.wav"]


def test_audio_audit_detects_upsampling(tmp_path: Path, capsys) -> None:
    sr = 48000
    # Fake 48 kHz file whose true spectral bandwidth cuts off at 4 kHz (~8 kHz effective SR)
    sig = _broadband_tone(sr, duration=1.0, max_freq=4000.0, amp=0.4)
    f = tmp_path / "upsampled.wav"
    sf.write(str(f), sig, sr, format="WAV", subtype="PCM_24")

    res = AudioAudit(f)
    assert isinstance(res, AuditResult)
    assert res.is_upsampled is True
    assert res.effective_sample_rate is not None and res.effective_sample_rate < 12000
    assert "upsampled" in res.warnings
    assert res.status == "WARN(upsampled)"

    line = capsys.readouterr().out.strip()
    assert "\n" not in line
    assert "(upsampled)" in line and "status=WARN(upsampled)" in line


def test_audio_audit_detects_dual_mono_stereo_and_silence(tmp_path: Path) -> None:
    sr = 44100
    mono = _broadband_tone(sr, duration=0.5)
    dual_mono = np.column_stack([mono, mono])
    f_dm = tmp_path / "dual_mono.wav"
    sf.write(str(f_dm), dual_mono, sr, format="WAV", subtype="PCM_16")

    res_dm = AudioAudit(f_dm, show=False)
    assert isinstance(res_dm, AuditResult)
    assert res_dm.is_dual_mono is True
    assert res_dm.channel_type == "Stereo(dual-mono)"
    assert res_dm.format_tag == "Stereo_channel(dual-mono)-44.1khz-16bit"
    assert "dual_mono" in res_dm.warnings

    # Pure silence file
    f_sil = tmp_path / "silent.wav"
    sf.write(str(f_sil), np.zeros(16000), 16000, format="WAV", subtype="PCM_16")
    res_sil = AudioAudit(f_sil, show=False)
    assert isinstance(res_sil, AuditResult)
    assert res_sil.silence_pct == pytest.approx(100.0)
    assert "silent" in res_sil.warnings


def test_audio_audit_header_only_fast_and_lossy_ogg(tmp_path: Path, capsys) -> None:
    sr = 48000
    left = _broadband_tone(sr, duration=0.5)
    right = np.roll(left, 500)  # true stereo (L != R)
    ogg_file = tmp_path / "clip.ogg"
    sf.write(str(ogg_file), np.column_stack([left, right]), sr, format="OGG", subtype="VORBIS")

    res_fast = AudioAudit(ogg_file, health_check=False)
    assert isinstance(res_fast, AuditResult)
    assert res_fast.summary == "Stereo_channel-48khz-lossy"
    assert capsys.readouterr().out.strip() == "Stereo_channel-48khz-lossy"

    res_full = AudioAudit(ogg_file, health_check=True, show=False)
    assert isinstance(res_full, AuditResult)
    assert res_full.bit_depth is None
    assert res_full.is_dual_mono is False
    assert "Stereo_channel-48khz-lossy |" in res_full.summary


def test_audio_audit_directory_one_line_per_file(tmp_path: Path, capsys) -> None:
    sf.write(str(tmp_path / "a.wav"), _broadband_tone(16000, 0.5), 16000, format="WAV", subtype="PCM_16")
    left = _broadband_tone(24000, 0.5)
    sf.write(str(tmp_path / "b.wav"), np.column_stack([left, np.roll(left, 200)]), 24000, format="WAV", subtype="PCM_24")
    (tmp_path / "ignore.txt").write_text("not audio", encoding="utf-8")

    results = AudioAudit(tmp_path)
    assert isinstance(results, list)
    assert len(results) == 2
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("a.wav: Mono_channel-16khz-16bit |")
    assert lines[1].startswith("b.wav: Stereo_channel-24khz-24bit |")


def test_audio_audit_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        AudioAudit(tmp_path / "nope.wav")
