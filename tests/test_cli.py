"""Tests for the nakhashi CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from nakhashi.cli import main


def _make_audio(path: Path, sr: int = 16000) -> Path:
    t1 = np.arange(round(3.0 * sr)) / sr
    speech = 0.5 * np.sin(2.0 * np.pi * 440.0 * t1)
    sil = np.zeros(round(0.8 * sr))
    audio = np.concatenate([speech, sil, speech, sil, speech])
    sf.write(str(path), audio, sr, format="WAV", subtype="PCM_16")
    return path


def test_cli_chunker_auto_and_json(tmp_path: Path, capsys) -> None:
    src = _make_audio(tmp_path / "sample.wav")
    out = tmp_path / "out_auto"

    code = main(["chunker", str(src), "-o", str(out), "--min", "2s", "--max", "6m", "--json"])
    assert code == 0

    payload = json.loads(capsys.readouterr().out)
    assert len(payload) >= 1
    for item in payload:
        assert 2.0 <= item["duration_sec"] <= 360.0
        assert Path(item["path"]).is_file()


def test_cli_chunker_timestamps_inline_and_padding(tmp_path: Path, capsys) -> None:
    src = _make_audio(tmp_path / "sample.wav", sr=48000)
    out = tmp_path / "out_ts"

    code = main([
        "chunker",
        str(src),
        "-o", str(out),
        "-t", "0:00.5-0:02.5|intro",
        "-t", "0:04-0:06|body",
        "--pad-before-us", "500",
        "--pad-after-us", "500",
        "--fade-us", "1000",
        "--json",
    ])
    assert code == 0

    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 2
    assert payload[0]["label"] == "intro"
    assert payload[0]["num_samples"] == 96_048  # 2.0s + 24 + 24 samples at 48 kHz
    assert payload[1]["label"] == "body"


def test_cli_chunker_timestamps_file(tmp_path: Path, capsys) -> None:
    src = _make_audio(tmp_path / "sample.wav")
    ts_file = tmp_path / "cuts.csv"
    ts_file.write_text("start,end,label\n0:00,0:02.5,clip1\n0:04,0:06.5,clip2\n", encoding="utf-8")

    code = main(["chunker", str(src), "--timestamps-file", str(ts_file), "--dry-run", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 2
    assert [p["label"] for p in payload] == ["clip1", "clip2"]
    assert all(p["path"] is None for p in payload)


def test_cli_error_on_missing_file(tmp_path: Path, capsys) -> None:
    code = main(["chunker", str(tmp_path / "missing.wav")])
    assert code == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_cli_name_uuid_and_audio_audit(tmp_path: Path, capsys) -> None:
    wav = tmp_path / "voice.wav"
    t = np.arange(12000, dtype=np.float64) / 24000
    sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(wav), sig, 24000, format="WAV", subtype="PCM_24")

    # AudioAudit CLI one-line output with HealthCheck
    code = main(["AudioAudit", str(wav)])
    assert code == 0
    line = capsys.readouterr().out.strip()
    assert "\n" not in line
    assert line.startswith("Mono_channel-24khz-24bit | clip=")
    assert "| silence=" in line and "| snr=" in line and "| eff_sr=" in line and "| status=" in line

    # AudioAudit CLI --fast header-only output
    code = main(["AudioAudit", str(wav), "--fast"])
    assert code == 0
    assert capsys.readouterr().out.strip() == "Mono_channel-24khz-24bit"

    # AudioAudit CLI JSON output
    code = main(["AudioAudit", str(wav), "--json"])
    assert code == 0
    audit_json = json.loads(capsys.readouterr().out)
    assert audit_json["format_tag"] == "Mono_channel-24khz-24bit"
    assert audit_json["bit_depth"] == 24
    assert audit_json["clipping_pct"] == 0.0

    # Name_UUID CLI
    code = main(["Name_UUID", str(tmp_path), "--audio-only", "--json"])
    assert code == 0
    rename_json = json.loads(capsys.readouterr().out)
    assert len(rename_json) == 1
    assert len(rename_json[0]["uuid"]) == 22
    assert rename_json[0]["uuid"].isalnum()
    assert Path(rename_json[0]["new_path"]).is_file()


def test_cli_musicdetector(tmp_path: Path, capsys) -> None:
    sr = 24000
    t = np.arange(sr, dtype=np.float64) / sr
    bright = 0.5 * np.sin(2.0 * np.pi * 3200.0 * t)
    wav = tmp_path / "track.wav"
    sf.write(str(wav), bright, sr, format="WAV", subtype="PCM_24")

    code = main(["musicdetector", str(wav)])
    assert code == 0
    assert capsys.readouterr().out.strip() == "music detected"

    code = main(["musicdetector", str(wav), "--json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["music_detected"] is True
    assert data["mean_centroid_hz"] > 2500.0
    assert data["mean_zcr"] > 0.2
    assert "bpm" in data and "detection_reason" in data


def test_cli_manmay_vad(tmp_path: Path, capsys) -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    voice = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    sil = np.zeros(sr // 2, dtype=np.float64)
    wav = tmp_path / "speech.wav"
    sf.write(str(wav), np.concatenate([sil, voice, sil, voice, sil]), sr, format="WAV", subtype="PCM_16")

    code = main(["manmay", str(wav), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["num_voice_segments"] == 2
    assert len(payload["voice_segments"]) == 2
    assert payload["speech_ratio"] > 0.4


def test_cli_datastats(tmp_path: Path, capsys) -> None:
    sr = 16000
    t = np.arange(2 * sr, dtype=np.float64) / sr
    sf.write(str(tmp_path / "a.wav"), 0.4 * np.sin(2.0 * np.pi * 300.0 * t), sr)
    sf.write(str(tmp_path / "b.wav"), 0.4 * np.sin(2.0 * np.pi * 700.0 * t), sr)

    code = main(["DataStats", str(tmp_path), "--json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid_audio_files"] == 2
    assert report["total_duration_sec"] == 4.0
    assert report["mismatches"] == []


def test_cli_help_all_commands(capsys) -> None:
    import pytest

    for argv in [
        ["--help"],
        ["chunker", "--help"],
        ["enhance-speech", "--help"],
        ["Name_UUID", "--help"],
        ["AudioAudit", "--help"],
        ["musicdetector", "--help"],
        ["manmay", "--help"],
        ["DataStats", "--help"],
    ]:
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 0
        assert "usage:" in capsys.readouterr().out.lower()





