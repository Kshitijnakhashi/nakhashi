"""Tests for nakhashi.matcher (audio-to-transcript lossless pairing)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from nakhashi import MatchResult, matcher
from nakhashi.cli import main as cli_main


def _touch_audio(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    return path


def test_matcher_pairs_wav_and_flac_with_txt_json_csv_recursively(tmp_path: Path, capsys):
    audio_dir = tmp_path / "audio"
    tx_dir = tmp_path / "transcripts"

    _touch_audio(audio_dir / "clip_a.wav")
    _touch_audio(audio_dir / "sub" / "clip_b.flac")
    _touch_audio(audio_dir / "clip_unpaired.wav")
    # Ignored metadata / OS junk in audio_dir should NOT trigger format error
    (audio_dir / "uuid_mapping.json").write_text("{}", encoding="utf-8")
    (audio_dir / ".DS_Store").write_bytes(b"\x00")

    (tx_dir / "clip_a.txt").parent.mkdir(parents=True, exist_ok=True)
    (tx_dir / "clip_a.txt").write_text("Hello world", encoding="utf-8")
    (tx_dir / "nested").mkdir(parents=True, exist_ok=True)
    (tx_dir / "nested" / "clip_b.json").write_text(json.dumps({"text": "Second clip"}), encoding="utf-8")
    (tx_dir / "orphan_tx.txt").write_text("No audio for this", encoding="utf-8")

    res = matcher(audio_dir, tx_dir)
    out = capsys.readouterr().out

    assert isinstance(res, MatchResult)
    assert res.total_audio == 3
    assert res.total_transcripts == 3
    assert res.matched_count == 2
    assert {m.key for m in res.matched} == {"clip_a", "clip_b"}
    assert [p.name for p in res.unpaired_audio] == ["clip_unpaired.wav"]
    assert [u.key for u in res.unpaired_transcripts] == ["orphan_tx"]
    assert res.empty_transcripts == ()
    assert not res.all_matched
    assert "Unpaired audio (1):" in out
    assert "clip_unpaired.wav" in out
    assert "Unpaired transcripts (1):" in out
    assert "orphan_tx" in out


def test_matcher_rejects_non_lossless_formats_by_default(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    tx_dir = tmp_path / "tx"
    _touch_audio(audio_dir / "ok.wav")
    (audio_dir / "bad.mp3").write_bytes(b"ID3")
    tx_dir.mkdir()
    (tx_dir / "ok.txt").write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="formats not useful"):
        matcher(audio_dir, tx_dir, show=False)

    # Non-strict mode reports invalid files and continues matching valid lossless files
    res = matcher(audio_dir, tx_dir, strict_formats=False, show=False)
    assert res.total_audio == 1
    assert res.matched_count == 1
    assert [p.name for p in res.invalid_audio_files] == ["bad.mp3"]
    assert any("formats not useful" in w for w in res.warnings)
    assert not res.all_matched


def test_matcher_flags_zero_byte_and_whitespace_transcripts(tmp_path: Path, capsys):
    audio_dir = tmp_path / "audio"
    tx_dir = tmp_path / "tx"
    _touch_audio(audio_dir / "a.wav")
    _touch_audio(audio_dir / "b.flac")
    _touch_audio(audio_dir / "c.wav")
    _touch_audio(audio_dir / "d.wav")
    tx_dir.mkdir()

    (tx_dir / "a.txt").write_text("Valid transcript", encoding="utf-8")
    (tx_dir / "b.txt").write_bytes(b"")  # 0-byte
    (tx_dir / "c.txt").write_text("   \n\t  ", encoding="utf-8")  # whitespace-only
    (tx_dir / "d.json").write_text(json.dumps({"text": "   "}), encoding="utf-8")  # whitespace JSON text

    res = matcher(audio_dir, tx_dir)
    out = capsys.readouterr().out

    assert res.matched_count == 4
    assert len(res.empty_transcripts) == 3
    reasons = {e.key: e.reason for e in res.empty_transcripts}
    assert reasons["b"] == "zero_byte_file"
    assert reasons["c"] == "whitespace_only"
    assert reasons["d"] == "whitespace_only"
    assert not res.all_matched
    assert "Empty / whitespace-only transcripts (3):" in out


def test_matcher_supports_csv_json_jsonl_manifests_and_file_uris(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    _touch_audio(audio_dir / "u1.wav")
    _touch_audio(audio_dir / "u2.flac")
    _touch_audio(audio_dir / "u3.wav")

    # 1. CSV manifest (with file:/// URI and empty transcript row)
    csv_path = tmp_path / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "transcript", "audio"])
        w.writeheader()
        w.writerow({"file": "u1.wav", "transcript": "First line", "audio": "file:///D:/data/u1.wav"})
        w.writerow({"file": "u2.flac", "transcript": "   ", "audio": "file:///D:/data/u2.flac"})
        w.writerow({"file": "missing_audio.wav", "transcript": "Orphan row", "audio": ""})

    res_csv = matcher(audio_dir, csv_path, show=False)
    assert res_csv.matched_count == 2
    assert [p.name for p in res_csv.unpaired_audio] == ["u3.wav"]
    assert [u.key for u in res_csv.unpaired_transcripts] == ["missing_audio"]
    assert [e.key for e in res_csv.empty_transcripts] == ["u2"]

    # 2. Flat mapping JSON
    json_map = tmp_path / "map.json"
    json_map.write_text(json.dumps({"u1.wav": "hi", "u2": "hello", "u3.wav": "hey"}), encoding="utf-8")
    res_map = matcher(audio_dir, json_map, show=False)
    assert res_map.all_matched
    assert res_map.matched_count == 3

    # 3. JSONL manifest
    jsonl_path = tmp_path / "data.jsonl"
    jsonl_path.write_text(
        "\n".join([
            json.dumps({"audio_filepath": "sub/u1.wav", "text": "one"}),
            json.dumps({"audio_filepath": "sub/u2.flac", "text": "two"}),
            json.dumps({"audio_filepath": "sub/u3.wav", "text": ""}),
        ]),
        encoding="utf-8",
    )
    res_jsonl = matcher(audio_dir, jsonl_path, show=False)
    assert res_jsonl.matched_count == 3
    assert [e.key for e in res_jsonl.empty_transcripts] == ["u3"]


def test_matcher_detects_duplicate_stems_and_resolves_with_relative_path(tmp_path: Path, capsys):
    audio_dir = tmp_path / "audio"
    tx_dir = tmp_path / "tx"
    _touch_audio(audio_dir / "spk1" / "clip_01.wav")
    _touch_audio(audio_dir / "spk2" / "clip_01.wav")

    (tx_dir / "spk1").mkdir(parents=True)
    (tx_dir / "spk2").mkdir(parents=True)
    (tx_dir / "spk1" / "clip_01.txt").write_text("Speaker one", encoding="utf-8")
    (tx_dir / "spk2" / "clip_01.txt").write_text("Speaker two", encoding="utf-8")

    # Default stem mode detects collisions and suggests relative path or shared UUID
    res = matcher(audio_dir, tx_dir)
    out = capsys.readouterr().out
    assert len(res.duplicate_audio_stems) == 1
    assert len(res.duplicate_transcript_stems) == 1
    assert not res.all_matched
    assert "Name_UUID" in out
    assert "--by-relative-path" in out

    # Relative path mode cleanly resolves mirrored subdirectories
    res_rel = matcher(audio_dir, tx_dir, match_by_relative_path=True, show=False)
    assert res_rel.all_matched
    assert res_rel.matched_count == 2
    assert {m.key for m in res_rel.matched} == {"spk1/clip_01", "spk2/clip_01"}


def test_matcher_relative_paths_and_non_recursive_and_ignore_case(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _touch_audio(Path("aud/ClipA.wav"))
    _touch_audio(Path("aud/sub/ClipB.flac"))
    Path("txt").mkdir()
    Path("txt/clipa.txt").write_text("Hello", encoding="utf-8")
    Path("txt/sub").mkdir()
    Path("txt/sub/clipb.txt").write_text("Nested", encoding="utf-8")

    res_top = matcher("aud", "txt", recursive=False, ignore_case=True, show=False)
    assert res_top.total_audio == 1
    assert res_top.total_transcripts == 1
    assert res_top.all_matched


def test_matcher_cli_json_and_format_error(tmp_path: Path, capsys):
    audio_dir = tmp_path / "audio"
    tx_dir = tmp_path / "tx"
    _touch_audio(audio_dir / "one.wav")
    tx_dir.mkdir()
    (tx_dir / "one.txt").write_text("sample text", encoding="utf-8")

    rc = cli_main(["matcher", str(audio_dir), str(tx_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_matched"] is True
    assert payload["matched_count"] == 1

    # Add lossy file -> CLI must fail with exit code 1 and mention 'formats not useful'
    (audio_dir / "lossy.ogg").write_bytes(b"OggS")
    rc_err = cli_main(["matcher", str(audio_dir), str(tx_dir)])
    err = capsys.readouterr().err
    assert rc_err == 1
    assert "formats not useful" in err
