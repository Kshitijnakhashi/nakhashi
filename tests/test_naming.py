"""Tests for nakhashi.Name_UUID."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nakhashi import Name_UUID, generate_uuid22

_ALNUM22 = re.compile(r"^[0-9A-Za-z]{22}$")


def test_generate_uuid22_format_and_uniqueness() -> None:
    uids = {generate_uuid22() for _ in range(500)}
    assert len(uids) == 500
    assert all(_ALNUM22.match(u) for u in uids)


def test_name_uuid_renames_directory_and_saves_mapping(tmp_path: Path) -> None:
    files = [tmp_path / "a.wav", tmp_path / "b.flac", tmp_path / "notes.txt"]
    for i, f in enumerate(files):
        f.write_bytes(f"payload-{i}".encode("utf-8"))

    results = Name_UUID(tmp_path)
    assert len(results) == 3

    seen_uids: set[str] = set()
    for r in results:
        assert r.renamed is True
        assert _ALNUM22.match(r.uuid)
        assert r.uuid not in seen_uids
        seen_uids.add(r.uuid)
        assert not r.original_path.exists()
        assert r.new_path.is_file()
        assert r.new_path.suffix == r.original_path.suffix
        assert r.new_path.stem == r.uuid

    mapping_file = tmp_path / "uuid_mapping.json"
    assert mapping_file.is_file()
    mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
    assert len(mapping) == 3


def test_name_uuid_single_file_and_prefix_suffix(tmp_path: Path) -> None:
    f = tmp_path / "clip.wav"
    f.write_bytes(b"abc")

    results = Name_UUID(f, prefix="DSS_", suffix="_spk1", save_mapping=False)
    assert len(results) == 1
    r = results[0]
    assert r.new_path.is_file()
    assert r.new_path.name == f"DSS_{r.uuid}_spk1.wav"
    assert not (tmp_path / "uuid_mapping.json").exists()


def test_name_uuid_audio_only_recursive_and_dry_run(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    wav1 = tmp_path / "one.wav"
    wav2 = sub / "two.flac"
    txt = tmp_path / "readme.txt"
    for p in (wav1, wav2, txt):
        p.write_bytes(b"data")

    planned = Name_UUID(tmp_path, audio_only=True, recursive=True, dry_run=True)
    assert len(planned) == 2
    assert all(not r.renamed for r in planned)
    assert wav1.is_file() and wav2.is_file() and txt.is_file()

    actual = Name_UUID(tmp_path, audio_only=True, recursive=True, dry_run=False)
    assert len(actual) == 2
    assert txt.is_file()  # untouched because audio_only=True


def test_name_uuid_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Name_UUID(tmp_path / "does_not_exist")
