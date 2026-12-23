"""Dataset grouping, lineage, reproducibility and manifest round trips."""

import json
from pathlib import Path

import numpy as np
import pytest

from nakhashi import chunker, dataset_split, save_audio


def _dataset(tmp_path, count=10):
    records = []
    for index in range(count):
        samples = np.random.default_rng(index).normal(0, 0.1, (8000, 1))
        path = save_audio(tmp_path / f"clip_{index}.wav", samples, 8000)
        records.append({"path": str(path), "source_id": f"track_{index}", "caption": f"recording {index}"})
    return records


def test_reproducible_duration_split_and_preserved_metadata(tmp_path):
    records = _dataset(tmp_path)
    first = dataset_split(records, tmp_path / "splits", detect_near_duplicates=False)
    second = dataset_split(list(reversed(records)), detect_near_duplicates=False)
    assert first.to_dict() == second.to_dict()
    assert first.counts == {"train": 8, "validation": 1, "test": 1}
    assert first.actual_ratios == first.target_ratios
    assert dataset_split(records, seed=99, detect_near_duplicates=False).records != first.records
    saved = json.loads((tmp_path / "splits/train.json").read_text())
    assert all(row["caption"].startswith("recording") for row in saved)
    assert all(Path(row["path"]).is_file() for row in saved)
    with pytest.raises(FileExistsError):
        dataset_split(records, tmp_path / "splits", detect_near_duplicates=False)


def test_transitive_sources_exact_duplicates_and_provided_links(tmp_path):
    rows = _dataset(tmp_path, 6)
    rows[1]["source_id"] = rows[0]["source_id"]
    # Join track 0 to track 2 by exact content, then track 2 to track 3
    # through another source link, and track 3 to track 4 through an external link.
    Path(rows[2]["path"]).write_bytes(Path(rows[0]["path"]).read_bytes())
    rows[3]["source_id"] = rows[2]["source_id"]
    result = dataset_split(rows, detect_near_duplicates=False,
                           duplicate_pairs=[(rows[3]["path"], rows[4]["path"])])
    grouped = {row["group_id"] for row in result.records if Path(row["path"]).name != "clip_5.wav"}
    assert len(grouped) == 1
    assert result.group_count == 2
    assert {relation["reason"] for relation in result.relations} >= {"source_id", "exact_duplicate", "provided_duplicate"}
    by_path = {row["path"]: row["split"] for row in result.records}
    assert all(by_path[link["path_a"]] == by_path[link["path_b"]] for link in result.relations)


def test_chunk_manifest_lineage_survives_cwd_change(tmp_path, monkeypatch):
    source = save_audio(tmp_path / "original.wav", np.random.default_rng(4).normal(0, 0.1, (24000, 1)), 8000)
    chunker(source, tmp_path / "chunks", mode="fixed", min_duration=0.5, max_duration=1.0, overlap=0.2)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = dataset_split(tmp_path, detect_near_duplicates=False)
    assert len(result.records) > 2
    assert result.group_count == 1
    assert len({row["split"] for row in result.records}) == 1
    assert any("empty" in message for message in result.warnings)


def test_acoustic_duplicates_can_join_different_containers(tmp_path):
    rng = np.random.default_rng(1)
    samples = rng.normal(0, 0.1, (8000, 1))
    wav = save_audio(tmp_path / "a.wav", samples, 8000)
    flac = save_audio(tmp_path / "b.flac", samples, 8000)
    result = dataset_split([{"path": wav}, {"path": flac}])
    assert result.group_count == 1
    assert result.relations[0]["reason"] == "near_duplicate"


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".csv"])
def test_manifest_formats_and_relative_audio_dir(tmp_path, suffix):
    rows = _dataset(tmp_path, 1)
    name = Path(rows[0]["path"]).name
    manifest = tmp_path / f"metadata{suffix}"
    if suffix == ".json":
        manifest.write_text(json.dumps({"source_id": "original", "chunks": [{"path": name, "caption": "audio"}]}))
    elif suffix == ".jsonl":
        manifest.write_text(json.dumps({"path": name, "caption": "audio"}) + "\n")
    else:
        manifest.write_text(f"path,caption\n{name},audio\n")
    result = dataset_split(manifest, audio_dir=tmp_path, train=1, validation=0, test=0, detect_near_duplicates=False)
    assert result.records[0]["caption"] == "audio"
    assert result.records[0]["path"] == str(Path(rows[0]["path"]).resolve())


def test_invalid_ratios_missing_audio_and_unknown_duplicate(tmp_path):
    rows = _dataset(tmp_path, 1)
    with pytest.raises(ValueError, match="ratios"):
        dataset_split(rows, train=0.9)
    with pytest.raises(FileNotFoundError):
        dataset_split([{"path": tmp_path / "missing.wav"}])
    with pytest.raises(ValueError, match="outside"):
        dataset_split(rows, duplicate_pairs=[(rows[0]["path"], tmp_path / "missing.wav")])
    with pytest.raises(ValueError, match="no audio"):
        dataset_split([])
