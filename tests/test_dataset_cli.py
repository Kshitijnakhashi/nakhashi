"""End-to-end commands, manifests, errors and caption batch routing."""

import json

import numpy as np
import pytest

from nakhashi import save_audio
from nakhashi.cli import main


def test_split_and_beat_commands(tmp_path, capsys):
    source = save_audio(tmp_path / "song.wav", np.zeros((6 * 8000, 1)), 8000)
    assert main(["dataset-split", str(tmp_path), "--no-near-duplicates", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["group_count"] == 1
    assert main(["beat_chunker", str(source), "--max", "2s", "--dry-run", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["fallback_reason"] == "rhythm_unclear"
    assert len(report["chunks"]) == 3
    assert main(["dataset_split", str(tmp_path), "--train", "2"]) == 1
    assert "ratios" in capsys.readouterr().err


def test_caption_single_and_batch_without_model_download(tmp_path, capsys, monkeypatch):
    source = save_audio(tmp_path / "song.wav", np.full((8000, 1), 0.1), 8000)
    report_file = tmp_path / "audit.json"
    assert main(["caption-audit", str(source), "singing vocals", "--json", "-o", str(report_file)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "uncertain"
    assert json.loads(report_file.read_text()) == report
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text(json.dumps({"path": source.name, "caption": "singing vocals"}))
    assert main(["caption_audit", str(metadata), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    assert main(["caption-audit", str(source), "singing vocals", "-o", str(report_file)]) == 1
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["caption-audit", "dataset-split", "beat-chunker"])
def test_command_help(command, capsys):
    with pytest.raises(SystemExit) as raised:
        main([command, "--help"])
    assert raised.value.code == 0
    assert "usage:" in capsys.readouterr().out
