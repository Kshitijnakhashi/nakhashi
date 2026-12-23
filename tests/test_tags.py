"""Tests for nakhashi.DataTags (bracketed paralinguistic tags + SSML tag counter)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from nakhashi import DataTags, DataTagsResult
from nakhashi.cli import main as cli_main


def test_datatags_counts_bracketed_and_ssml_tags_across_formats(tmp_path: Path, capsys):
    tx_dir = tmp_path / "transcripts"
    sub_dir = tx_dir / "nested"
    sub_dir.mkdir(parents=True)

    # 1. Plain .txt with bracketed tags (mixed case) + numeric citation [1] that should be ignored
    (tx_dir / "clip1.txt").write_text(
        "[laugh] Hello there [clear-throat] see [1] for details [Laugh] [yawn].",
        encoding="utf-8",
    )

    # 2. SSML / XML file with opening, closing, and self-closing SSML tags
    (sub_dir / "clip2.ssml").write_text(
        '<speak>Hello <break time="500ms"/> '
        '<prosody rate="slow">world</prosody> '
        '<emphasis level="strong">important</emphasis> '
        '<break time="200ms"/> [sigh]</speak>',
        encoding="utf-8",
    )

    # 3. Multi-row CSV manifest with both bracketed and vendor SSML tags
    csv_path = tx_dir / "dataset.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "transcript"])
        w.writeheader()
        w.writerow({"file": "a.wav", "transcript": "[laugh] okay <break time='300ms'/> fine"})
        w.writerow({"file": "b.wav", "transcript": "Plain clean sentence with no tags"})
        w.writerow({"file": "c.wav", "transcript": '<mstts:express-as style="cheerful">Hi [yawn]</mstts:express-as>'})

    # 4. JSON file with records list
    (tx_dir / "more.json").write_text(
        json.dumps([
            {"file": "d.wav", "text": "[clear-throat] <say-as interpret-as='digits'>123</say-as>"},
        ]),
        encoding="utf-8",
    )

    res = DataTags(tx_dir)
    out = capsys.readouterr().out

    assert isinstance(res, DataTagsResult)
    assert res.files_scanned == 4
    assert res.files_with_tags == 4
    assert res.transcripts_scanned == 6
    assert res.transcripts_with_tags == 5

    # Bracketed counts: [laugh]=3, [clear-throat]=2, [yawn]=2, [sigh]=1 -> 8 total, 4 types
    assert res.bracket_tag_counts == {
        "[laugh]": 3,
        "[clear-throat]": 2,
        "[yawn]": 2,
        "[sigh]": 1,
    }
    assert res.total_bracket_tags == 8
    assert res.total_bracket_tag_types == 4

    # SSML counts (closing tags NOT double-counted):
    # <break>=3, <speak>=1, <prosody>=1, <emphasis>=1, <mstts:express-as>=1, <say-as>=1 -> 8 total, 6 types
    assert res.ssml_tag_counts == {
        "<break>": 3,
        "<emphasis>": 1,
        "<mstts:express-as>": 1,
        "<prosody>": 1,
        "<say-as>": 1,
        "<speak>": 1,
    }
    assert res.total_ssml_tags == 8
    assert res.total_ssml_tag_types == 6

    assert res.total_tags == 16
    assert res.total_tag_types == 10
    assert "Total Tags:  16" in out
    assert "Tag Types:   10" in out
    assert "[clear-throat]" in out
    assert "<break>" in out


def test_datatags_case_sensitive_and_non_recursive_and_cli(tmp_path: Path, capsys):
    tx_dir = tmp_path / "tx"
    nested = tx_dir / "sub"
    nested.mkdir(parents=True)
    (tx_dir / "a.txt").write_text("[Laugh] and [laugh] <BREAK/>", encoding="utf-8")
    (nested / "b.txt").write_text("[yawn]", encoding="utf-8")

    res_cs = DataTags(tx_dir, recursive=False, case_sensitive=True, show=False)
    assert res_cs.files_scanned == 1
    assert res_cs.bracket_tag_counts == {"[Laugh]": 1, "[laugh]": 1}
    assert res_cs.ssml_tag_counts == {"<BREAK>": 1}

    # CLI JSON mode
    rc = cli_main(["DataTags", str(tx_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_tags"] == 4
    assert payload["total_tag_types"] == 3
    assert payload["tag_counts"]["[laugh]"] == 2
    assert payload["tag_counts"]["[yawn]"] == 1
    assert payload["tag_counts"]["<break>"] == 1
