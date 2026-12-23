"""Static report safety, absent values, media paths, and saved-state portability."""

import json
import re
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest

from nakhashi import batch_process, review_report, save_audio
from nakhashi.cli import main


def test_missing_metrics_missing_media_and_html_escaping(tmp_path):
    output = tmp_path / "report.html"
    evil = '<script>alert("caption")</script>'
    result = review_report([
        {"path": tmp_path / "missing.wav", "caption": evil, "metrics": {"clipping_pct": None, "snr_db": None}},
        {"path": tmp_path / "failed.wav", "status": "failed", "error": {"message": evil}},
    ], output)
    content = output.read_text(encoding="utf-8")
    assert evil not in content and "&lt;script&gt;" in content
    assert "Unavailable" in content
    assert "Missing media/output file" in content
    assert result.counts["failed"] == 1 and result.counts["quality_flags"] == 0
    assert 'data-kind="failure"' in content and 'data-kind="missing"' in content
    assert "autoplay" not in content
    assert 'preload="none"' not in content  # absent media is not offered as playable


def test_spaces_unicode_and_unsupported_browser_formats(tmp_path):
    media = tmp_path / "audio files" / "संगीत & clip #1.wav"
    save_audio(media, np.zeros((8000, 1)), 8000)
    aiff = tmp_path / "other.aiff"
    aiff.write_bytes(b"stored file; report must not decode it")
    output = tmp_path / "reports" / "index.html"
    result = review_report([{"path": media, "caption": "supplied"}, {"path": aiff}], output)
    content = output.read_text(encoding="utf-8")
    assert "../audio%20files/" in content and "%23" in content and "%26" in content
    assert "Browser playback is unavailable" in content
    assert 'controls preload="none"' in content
    assert result.counts["missing_media"] == 0
    assert "https://" not in content and "http://" not in content
    for href in re.findall(r'<a href="([^"]+)">', content):
        assert (output.parent / unquote(href)).resolve().is_file()


def test_thresholds_are_recorded_and_unknown_values_do_not_become_zero(tmp_path):
    source = save_audio(tmp_path / "audio.wav", np.zeros((8000, 1)), 8000)
    report = review_report([
        {"path": source, "metrics": {"snr_db": 12, "silence_pct": 20, "clipping_pct": None}},
        {"path": source, "metrics": {"snr_db": None}},
    ], tmp_path / "report.html", thresholds={"min_snr_db": 10})
    assert report.counts["quality_flags"] == 0
    assert report.thresholds["min_snr_db"] == 10
    content = report.path.read_text(encoding="utf-8")
    assert "12 dB" in content and "Estimated SNR" in content
    assert "min_snr_db" in content


def test_report_never_processes_audio_and_handles_manifest_missing_files(tmp_path, monkeypatch):
    from nakhashi import io
    monkeypatch.setattr(io, "load_audio", lambda *a, **k: pytest.fail("Audio was reprocessed"))
    monkeypatch.setattr(io, "probe_audio", lambda *a, **k: pytest.fail("Audio was probed"))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"source": "original.wav", "chunks": [
        {"path": "missing.wav", "start_sec": 2.5, "end_sec": 4, "caption": "stored caption"},
    ]}))
    report = review_report(manifest, tmp_path / "report.html")
    assert report.counts["missing_media"] == 1
    content = report.path.read_text(encoding="utf-8")
    assert "stored caption" in content and "2.5" in content and "original.wav" in content


def test_only_owned_report_can_be_replaced(tmp_path):
    report = tmp_path / "report.html"
    source = [{"path": tmp_path / "audio.wav"}]
    review_report(source, report)
    with pytest.raises(FileExistsError):
        review_report(source, report)
    review_report(source, report, replace=True, title="Rebuilt")
    assert "Rebuilt" in report.read_text()
    other = tmp_path / "user.html"
    other.write_text("user content")
    with pytest.raises(PermissionError):
        review_report(source, other, replace=True)
    assert other.read_text() == "user content"


def test_moving_job_keeps_generated_media_links_working(tmp_path):
    source = save_audio(tmp_path / "audio.wav", np.zeros((8000, 1)), 8000)
    root = tmp_path / "job"
    assert batch_process(source, root, audit=False, chunk_options={"mode": "fixed", "min_duration": 0.1, "max_duration": 0.5}).exit_code == 0
    moved = tmp_path / "moved job"
    root.rename(moved)
    report = review_report(moved, moved / "review.html")
    assert report.counts["missing_media"] == 0


def test_review_cli_json_and_exit_codes(tmp_path, capsys):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps([{"path": "absent.wav"}]))
    assert main(["review-report", str(metadata), "-o", str(tmp_path / "report.html"), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["missing_media"] == 1
    assert main(["review_report", str(metadata), "-o", str(tmp_path / "report.html"), "--replace"]) == 0


def test_cross_drive_paths_are_explained(tmp_path, monkeypatch):
    from nakhashi import review
    monkeypatch.setattr(review.os.path, "relpath", lambda *args: (_ for _ in ()).throw(ValueError("different drives")))
    result = review_report([{"path": tmp_path / "audio.wav"}], tmp_path / "report.html")
    assert "another drive" in result.path.read_text(encoding="utf-8")


def test_saved_cli_summary_can_rebuild_report(tmp_path):
    source = save_audio(tmp_path / "source.wav", np.zeros((8000, 1)), 8000)
    result = batch_process(source, tmp_path / "job", audit=False, chunk=False)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(result.to_dict()))
    report = review_report(summary, tmp_path / "review.html")
    assert report.counts["completed"] == 1
    assert report.counts["clips"] == 1


def test_missing_manifest_output_is_a_warning_not_an_audio_flag(tmp_path):
    source = save_audio(tmp_path / "source.wav", np.zeros((8000, 1)), 8000)
    result = batch_process(source, tmp_path / "job", audit=False, chunk=False)
    from nakhashi import read_batch_state
    entry = next(iter(read_batch_state(result.state_path)["files"].values()))
    target = next(output for output in entry["outputs"] if output["path"].endswith("result.json"))
    (result.state_path.parent / target["path"]).unlink()
    report = review_report(result.state_path, tmp_path / "review.html")
    assert "Missing output:" in report.path.read_text()
    assert report.counts["quality_flags"] == 0
