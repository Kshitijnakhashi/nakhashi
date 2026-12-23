"""Resumption, invalidation, crash boundaries, output ownership, and CLI streams."""

import importlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from nakhashi import batch_process, read_batch_state, save_audio
from nakhashi.checkpoint import atomic_json, job_lock
from nakhashi.cli import main

batch_module = importlib.import_module("nakhashi.batch")


def _source(path, seed=1):
    return save_audio(path, np.random.default_rng(seed).normal(0, 0.1, (8000, 1)), 8000)


def _run(inputs, root, **kwargs):
    kwargs.setdefault("audit", False)
    kwargs.setdefault("chunk_options", {"mode": "fixed", "min_duration": 0.1, "max_duration": 0.5})
    return batch_process(inputs, root, **kwargs)


def test_resume_after_partial_failure_and_retry(tmp_path, monkeypatch):
    a = _source(tmp_path / "a.wav")
    b = _source(tmp_path / "b.wav", 2)
    root = tmp_path / "job"
    original = batch_module._process_file
    calls = []

    def fail_one(source, *args):
        calls.append(source.name)
        if source == b:
            raise ValueError("deliberate per-file failure")
        return original(source, *args)

    monkeypatch.setattr(batch_module, "_process_file", fail_one)
    first = _run([a, b], root)
    assert first.exit_code == 2
    assert first.counts["completed"] == first.counts["failed"] == 1
    failed = next(entry for entry in read_batch_state(root)["files"].values() if entry["status"] == "failed")
    assert failed["error"]["type"] == "ValueError"
    assert "deliberate" in failed["error"]["traceback"]
    assert _run([a, b], root).skipped == 2
    assert calls == ["a.wav", "b.wav"]
    monkeypatch.setattr(batch_module, "_process_file", original)
    retried = _run([a, b], root, retry_failed=True)
    assert retried.exit_code == 0
    assert retried.processed == 1 and retried.skipped == 1
    assert "retry_failed" in retried.actions[1]["reasons"]


def test_input_changes_settings_changes_and_mtime_policy(tmp_path):
    source = _source(tmp_path / "audio.wav")
    root = tmp_path / "job"
    _run(source, root)
    state = read_batch_state(root)
    entry = next(iter(state["files"].values()))
    old_output = root / next(item["path"] for item in entry["outputs"] if item["kind"] == "audio")
    old_bytes = old_output.read_bytes()
    os.utime(source, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns + 10000000))
    assert _run(source, root).skipped == 1
    _source(source, 9)
    changed = _run(source, root)
    assert "input_changed" in changed.actions[0]["reasons"]
    configured = _run(source, root, chunk_options={"mode": "fixed", "min_duration": 0.2, "max_duration": 0.5})
    assert "configuration_changed" in configured.actions[0]["reasons"]
    assert old_output.read_bytes() == old_bytes
    assert next(iter(read_batch_state(root)["files"].values()))["attempts"] == 3


@pytest.mark.parametrize("damage", ["missing", "invalid"])
def test_missing_or_invalid_outputs_reprocess_into_new_generation(tmp_path, damage):
    source = _source(tmp_path / "audio.wav")
    root = tmp_path / "job"
    _run(source, root)
    entry = next(iter(read_batch_state(root)["files"].values()))
    target = root / next(item["path"] for item in entry["outputs"] if item["kind"] == "audio")
    if damage == "missing":
        target.unlink()
    else:
        target.write_bytes(b"invalid audio")
    result = _run(source, root)
    assert result.processed == 1 and result.exit_code == 0
    assert any("output_" in reason for reason in result.actions[0]["reasons"])
    assert "run-000002" in next(iter(read_batch_state(root)["files"].values()))["generation"]
    if damage == "invalid":
        assert target.read_bytes() == b"invalid audio"


def test_clean_interruption_preserves_all_pending_files_and_completed_work(tmp_path, monkeypatch):
    sources = [_source(tmp_path / f"{name}.wav", index) for index, name in enumerate("abc")]
    root = tmp_path / "job"
    original = batch_module._process_file

    def interrupt_second(source, *args):
        if source == sources[1]:
            raise KeyboardInterrupt
        return original(source, *args)

    monkeypatch.setattr(batch_module, "_process_file", interrupt_second)
    result = _run(sources, root)
    assert result.exit_code == 130 and result.interrupted
    assert result.counts == {"pending": 2, "running": 0, "completed": 1, "failed": 0}
    state = read_batch_state(root)
    assert len(state["files"]) == 3
    first = state["files"][batch_module._source_id(sources[0])]
    monkeypatch.setattr(batch_module, "_process_file", original)
    resumed = _run(sources, root)
    assert resumed.processed == 2 and resumed.skipped == 1
    assert read_batch_state(root)["files"][first["source_id"]]["attempts"] == 1


def test_previously_running_file_is_retried(tmp_path):
    source = _source(tmp_path / "audio.wav")
    root = tmp_path / "job"
    _run(source, root)
    state = read_batch_state(root)
    entry = next(iter(state["files"].values()))
    entry["status"] = "running"
    atomic_json(root / "batch_state.json", state)
    resumed = _run(source, root)
    assert resumed.processed == 1
    assert "interrupted" in resumed.actions[0]["reasons"]


def test_identical_basenames_and_foreign_outputs_are_protected(tmp_path):
    a = _source(tmp_path / "one/same.wav")
    b = _source(tmp_path / "two/same.wav", 2)
    root = tmp_path / "job"
    foreign = root / "artifacts" / batch_module._source_id(a) / "run-000001"
    foreign.mkdir(parents=True)
    (foreign / "user.txt").write_text("keep me")
    first = _run([a, b], root)
    assert first.counts["failed"] == 1 and first.counts["completed"] == 1
    assert (foreign / "user.txt").read_text() == "keep me"
    assert _run([a, b], root, retry_failed=True).exit_code == 0
    entries = list(read_batch_state(root)["files"].values())
    assert entries[0]["generation"] != entries[1]["generation"]


def test_atomic_checkpoint_failure_keeps_old_valid_json(tmp_path, monkeypatch):
    from nakhashi import checkpoint

    target = tmp_path / "state.json"
    atomic_json(target, {"status": "completed"})
    original = target.read_bytes()

    def fail_publish(*args):
        raise OSError("publication failed")

    monkeypatch.setattr(checkpoint.os, "replace", fail_publish)
    with pytest.raises(OSError):
        atomic_json(target, {"status": "running"})
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


def test_output_publication_failure_never_counts_as_completed(tmp_path, monkeypatch):
    source = _source(tmp_path / "audio.wav")
    root = tmp_path / "job"
    original = batch_module.os.rename
    monkeypatch.setattr(batch_module.os, "rename", lambda *args: (_ for _ in ()).throw(OSError("publish failed")))
    result = _run(source, root)
    assert result.counts["completed"] == 0 and result.counts["failed"] == 1
    entry = next(iter(read_batch_state(root)["files"].values()))
    assert not (root / entry["generation"]).exists()
    monkeypatch.setattr(batch_module.os, "rename", original)
    assert _run(source, root, retry_failed=True).exit_code == 0


def test_dry_run_writes_nothing_and_excludes_generated_outputs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    source = _source(data / "audio.wav")
    root = data / "generated"
    result = _run(data, root, dry_run=True, report=True)
    assert not root.exists()
    assert result.actions[0]["action"] == "process"
    assert result.report_path.suffix == ".html"
    _run(data, root)
    state_bytes = (root / "batch_state.json").read_bytes()
    before = sorted(str(path) for path in root.rglob("*"))
    result = _run(data, root, dry_run=True)
    assert len(result.actions) == 1 and result.actions[0]["action"] == "skip"
    assert (root / "batch_state.json").read_bytes() == state_bytes
    assert sorted(str(path) for path in root.rglob("*")) == before
    with pytest.raises(ValueError, match="generated"):
        _run([next(root.rglob("clip*.wav"))], root)


def test_changed_timestamp_resource_invalidates_configuration(tmp_path):
    source = _source(tmp_path / "audio.wav")
    cuts = tmp_path / "cuts.json"
    cuts.write_text('[[0,0.4]]')
    options = {"timestamps": cuts, "min_duration": 0.1}
    root = tmp_path / "job"
    _run(source, root, chunk_options=options)
    cuts.write_text('[[0,0.5]]')
    assert "configuration_changed" in _run(source, root, chunk_options=options).actions[0]["reasons"]


def test_batch_report_rebuild_and_machine_readable_cli(tmp_path, capsys):
    source = _source(tmp_path / "audio.wav")
    root = tmp_path / "job"
    assert main(["batch", str(source), "-o", str(root), "--no-audit", "--min", "0.1s", "--max", "0.5s", "--report", "--json"]) == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert "[process]" in captured.err
    assert Path(summary["report_path"]).is_file()
    again = _run(source, root, report=True, chunk_options={"min_duration": "0.1s", "max_duration": "0.5s"})
    assert again.report_path.is_file() and again.report_path != Path(summary["report_path"])


def test_os_lock_excludes_second_writer(tmp_path):
    with job_lock(tmp_path / "job"):
        with pytest.raises(RuntimeError, match="already running"):
            with job_lock(tmp_path / "job"):
                pytest.fail("Second writer acquired the job lock")


def test_native_audit_and_enhancement_are_reused(tmp_path):
    source = _source(tmp_path / "voice.wav")
    root = tmp_path / "job"
    result = batch_process(source, root, enhance=True, chunk=False, audit_options={"health_check": False})
    assert result.exit_code == 0
    entry = next(iter(read_batch_state(root)["files"].values()))
    media = Path(entry["result"]["enhanced_path"])
    assert media.is_file()
    assert entry["result"]["clips"][0]["metrics"]["path"] == str(media)
    assert entry["configuration"]["enhancement_options"]["strength"] == 0.6
    assert batch_process(source, root, enhance=True, chunk=False, audit_options={"health_check": False}).skipped == 1


def test_partial_expected_audio_never_completes(tmp_path, monkeypatch):
    source = _source(tmp_path / "voice.wav")
    original = batch_module._process_file

    def delete_export(source, stage, final, *args):
        result = original(source, stage, final, *args)
        next((stage / "chunks").glob("*.wav")).unlink()
        return result

    monkeypatch.setattr(batch_module, "_process_file", delete_export)
    result = _run(source, tmp_path / "job")
    assert result.counts["failed"] == 1 and result.counts["completed"] == 0


def test_other_job_outputs_are_excluded_from_discovery(tmp_path):
    source = _source(tmp_path / "data/audio.wav")
    _run(source, tmp_path / "data/old_job")
    result = _run(tmp_path / "data", tmp_path / "data/new_job")
    assert len(result.actions) == 1


def test_actual_bad_audio_is_isolated_and_fixed_input_auto_retries(tmp_path):
    source = _source(tmp_path / "good.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    root = tmp_path / "job"
    assert _run([source, bad], root).exit_code == 2
    _source(bad, 5)
    result = _run([source, bad], root)
    assert result.exit_code == 0 and result.processed == 1 and result.skipped == 1


def test_input_changed_during_processing_is_not_published(tmp_path, monkeypatch):
    source = _source(tmp_path / "voice.wav")
    original = batch_module._process_file

    def mutate_input(source, *args):
        result = original(source, *args)
        _source(source, 999)
        return result

    monkeypatch.setattr(batch_module, "_process_file", mutate_input)
    result = _run(source, tmp_path / "job")
    assert result.exit_code == 2
    entry = next(iter(read_batch_state(tmp_path / "job")["files"].values()))
    assert "Input changed during processing" in entry["error"]["message"]
    assert not (tmp_path / "job" / entry["generation"]).exists()


def test_library_version_change_reprocesses_and_is_recorded(tmp_path, monkeypatch):
    import nakhashi
    source = _source(tmp_path / "voice.wav")
    root = tmp_path / "job"
    _run(source, root)
    monkeypatch.setattr(nakhashi, "__version__", "0.1.1-test")
    result = _run(source, root)
    assert "configuration_changed" in result.actions[0]["reasons"]
    assert next(iter(read_batch_state(root)["files"].values()))["library_version"] == "0.1.1-test"


def test_json_stdout_survives_legacy_windows_encoding(tmp_path, monkeypatch):
    source = _source(tmp_path / "संगीत.wav")
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    assert main(["batch", str(source), "-o", str(tmp_path / "job"), "--dry-run", "--json"]) == 0
    stream.flush()
    assert json.loads(buffer.getvalue())["actions"][0]["source"] == str(source)
