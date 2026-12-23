"""Channel/sample preservation, strict subtypes and all-output file safety."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from nakhashi import AudioData, load_audio, save_audio, split_channels
from nakhashi.cli import main

channel_module = importlib.import_module("nakhashi.channels")


def _stereo(frames=1600):
    rng = np.random.default_rng(82)
    return AudioData(rng.uniform(-0.8, 0.8, (frames, 2)), 16000)


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"])
def test_compatible_wav_subtypes_keep_decoded_values_and_order(tmp_path, subtype):
    data = _stereo()
    source = save_audio(tmp_path / "recording.wav", data.samples, data.sample_rate, subtype=subtype)
    original = load_audio(source)
    before = source.read_bytes()
    outputs = split_channels(source, tmp_path / "channels")
    assert [result.label for result in outputs] == ["Mono-left", "Mono-right"]
    assert [result.path.name for result in outputs] == ["recording_left.wav", "recording_right.wav"]
    for index, result in enumerate(outputs):
        decoded = load_audio(result.path)
        assert decoded.channels == 1
        assert decoded.sample_rate == data.sample_rate
        assert decoded.num_frames == data.num_frames
        assert result.subtype == subtype
        assert result.source == source.resolve() and result.channel_index == index
        assert result.sample_values_preserved and result.max_abs_error == 0
        np.testing.assert_array_equal(decoded.samples[:, 0], original.samples[:, index])
    assert source.read_bytes() == before


def test_arbitrary_audio_data_floats_do_not_silently_quantize(tmp_path):
    data = _stereo()
    outputs = split_channels(data, tmp_path / "channels")
    assert all(result.subtype == "DOUBLE" and result.sample_values_preserved for result in outputs)
    for index, result in enumerate(outputs):
        np.testing.assert_array_equal(load_audio(result.path).samples[:, 0], data.samples[:, index])


@pytest.mark.parametrize("kind", ["identical", "silent_right", "all_silent"])
def test_identical_and_silent_channels_still_produce_both_outputs(tmp_path, kind):
    data = _stereo()
    if kind == "identical":
        data.samples[:, 1] = data.samples[:, 0]
    elif kind == "silent_right":
        data.samples[:, 1] = 0
    else:
        data.samples[:] = 0
    outputs = split_channels(data, tmp_path / "channels")
    assert len(outputs) == 2
    for index, result in enumerate(outputs):
        np.testing.assert_array_equal(load_audio(result.path).samples[:, 0], data.samples[:, index])


@pytest.mark.parametrize("count", [1, 3, 6])
def test_mono_and_multichannel_outputs_are_explicit(tmp_path, count):
    data = AudioData(np.random.default_rng(1).uniform(-0.9, 0.9, (400, count)), 8000)
    outputs = split_channels(data, tmp_path / "channels")
    assert len(outputs) == count
    assert outputs[0].label == ("Mono" if count == 1 else "Mono-channel-1")
    assert outputs[0].path.name == ("audio_mono.wav" if count == 1 else "audio_channel_01.wav")
    for index, result in enumerate(outputs):
        np.testing.assert_array_equal(load_audio(result.path).samples[:, 0], data.samples[:, index])


def test_flac_preserves_compatible_pcm_and_reports_incompatible_quantization(tmp_path):
    data = _stereo()
    source = save_audio(tmp_path / "pcm.wav", data.samples, 16000, subtype="PCM_16")
    outputs = split_channels(source, tmp_path / "exact", output_format="flac")
    assert all(result.subtype == "PCM_16" and result.sample_values_preserved for result in outputs)
    quantized = split_channels(data, tmp_path / "quantized", output_format="flac")
    assert all(not result.sample_values_preserved and result.max_abs_error > 0 and result.warnings for result in quantized)
    assert all(load_audio(result.path).num_frames == data.num_frames for result in quantized)


def test_invalid_subtype_is_rejected_before_any_directory_or_file_write(tmp_path):
    destination = tmp_path / "channels"
    with pytest.raises(ValueError, match="subtype"):
        split_channels(_stereo(), destination, subtype="NOT_A_SUBTYPE")
    assert not destination.exists()
    with pytest.raises(ValueError, match="subtype"):
        split_channels(_stereo(), destination, output_format="flac", subtype="FLOAT")
    assert not destination.exists()


def test_all_destinations_are_preflighted_and_source_is_protected(tmp_path, monkeypatch):
    source = save_audio(tmp_path / "recording.wav", _stereo().samples, 16000)
    root = tmp_path / "channels"
    root.mkdir()
    occupied = root / "recording_right.wav"
    occupied.write_bytes(b"unrelated existing file")
    monkeypatch.setattr(channel_module, "save_audio", lambda *a, **k: pytest.fail("Preflight should precede writes"))
    with pytest.raises(FileExistsError):
        split_channels(source, root)
    assert not (root / "recording_left.wav").exists()
    assert occupied.read_bytes() == b"unrelated existing file"


def test_source_destination_collision_is_rejected(tmp_path):
    source = save_audio(tmp_path / "recording_left.wav", _stereo().samples, 16000)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="source"):
        split_channels(source, tmp_path, prefix="recording")
    assert source.read_bytes() == before


def test_partial_write_failure_cleans_only_own_temporaries(tmp_path, monkeypatch):
    root = tmp_path / "channels"
    root.mkdir()
    unrelated = root / "notes.txt"
    unrelated.write_text("keep me")
    original = channel_module.save_audio
    calls = []

    def fail_second(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            Path(path).write_bytes(b"partial output")
            raise OSError("simulated write failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(channel_module, "save_audio", fail_second)
    with pytest.raises(OSError, match="simulated"):
        split_channels(_stereo(), root)
    assert list(root.iterdir()) == [unrelated]


def test_publication_race_never_overwrites_foreign_file(tmp_path, monkeypatch):
    root = tmp_path / "channels"
    original = channel_module._publish_channel
    calls = []

    def race_second(temporary, destination):
        calls.append(destination)
        if len(calls) == 2:
            destination.write_bytes(b"new unrelated file")
        return original(temporary, destination)

    monkeypatch.setattr(channel_module, "_publish_channel", race_second)
    with pytest.raises(FileExistsError):
        split_channels(_stereo(), root)
    assert not (root / "audio_left.wav").exists()
    assert (root / "audio_right.wav").read_bytes() == b"new unrelated file"
    assert not list(root.glob(".nakhashi*"))


def test_failure_after_publication_rolls_back_new_artifacts(tmp_path, monkeypatch):
    root = tmp_path / "channels"
    original = channel_module._publish_channel
    calls = []

    def publish_then_fail(temporary, destination):
        original(temporary, destination)
        calls.append(destination)
        if len(calls) == 2:
            raise OSError("failure after rename")

    monkeypatch.setattr(channel_module, "_publish_channel", publish_then_fail)
    with pytest.raises(OSError, match="after rename"):
        split_channels(_stereo(), root)
    assert not root.exists()


def test_rollback_preserves_an_externally_changed_output(tmp_path, monkeypatch):
    root = tmp_path / "channels"
    original = channel_module._publish_channel
    calls = []

    def change_first_then_fail(temporary, destination):
        if calls:
            calls[0].write_bytes(b"externally changed content must be retained")
            raise OSError("second publication failed")
        original(temporary, destination)
        calls.append(destination)

    monkeypatch.setattr(channel_module, "_publish_channel", change_first_then_fail)
    with pytest.raises(OSError):
        split_channels(_stereo(), root)
    assert calls[0].read_bytes() == b"externally changed content must be retained"
    assert not list(root.glob(".nakhashi*"))


def test_space_unicode_paths_and_json_cli(tmp_path, capsys):
    source = save_audio(tmp_path / "संगीत recording.wav", _stereo().samples, 16000, subtype="DOUBLE")
    assert main(["split-channels", str(source), "-o", str(tmp_path / "mono outputs"), "--json"]) == 0
    results = json.loads(capsys.readouterr().out, parse_constant=lambda item: pytest.fail(f"Invalid JSON value: {item}"))
    assert len(results) == 2 and all(Path(result["path"]).is_file() for result in results)
    assert results[0]["source"] == str(source.resolve())


@pytest.mark.parametrize("samples", [np.empty((0, 2)), np.array([[np.nan, 0]]), np.array([[np.inf, 0]]), np.ones((2, 0)), np.ones((2, 2), dtype=int)])
def test_invalid_or_empty_audio_creates_no_outputs(tmp_path, samples):
    with pytest.raises(ValueError):
        split_channels(AudioData(samples, 16000), tmp_path / "channels")
    assert not (tmp_path / "channels").exists()
