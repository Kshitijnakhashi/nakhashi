"""Real pYIN execution plus musical boundaries, validity and frame semantics."""

import builtins
import importlib
import json

import numpy as np
import pytest

from nakhashi import AudioData, frequency_to_note, save_audio, speech_pitch, split_channels
from nakhashi.cli import main

pitch_module = importlib.import_module("nakhashi.pitch")


def _tone(frequency=220, duration=0.6, sr=16000):
    time = np.arange(round(duration * sr)) / sr
    return AudioData((0.5 * np.sin(2 * np.pi * frequency * time))[:, None], sr)


@pytest.fixture
def pyin_available():
    pytest.importorskip("librosa")


@pytest.mark.parametrize("frequency,octave", [(110, 2), (220, 3), (440, 4)])
def test_real_pyin_constant_frequencies(frequency, octave, pyin_available):
    data = _tone(frequency)
    original = data.samples.copy()
    result = speech_pitch(data)
    summary = result.channels[0].summary
    assert summary.status == "ok"
    assert summary.median_f0_hz == pytest.approx(frequency, rel=0.02)
    assert summary.note == "A" and summary.octave == octave
    assert summary.accepted_frame_pct > 80
    assert summary.range_low_hz <= summary.median_f0_hz <= summary.range_high_hz
    assert result.backend == "librosa.pyin" and result.backend_version
    assert result.sample_rate == data.sample_rate
    np.testing.assert_array_equal(data.samples, original)
    json.dumps(result.to_dict(), allow_nan=False)


def test_changing_frequency_has_correct_unpadded_timeline(pyin_available):
    sr = 16000
    time = np.arange(sr) / sr
    signal = 0.5 * np.sin(2 * np.pi * (160 * time + 0.5 * 80 * time ** 2))
    result = speech_pitch(AudioData(signal, sr))
    frames = result.channels[0].frames
    accepted = [frame for frame in frames if frame.accepted]
    assert len(accepted) > 50
    assert frames[0].timestamp_sec == 0.04
    assert frames[0].start_sec == 0 and frames[0].end_sec == 0.08
    assert all(frame.start_sec >= 0 and frame.end_sec <= 1 for frame in frames)
    assert all(b.timestamp_sec - a.timestamp_sec == pytest.approx(0.01) for a, b in zip(frames, frames[1:]))
    assert np.median([frame.f0_hz for frame in accepted[-10:]]) > np.median([frame.f0_hz for frame in accepted[:10]]) * 1.25
    errors = [abs(frame.f0_hz - (160 + 80 * frame.timestamp_sec)) for frame in accepted]
    assert np.median(errors) < 5


def test_voice_and_silence_keep_unvoiced_evidence(pyin_available):
    tone = _tone(220, 0.4).samples
    silence = np.zeros_like(tone)
    result = speech_pitch(AudioData(np.concatenate([silence, tone, silence]), 16000))
    frames = result.channels[0].frames
    interior_silence = [frame for frame in frames if frame.end_sec < 0.3 or frame.start_sec > 0.9]
    assert interior_silence and all(not frame.accepted and frame.f0_hz is None for frame in interior_silence)
    assert any(frame.accepted and frame.f0_hz == pytest.approx(220, rel=0.02) for frame in frames)
    assert 0 < result.channels[0].summary.voiced_frame_pct < 100
    assert all(frame.voicing_probability is not None for frame in frames)


def test_silence_only_has_no_fabricated_pitch(pyin_available):
    result = speech_pitch(AudioData(np.zeros((8000, 1)), 16000))
    channel = result.channels[0]
    assert channel.summary.status == "no_reliable_pitch"
    assert channel.summary.median_f0_hz is None and channel.summary.note is None
    assert channel.summary.voiced_frame_pct == 0
    assert all(frame.f0_hz is None and frame.note is None and not frame.accepted for frame in channel.frames)
    assert all(frame.voicing_probability == 0 for frame in channel.frames)
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("frames", [0, 1, 200])
def test_empty_and_short_recordings_do_not_load_backend(frames, monkeypatch):
    monkeypatch.setattr(pitch_module, "_load_pyin", lambda: pytest.fail("No full frames exist"))
    result = speech_pitch(AudioData(np.zeros((frames, 2)), 16000))
    assert len(result.channels) == 2
    for channel in result.channels:
        assert channel.frames == ()
        assert channel.summary.status == "no_reliable_pitch"
        assert channel.summary.voiced_frame_pct is None
        assert channel.summary.accepted_frame_pct is None
    json.dumps(result.to_dict(), allow_nan=False)


def test_too_few_accepted_frames_do_not_get_a_summary(pyin_available):
    result = speech_pitch(_tone(220, 0.08))
    summary = result.channels[0].summary
    assert summary.frame_count == 1 and summary.accepted_frame_count == 1
    assert summary.status == "no_reliable_pitch"
    assert summary.median_f0_hz is None and summary.range_low_hz is None


def test_independent_stereo_and_channel_selection(pyin_available):
    left, right = _tone(110), _tone(440)
    stereo = AudioData(np.column_stack([left.samples[:, 0], right.samples[:, 0]]), 16000)
    result = speech_pitch(stereo)
    assert [channel.channel_index for channel in result.channels] == [0, 1]
    assert result.channels[0].summary.median_f0_hz == pytest.approx(110, rel=0.02)
    assert result.channels[1].summary.median_f0_hz == pytest.approx(440, rel=0.02)
    selected = speech_pitch(stereo, channel="right")
    assert len(selected.channels) == 1 and selected.channels[0].channel_index == 1
    assert selected.channels[0].summary.median_f0_hz == pytest.approx(440, rel=0.02)
    stereo.samples[:, 1] = -stereo.samples[:, 0]
    assert all(channel.summary.status == "ok" for channel in speech_pitch(stereo).channels)


def test_narrow_frequency_band_backend_regression(pyin_available):
    result = speech_pitch(_tone(220), fmin=215, fmax=225)
    assert result.channels[0].summary.median_f0_hz == pytest.approx(220, abs=2)
    assert result.configuration["max_transition_rate_octaves_per_sec"] > 0


def test_nondefault_sample_rate_and_explicit_frame_lengths(pyin_available):
    data = _tone(220, duration=0.25, sr=48000)
    result = speech_pitch(data, frame_length=3840, hop_length=480)
    assert result.sample_rate == 48000
    assert result.channels[0].summary.median_f0_hz == pytest.approx(220, rel=0.02)
    assert result.channels[0].frames[0].timestamp_sec == 0.04


def test_rejection_preserves_voicing_and_json_has_only_null_pitch(monkeypatch):
    def backend(*args, **kwargs):
        return np.array([220, 220, np.nan, np.inf, 600, 220]), np.array([True, True, False, True, True, True]), np.array([0.9, 0.2, 0.7, 0.8, 0.9, np.nan])

    monkeypatch.setattr(pitch_module, "_load_pyin", lambda: (backend, "fixture"))
    result = speech_pitch(AudioData(np.full((2080, 1), 0.1), 16000), include_cents=False)
    frames = result.channels[0].frames
    assert len(frames) == 6 and frames[0].accepted
    assert all(frame.f0_hz is None and frame.note is None and frame.octave is None for frame in frames[1:])
    assert frames[1].voiced and frames[1].voicing_probability == 0.2
    assert not frames[2].voiced and frames[2].voicing_probability == 0.7
    assert frames[-1].voiced and frames[-1].voicing_probability is None
    assert result.channels[0].summary.voiced_frame_pct == pytest.approx(100 * 5 / 6)
    assert result.channels[0].summary.accepted_frame_pct == pytest.approx(100 / 6)
    assert result.channels[0].summary.median_f0_hz is None
    payload = json.dumps(result.to_dict(), allow_nan=False)
    assert "NaN" not in payload and "Infinity" not in payload
    assert "not probability that F0 is correct" in payload


@pytest.mark.parametrize("hz,note,octave", [(110, "A", 2), (220, "A", 3), (440, "A", 4), (261.6255653006, "C", 4), (16.3515978313, "C", 0)])
def test_scientific_note_reference(hz, note, octave):
    result = frequency_to_note(hz)
    assert result.note == note and result.octave == octave
    assert abs(result.cents) < 1e-5


@pytest.mark.parametrize("lower_midi,lower_note,lower_octave,higher_note,higher_octave", [
    (11, "B", -1, "C", 0), (59, "B", 3, "C", 4), (60, "C", 4, "C#", 4), (71, "B", 4, "C", 5),
])
def test_half_semitone_and_octave_boundaries_round_up(lower_midi, lower_note, lower_octave, higher_note, higher_octave):
    midpoint = 440 * 2 ** ((lower_midi + 0.5 - 69) / 12)
    below = frequency_to_note(midpoint * 2 ** (-0.001 / 1200))
    at = frequency_to_note(midpoint)
    above = frequency_to_note(midpoint * 2 ** (0.001 / 1200))
    assert (at.note, at.octave) == (higher_note, higher_octave)
    assert (above.note, above.octave) == (at.note, at.octave)
    assert (below.note, below.octave) == (lower_note, lower_octave)
    assert at.cents == pytest.approx(-50, abs=1e-8)


def test_alternate_tuning():
    result = frequency_to_note(442, tuning_hz=442)
    assert result.label == "A4" and result.cents == pytest.approx(0)


@pytest.mark.parametrize("frequency", [0, -1, float("nan"), float("inf"), True, "220"])
def test_invalid_musical_frequencies_are_rejected(frequency):
    with pytest.raises(ValueError, match="frequency_hz"):
        frequency_to_note(frequency)


@pytest.mark.parametrize("options", [
    {"fmin": 0}, {"fmin": 500, "fmax": 100}, {"fmax": 9000}, {"frame_ms": 10},
    {"frame_length": 0}, {"frame_length": 200}, {"hop_length": 2000}, {"hop_ms": float("nan")},
    {"min_voicing_probability": 2}, {"silence_db": float("inf")}, {"min_accepted_frames": 0},
    {"range_percentiles": (90, 10)}, {"tuning_hz": 0}, {"channel": 2}, {"channel": True},
    {"range_percentiles": None}, {"min_voicing_probability": None}, {"silence_db": "quiet"},
])
def test_invalid_parameters_fail_before_backend(options, monkeypatch):
    monkeypatch.setattr(pitch_module, "_load_pyin", lambda: pytest.fail("Validation should happen before loading backend"))
    with pytest.raises(ValueError):
        speech_pitch(_tone(), **options)


@pytest.mark.parametrize("samples", [np.array([[np.nan]]), np.array([[np.inf]]), np.ones((4, 0)), np.ones((4, 2), dtype=complex), np.ones((4, 2), dtype=int)])
def test_invalid_samples_are_deliberately_rejected(samples):
    with pytest.raises(ValueError):
        speech_pitch(AudioData(samples, 16000))


def test_path_inputs_short_empty_and_unsupported_values(tmp_path):
    empty = save_audio(tmp_path / "empty.wav", np.empty((0, 1)), 16000)
    short = save_audio(tmp_path / "short.wav", np.zeros((100, 1)), 16000)
    assert speech_pitch(empty).channels[0].summary.reason == "empty_audio"
    assert speech_pitch(short).channels[0].summary.reason == "recording_shorter_than_frame"
    with pytest.raises(TypeError, match="path or AudioData"):
        speech_pitch(np.zeros(100))
    with pytest.raises(ValueError, match="sample_rate"):
        speech_pitch(AudioData(np.zeros((100, 1)), 0))


def test_missing_dependency_and_contextual_backend_errors(monkeypatch):
    original_import = builtins.__import__

    def no_librosa(name, *args, **kwargs):
        if name == "librosa":
            raise ModuleNotFoundError("not installed")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", no_librosa)
        with pytest.raises(ImportError, match=r"nakhashi\[pitch\]"):
            speech_pitch(_tone())

    def fail_backend(*args, **kwargs):
        raise ValueError("deliberate backend failure")

    monkeypatch.setattr(pitch_module, "_load_pyin", lambda: (fail_backend, "fixture"))
    with pytest.raises(RuntimeError, match="channel 0.*frame_length.*deliberate backend failure"):
        speech_pitch(_tone())


def test_split_results_feed_naturally_into_pitch(tmp_path, pyin_available):
    left, right = _tone(220), _tone(440)
    stereo = AudioData(np.column_stack([left.samples[:, 0], right.samples[:, 0]]), 16000)
    split = split_channels(stereo, tmp_path / "channels")
    assert speech_pitch(split[0]).channels[0].summary.median_f0_hz == pytest.approx(220, rel=0.02)
    assert speech_pitch(split[1].path).channels[0].summary.median_f0_hz == pytest.approx(440, rel=0.02)


def test_pitch_cli_json_summary_and_missing_dependency(tmp_path, capsys, monkeypatch, pyin_available):
    data = _tone()
    source = save_audio(tmp_path / "आवाज़ sample.wav", data.samples, data.sample_rate)
    assert main(["speech-pitch", str(source), "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out, parse_constant=lambda value: pytest.fail(value))
    assert payload["channels"][0]["summary"]["note_label"] == "A3"
    assert main(["speech_pitch", str(source)]) == 0
    assert "median" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["speech-pitch", "split-channels"])
def test_cli_help_does_not_load_backend(command, capsys, monkeypatch):
    monkeypatch.setattr(pitch_module, "_load_pyin", lambda: pytest.fail("Help should not load pitch dependencies"))
    with pytest.raises(SystemExit) as caught:
        main([command, "--help"])
    assert caught.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_cli_missing_dependency_has_clean_stdout(tmp_path, capsys, monkeypatch):
    source = save_audio(tmp_path / "source.wav", _tone().samples, 16000)

    def missing():
        raise ImportError('Install the optional extra: pip install "nakhashi[pitch]"')

    monkeypatch.setattr(pitch_module, "_load_pyin", missing)
    assert main(["speech-pitch", str(source), "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "nakhashi[pitch]" in captured.err
