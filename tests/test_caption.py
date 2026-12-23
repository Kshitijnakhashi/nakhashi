"""Caption evidence aggregation with deterministic scorer fixtures."""

import builtins

import numpy as np
import pytest

from nakhashi import AudioData, caption_audit


def _audio(duration=2.5, sr=8000):
    return AudioData(np.random.default_rng(8).normal(0, 0.1, (round(duration * sr), 2)), sr)


def test_low_similarity_and_vocal_claim_contradiction_have_window_evidence():
    calls = []

    def instrumental_scorer(audio, texts):
        calls.append((audio.duration, texts))
        return [0.05, 0.10, 0.55]

    result = caption_audit(_audio(), "A song with singing vocals", scorer=instrumental_scorer, window_duration=1)
    assert result.status == "review"
    assert result.vocal_claim == "present"
    assert set(result.reasons) == {"low_caption_similarity", "vocal_claim_contradicted"}
    assert [(item.start_sec, item.end_sec) for item in result.evidence] == [(0, 1), (1, 2), (2, 2.5)]
    assert [call[0] for call in calls] == [1, 1, 0.5]
    assert all(call[1][0] == result.caption for call in calls)
    assert all(item.instrumental_similarity == 0.55 for item in result.evidence)
    assert result.score_kind == "uncalibrated_cosine_evidence"
    assert 0 <= result.confidence <= 1


def test_vocals_later_in_clip_do_not_imply_global_absence():
    values = iter([[0.35, 0.1, 0.55], [0.5, 0.6, 0.1]])
    result = caption_audit(_audio(2), "Music with singing", scorer=lambda *args: next(values), window_duration=1)
    assert result.status == "supported"
    assert "vocal_claim_contradicted" not in result.reasons
    assert "vocal_claim_contradicted" in result.evidence[0].reasons


@pytest.mark.parametrize("caption,claim", [
    ("instrumental music without vocals", "absent"),
    ("a vocalist singing", "present"),
    ("instrumental intro followed by singing", None),
    ("not instrumental", None),
    ("a busy street", None),
])
def test_caption_claims_are_limited_and_negation_is_handled(caption, claim):
    result = caption_audit(_audio(), caption, scorer=lambda *args: [0.25, 0.2, 0.2])
    assert result.vocal_claim == claim
    assert result.status == "uncertain"
    assert result.confidence == 0


def test_silent_clip_produces_measured_evidence_without_loading_model():
    def no_model(*args):
        pytest.fail("Silent windows should not load the semantic model")

    result = caption_audit(AudioData(np.zeros((8000, 1)), 8000), "A loud song", scorer=no_model)
    assert result.status == "review"
    assert result.reasons == ("silent_audio_windows",)
    assert result.similarity is None
    assert result.confidence == 1
    assert result.evidence[0].rms_db == -240


def test_similarity_aggregation_is_duration_weighted_and_covers_tail():
    values = iter([[0.4, 0.2, 0.2], [0.2, 0.2, 0.2]])
    result = caption_audit(_audio(1.5), "Music", scorer=lambda *args: next(values), window_duration=1)
    assert result.similarity == pytest.approx((0.4 + 0.2 * 0.5) / 1.5)
    assert result.evidence[-1].end_sec == 1.5


def test_a_caption_describing_silence_is_supported_by_silent_audio():
    result = caption_audit(AudioData(np.zeros((8000, 1)), 8000), "Silence.")
    assert result.status == "supported"
    assert result.reasons == ()
    assert result.backend == "measured_silence"
    # A longer caption mentioning other sounds must still be reviewed.
    result = caption_audit(AudioData(np.zeros((8000, 1)), 8000), "Silence followed by loud drums")
    assert result.status == "review"


@pytest.mark.parametrize("scores", [[0.1], [0.1, float("nan"), 0.4], [2, 0, 0]])
def test_invalid_scorer_output_is_rejected(scores):
    with pytest.raises(ValueError, match="three finite cosine"):
        caption_audit(_audio(), "music", scorer=lambda *args: scores)


def test_native_auditor_does_not_import_models(monkeypatch):
    original_import = builtins.__import__

    def without_model(name, *args, **kwargs):
        if name in ("torch", "transformers"):
            raise ImportError("unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_model)
    result = caption_audit(_audio(), "music")
    assert result.status == "uncertain"
    assert result.backend == "native_signal_checks"
    assert "semantic_similarity_unavailable" in result.evidence[0].reasons


def test_invalid_caption_and_window():
    with pytest.raises(ValueError, match="caption"):
        caption_audit(_audio(), " ")
    with pytest.raises(ValueError, match="window_duration"):
        caption_audit(_audio(), "music", window_duration=float("inf"))
    with pytest.raises(ValueError, match="thresholds"):
        caption_audit(_audio(), "music", mismatch_threshold=0.5, match_threshold=0.1)
