"""Audio-caption consistency evidence for human review."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from nakhashi.io import AudioData, PathLike, load_audio

CaptionScorer = Callable[[AudioData, Sequence[str]], Sequence[float]]
_VOCALS = "Music with a person singing vocals."
_INSTRUMENTAL = "Instrumental music without singing or speech."


@dataclass(frozen=True)
class CaptionEvidence:
    start_sec: float
    end_sec: float
    rms_db: float
    caption_similarity: float | None
    vocal_similarity: float | None
    instrumental_similarity: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class CaptionAuditResult:
    path: Path | None
    caption: str
    status: str
    confidence: float
    similarity: float | None
    vocal_claim: str | None
    reasons: tuple[str, ...]
    evidence: tuple[CaptionEvidence, ...]
    backend: str
    mismatch_threshold: float
    match_threshold: float
    score_kind: str = "uncalibrated_cosine_evidence"

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "path": str(self.path) if self.path is not None else None,
                "reasons": list(self.reasons), "evidence": [item.to_dict() for item in self.evidence]}


def _vocal_claim(caption: str) -> str | None:
    text = caption.lower()
    # Mixed descriptions such as 'instrumental intro followed by singing' do not
    # imply that vocals should be present/absent throughout the recording.
    text = re.sub(r"\bnot\s+instrumental\b", "", text)
    negative = r"\b(?:no|without)\s+(?:any\s+)?(?:vocals?|singing|voices?)\b|\binstrumental\b|\bvocal[- ]free\b"
    absent = bool(re.search(negative, text))
    remainder = re.sub(negative, "", text)
    present = bool(re.search(r"\b(?:vocals?|singing|singer|sings|rapping|rapper)\b", remainder))
    return "absent" if absent and not present else "present" if present and not absent else None


def caption_audit(
    audio: PathLike | AudioData,
    caption: str,
    *,
    scorer: CaptionScorer | None = None,
    window_duration: float = 10.0,
    mismatch_threshold: float = 0.15,
    match_threshold: float = 0.30,
    vocal_margin: float = 0.08,
    silence_db: float = -60.0,
) -> CaptionAuditResult:
    """Flag potentially mismatched clip captions, returning timestamped evidence.

    Each non-overlapping window (including the tail) gets an audio/text cosine
    similarity. Any low-scoring window requests review. A simple English vocal
    claim also compares singing/instrumental reference prompts, flagging a global
    contradiction only when every window supports the opposite claim. Silent
    windows are flagged directly without requiring a model.

    Thresholds and confidence are uncalibrated review heuristics, not truth or
    probabilities. Status is 'review', 'uncertain', or 'supported'; even supported
    captions need task-specific evaluation. No captions are rewritten or removed.
    Inject a scorer(audio_window, texts) returning cosine scores in [-1, 1] to use
    another locally implemented scorer. Without a scorer, only native signal
    checks run; semantic and vocal judgments are explicitly unavailable.
    """
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption must be a non-empty string.")
    if not math.isfinite(window_duration) or window_duration <= 0:
        raise ValueError("window_duration must be finite and positive.")
    if not all(math.isfinite(value) for value in (mismatch_threshold, match_threshold, vocal_margin, silence_db)) or not -1 <= mismatch_threshold < match_threshold <= 1 or not 0 < vocal_margin <= 2:
        raise ValueError("Use finite cosine thresholds -1 <= mismatch < match <= 1 and 0 < vocal_margin <= 2.")
    data = audio if isinstance(audio, AudioData) else load_audio(audio)
    samples = np.asarray(data.samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or not samples.shape[0] or not samples.shape[1] or not np.isfinite(samples).all() or not isinstance(data.sample_rate, (int, np.integer)) or data.sample_rate <= 0:
        raise ValueError("Audio must have finite, nonempty samples and a positive integer sample rate.")
    engine = scorer
    backend = getattr(engine, "__name__", type(engine).__name__) if engine else "native_signal_checks"
    claim = _vocal_claim(caption)
    silence_caption = bool(re.fullmatch(
        r"(?:complete |total |a recording of |the sound of )?(?:silence|silent audio|no sound|no audio)[.!]?",
        caption.strip().lower(),
    ))
    width = max(1, round(window_duration * data.sample_rate))
    evidence: list[CaptionEvidence] = []
    strengths: list[float] = []
    for start in range(0, len(samples), width):
        end = min(len(samples), start + width)
        window = samples[start:end]
        rms_db = 20 * math.log10(max(float(np.sqrt(np.mean(window ** 2))), 1e-12))
        reasons: list[str] = []
        similarity = vocal = instrumental = None
        if rms_db < silence_db:
            if silence_caption:
                reasons.append("silence_caption_supported")
            else:
                reasons.append("silent_window")
                strengths.append(1.0)
        elif engine is not None:
            scores = np.asarray(engine(AudioData(window.copy(), data.sample_rate), [caption, _VOCALS, _INSTRUMENTAL]), dtype=float)
            if scores.shape != (3,) or not np.isfinite(scores).all() or np.any(np.abs(scores) > 1 + 1e-6):
                raise ValueError("Caption scorer must return three finite cosine similarities in [-1, 1].")
            similarity, vocal, instrumental = map(float, np.clip(scores, -1, 1))
            if similarity < mismatch_threshold:
                reasons.append("low_caption_similarity")
                strengths.append(min(1.0, (mismatch_threshold - similarity) / 0.25))
            contrary, expected = (instrumental, vocal) if claim == "present" else (vocal, instrumental)
            if claim is not None and contrary >= match_threshold and contrary - expected >= vocal_margin:
                reasons.append("vocal_claim_contradicted")
        else:
            reasons.append("semantic_similarity_unavailable")
            if claim is not None:
                reasons.append("vocal_detection_unavailable")
            if silence_caption:
                reasons.append("silence_claim_contradicted")
                strengths.append(min(1.0, (rms_db - silence_db) / 20))
        evidence.append(CaptionEvidence(start / data.sample_rate, end / data.sample_rate, rms_db,
                                        similarity, vocal, instrumental, tuple(reasons)))

    reasons = []
    if any("silent_window" in item.reasons for item in evidence):
        reasons.append("silent_audio_windows")
    if any("low_caption_similarity" in item.reasons for item in evidence):
        reasons.append("low_caption_similarity")
    if any("silence_claim_contradicted" in item.reasons for item in evidence):
        reasons.append("silence_claim_contradicted")
    if all("vocal_claim_contradicted" in item.reasons for item in evidence):
        reasons.append("vocal_claim_contradicted")
        margin = min(abs(item.vocal_similarity - item.instrumental_similarity) for item in evidence)
        strengths.append(min(1.0, margin / 0.25))
    scored = [item for item in evidence if item.caption_similarity is not None]
    similarity = (sum(item.caption_similarity * (item.end_sec - item.start_sec) for item in scored) /
                  sum(item.end_sec - item.start_sec for item in scored)) if scored else None
    supported = all(
        "silence_caption_supported" in item.reasons or
        (item.caption_similarity is not None and item.caption_similarity >= match_threshold)
        for item in evidence
    )
    status = "review" if reasons else "supported" if supported else "uncertain"
    confidence = 0.0
    if reasons:
        confidence = max(strengths, default=0.0)
    elif status == "supported" and scored:
        weakest = min(item.caption_similarity for item in scored)
        confidence = min(1.0, max(0.0, (weakest - match_threshold) / 0.25))
    elif status == "supported":
        confidence = 1.0
    return CaptionAuditResult(Path(audio).resolve() if not isinstance(audio, AudioData) else None,
                              caption, status, confidence, similarity, claim, tuple(reasons),
                              tuple(evidence), str(backend) if scored or any(item.rms_db >= silence_db for item in evidence) else "measured_silence",
                              mismatch_threshold, match_threshold,
                              "uncalibrated_cosine_evidence" if scored else "native_signal_evidence")
