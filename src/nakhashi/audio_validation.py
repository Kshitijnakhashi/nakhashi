"""Strict input checks shared by pitch analysis and transparent channel export."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from nakhashi.io import AudioData, load_audio


def validated_audio(audio, *, allow_empty: bool = True) -> tuple[AudioData, np.ndarray, Path | None]:
    source = None
    if isinstance(audio, AudioData):
        data = audio
    elif isinstance(audio, (str, os.PathLike)):
        source = Path(audio).resolve()
        data = load_audio(source)
    else:
        raise TypeError("Audio must be a file path or AudioData containing decoded floating-point PCM.")
    if isinstance(data.sample_rate, (bool, np.bool_)) or not isinstance(data.sample_rate, (int, np.integer)) or data.sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer in Hz.")
    raw = np.asarray(data.samples)
    if raw.dtype.kind != "f":
        raise ValueError("AudioData.samples must contain real floating-point decoded PCM, not raw integers or complex values.")
    samples = np.asarray(raw, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[1] == 0:
        raise ValueError("Audio samples must have shape (frames, channels), with at least one channel.")
    if not np.isfinite(samples).all():
        raise ValueError("Audio samples must contain only finite values (no NaN or infinity).")
    if not allow_empty and samples.shape[0] == 0:
        raise ValueError("Cannot split empty audio.")
    return data, samples, source


def channel_label(index: int, count: int) -> str:
    if count == 1:
        return "Mono"
    if count == 2:
        return ("Mono-left", "Mono-right")[index]
    return f"Mono-channel-{index + 1}"
