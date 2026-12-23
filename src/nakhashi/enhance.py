"""Native NumPy spectral gating with sample-aligned overlap/add synthesis."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from nakhashi.io import AudioData, PathLike, load_audio, resolve_output_format, save_audio


def _validated_samples(data: AudioData) -> np.ndarray:
    if not isinstance(data.sample_rate, (int, np.integer)) or data.sample_rate <= 0:
        raise ValueError("Audio sample_rate must be a positive integer.")
    samples = np.asarray(data.samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]
    if samples.ndim != 2 or samples.shape[1] == 0:
        raise ValueError("Audio samples must have shape (frames, channels).")
    if not np.isfinite(samples).all():
        raise ValueError("Audio samples must contain only finite values.")
    return samples


def _noise_power(samples: np.ndarray, width: int, hop: int, window: np.ndarray, *, quiet_only: bool) -> np.ndarray:
    padded = np.pad(samples, (width // 2, width), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    energy = np.mean(frames ** 2, axis=1)
    selected = energy <= np.quantile(energy, 0.2) if quiet_only else np.ones(len(frames), dtype=bool)
    total = np.zeros(width // 2 + 1)
    count = 0
    for offset in range(0, len(frames), 256):
        block = frames[offset:offset + 256][selected[offset:offset + 256]]
        if len(block):
            total += np.sum(np.abs(np.fft.rfft(block * window, axis=1)) ** 2, axis=0)
            count += len(block)
    return total / max(1, count)


def _spectral_gate(samples: np.ndarray, rate: int, strength: float, stationary: bool, profile: np.ndarray | None) -> np.ndarray:
    """Locally implemented power subtraction, smoothed masks, and overlap/add."""
    width = max(32, 2 ** math.ceil(math.log2(rate * 0.032)))
    hop = width // 4
    window = np.hanning(width)
    result = np.zeros_like(samples)
    for channel in range(samples.shape[1]):
        signal = samples[:, channel]
        if not np.any(signal):
            continue
        reference = profile[:, channel] if profile is not None else signal
        noise = _noise_power(reference, width, hop, window, quiet_only=profile is None)
        padded = np.pad(signal, (width // 2, width), mode="constant")
        frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
        output = np.zeros(len(padded))
        normalization = np.zeros(len(padded))
        previous = np.ones(width // 2 + 1)
        for index, frame in enumerate(frames):
            spectrum = np.fft.rfft(frame * window)
            power = np.abs(spectrum) ** 2
            if not stationary and profile is None:
                noise = 0.98 * noise + 0.02 * np.minimum(power, noise * 1.5)
            gain = np.maximum(1.0 - strength, 1.0 - strength * noise / np.maximum(power, 1e-24))
            gain = np.convolve(np.pad(gain, (1, 1), mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            gain = 0.3 * gain + 0.7 * previous
            previous = gain
            start = index * hop
            output[start:start + width] += np.fft.irfft(spectrum * gain, n=width) * window
            normalization[start:start + width] += window ** 2
        begin = width // 2
        result[:, channel] = (output / np.maximum(normalization, 1e-12))[begin:begin + len(signal)]
    return result


def enhance_speech(
    audio: PathLike | AudioData,
    output_path: PathLike | None = None,
    *,
    strength: float = 0.6,
    stationary: bool = False,
    noise_profile: PathLike | AudioData | None = None,
) -> AudioData:
    """Reduce noise using native NumPy spectral gating implemented in this module.

    Returns new AudioData with the same sample rate, frame count, channel count,
    and time alignment. The input is never modified. ``strength`` ranges from
    0 (a copy with no processing) to 1 (full suppression). The default uses an
    evolving noise estimate; ``stationary=True`` suits steady noise. Providing
    a noise-only ``noise_profile`` enables stationary processing and requires
    matching sample rate and channels.

    An optional output_path writes a separate WAV or FLAC file; existing files
    are rejected. This is noise reduction, not speech reconstruction or speaker
    separation. Audition representative recordings before processing a dataset.
    """
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be a finite number between 0 and 1.")

    data = audio if isinstance(audio, AudioData) else load_audio(audio)
    samples = _validated_samples(data)
    profile = None
    if noise_profile is not None:
        noise = noise_profile if isinstance(noise_profile, AudioData) else load_audio(noise_profile)
        profile = _validated_samples(noise)
        if noise.sample_rate != data.sample_rate or profile.shape[1] != samples.shape[1]:
            raise ValueError("noise_profile must match the audio sample rate and channel count.")
        if profile.shape[0] == 0:
            raise ValueError("noise_profile must contain at least one frame.")
        stationary = True

    destination = Path(output_path) if output_path is not None else None
    if destination is not None:
        if not isinstance(audio, AudioData) and destination.resolve() == Path(audio).resolve():
            raise ValueError("output_path must be different from the input audio path.")
        if destination.exists():
            raise FileExistsError(f"Output file already exists: {destination}")
        if destination.suffix.lower() not in (".wav", ".flac"):
            raise ValueError("Enhanced output must be WAV or FLAC to preserve sample timing.")

    if strength == 0 or samples.shape[0] == 0 or not np.any(samples):
        cleaned = samples.copy()
    else:
        cleaned = _spectral_gate(samples, data.sample_rate, strength, stationary, profile)
        if cleaned.shape != samples.shape or not np.isfinite(cleaned).all():
            raise RuntimeError("Speech enhancement returned invalid samples or changed the audio shape.")

    result = AudioData(
        samples=cleaned,
        sample_rate=data.sample_rate,
        format=data.format,
        subtype=data.subtype,
    )
    if destination is not None:
        _, fmt, subtype = resolve_output_format(destination.suffix, data.format, data.subtype)
        save_audio(destination, result.samples, result.sample_rate, fmt=fmt, subtype=subtype)
    return result
