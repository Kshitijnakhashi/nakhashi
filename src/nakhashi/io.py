"""Native in-process audio I/O for nakhashi (no FFmpeg CLI wrapper)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf

PathLike = Union[str, Path]

# Formats that libsndfile can reliably write, mapped by extension
_EXT_TO_SF_FORMAT: dict[str, str] = {
    ".wav": "WAV",
    ".flac": "FLAC",
    ".ogg": "OGG",
    ".mp3": "MP3",
    ".aiff": "AIFF",
    ".aif": "AIFF",
    ".au": "AU",
    ".caf": "CAF",
    ".w64": "W64",
    ".rf64": "RF64",
}

_FORMAT_TO_EXT: dict[str, str] = {
    "WAV": ".wav",
    "FLAC": ".flac",
    "OGG": ".ogg",
    "MP3": ".mp3",
    "AIFF": ".aiff",
    "AU": ".au",
    "CAF": ".caf",
    "W64": ".w64",
    "RF64": ".rf64",
}

_DEFAULT_SUBTYPE: dict[str, str] = {
    "WAV": "PCM_24",
    "FLAC": "PCM_24",
    "OGG": "VORBIS",
    "MP3": "MPEG_LAYER_III",
    "AIFF": "PCM_24",
}


class UnsupportedFormatError(ValueError):
    """Raised when an audio format cannot be decoded by installed backends."""


@dataclass(frozen=True)
class AudioInfo:
    """Metadata describing an audio file."""

    path: Path
    sample_rate: int
    channels: int
    num_frames: int
    duration: float
    format: str
    subtype: str | None = None


@dataclass
class AudioData:
    """In-memory PCM audio samples with shape (num_frames, channels)."""

    samples: np.ndarray
    sample_rate: int
    format: str = "WAV"
    subtype: str | None = "PCM_24"

    @property
    def num_frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1]) if self.samples.ndim == 2 else 1

    @property
    def duration(self) -> float:
        return self.num_frames / self.sample_rate if self.sample_rate > 0 else 0.0


def _load_with_pyav(path: Path) -> AudioData:
    """Optional in-process decode via PyAV for M4A/AAC/MP4/WebM containers."""
    try:
        import av  # type: ignore[import-not-found]
    except ImportError as exc:
        raise UnsupportedFormatError(
            f"Cannot decode '{path.name}' with libsndfile (native formats: WAV, FLAC, MP3, OGG, "
            f"Opus, AIFF, CAF). For container formats like M4A/AAC/MP4/WebM, install the optional "
            f"in-process decoder extra: `pip install nakhashi[all-formats]`."
        ) from exc

    chunks: list[np.ndarray] = []
    sample_rate: int | None = None
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise UnsupportedFormatError(f"No audio stream found in '{path}'.")
        stream = audio_streams[0]
        resampler = av.AudioResampler(format="dbl", layout=stream.layout)
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                sample_rate = out_frame.sample_rate
                arr = out_frame.to_ndarray()
                # PyAV packed float64 arrives as (1, frames * channels) or (channels, frames)
                if arr.ndim == 2 and arr.shape[0] == stream.channels:
                    arr = arr.T
                else:
                    arr = arr.reshape(-1, stream.channels)
                chunks.append(np.asarray(arr, dtype=np.float64))

    if not chunks or sample_rate is None:
        raise UnsupportedFormatError(f"Decoded 0 audio frames from '{path}'.")

    samples = np.concatenate(chunks, axis=0)
    return AudioData(
        samples=samples,
        sample_rate=sample_rate,
        format=path.suffix.lstrip(".").upper() or "WAV",
        subtype="PCM_24",
    )


def probe_audio(path: PathLike) -> AudioInfo:
    """Read audio file metadata without loading full PCM samples into memory."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    try:
        info = sf.info(str(p))
        return AudioInfo(
            path=p,
            sample_rate=info.samplerate,
            channels=info.channels,
            num_frames=info.frames,
            duration=info.duration,
            format=info.format,
            subtype=info.subtype,
        )
    except sf.LibsndfileError:
        audio = _load_with_pyav(p)
        return AudioInfo(
            path=p,
            sample_rate=audio.sample_rate,
            channels=audio.channels,
            num_frames=audio.num_frames,
            duration=audio.duration,
            format=audio.format,
            subtype=audio.subtype,
        )


def load_audio(path: PathLike) -> AudioData:
    """Load an audio file into a 2D float64 NumPy array of shape (frames, channels)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    try:
        info = sf.info(str(p))
        samples, sr = sf.read(str(p), dtype="float64", always_2d=True)
        return AudioData(
            samples=samples,
            sample_rate=sr,
            format=info.format,
            subtype=info.subtype,
        )
    except sf.LibsndfileError:
        return _load_with_pyav(p)


def resolve_output_format(
    requested_format: str | None,
    source_format: str | None = None,
    source_subtype: str | None = None,
) -> tuple[str, str, str | None]:
    """Return (extension, sf_format, sf_subtype) for writing an output clip."""
    if requested_format:
        fmt = requested_format.strip().lstrip(".").upper()
        if fmt == "AIF":
            fmt = "AIFF"
        if fmt not in _FORMAT_TO_EXT:
            supported = ", ".join(sorted(k.lower() for k in _FORMAT_TO_EXT))
            raise ValueError(f"Unsupported output_format '{requested_format}'. Supported: {supported}")
        ext = _FORMAT_TO_EXT[fmt]
        subtype = (
            source_subtype
            if (source_format == fmt and source_subtype and sf.check_format(fmt, source_subtype))
            else _DEFAULT_SUBTYPE.get(fmt)
        )
        return ext, fmt, subtype

    if source_format and source_format.upper() in _FORMAT_TO_EXT:
        fmt = source_format.upper()
        ext = _FORMAT_TO_EXT[fmt]
        subtype = (
            source_subtype
            if (source_subtype and sf.check_format(fmt, source_subtype))
            else _DEFAULT_SUBTYPE.get(fmt)
        )
        return ext, fmt, subtype

    return ".wav", "WAV", "PCM_24"


def save_audio(
    path: PathLike,
    samples: np.ndarray,
    sample_rate: int,
    *,
    fmt: str | None = None,
    subtype: str | None = None,
) -> Path:
    """Write PCM audio samples to disk using native libsndfile."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sf_format = fmt or _EXT_TO_SF_FORMAT.get(out_path.suffix.lower(), "WAV")
    sf_subtype = subtype if (subtype and sf.check_format(sf_format, subtype)) else _DEFAULT_SUBTYPE.get(sf_format)

    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]

    sf.write(str(out_path), data, sample_rate, format=sf_format, subtype=sf_subtype)
    return out_path
