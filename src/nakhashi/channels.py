"""Channel exports without mixing, waveform processing or silent subtype changes."""

from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from nakhashi.audio_validation import channel_label, validated_audio
from nakhashi.checkpoint import sync_directory
from nakhashi.io import AudioData, PathLike, load_audio, probe_audio, save_audio

_PCM_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def _representable(samples: np.ndarray, subtype: str) -> bool:
    if subtype == "DOUBLE":
        return True
    if subtype == "FLOAT":
        with np.errstate(over="ignore", invalid="ignore"):
            return bool(np.array_equal(samples.astype(np.float32).astype(np.float64), samples))
    bits = _PCM_BITS.get(subtype)
    if bits is None:
        return False
    scale = 2 ** (bits - 1)
    if np.any(samples < -1) or np.any(samples > 1 - 1 / scale):
        return False
    return bool(np.array_equal(np.rint(samples * scale) / scale, samples))


def _subtype(samples: np.ndarray, data: AudioData, fmt: str, requested: str | None) -> str:
    if requested is not None:
        if not isinstance(requested, str) or not sf.check_format(fmt, requested.upper()):
            raise ValueError(f"Unsupported {fmt} subtype: {requested!r}")
        chosen = requested.upper()
        if chosen not in {*_PCM_BITS, "FLOAT", "DOUBLE"}:
            raise ValueError("Channel exports require a lossless PCM, FLOAT or DOUBLE subtype.")
        return chosen
    original = data.subtype
    if original in {*_PCM_BITS, "FLOAT", "DOUBLE"} and sf.check_format(fmt, original) and _representable(samples, original):
        return original
    if fmt == "WAV":
        return "DOUBLE"
    return "PCM_16" if _PCM_BITS.get(original, 24) <= 16 else "PCM_24"


@dataclass(frozen=True)
class ChannelSplitResult(os.PathLike[str]):
    path: Path
    source: Path | None
    channel_index: int
    label: str
    sample_rate: int
    num_frames: int
    duration_sec: float
    format: str
    subtype: str
    source_subtype: str | None
    sample_values_preserved: bool
    max_abs_error: float
    warnings: tuple[str, ...] = ()

    def __fspath__(self) -> str:
        return str(self.path)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "path": str(self.path), "source": str(self.source) if self.source else None,
                "warnings": list(self.warnings)}


def _publish_channel(temporary: Path, destination: Path) -> None:
    # Both forms fail instead of replacing an occupied destination. On POSIX the
    # staged hard link stays until the operation's finally block removes it.
    if os.name == "nt":
        os.rename(temporary, destination)
    else:
        os.link(temporary, destination)


def split_channels(
    audio: PathLike | AudioData,
    output_dir: PathLike | None = None,
    *,
    output_format: str = "wav",
    subtype: str | None = None,
    prefix: str | None = None,
) -> list[ChannelSplitResult]:
    """Export each recorded channel as mono without waveform processing.

    Stereo produces '<stem>_left/right', mono produces one '<stem>_mono', and
    multichannel input produces '<stem>_channel_01', etc., in original order.
    WAV defaults to a source-compatible exact subtype or DOUBLE; FLAC may require
    quantization. Decoded round-trip equality/error is measured and reported.
    Existing destinations and source aliases are rejected before any write.

    All files are staged/validated first, then individually published atomically.
    A multi-file operation is not one filesystem transaction. Failed publication
    rolls back only outputs whose identity still matches this operation's files.
    This separates recorded channels, not speakers/instruments mixed within them.
    """
    data, samples, source = validated_audio(audio, allow_empty=False)
    if not isinstance(output_format, str) or output_format.upper().lstrip(".") not in {"WAV", "FLAC"}:
        raise ValueError("Channel output_format must be WAV or FLAC.")
    fmt = output_format.upper().lstrip(".")
    selected = _subtype(samples, data, fmt, subtype)
    stem = prefix if prefix is not None else source.stem if source else "audio"
    if not isinstance(stem, str) or not stem or stem in {".", ".."} or stem.rstrip(" .") != stem or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in stem):
        raise ValueError("prefix must be a single portable filename stem without separators or reserved characters.")
    if output_dir is None:
        if source is None:
            raise ValueError("output_dir is required for in-memory AudioData.")
        output_dir = source.parent / f"{source.stem}_channels"
    root = Path(output_dir).resolve()
    if root.exists() and not root.is_dir():
        raise ValueError("output_dir must be a directory.")
    count = samples.shape[1]
    suffixes = ["mono"] if count == 1 else ["left", "right"] if count == 2 else [f"channel_{index + 1:02d}" for index in range(count)]
    destinations = [root / f"{stem}_{suffix}.{fmt.lower()}" for suffix in suffixes]
    for destination in destinations:
        if source is not None and destination.resolve() == source:
            raise ValueError("An output destination would overwrite the source recording.")
        if os.path.lexists(destination):
            raise FileExistsError(f"Output already exists: {destination}")

    created_root = False
    try:
        root.mkdir(parents=True, exist_ok=False)
        created_root = True
    except FileExistsError:
        if not root.is_dir():
            raise ValueError("output_dir must be a directory.")
    try:
        stage = Path(tempfile.mkdtemp(prefix=".nakhashi-channels-", dir=root)).resolve()
    except BaseException:
        if created_root:
            try:
                root.rmdir()
            except OSError:
                pass
        raise
    if not stage.is_relative_to(root):
        raise RuntimeError("Temporary channel directory escaped output_dir.")
    staged = [stage / destination.name for destination in destinations]
    published: list[tuple[Path, tuple[int, int, int, int]]] = []
    results = []
    try:
        for index, temporary in enumerate(staged):
            original = samples[:, index:index + 1]
            save_audio(temporary, original, data.sample_rate, fmt=fmt, subtype=selected)
            info = probe_audio(temporary)
            decoded = load_audio(temporary)
            if (info.sample_rate, info.num_frames, info.channels, info.subtype) != (data.sample_rate, len(samples), 1, selected):
                raise RuntimeError("Channel writer changed the requested rate, frame count, channel count or subtype.")
            if not np.isfinite(decoded.samples).all():
                raise ValueError("Selected subtype produced non-finite samples; choose WAV/DOUBLE.")
            equal = bool(np.array_equal(decoded.samples, original))
            error = float(np.max(np.abs(decoded.samples - original)))
            notes = () if equal else (f"{fmt}/{selected} quantization or range clipping changed decoded values (maximum absolute error {error:g}); sample equality is not preserved.",)
            results.append(ChannelSplitResult(destinations[index], source, index, channel_label(index, count),
                                              int(data.sample_rate), len(samples), len(samples) / data.sample_rate,
                                              fmt, selected, data.subtype, equal, error, notes))
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
        for temporary, destination in zip(staged, destinations):
            info = temporary.stat()
            identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            published.append((destination, identity))
            _publish_channel(temporary, destination)
        sync_directory(root)
        return results
    except BaseException:
        for destination, identity in reversed(published):
            try:
                info = destination.lstat()
                if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) == identity:
                    destination.unlink()
            except OSError:
                pass  # An externally changed/locked file is never forcibly removed.
        raise
    finally:
        for temporary in staged:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as exc:
                warnings.warn(f"Cannot remove this operation's temporary file {temporary}: {exc}", RuntimeWarning)
        try:
            stage.rmdir()
        except OSError:
            pass
        if created_root:
            try:
                root.rmdir()  # Only succeeds on failure with an empty owned directory.
            except OSError:
                pass
