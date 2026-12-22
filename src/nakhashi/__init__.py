"""nakhashi — Audio data processing library for TTS, STT, STS, and Text-to-Music."""

from nakhashi.audit import AudioAudit, AuditResult
from nakhashi.chunker import ChunkResult, chunker
from nakhashi.io import AudioData, AudioInfo, load_audio, probe_audio, save_audio
from nakhashi.music import BPMResult, MusicDetectionResult, detect_bpm, musicdetector
from nakhashi.naming import Name_UUID, RenameResult, generate_uuid22
from nakhashi.stats import (
    ContextWindow,
    DataStats,
    DataStatsResult,
    HallucinationFlag,
    NearDuplicatePair,
    OverlapEvent,
    TurnAnalysisResult,
)
from nakhashi.timeparse import TimeRange, parse_duration, parse_timestamp, parse_timestamps
from nakhashi.vad import VADResult, VoiceSegment, manmay

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AudioAudit",
    "AudioData",
    "AudioInfo",
    "AuditResult",
    "BPMResult",
    "ChunkResult",
    "ContextWindow",
    "DataStats",
    "DataStatsResult",
    "HallucinationFlag",
    "MusicDetectionResult",
    "Name_UUID",
    "NearDuplicatePair",
    "OverlapEvent",
    "RenameResult",
    "TimeRange",
    "TurnAnalysisResult",
    "VADResult",
    "VoiceSegment",
    "chunker",
    "detect_bpm",
    "generate_uuid22",
    "load_audio",
    "manmay",
    "musicdetector",
    "probe_audio",
    "save_audio",
    "parse_duration",
    "parse_timestamp",
    "parse_timestamps",
]
