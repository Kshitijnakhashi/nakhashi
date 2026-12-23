"""nakhashi — Audio data processing library for TTS, STT, STS, and Text-to-Music."""

from nakhashi.audit import AudioAudit, AuditResult
from nakhashi.batch import BatchResult, batch_process, read_batch_state
from nakhashi.beat import BeatChunkingResult, BeatChunkResult, beat_chunker
from nakhashi.caption import CaptionAuditResult, CaptionEvidence, caption_audit
from nakhashi.channels import ChannelSplitResult, split_channels
from nakhashi.chunker import ChunkResult, chunker
from nakhashi.enhance import enhance_speech
from nakhashi.io import AudioData, AudioInfo, load_audio, probe_audio, save_audio
from nakhashi.matcher import (
    DuplicateStem,
    EmptyTranscript,
    MatchedPair,
    MatchResult,
    UnpairedTranscript,
    matcher,
)
from nakhashi.merger import MergeResult, merger
from nakhashi.music import BPMResult, MusicDetectionResult, detect_bpm, musicdetector
from nakhashi.naming import Name_UUID, RenameResult, generate_uuid22
from nakhashi.pitch import MusicalNote, PitchChannelResult, PitchFrame, PitchSummary, SpeechPitchResult, frequency_to_note, speech_pitch
from nakhashi.review import ReviewReportResult, ReviewThresholds, review_report
from nakhashi.split import DatasetSplitResult, dataset_split
from nakhashi.stats import (
    ContextWindow,
    DataStats,
    DataStatsResult,
    HallucinationFlag,
    NearDuplicatePair,
    OverlapEvent,
    TurnAnalysisResult,
)
from nakhashi.tags import DataTags, DataTagsResult
from nakhashi.timeparse import TimeRange, parse_duration, parse_timestamp, parse_timestamps
from nakhashi.vad import VADResult, VoiceSegment, manmay

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "AudioAudit",
    "AudioData",
    "AudioInfo",
    "AuditResult",
    "BPMResult",
    "BatchResult",
    "BeatChunkingResult",
    "BeatChunkResult",
    "CaptionAuditResult",
    "CaptionEvidence",
    "ChunkResult",
    "ChannelSplitResult",
    "MusicalNote",
    "PitchChannelResult",
    "PitchFrame",
    "PitchSummary",
    "SpeechPitchResult",
    "ContextWindow",
    "DataStats",
    "DataStatsResult",
    "DataTags",
    "DataTagsResult",
    "DatasetSplitResult",
    "DuplicateStem",
    "EmptyTranscript",
    "HallucinationFlag",
    "MatchResult",
    "MatchedPair",
    "MergeResult",
    "MusicDetectionResult",
    "Name_UUID",
    "NearDuplicatePair",
    "OverlapEvent",
    "RenameResult",
    "ReviewReportResult",
    "ReviewThresholds",
    "TimeRange",
    "TurnAnalysisResult",
    "UnpairedTranscript",
    "VADResult",
    "VoiceSegment",
    "chunker",
    "speech_pitch",
    "frequency_to_note",
    "split_channels",
    "batch_process",
    "read_batch_state",
    "review_report",
    "beat_chunker",
    "caption_audit",
    "dataset_split",
    "detect_bpm",
    "enhance_speech",
    "generate_uuid22",
    "load_audio",
    "manmay",
    "matcher",
    "merger",
    "musicdetector",
    "probe_audio",
    "save_audio",
    "parse_duration",
    "parse_timestamp",
    "parse_timestamps",
]
