"""Command-line interface for nakhashi."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from nakhashi import __version__
from nakhashi.audit import AudioAudit, AuditResult
from nakhashi.audio_features_cli import add_audio_feature_commands, run_audio_feature_command
from nakhashi.batch_cli import add_batch_commands, run_batch_command
from nakhashi.chunker import ChunkResult, chunker
from nakhashi.dataset_cli import add_dataset_commands, run_dataset_command
from nakhashi.enhance import enhance_speech
from nakhashi.matcher import matcher
from nakhashi.merger import merger
from nakhashi.music import MusicDetectionResult, musicdetector
from nakhashi.naming import Name_UUID, RenameResult
from nakhashi.stats import DataStats
from nakhashi.tags import DataTags
from nakhashi.vad import VADResult, manmay


def _format_clock(seconds: float) -> str:
    mins, secs = divmod(seconds, 60.0)
    hours, mins = divmod(mins, 60.0)
    if hours >= 1:
        return f"{int(hours):02d}:{int(mins):02d}:{secs:06.3f}"
    return f"{int(mins):02d}:{secs:06.3f}"


def _print_chunk_summary(results: list[ChunkResult], *, dry_run: bool) -> None:
    if not results:
        print("No chunks produced.")
        return

    action = "Planned" if dry_run else "Created"
    total_dur = sum(r.duration_sec for r in results)
    print(f"{action} {len(results)} chunk(s) (total {total_dur:.3f}s, {results[0].sample_rate} Hz):\n")

    header = f"{'#':>4}  {'Start':>10}  {'End':>10}  {'Duration':>9}  {'Samples':>9}  {'Output / Label'}"
    print(header)
    print("-" * len(header))
    for r in results:
        target = str(r.path) if r.path is not None else (r.label or "(dry-run)")
        print(
            f"{r.index:>4}  {_format_clock(r.start_sec):>10}  {_format_clock(r.end_sec):>10}  "
            f"{r.duration_sec:>8.3f}s  {r.num_samples:>9}  {target}"
        )


def _print_rename_summary(results: list[RenameResult], *, dry_run: bool) -> None:
    if not results:
        print("No files found to rename.")
        return

    action = "Planned rename for" if dry_run else "Renamed"
    print(f"{action} {len(results)} file(s):\n")
    for r in results:
        print(f"  {r.original_path.name}  ->  {r.new_path.name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nakhashi",
        description="nakhashi — Audio data processing toolkit for TTS, STT, STS, and Text-to-Music.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"nakhashi {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ chunker
    p_chunk = subparsers.add_parser(
        "chunker",
        help="Chunk an audio file by duration bounds, silence pauses, or explicit timestamps.",
        description=(
            "Split audio into chunks using silence-aware bounds, fixed windows, or explicit timestamps.\n"
            "Time values accept seconds (12.5), unit suffixes (500us, 200ms, 2s, 6m), or clock format (01:23.5)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_chunk.add_argument("input", type=Path, help="Path to input audio file (WAV, FLAC, MP3, OGG, Opus, etc.)")
    p_chunk.add_argument("-o", "--output-dir", type=Path, default=None, help="Output directory for chunks")

    p_chunk.add_argument(
        "--min", "--min-duration", dest="min_duration", default="2s",
        help="Minimum chunk duration (default: 2s). E.g. 2, 2s, 500ms",
    )
    p_chunk.add_argument(
        "--max", "--max-duration", dest="max_duration", default="6m",
        help="Maximum chunk duration (default: 6m / 360s). E.g. 360, 6m, 30s",
    )
    p_chunk.add_argument(
        "--target", "--target-duration", dest="target_duration", default=None,
        help="Preferred target chunk duration within [min, max]. E.g. 15s",
    )
    p_chunk.add_argument(
        "--mode", choices=["auto", "silence", "fixed", "timestamps"], default="auto",
        help="Chunking mode (default: auto; switches to timestamps automatically if -t/--timestamps-file is set)",
    )
    p_chunk.add_argument(
        "--overlap", default="0",
        help="Overlap between chunks in fixed mode (default: 0). E.g. 0.5s, 500ms",
    )

    p_chunk.add_argument(
        "-t", "--timestamps", action="append", default=None,
        help="Timestamp range(s) 'START-END' (repeatable or comma-separated). E.g. -t '0:00-0:15, 0:20-1:05'",
    )
    p_chunk.add_argument(
        "--timestamps-file", type=Path, default=None,
        help="Path to a .csv, .json, or .txt file containing timestamp ranges",
    )
    p_chunk.add_argument(
        "--enforce-bounds", action="store_true",
        help="In timestamps mode, also enforce --min and --max duration bounds",
    )

    p_chunk.add_argument(
        "--pad-before", default="0",
        help="Padding before each chunk (default: 0). E.g. 0.3s, 200ms, 500us",
    )
    p_chunk.add_argument(
        "--pad-after", default="0",
        help="Padding after each chunk (default: 0). E.g. 0.5s, 200ms, 500us",
    )
    p_chunk.add_argument(
        "--pad-before-us", type=float, default=None,
        help="Explicit padding before each chunk in microseconds (overrides --pad-before)",
    )
    p_chunk.add_argument(
        "--pad-after-us", type=float, default=None,
        help="Explicit padding after each chunk in microseconds (overrides --pad-after)",
    )
    p_chunk.add_argument(
        "--pad-mode", choices=["context", "silence", "context_then_silence"], default="context",
        help="Padding strategy (default: context)",
    )
    p_chunk.add_argument(
        "--allow-overlap", action="store_true",
        help="Allow context padding to extend past midpoint into neighboring chunks",
    )
    p_chunk.add_argument(
        "--fade-us", type=float, default=0.0,
        help="Anti-click fade-in/out duration in microseconds (default: 0, e.g. 2000 for 2ms)",
    )

    p_chunk.add_argument(
        "--silence-db", type=float, default=-40.0,
        help="RMS silence threshold in dBFS (default: -40.0)",
    )
    p_chunk.add_argument(
        "--min-silence", default="0.4s",
        help="Minimum silence duration to split on (default: 0.4s)",
    )
    p_chunk.add_argument(
        "--frame-ms", type=float, default=20.0,
        help="RMS analysis frame hop in milliseconds (default: 20.0)",
    )
    p_chunk.add_argument(
        "--enhance", action="store_true",
        help="Reduce noise before boundary detection using native spectral gating",
    )
    p_chunk.add_argument(
        "--enhance-strength", type=float, default=0.6,
        help="Noise suppression strength from 0 to 1 (default: 0.6)",
    )
    p_chunk.add_argument(
        "--enhance-output", action="store_true",
        help="Also export enhanced samples; requires --enhance",
    )
    p_chunk.add_argument(
        "--drop-short", action="store_true",
        help="Drop trailing/isolated chunks shorter than --min if they cannot be merged",
    )

    p_chunk.add_argument(
        "-f", "--format", dest="output_format", default=None,
        help="Output audio format (wav, flac, ogg, mp3). Defaults to preserving source format",
    )
    p_chunk.add_argument("--prefix", default=None, help="Output filename prefix")
    p_chunk.add_argument("--source-id", default=None, help="Original track/group identity for dataset splitting")
    p_chunk.add_argument("--no-manifest", action="store_true", help="Do not write manifest.json")
    p_chunk.add_argument("--dry-run", action="store_true", help="Plan chunks without writing audio files")
    p_chunk.add_argument("--json", dest="as_json", action="store_true", help="Print chunk metadata as JSON")

    # ---------------------------------------------------------- enhance-speech
    p_enhance = subparsers.add_parser(
        "enhance-speech", help="Reduce speech recording noise using native spectral gating.",
    )
    p_enhance.add_argument("input", type=Path, help="Input audio file")
    p_enhance.add_argument("-o", "--output", type=Path, required=True, help="New WAV or FLAC file")
    p_enhance.add_argument("--strength", type=float, default=0.6, help="Suppression strength from 0 to 1")
    p_enhance.add_argument("--stationary", action="store_true", help="Use a steady noise estimate")
    p_enhance.add_argument("--noise-profile", type=Path, default=None, help="Noise-only audio; enables stationary processing")

    # ---------------------------------------------------------------- Name_UUID
    p_uuid = subparsers.add_parser(
        "Name_UUID",
        aliases=["name-uuid"],
        help="Rename a file or all files in a folder to unique 22-character alphanumeric UUIDs.",
    )
    p_uuid.add_argument("path", type=Path, help="File or directory path")
    p_uuid.add_argument("--prefix", default="", help="Optional prefix before the 22-character UUID")
    p_uuid.add_argument("--suffix", default="", help="Optional suffix after the 22-character UUID")
    p_uuid.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories")
    p_uuid.add_argument(
        "--ext", "--extensions", dest="extensions", nargs="+", default=None,
        help="Only rename files matching these extensions (e.g. --ext .wav .flac)",
    )
    p_uuid.add_argument("--audio-only", action="store_true", help="Only rename recognized audio files")
    p_uuid.add_argument("--no-mapping", action="store_true", help="Do not save uuid_mapping.json")
    p_uuid.add_argument("--mapping-path", type=Path, default=None, help="Custom path for uuid_mapping.json")
    p_uuid.add_argument("--dry-run", action="store_true", help="Preview renames without modifying files")
    p_uuid.add_argument("--json", dest="as_json", action="store_true", help="Print rename records as JSON")

    # --------------------------------------------------------------- AudioAudit
    p_audit = subparsers.add_parser(
        "AudioAudit",
        aliases=["audio-audit", "audit"],
        help="Audit channel, frequency, bit depth, and HealthCheck (clipping, silence, SNR, upsampling) in one line.",
    )
    p_audit.add_argument("path", type=Path, help="Audio file or directory path")
    p_audit.add_argument(
        "--no-health-check", "--fast", dest="no_health_check", action="store_true",
        help="Header-only mode (skip clipping/silence/SNR/bandwidth HealthCheck)",
    )
    p_audit.add_argument("--clip-threshold", type=float, default=0.999, help="Clipping amplitude cutoff (default: 0.999)")
    p_audit.add_argument("--silence-db", type=float, default=-45.0, help="Silence frame RMS cutoff in dBFS (default: -45.0)")
    p_audit.add_argument("--low-snr-db", type=float, default=15.0, help="Minimum SNR (dB) before warning (default: 15.0)")
    p_audit.add_argument("--only-clipped", action="store_true", help="When scanning a folder, show only clipped files")
    p_audit.add_argument("--only-warnings", action="store_true", help="When scanning a folder, show only files with warnings")
    p_audit.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories")
    p_audit.add_argument("--json", dest="as_json", action="store_true", help="Print full audit info as JSON")

    # ------------------------------------------------------------ musicdetector
    p_music = subparsers.add_parser(
        "musicdetector",
        aliases=["music-detector"],
        help="Detect music and estimate BPM using FFT spectral centroid, ZCR, and onset rhythm.",
    )
    p_music.add_argument("path", type=Path, help="Audio file or directory path")
    p_music.add_argument(
        "--centroid-threshold", type=float, default=1500.0,
        help="Spectral centroid threshold in Hz (default: 1500.0)",
    )
    p_music.add_argument(
        "--zcr-threshold", type=float, default=0.08,
        help="Zero crossing rate threshold in [0.0, 1.0] (default: 0.08)",
    )
    p_music.add_argument(
        "--min-ratio", type=float, default=0.25,
        help="Minimum fraction of active frames crossing thresholds (default: 0.25)",
    )
    p_music.add_argument(
        "--match", choices=["all", "any"], default="all",
        help="Require both centroid & ZCR ('all') or either ('any') to cross threshold (default: all)",
    )
    p_music.add_argument("--frame-ms", type=float, default=40.0, help="FFT frame length in ms (default: 40.0)")
    p_music.add_argument("--hop-ms", type=float, default=20.0, help="Frame hop length in ms (default: 20.0)")
    p_music.add_argument("--silence-db", type=float, default=-45.0, help="Silence RMS cutoff in dBFS (default: -45.0)")
    p_music.add_argument("--no-bpm", action="store_true", help="Disable BPM / rhythmic pulse detection")
    p_music.add_argument("--min-bpm", type=float, default=60.0, help="Minimum BPM to search (default: 60.0)")
    p_music.add_argument("--max-bpm", type=float, default=200.0, help="Maximum BPM to search (default: 200.0)")
    p_music.add_argument(
        "--bpm-confidence", type=float, default=0.35,
        help="Minimum rhythmic confidence in [0, 1] to flag music via BPM (default: 0.35)",
    )
    p_music.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories")
    p_music.add_argument("--details", action="store_true", help="Print spectral centroid, ZCR, BPM, and frame ratios")
    p_music.add_argument("--json", dest="as_json", action="store_true", help="Print full detection metrics as JSON")

    # ------------------------------------------------------------------- manmay
    p_vad = subparsers.add_parser(
        "manmay",
        aliases=["vad"],
        help="Silence-sense VAD using short-time energy (STE) and zero crossing rate (ZCR).",
    )
    p_vad.add_argument("path", type=Path, help="Audio file or directory path")
    p_vad.add_argument("--frame-ms", type=float, default=25.0, help="Frame window in ms (default: 25.0)")
    p_vad.add_argument("--hop-ms", type=float, default=10.0, help="Frame hop in ms (default: 10.0)")
    p_vad.add_argument(
        "--energy-threshold", type=float, default=None,
        help="Explicit linear short-time energy threshold (overrides adaptive floor)",
    )
    p_vad.add_argument(
        "--energy-db", dest="energy_db_threshold", type=float, default=None,
        help="Explicit short-time energy threshold in dBFS (overrides adaptive floor)",
    )
    p_vad.add_argument(
        "--min-energy-db", type=float, default=-45.0,
        help="Minimum adaptive energy floor in dBFS (default: -45.0)",
    )
    p_vad.add_argument(
        "--adaptive-margin-db", type=float, default=10.0,
        help="Adaptive threshold margin above noise floor in dB (default: 10.0)",
    )
    p_vad.add_argument("--zcr-threshold", type=float, default=0.08, help="Unvoiced ZCR edge threshold (default: 0.08)")
    p_vad.add_argument("--max-zcr", type=float, default=0.65, help="Upper ZCR noise guard (default: 0.65)")
    p_vad.add_argument("--min-speech-ms", type=float, default=150.0, help="Minimum voice segment in ms (default: 150.0)")
    p_vad.add_argument("--min-silence-ms", type=float, default=200.0, help="Minimum silence gap in ms (default: 200.0)")
    p_vad.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories")
    p_vad.add_argument("--json", dest="as_json", action="store_true", help="Print VAD segments and metrics as JSON")

    # ---------------------------------------------------------------- DataStats
    p_stats = subparsers.add_parser(
        "DataStats",
        aliases=["data-stats", "stats"],
        help="Dataset stats, manifest integrity, acoustic dedup, hallucination guard, and STS turn analyzer.",
    )
    p_stats.add_argument("path", type=Path, help="Dataset folder or manifest (.csv, .json, .jsonl)")
    p_stats.add_argument("-m", "--manifest", type=Path, default=None, help="Optional manifest path (.csv/.json/.jsonl)")
    p_stats.add_argument("--audio-dir", type=Path, default=None, help="Audio directory for resolving manifest paths")
    p_stats.add_argument("--turns", type=Path, default=None, help="Multi-speaker turns file (.json/.jsonl/.csv) for STS analysis")
    p_stats.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories")
    p_stats.add_argument("--no-dedup", action="store_true", help="Skip exact and near-duplicate fingerprinting")
    p_stats.add_argument("--dup-similarity", type=float, default=0.985, help="Near-duplicate cosine similarity threshold (default: 0.985)")
    p_stats.add_argument("--no-hallucination", action="store_true", help="Skip TTS/STT hallucination & alignment guard")
    p_stats.add_argument("--min-cps", type=float, default=2.5, help="Minimum characters/sec before outlier flag (default: 2.5)")
    p_stats.add_argument("--max-cps", type=float, default=28.0, help="Maximum characters/sec before outlier flag (default: 28.0)")
    p_stats.add_argument("--silence-transcript-pct", type=float, default=80.0, help="Silence %% threshold for hallucinated transcripts (default: 80.0)")
    p_stats.add_argument("--backchannel-max-sec", type=float, default=1.2, help="Max duration (s) to classify overlap as backchannel (default: 1.2)")
    p_stats.add_argument("--window-turns", type=int, default=4, help="STS context window size in turns (default: 4)")
    p_stats.add_argument("--window-stride", type=int, default=2, help="STS context window stride in turns (default: 2)")
    p_stats.add_argument("--json", dest="as_json", action="store_true", help="Print full DataStats report as JSON")

    # ------------------------------------------------------------------ matcher
    p_match = subparsers.add_parser(
        "matcher",
        help="Match lossless audio files (.wav/.flac) against transcripts (.txt/.json/.csv/.jsonl).",
    )
    p_match.add_argument("audio_path", type=Path, help="Audio directory or file (.wav/.flac only by default)")
    p_match.add_argument(
        "transcript_path",
        type=Path,
        help="Transcript directory (.txt/.json/.csv) or manifest file (.csv/.json/.jsonl)",
    )
    p_match.add_argument(
        "--no-recursive",
        action="store_true",
        help="Scan only the top-level directory instead of recursing into subfolders",
    )
    p_match.add_argument(
        "--allow-formats",
        nargs="+",
        default=None,
        help="Override allowed audio extensions (default: .wav .flac)",
    )
    p_match.add_argument(
        "--no-strict-formats",
        action="store_true",
        help="Warn about non-lossless files instead of failing with 'formats not useful'",
    )
    p_match.add_argument(
        "--by-relative-path",
        action="store_true",
        help="Match by relative path without extension (e.g. speaker1/clip_001) to resolve duplicate stems",
    )
    p_match.add_argument(
        "--ignore-case",
        action="store_true",
        help="Perform case-insensitive stem matching",
    )
    p_match.add_argument("--json", dest="as_json", action="store_true", help="Print match report as JSON")

    # ------------------------------------------------------------------- merger
    p_merge = subparsers.add_parser(
        "merger",
        help="Merge (mix) two audio tracks with independent dB/volume controls.",
    )
    p_merge.add_argument("track_a", type=Path, help="Path to first audio track")
    p_merge.add_argument("track_b", type=Path, help="Path to second audio track")
    p_merge.add_argument("-o", "--output", type=Path, required=True, help="Output path for mixed audio")
    p_merge.add_argument("--gain-a-db", type=float, default=0.0, help="Gain adjustment for track A in dB (default: 0.0)")
    p_merge.add_argument("--gain-b-db", type=float, default=0.0, help="Gain adjustment for track B in dB (default: 0.0)")
    p_merge.add_argument("--volume-a", type=float, default=None, help="Linear volume multiplier for track A (>= 0.0)")
    p_merge.add_argument("--volume-b", type=float, default=None, help="Linear volume multiplier for track B (>= 0.0)")
    p_merge.add_argument(
        "--length-mode",
        choices=["longest", "shortest", "first", "second"],
        default="longest",
        help="Output length alignment mode (default: longest)",
    )
    p_merge.add_argument("--offset-b", type=float, default=0.0, help="Delay in seconds before track B starts (default: 0.0)")
    p_merge.add_argument("--no-resample", action="store_true", help="Fail instead of resampling track B on sample-rate mismatch")
    p_merge.add_argument("--no-clip-guard", action="store_true", help="Disable automatic peak attenuation above peak-limit-db")
    p_merge.add_argument("--peak-limit-db", type=float, default=-0.1, help="Peak limit in dBFS when clip guard is enabled (default: -0.1)")
    p_merge.add_argument("-f", "--format", dest="output_format", default=None, help="Output format override (wav, flac, ogg, mp3)")
    p_merge.add_argument("--subtype", default=None, help="Optional libsndfile subtype (e.g. PCM_16, PCM_24)")
    p_merge.add_argument("--overwrite", action="store_true", help="Overwrite output file if it already exists")
    p_merge.add_argument("--json", dest="as_json", action="store_true", help="Print merge summary as JSON")

    # ----------------------------------------------------------------- DataTags
    p_tags = subparsers.add_parser(
        "DataTags",
        aliases=["data-tags", "tags"],
        help="Count bracketed tags ([laugh], [clear-throat], [yawn], etc.) and SSML tags across transcripts.",
    )
    p_tags.add_argument("path", type=Path, help="Transcript file (.txt/.csv/.json/.jsonl/.xml/.ssml) or directory")
    p_tags.add_argument("--no-recursive", action="store_true", help="Scan only the top-level directory")
    p_tags.add_argument("--case-sensitive", action="store_true", help="Treat [Laugh] and [laugh] as separate tag types")
    p_tags.add_argument("--json", dest="as_json", action="store_true", help="Print tag counts as JSON")

    add_dataset_commands(subparsers)
    add_batch_commands(subparsers)
    add_audio_feature_commands(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    feature_status = run_audio_feature_command(args)
    if feature_status is not None:
        return feature_status
    batch_status = run_batch_command(args)
    if batch_status is not None:
        return batch_status
    dataset_status = run_dataset_command(args)
    if dataset_status is not None:
        return dataset_status

    if args.command == "chunker":
        if args.timestamps and args.timestamps_file:
            parser.error("Use either --timestamps (-t) or --timestamps-file, not both.")

        ts_spec = args.timestamps_file if args.timestamps_file is not None else args.timestamps

        try:
            results = chunker(
                args.input,
                output_dir=args.output_dir,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                target_duration=args.target_duration,
                mode=args.mode,
                timestamps=ts_spec,
                enforce_bounds=args.enforce_bounds,
                overlap=args.overlap,
                pad_before=args.pad_before,
                pad_after=args.pad_after,
                pad_before_us=args.pad_before_us,
                pad_after_us=args.pad_after_us,
                pad_mode=args.pad_mode,
                prevent_overlap=not args.allow_overlap,
                fade_us=args.fade_us,
                silence_db=args.silence_db,
                min_silence=args.min_silence,
                frame_ms=args.frame_ms,
                enhance=args.enhance,
                enhance_strength=args.enhance_strength,
                enhance_output=args.enhance_output,
                drop_short=args.drop_short,
                output_format=args.output_format,
                prefix=args.prefix,
                source_id=args.source_id,
                manifest=not args.no_manifest,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps([r.to_dict() for r in results], indent=2))
        else:
            _print_chunk_summary(results, dry_run=args.dry_run)
        return 0

    if args.command == "enhance-speech":
        try:
            result = enhance_speech(
                args.input,
                output_path=args.output,
                strength=args.strength,
                stationary=args.stationary,
                noise_profile=args.noise_profile,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Enhanced {result.duration:.3f}s ({result.sample_rate} Hz, {result.channels} channel(s)) -> {args.output}")
        return 0

    if args.command in ("Name_UUID", "name-uuid"):
        try:
            renamed = Name_UUID(
                args.path,
                prefix=args.prefix,
                suffix=args.suffix,
                recursive=args.recursive,
                extensions=args.extensions,
                audio_only=args.audio_only,
                dry_run=args.dry_run,
                save_mapping=not args.no_mapping,
                mapping_path=args.mapping_path,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps([r.to_dict() for r in renamed], indent=2))
        else:
            _print_rename_summary(renamed, dry_run=args.dry_run)
        return 0

    if args.command in ("AudioAudit", "audio-audit", "audit"):
        try:
            audit_res = AudioAudit(
                args.path,
                health_check=not args.no_health_check,
                clip_threshold=args.clip_threshold,
                silence_db=args.silence_db,
                low_snr_db=args.low_snr_db,
                only_clipped=args.only_clipped,
                only_warnings=args.only_warnings,
                recursive=args.recursive,
                show=not args.as_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            if isinstance(audit_res, AuditResult):
                print(json.dumps(audit_res.to_dict(), indent=2))
            else:
                print(json.dumps([r.to_dict() for r in audit_res], indent=2))
        return 0

    if args.command in ("musicdetector", "music-detector"):
        try:
            music_res = musicdetector(
                args.path,
                centroid_threshold=args.centroid_threshold,
                zcr_threshold=args.zcr_threshold,
                min_music_ratio=args.min_ratio,
                match=args.match,
                frame_ms=args.frame_ms,
                hop_ms=args.hop_ms,
                silence_db=args.silence_db,
                use_bpm=not args.no_bpm,
                min_bpm=args.min_bpm,
                max_bpm=args.max_bpm,
                bpm_confidence_threshold=args.bpm_confidence,
                recursive=args.recursive,
                show=not args.as_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            if isinstance(music_res, MusicDetectionResult):
                print(json.dumps(music_res.to_dict(), indent=2))
            else:
                print(json.dumps([r.to_dict() for r in music_res], indent=2))
        elif args.details:
            items = [music_res] if isinstance(music_res, MusicDetectionResult) else music_res
            for item in items:
                label = item.path.name if item.path else "audio"
                bpm_str = f"{item.bpm:.1f} BPM (conf={item.tempo_confidence:.2f}, beats={len(item.beat_times_sec)})" if item.bpm else "N/A"
                print(
                    f"  [{label}] reason={item.detection_reason} | bpm={bpm_str} | "
                    f"centroid(mean={item.mean_centroid_hz:.1f}Hz, max={item.max_centroid_hz:.1f}Hz) | "
                    f"zcr(mean={item.mean_zcr:.4f}, max={item.max_zcr:.4f}) | "
                    f"music_frames={item.music_frames}/{item.active_frames} ({item.music_frame_ratio * 100:.1f}%)"
                )
        return 0

    if args.command in ("manmay", "vad"):
        try:
            vad_res = manmay(
                args.path,
                frame_ms=args.frame_ms,
                hop_ms=args.hop_ms,
                energy_threshold=args.energy_threshold,
                energy_db_threshold=args.energy_db_threshold,
                min_energy_db=args.min_energy_db,
                adaptive_margin_db=args.adaptive_margin_db,
                zcr_threshold=args.zcr_threshold,
                max_zcr=args.max_zcr,
                min_speech_ms=args.min_speech_ms,
                min_silence_ms=args.min_silence_ms,
                recursive=args.recursive,
                show=not args.as_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            if isinstance(vad_res, VADResult):
                print(json.dumps(vad_res.to_dict(), indent=2))
            else:
                print(json.dumps([r.to_dict() for r in vad_res], indent=2))
        return 0

    if args.command in ("DataStats", "data-stats", "stats"):
        try:
            stats_res = DataStats(
                args.path,
                manifest=args.manifest,
                audio_dir=args.audio_dir,
                turns=args.turns,
                recursive=args.recursive,
                check_duplicates=not args.no_dedup,
                dup_similarity=args.dup_similarity,
                check_hallucinations=not args.no_hallucination,
                min_cps=args.min_cps,
                max_cps=args.max_cps,
                silence_transcript_pct=args.silence_transcript_pct,
                backchannel_max_sec=args.backchannel_max_sec,
                window_turns=args.window_turns,
                window_stride=args.window_stride,
                show=not args.as_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps(stats_res.to_dict(), indent=2))
        return 0

    if args.command == "matcher":
        try:
            match_res = matcher(
                args.audio_path,
                args.transcript_path,
                recursive=not args.no_recursive,
                allowed_formats=tuple(args.allow_formats) if args.allow_formats else (".wav", ".flac"),
                strict_formats=not args.no_strict_formats,
                match_by_relative_path=args.by_relative_path,
                ignore_case=args.ignore_case,
                show=not args.as_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps(match_res.to_dict(), indent=2))
        return 0

    if args.command == "merger":
        try:
            merge_res = merger(
                args.track_a,
                args.track_b,
                args.output,
                gain_a_db=args.gain_a_db,
                gain_b_db=args.gain_b_db,
                volume_a=args.volume_a,
                volume_b=args.volume_b,
                length_mode=args.length_mode,
                offset_b_sec=args.offset_b,
                allow_resample=not args.no_resample,
                prevent_clipping=not args.no_clip_guard,
                peak_limit_db=args.peak_limit_db,
                output_format=args.output_format,
                subtype=args.subtype,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps(merge_res.to_dict(), indent=2))
        else:
            clip_note = (
                f" | clip_guard={merge_res.auto_attenuation_db:.2f}dB"
                if merge_res.clipping_prevented
                else ""
            )
            print(
                f"Merged {merge_res.duration_sec:.3f}s ({merge_res.sample_rate} Hz, "
                f"{merge_res.channels}ch, peak={merge_res.peak_after_limit:.3f}{clip_note}) -> {args.output}"
            )
            for w in merge_res.warnings:
                print(f"  Warning: {w}", file=sys.stderr)
        return 0

    if args.command in ("DataTags", "data-tags", "tags"):
        try:
            tags_res = DataTags(
                args.path,
                recursive=not args.no_recursive,
                case_sensitive=args.case_sensitive,
                show=not args.as_json,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            print(json.dumps(tags_res.to_dict(), indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
