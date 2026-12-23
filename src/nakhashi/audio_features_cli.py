"""Console and JSON entry points for pitch analysis and channel splitting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from nakhashi.channels import split_channels
from nakhashi.pitch import speech_pitch


def add_audio_feature_commands(subparsers) -> None:
    parser = subparsers.add_parser("speech-pitch", aliases=["speech_pitch"], help="Independent-channel speech F0 analysis with optional local pYIN")
    parser.add_argument("input", type=Path)
    parser.add_argument("--channel", default=None, help="Zero-based index, left, right, or all (default)")
    parser.add_argument("--fmin", type=float, default=65.0, help="Minimum F0 in Hz (default: 65)")
    parser.add_argument("--fmax", type=float, default=500.0, help="Maximum F0 in Hz (default: 500)")
    parser.add_argument("--frame-ms", type=float, default=80.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--frame-length", type=int, default=None, help="Frame samples; overrides --frame-ms")
    parser.add_argument("--hop-length", type=int, default=None, help="Hop samples; overrides --hop-ms")
    parser.add_argument("--min-voicing-probability", type=float, default=0.5, help="Voicing threshold, not F0-correctness confidence")
    parser.add_argument("--silence-db", type=float, default=-60.0)
    parser.add_argument("--tuning-hz", type=float, default=440.0, help="A4 tuning reference in Hz")
    parser.add_argument("--min-accepted-frames", type=int, default=3)
    parser.add_argument("--range-percentiles", nargs=2, type=float, default=(10.0, 90.0), metavar=("LOW", "HIGH"))
    parser.add_argument("--no-cents", action="store_true")
    parser.add_argument("--json", dest="as_json", action="store_true")

    parser = subparsers.add_parser("split-channels", aliases=["split_channels"], help="Export original channels as mono WAV/FLAC without mixing")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output-dir", type=Path, default=None)
    parser.add_argument("--format", dest="output_format", choices=["wav", "flac"], default="wav")
    parser.add_argument("--subtype", default=None, help="Explicit libsndfile subtype, e.g. PCM_24, FLOAT, DOUBLE")
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--json", dest="as_json", action="store_true")


def run_audio_feature_command(args) -> int | None:
    if args.command not in {"speech-pitch", "speech_pitch", "split-channels", "split_channels"}:
        return None
    try:
        if args.command in {"speech-pitch", "speech_pitch"}:
            result = speech_pitch(
                args.input, channel=args.channel, fmin=args.fmin, fmax=args.fmax,
                frame_ms=args.frame_ms, hop_ms=args.hop_ms, frame_length=args.frame_length, hop_length=args.hop_length,
                min_voicing_probability=args.min_voicing_probability, silence_db=args.silence_db,
                tuning_hz=args.tuning_hz, min_accepted_frames=args.min_accepted_frames,
                range_percentiles=tuple(args.range_percentiles), include_cents=not args.no_cents,
            )
            if args.as_json:
                print(json.dumps(result.to_dict(), allow_nan=False, ensure_ascii=True))
            else:
                print(f"Speech pitch: {result.sample_rate} Hz input, A4={result.configuration['tuning_hz']:g} Hz; channels analyzed independently")
                for channel in result.channels:
                    summary = channel.summary
                    if summary.status == "ok":
                        print(f"  {channel.label} [index {channel.channel_index}]: median {summary.median_f0_hz:.2f} Hz ~ {summary.note}{summary.octave}; "
                              f"range P{summary.range_percentiles[0]:g}-P{summary.range_percentiles[1]:g} {summary.range_low_hz:.2f}-{summary.range_high_hz:.2f} Hz")
                    else:
                        print(f"  {channel.label} [index {channel.channel_index}]: no reliable pitch ({summary.reason})")
                    print(f"    voiced {summary.voiced_frame_count}/{summary.frame_count}; accepted {summary.accepted_frame_count}/{summary.frame_count} analyzed frames")
                    for warning in channel.warnings:
                        print(f"Warning: channel {channel.channel_index}: {warning}", file=sys.stderr)
                print("Voicing probabilities describe voicing, not whether F0 is correct. Musical labels approximate speech frequency.")
        else:
            results = split_channels(args.input, args.output_dir, output_format=args.output_format, subtype=args.subtype, prefix=args.prefix)
            if args.as_json:
                print(json.dumps([result.to_dict() for result in results], allow_nan=False, ensure_ascii=True))
            else:
                for result in results:
                    # Escape paths for Windows consoles whose codepage is not UTF-8.
                    path = str(result.path).encode(sys.stdout.encoding or "utf-8", errors="backslashreplace").decode(sys.stdout.encoding or "utf-8")
                    print(f"{result.label} [index {result.channel_index}] -> {path} | {result.sample_rate} Hz | {result.num_frames} frames | {result.subtype}")
                    for warning in result.warnings:
                        print(f"Warning: {warning}", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
