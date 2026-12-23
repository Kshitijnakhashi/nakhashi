"""CLI integration for splitting, music chunking and caption audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nakhashi.beat import beat_chunker
from nakhashi.caption import caption_audit
from nakhashi.records import load_records, write_json_files
from nakhashi.split import dataset_split


def add_dataset_commands(subparsers) -> None:
    p_split = subparsers.add_parser("dataset-split", aliases=["dataset_split"], help="Split datasets while keeping source tracks and duplicates together")
    p_split.add_argument("path", type=Path, help="Dataset folder or CSV/JSON/JSONL manifest")
    p_split.add_argument("-o", "--output-dir", type=Path, default=None, help="Write split manifests and report")
    p_split.add_argument("--audio-dir", type=Path, default=None)
    p_split.add_argument("--train", type=float, default=0.8)
    p_split.add_argument("--validation", type=float, default=0.1)
    p_split.add_argument("--test", type=float, default=0.1)
    p_split.add_argument("--seed", type=int, default=42)
    p_split.add_argument("--no-near-duplicates", action="store_true", help="Keep exact checks, skip approximate acoustic matching")
    p_split.add_argument("--duplicate-similarity", type=float, default=0.985)
    p_split.add_argument("--duplicate-pairs", type=Path, default=None, help="JSON list of [path_a, path_b] duplicate links")
    p_split.add_argument("--json", dest="as_json", action="store_true")

    p_beat = subparsers.add_parser("beat-chunker", aliases=["beat_chunker"], help="Create duration-bounded clips at beats or supplied downbeats")
    p_beat.add_argument("input", type=Path)
    p_beat.add_argument("-o", "--output-dir", type=Path, default=None)
    p_beat.add_argument("--min", dest="min_duration", default="2s")
    p_beat.add_argument("--max", dest="max_duration", default="30s")
    p_beat.add_argument("--target", dest="target_duration", default=None)
    p_beat.add_argument("--min-confidence", type=float, default=0.35)
    p_beat.add_argument("--alignment", choices=["beat", "bar"], default="beat")
    p_beat.add_argument("--downbeats-file", type=Path, default=None, help="JSON list of downbeat timestamps for bar alignment")
    p_beat.add_argument("--fallback", choices=["fixed", "error"], default="fixed")
    p_beat.add_argument("--source-id", default=None)
    p_beat.add_argument("--fade-us", type=float, default=0.0)
    p_beat.add_argument("--format", dest="output_format", choices=["wav", "flac"], default="wav")
    p_beat.add_argument("--dry-run", action="store_true")
    p_beat.add_argument("--json", dest="as_json", action="store_true")

    p_caption = subparsers.add_parser("caption-audit", aliases=["caption_audit"], help="Review native signal evidence without loading models")
    p_caption.add_argument("path", type=Path, help="Audio file, or dataset manifest/folder for batch review")
    p_caption.add_argument("caption", nargs="?", help="Description for a single clip; batches use caption/description/text fields")
    p_caption.add_argument("--audio-dir", type=Path, default=None)
    p_caption.add_argument("--window-duration", type=float, default=10.0)
    p_caption.add_argument("--mismatch-threshold", type=float, default=0.15)
    p_caption.add_argument("--match-threshold", type=float, default=0.30)
    p_caption.add_argument("--vocal-margin", type=float, default=0.08)
    p_caption.add_argument("-o", "--output", type=Path, default=None, help="Write a new JSON audit report")
    p_caption.add_argument("--json", dest="as_json", action="store_true")


def run_dataset_command(args: argparse.Namespace) -> int | None:
    if args.command not in {"dataset-split", "dataset_split", "beat-chunker", "beat_chunker", "caption-audit", "caption_audit"}:
        return None
    try:
        if args.command in ("dataset-split", "dataset_split"):
            pairs = json.loads(args.duplicate_pairs.read_text(encoding="utf-8")) if args.duplicate_pairs else []
            result = dataset_split(
                args.path, args.output_dir, audio_dir=args.audio_dir,
                train=args.train, validation=args.validation, test=args.test, seed=args.seed,
                detect_near_duplicates=not args.no_near_duplicates,
                duplicate_similarity=args.duplicate_similarity, duplicate_pairs=pairs,
            )
            if args.as_json:
                print(json.dumps(result.to_dict()))
            else:
                print(f"Split {len(result.records)} clips in {result.group_count} groups: {result.counts}")
                for warning in result.warnings:
                    print(f"Warning: {warning}")
        elif args.command in ("beat-chunker", "beat_chunker"):
            downbeats = json.loads(args.downbeats_file.read_text(encoding="utf-8")) if args.downbeats_file else None
            result = beat_chunker(
                args.input, args.output_dir, min_duration=args.min_duration,
                max_duration=args.max_duration, target_duration=args.target_duration,
                min_confidence=args.min_confidence, alignment=args.alignment,
                downbeats=downbeats, fallback=args.fallback, source_id=args.source_id,
                fade_us=args.fade_us, output_format=args.output_format, dry_run=args.dry_run,
            )
            if args.as_json:
                print(json.dumps(result.to_dict()))
            else:
                print(f"{'Planned' if args.dry_run else 'Created'} {len(result.chunks)} music chunks ({result.boundary_source})")
                if result.fallback_reason:
                    print(f"Fallback: {result.fallback_reason}")
        else:
            if args.output is not None and args.output.exists():
                raise FileExistsError(f"Output file already exists: {args.output}")
            records = [{"path": str(args.path), "caption": args.caption}] if args.caption is not None else load_records(args.path, args.audio_dir)
            if not records:
                raise ValueError("No captions to audit.")
            results = []
            for row in records:
                caption = next((row[key] for key in ("caption", "description", "text") if row.get(key)), None)
                if not caption:
                    raise ValueError(f"Missing caption for {row['path']}")
                results.append(caption_audit(
                    row["path"], caption, window_duration=args.window_duration,
                    mismatch_threshold=args.mismatch_threshold, match_threshold=args.match_threshold,
                    vocal_margin=args.vocal_margin,
                ))
            payload = results[0].to_dict() if args.caption is not None else [result.to_dict() for result in results]
            if args.output is not None:
                write_json_files(args.output.parent, {args.output.name: payload})
            if args.as_json:
                print(json.dumps(payload))
            else:
                for result in results:
                    print(f"{result.path}: {result.status} | confidence={result.confidence:.2f} (uncalibrated) | {', '.join(result.reasons) or 'no review flags'}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
