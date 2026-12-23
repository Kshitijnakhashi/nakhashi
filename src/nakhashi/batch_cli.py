"""CLI for resumable batches and offline HTML review."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from nakhashi.batch import batch_process
from nakhashi.review import review_report


def add_batch_commands(subparsers) -> None:
    parser = subparsers.add_parser("batch", aliases=["batch-process", "batch_process"],
                                  help="Resume sequential audit/enhancement/chunking with durable checkpoints")
    parser.add_argument("inputs", nargs="+", type=Path, help="One directory or an explicit file list")
    parser.add_argument("-o", "--output-dir", required=True, type=Path, help="Persistent job directory")
    parser.add_argument("--config", type=Path, help="JSON processing settings")
    parser.add_argument("--no-audit", dest="audit", action="store_false", default=None)
    parser.add_argument("--enhance", action="store_true", default=None, help="Native NumPy speech noise reduction")
    parser.add_argument("--no-chunk", dest="chunk", action="store_false", default=None)
    parser.add_argument("--min", dest="min_duration", default=None)
    parser.add_argument("--max", dest="max_duration", default=None)
    parser.add_argument("--mode", choices=["auto", "silence", "fixed", "timestamps"], default=None)
    parser.add_argument("--enhance-strength", type=float, default=None)
    parser.add_argument("--captions", type=Path, help="JSON mapping of source paths to supplied captions")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--no-recursive", action="store_true")
    parser.add_argument("--report", action="store_true", help="Build a new offline HTML review report")
    parser.add_argument("--thresholds", type=Path, help="JSON review thresholds")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", dest="as_json", action="store_true")

    parser = subparsers.add_parser("review-report", aliases=["review_report"], help="Build searchable HTML from saved results without processing audio")
    parser.add_argument("results", nargs="+", type=Path, help="Batch checkpoints/job directories or existing manifests")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, help="JSON threshold settings")
    parser.add_argument("--replace", action="store_true", help="Rebuild only a report owned by the same results/job")
    parser.add_argument("--json", dest="as_json", action="store_true")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def run_batch_command(args) -> int | None:
    if args.command not in {"batch", "batch-process", "batch_process", "review-report", "review_report"}:
        return None
    try:
        if args.command in {"review-report", "review_report"}:
            result = review_report(args.results, args.output, thresholds=_read(args.thresholds), replace=args.replace)
            code = 0
        else:
            config = _read(args.config) or {}
            allowed = {"audit", "enhance", "chunk", "audit_options", "enhancement_options", "chunk_options"}
            if not isinstance(config, dict) or set(config) - allowed:
                raise ValueError(f"Config accepts only {sorted(allowed)}")
            if args.config:
                for section, field in (("chunk_options", "timestamps"), ("enhancement_options", "noise_profile")):
                    raw = config.get(section, {}).get(field)
                    if isinstance(raw, str):
                        resource = args.config.parent / raw
                        if resource.is_file():
                            config[section][field] = str(resource.resolve())
            for name in ("audit", "enhance", "chunk"):
                if getattr(args, name) is not None:
                    config[name] = getattr(args, name)
            chunk_options = dict(config.get("chunk_options", {}))
            for name in ("min_duration", "max_duration", "mode"):
                if getattr(args, name) is not None:
                    chunk_options[name] = getattr(args, name)
            config["chunk_options"] = chunk_options
            if args.enhance_strength is not None:
                config.setdefault("enhancement_options", {})["strength"] = args.enhance_strength
            captions = _read(args.captions)
            if captions is not None:
                captions = {str((args.captions.parent / key).resolve()): value for key, value in captions.items()}
            result = batch_process(
                args.inputs[0] if len(args.inputs) == 1 else args.inputs,
                args.output_dir, **config, captions=captions, report=args.report,
                review_thresholds=_read(args.thresholds), retry_failed=args.retry_failed,
                recursive=not args.no_recursive, dry_run=args.dry_run,
            )
            code = result.exit_code
        if args.as_json:
            # Escaped JSON remains valid on Windows consoles using a legacy code page.
            print(json.dumps(result.to_dict(), ensure_ascii=True, allow_nan=False))
        else:
            print(json.dumps(result.to_dict(), ensure_ascii=True, indent=2))
        return code
    except KeyboardInterrupt:
        print("Interrupted; the last durable checkpoint is preserved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
