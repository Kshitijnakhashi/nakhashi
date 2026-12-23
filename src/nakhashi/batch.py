"""Sequential resumable processing with immutable, atomically published outputs."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import traceback
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from nakhashi.audit import AudioAudit
from nakhashi.checkpoint import atomic_json, contained, fingerprint, job_lock, same_content, sync_directory
from nakhashi.chunker import chunker
from nakhashi.enhance import enhance_speech
from nakhashi.io import PathLike, probe_audio
from nakhashi.records import _AUDIO_SUFFIXES

BATCH_SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_value(value: Any, *, configuration: bool = False) -> Any:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item, configuration=configuration) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item, configuration=configuration) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if configuration:
            raise ValueError("Processing settings must contain finite numbers.")
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"Settings/results must be JSON-compatible, got {type(value).__name__}")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _source_id(path: Path) -> str:
    return hashlib.sha256(os.path.normcase(str(path.resolve())).encode()).hexdigest()


def read_batch_state(path: PathLike) -> dict[str, Any]:
    target = Path(path)
    if target.is_dir():
        target /= "batch_state.json"
    state = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("kind") != "nakhashi_batch" or state.get("schema_version") != BATCH_SCHEMA_VERSION:
        raise ValueError("Unrecognized or unsupported batch checkpoint schema.")
    if not isinstance(state.get("job_id"), str) or not isinstance(state.get("files"), dict):
        raise ValueError("Invalid batch checkpoint: missing job identity or file records.")
    for key, entry in state["files"].items():
        if not isinstance(entry, dict) or entry.get("status") not in {"pending", "running", "completed", "failed"}:
            raise ValueError("Invalid batch file status.")
        if _source_id(Path(entry["source"])) != key:
            raise ValueError("Checkpoint source identity does not match its path.")
        if entry.get("source_id") != key or not isinstance(entry.get("attempts"), int) or entry["attempts"] < 0:
            raise ValueError("Invalid checkpoint source identity or attempt counter.")
    return state


def _options(function: Callable, supplied: Mapping | None, reserved: set[str]) -> dict[str, Any]:
    values = dict(supplied or {})
    signature = inspect.signature(function)
    invalid = set(values) & reserved
    unknown = set(values) - set(signature.parameters)
    if invalid or unknown:
        raise ValueError(f"Unsupported batch {function.__name__} options: {sorted(invalid | unknown)}")
    defaults = {name: parameter.default for name, parameter in signature.parameters.items()
                if name not in reserved and parameter.default is not inspect.Parameter.empty}
    return _json_value({**defaults, **values}, configuration=True)


def _configuration(audit: bool, enhance: bool, chunk: bool, audit_options, enhancement_options, chunk_options) -> dict:
    from nakhashi import __version__
    config = {
        "library_version": __version__, "pipeline_version": 1,
        "audit": bool(audit), "enhance": bool(enhance), "chunk": bool(chunk),
        "audit_options": _options(AudioAudit, audit_options, {"path", "show", "recursive", "only_clipped", "only_warnings"}),
        "enhancement_options": _options(enhance_speech, enhancement_options, {"audio", "output_path"}),
        "chunk_options": _options(chunker, chunk_options, {"audio", "output_dir", "manifest", "dry_run", "prefix", "source_id", "enhance", "enhance_output"}),
        "resources": {},
    }
    for options, key in ((config["enhancement_options"], "noise_profile"), (config["chunk_options"], "timestamps")):
        raw = options.get(key)
        if isinstance(raw, str) and Path(raw).is_file():
            path = Path(raw).resolve()
            options[key] = str(path)
            identity = fingerprint(path)
            identity.pop("mtime_ns", None)
            config["resources"][str(path)] = identity
    return config


def _discover(inputs: PathLike | Sequence[PathLike], root: Path, recursive: bool) -> list[Path]:
    if isinstance(inputs, (str, Path)):
        source = Path(inputs).resolve()
        if source.is_dir():
            if source.is_relative_to(root):
                raise ValueError("Input directory must be outside the batch output directory.")
            candidates = []
            for directory, names, files in os.walk(source):
                current = Path(directory)
                marker = current / "batch_state.json"
                if marker.is_file():
                    try:
                        generated = json.loads(marker.read_text(encoding="utf-8")).get("kind") == "nakhashi_batch"
                    except (OSError, ValueError, AttributeError):
                        generated = False
                    if generated:
                        names[:] = []
                        continue
                names[:] = [name for name in names if not (current / name).resolve().is_relative_to(root)] if recursive else []
                candidates.extend((current / name).resolve() for name in files if Path(name).suffix.lower() in _AUDIO_SUFFIXES)
            return sorted({path for path in candidates if not path.is_relative_to(root)})
        candidates = [source]
    else:
        candidates = [Path(path).resolve() for path in inputs]
    if any(path.is_relative_to(root) for path in candidates):
        raise ValueError("Explicit inputs must not include generated batch outputs.")
    return sorted(set(candidates))


def _output_problem(root: Path, entry: dict, job_id: str) -> str | None:
    outputs = entry.get("outputs")
    if not outputs or not isinstance(entry.get("result"), dict):
        return "output_inventory_missing"
    try:
        generation = contained(root, entry["generation"])
        owner = json.loads((generation / ".owner.json").read_text(encoding="utf-8"))
        if owner != {"job_id": job_id, "source_id": entry["source_id"]}:
            return "output_ownership_invalid"
        for output in outputs:
            path = contained(root, output["path"])
            if not path.is_relative_to(generation):
                return "output_path_invalid"
            if not path.is_file():
                return f"output_missing: {output['path']}"
            if not same_content(output["fingerprint"], fingerprint(path)):
                return f"output_changed_or_invalid: {output['path']}"
            if output["kind"] == "json":
                json.loads(path.read_text(encoding="utf-8"))
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "output_missing_or_invalid"


def _process_file(source: Path, stage: Path, final: Path, source_id: str, config: dict, caption: str | None) -> dict:
    """Reuse single-file APIs; every write stays in a private staging directory."""
    audit = AudioAudit(source, show=False, **config["audit_options"]).to_dict() if config["audit"] else None
    enhanced = None
    enhanced_path = None
    if config["enhance"]:
        enhanced = enhance_speech(source, stage / "enhanced.wav", **config["enhancement_options"])
        enhanced_path = str(final / "enhanced.wav")
    clips = []
    if config["chunk"]:
        chunks = chunker(enhanced if enhanced is not None else source, stage / "chunks",
                         prefix="clip", source_id=source_id, manifest=False, **config["chunk_options"])
        for item in chunks:
            row = item.to_dict()
            relative = item.path.relative_to(stage)
            row.update(path=str(final / relative), source=str(source), source_id=source_id)
            row["metrics"] = AudioAudit(item.path, show=False, **config["audit_options"]).to_dict() if config["audit"] else None
            if row["metrics"]:
                row["metrics"]["path"] = row["path"]
            if caption is not None:
                row["caption"] = caption
                row["caption_scope"] = "supplied_for_source"
            clips.append(row)
        atomic_json(stage / "chunks_manifest.json", {"source": str(source), "source_id": source_id, "chunks": clips})
    else:
        media = stage / "enhanced.wav" if enhanced is not None else source
        metrics = (AudioAudit(media, show=False, **config["audit_options"]).to_dict()
                   if config["audit"] and enhanced is not None else audit)
        if metrics is not None:
            metrics = {**metrics, "path": enhanced_path or str(source)}
        row = {"path": enhanced_path or str(source), "source": str(source), "source_id": source_id,
               "metrics": metrics, "start_sec": 0.0, "end_sec": probe_audio(media).duration}
        if caption is not None:
            row["caption"] = caption
        clips.append(row)
    return _json_value({"source": str(source), "source_id": source_id, "audit": audit,
                        "enhanced_path": enhanced_path, "clips": clips, "configuration": config})


@dataclass(frozen=True)
class BatchResult:
    state_path: Path
    counts: dict[str, int]
    processed: int
    skipped: int
    interrupted: bool
    actions: tuple[dict[str, Any], ...]
    report_path: Path | None = None
    report_error: dict[str, str] | None = None
    dry_run: bool = False

    @property
    def exit_code(self) -> int:
        if self.dry_run and not self.interrupted:
            return 0
        return 130 if self.interrupted else 2 if self.counts["failed"] or self.report_error else 0

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "state_path": str(self.state_path),
                "report_path": str(self.report_path) if self.report_path else None,
                "actions": list(self.actions), "exit_code": self.exit_code}


def batch_process(
    inputs: PathLike | Sequence[PathLike],
    output_dir: PathLike,
    *,
    audit: bool = True,
    enhance: bool = False,
    chunk: bool = True,
    audit_options: Mapping[str, Any] | None = None,
    enhancement_options: Mapping[str, Any] | None = None,
    chunk_options: Mapping[str, Any] | None = None,
    captions: Mapping[PathLike, str] | None = None,
    report: bool = False,
    review_thresholds: Mapping[str, float] | None = None,
    retry_failed: bool = False,
    recursive: bool = True,
    dry_run: bool = False,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> BatchResult:
    """Audit/enhance/chunk independent files, checkpointing every transition.

    Full content SHA-256 + byte size identify changes, not filenames or mtimes.
    Completed outputs are fully rehashed on resume. Changes create immutable new
    generations; existing audio is never replaced. OS locking serializes callers.
    Failed files require retry_failed=True unless their input/configuration changed.
    Ctrl+C returns exit_code=130 with the current file pending for retry.
    Dry runs only read/fingerprint and explain actions; they never write or process.
    """
    root = Path(output_dir).resolve()
    state_path = root / "batch_state.json"
    config = _configuration(audit, enhance, chunk, audit_options, enhancement_options, chunk_options)
    config_hash = _digest(config)
    from nakhashi.review import ReviewThresholds
    review_limits = asdict(ReviewThresholds(**dict(review_thresholds or {}))) if report or review_thresholds is not None else None
    paths = _discover(inputs, root, recursive)
    caption_map = {str(Path(path).resolve()): text for path, text in (captions or {}).items()}
    if any(not isinstance(text, str) for text in caption_map.values()):
        raise ValueError("Supplied captions must be strings.")
    actions = []
    processed = skipped = 0
    interrupted = False
    report_path = None
    report_error = None
    selected = {_source_id(path) for path in paths}

    def emit(event: dict) -> None:
        if progress is not None:
            progress(event)
        else:
            print(f"[{event['status']}] {event['source']}: {', '.join(event.get('reasons', []))}", file=sys.stderr)

    with (nullcontext() if dry_run else job_lock(root)):
        state = read_batch_state(state_path) if state_path.exists() else {
            "kind": "nakhashi_batch", "schema_version": BATCH_SCHEMA_VERSION,
            "job_id": uuid.uuid4().hex, "created_at": _now(), "files": {}, "reports": [],
            "output_policy": "immutable_generations_never_replace_audio",
            "output_root": str(root),
            "fingerprint_policy": "sha256-full-v1: every byte plus size; mtime is informational",
        }
        state.update(configuration=config, configuration_hash=config_hash, library_version=config["library_version"],
                     selected_sources=sorted(selected), updated_at=_now(), interrupted=False)
        if review_limits is not None:
            state["review_thresholds"] = review_limits
        for path in paths:
            key = _source_id(path)
            state["files"].setdefault(key, {"source": str(path), "source_id": key, "status": "pending", "attempts": 0})
        if not dry_run:
            atomic_json(state_path, state)
        active = None
        try:
            for path in paths:
                key = _source_id(path)
                entry = state["files"].get(key)
                problem = None
                try:
                    identity = fingerprint(path)
                except (OSError, ValueError) as exc:
                    identity = None
                    problem = f"input_unreadable: {exc}"
                reasons = []
                if not entry.get("configuration_hash") and entry.get("attempts", 0) == 0:
                    reasons.append("new_input")
                else:
                    if not same_content(entry.get("fingerprint"), identity):
                        reasons.append("input_changed")
                    if entry.get("configuration_hash") != config_hash:
                        reasons.append("configuration_changed")
                    if entry["status"] in ("running", "pending"):
                        reasons.append("interrupted" if entry["status"] == "running" else "pending")
                    elif entry["status"] == "completed":
                        output_problem = _output_problem(root, entry, state["job_id"])
                        if output_problem:
                            reasons.append(output_problem)
                    elif entry["status"] == "failed" and retry_failed:
                        reasons.append("retry_failed")
                if problem and entry["status"] != "failed":
                    reasons.append(problem)
                caption = caption_map.get(str(path), entry.get("caption"))
                if caption is not None:
                    entry["caption"] = caption
                    for clip in entry.get("result", {}).get("clips", []):
                        clip["caption"] = caption
                        clip["caption_scope"] = "supplied_for_source"
                action = "process" if reasons else "skip"
                reasons = reasons or ["failed_not_retried" if entry["status"] == "failed" else "completed_valid"]
                event = {"source": str(path), "source_id": key, "action": action, "status": "planned" if dry_run else action, "reasons": reasons,
                         "operations": [name for name in ("audit", "enhance", "chunk") if config[name]], "configuration_hash": config_hash}
                actions.append(event)
                emit(event)
                if dry_run:
                    continue
                if action == "skip":
                    skipped += 1
                    continue
                active = entry
                entry.update(status="running", attempts=entry["attempts"] + 1,
                             fingerprint=identity, configuration=config, configuration_hash=config_hash,
                             library_version=config["library_version"], reasons=reasons, error=None, started_at=_now(), output_root=str(root))
                relative = f"artifacts/{key}/run-{entry['attempts']:06d}"
                entry["generation"] = relative
                entry["staging"] = f".staging/{key}-{entry['attempts']:06d}"
                atomic_json(state_path, state)
                stage = contained(root, entry["staging"])
                final = contained(root, relative)
                try:
                    if identity is None:
                        raise OSError(problem)
                    if stage.exists() or final.exists():
                        raise FileExistsError("Attempt destination already exists; existing outputs are protected.")
                    stage.mkdir(parents=True, exist_ok=False)
                    atomic_json(stage / ".owner.json", {"job_id": state["job_id"], "source_id": key})
                    result = _process_file(path, stage, final, key, config, caption)
                    atomic_json(stage / "result.json", result)
                    required_media = [clip["path"] for clip in result.get("clips", [])]
                    if result.get("enhanced_path"):
                        required_media.append(result["enhanced_path"])
                    for raw_media in required_media:
                        media = Path(raw_media)
                        if media.is_relative_to(final) and not (stage / media.relative_to(final)).is_file():
                            raise ValueError(f"Expected generated output is missing: {media.name}")
                    inventory = []
                    for generated in sorted(stage.rglob("*")):
                        if not generated.is_file():
                            continue
                        kind = "audio" if generated.suffix.lower() in _AUDIO_SUFFIXES else "json"
                        if kind == "audio":
                            info = probe_audio(generated)
                            if info.num_frames <= 0:
                                raise ValueError(f"Generated audio is empty: {generated.name}")
                        else:
                            json.loads(generated.read_text(encoding="utf-8"))
                        # Windows _commit/fsync requires a writable descriptor.
                        with generated.open("r+b") as stream:
                            os.fsync(stream.fileno())
                        inventory.append({"path": str((final / generated.relative_to(stage)).relative_to(root)),
                                          "kind": kind, "fingerprint": fingerprint(generated)})
                    for directory in sorted((item for item in stage.rglob("*") if item.is_dir()), key=lambda item: len(item.parts), reverse=True):
                        sync_directory(directory)
                    sync_directory(stage)
                    if not same_content(identity, fingerprint(path)):
                        raise OSError("Input changed during processing; outputs were not published.")
                    for resource, expected in config["resources"].items():
                        if not same_content(expected, fingerprint(Path(resource))):
                            raise OSError(f"Settings resource changed during processing: {resource}")
                    final.parent.mkdir(parents=True, exist_ok=True)
                    if final.exists():
                        raise FileExistsError(f"Refusing to replace existing output: {final}")
                    os.rename(stage, final)
                    sync_directory(final.parent)
                    sync_directory(final.parent.parent)
                    sync_directory(stage.parent)
                    entry.update(status="completed", result=result, outputs=inventory, finished_at=_now(), error=None)
                    processed += 1
                except Exception as exc:
                    entry.update(status="failed", error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}, finished_at=_now())
                atomic_json(state_path, state)
                emit({"source": str(path), "status": entry["status"], "reasons": [entry["error"]["message"]] if entry.get("error") else []})
                active = None
            if not dry_run:
                state["updated_at"] = _now()
                atomic_json(state_path, state)
                if report:
                    try:
                        from nakhashi.review import review_report
                        state.pop("report_error", None)
                        number = len(state["reports"]) + 1
                        report_path = contained(root, f"reviews/review-{number:06d}.html")
                        while report_path.exists():
                            number += 1
                            report_path = contained(root, f"reviews/review-{number:06d}.html")
                        review_report(state_path, report_path, thresholds=review_limits)
                        state["reports"].append(str(report_path.relative_to(root)))
                        atomic_json(state_path, state)
                    except Exception as exc:
                        report_error = {"type": type(exc).__name__, "message": str(exc)}
                        state["report_error"] = report_error
                        atomic_json(state_path, state)
        except KeyboardInterrupt:
            interrupted = True
            if not dry_run:
                if active is not None and active["status"] == "running":
                    active.update(status="pending", error={"type": "KeyboardInterrupt", "message": "Interrupted; eligible for retry."})
                state.update(interrupted=True, updated_at=_now())
                atomic_json(state_path, state)
        counts = {status: sum(entry["status"] == status for key, entry in state["files"].items() if key in selected)
                  for status in ("pending", "running", "completed", "failed")}
        if dry_run and report:
            report_path = root / "reviews" / f"review-{len(state['reports']) + 1:06d}.html"
    return BatchResult(state_path, counts, processed, skipped, interrupted, tuple(actions), report_path, report_error, dry_run)
