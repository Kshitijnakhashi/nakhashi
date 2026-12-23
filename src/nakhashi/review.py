"""Offline static HTML review of saved results; never decodes/processes audio."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from nakhashi.checkpoint import atomic_text
from nakhashi.io import PathLike
from nakhashi.records import _read_manifest


@dataclass(frozen=True)
class ReviewThresholds:
    clipping_pct: float = 0.5
    silence_pct: float = 95.0
    min_snr_db: float = 15.0
    min_duration_sec: float = 0.0
    flag_upsampled: bool = True
    flag_dual_mono: bool = True

    def __post_init__(self):
        for key in ("clipping_pct", "silence_pct", "min_snr_db", "min_duration_sec"):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"Review threshold {key} must be finite.")
        if not 0 <= self.clipping_pct <= 100 or not 0 <= self.silence_pct <= 100 or self.min_duration_sec < 0:
            raise ValueError("Percentage thresholds must be in [0,100]; minimum duration must be non-negative.")


@dataclass(frozen=True)
class ReviewReportResult:
    path: Path
    counts: dict[str, int]
    thresholds: dict[str, Any]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"path": str(self.path), "counts": self.counts,
                "thresholds": self.thresholds, "warnings": list(self.warnings)}


def _number(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _flags(metrics: Mapping, row: Mapping, thresholds: ReviewThresholds) -> list[str]:
    reasons = []
    for key, limit, direction, label in (
        ("clipping_pct", thresholds.clipping_pct, "high", "Estimated clipping"),
        ("silence_pct", thresholds.silence_pct, "high", "Estimated silence"),
        ("snr_db", thresholds.min_snr_db, "low", "Estimated SNR"),
        ("duration_sec", thresholds.min_duration_sec, "low", "Duration"),
    ):
        value = _number(metrics.get(key, row.get(key)))
        if value is not None and ((direction == "high" and value >= limit) or (direction == "low" and value < limit)):
            unit = "dB" if key == "snr_db" else "s" if key == "duration_sec" else "%"
            reasons.append(f"{label} {value:g} {unit} {'≥' if direction == 'high' else '<'} review threshold {limit:g} {unit}")
    if thresholds.flag_upsampled and metrics.get("is_upsampled") is True:
        reasons.append("Estimated bandwidth suggests upsampling")
    if thresholds.flag_dual_mono and metrics.get("is_dual_mono") is True:
        reasons.append("Channels appear to be dual mono (heuristic)")
    # Preserve non-metric flags while allowing configurable thresholds to replace
    # the fixed thresholds baked into old AudioAudit warning strings.
    for warning in metrics.get("warnings", []) or []:
        if warning not in {"clipping", "flat_top_clipping", "silent", "low_snr", "upsampled", "dual_mono"}:
            reasons.append(str(warning))
    extra = row.get("review_flags", row.get("reasons", [])) or []
    reasons.extend([extra] if isinstance(extra, str) else map(str, extra))
    return list(dict.fromkeys(reasons))


def _resolve(raw: Any, base: Path) -> Path | None:
    if raw is None or str(raw) == "":
        return None
    path = Path(str(raw))
    if path.is_absolute():
        return path.resolve()
    candidates = [base / path, Path.cwd() / path]
    # Older chunk manifests stored 'chunks/clip.wav' beside chunks/manifest.json.
    if path.parts and path.parts[0] == base.name:
        candidates.append(base.parent / path)
    return next((candidate.resolve() for candidate in candidates if candidate.is_file()), candidates[0].resolve())


def _collect(source: Path, visited: set[Path] | None = None) -> tuple[list[dict], list[str], dict[str, int]]:
    rows: list[dict] = []
    identities = []
    outcomes = {status: 0 for status in ("pending", "running", "completed", "failed", "saved")}
    visited = set(visited or ())
    if source in visited:
        raise ValueError("Cyclic saved batch summary reference.")
    visited.add(source)
    paths = sorted(p for p in source.rglob("*") if p.name in {"batch_state.json", "manifest.json", "metadata.csv", "metadata.json", "metadata.jsonl"}) if source.is_dir() else [source]
    # A job root has its own authoritative state; do not double count generated manifests.
    if source.is_dir() and (source / "batch_state.json").is_file():
        paths = [source / "batch_state.json"]
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8")) if path.suffix.lower() == ".json" else None
        if isinstance(payload, dict) and payload.get("state_path") and "files" not in payload:
            collected, owners, counts = _collect(_resolve(payload["state_path"], path.parent), visited)
            rows.extend(collected)
            identities.extend(owners)
            for key, count in counts.items():
                outcomes[key] += count
            continue
        if isinstance(payload, dict) and payload.get("kind") == "nakhashi_batch":
            from nakhashi.batch import read_batch_state
            state = read_batch_state(path)
            identities.append("batch:" + state["job_id"])
            for entry in state["files"].values():
                status = entry["status"]
                outcomes[status] += 1
                result = entry.get("result", {}) if status == "completed" else {}
                if status != "completed":
                    rows.append({"path": entry["source"], "source": entry["source"], "status": status,
                                 "error": entry.get("error"), "caption": entry.get("caption"),
                                 "provenance": {key: entry.get(key) for key in ("configuration", "library_version", "reasons", "attempts")},
                                 "record_type": "source", "base": path.parent})
                    continue
                clips = result.get("clips", [])
                missing_outputs = [f"Missing output: {item['path']}" for item in entry.get("outputs", [])
                                   if not (path.parent / item["path"]).is_file()]
                for raw in clips:
                    row = dict(raw)
                    media = _resolve(row.get("path"), path.parent)
                    original_root = Path(entry.get("output_root", state.get("output_root", path.parent)))
                    if media is not None and media.is_relative_to(original_root):
                        media = path.parent / media.relative_to(original_root)
                    row.update(path=str(media) if media else None, status=status, record_type="clip", base=path.parent,
                               output_warnings=missing_outputs,
                               provenance={key: entry.get(key) for key in ("configuration", "library_version", "reasons", "attempts")})
                    rows.append(row)
                # Retain source health evidence even if a clip could not be emitted.
                if result.get("audit") or not clips:
                    rows.append({"path": entry["source"], "source": entry["source"], "status": status,
                                 "metrics": result.get("audit"), "caption": entry.get("caption"),
                                 "review_flags": ["No chunks were produced"] if not clips and entry.get("configuration", {}).get("chunk") else [],
                                 "provenance": result.get("configuration"), "record_type": "source", "base": path.parent})
        else:
            identities.append("manifest:" + str(path.resolve()))
            if isinstance(payload, dict) and "path" in payload:
                manifest_rows = [payload]
            else:
                manifest_rows = _read_manifest(path)
            for raw in manifest_rows:
                row = dict(raw)
                row.setdefault("status", "saved")
                row.update(base=path.parent, record_type="clip")
                rows.append(row)
                outcomes[row["status"] if row["status"] in outcomes else "saved"] += 1
    return rows, identities, outcomes


def _media(path: Path | None, output: Path) -> tuple[str | None, str | None]:
    if path is None:
        return None, "Media path unavailable"
    try:
        relative = os.path.relpath(path, output.parent).replace(os.sep, "/")
    except ValueError:
        return None, "Media is on another drive; move the report onto the media drive to make a relative link"
    link = quote(relative, safe="/")
    return link, None if path.is_file() else "Missing media/output file"


_CSS = """
:root{color-scheme:light dark;font:16px system-ui;line-height:1.5}body{max-width:1160px;margin:32px auto;padding:0 20px;background:#101923;color:#e7eef4}h1{font-size:2rem}a{color:#82caff;overflow-wrap:anywhere}.muted{color:#b6c4d1}header,.controls,article,.summary{background:#1a2735;border:1px solid #32465a;border-radius:12px;padding:20px;margin-bottom:18px}.summary{display:flex;gap:24px;flex-wrap:wrap}.controls{display:flex;gap:14px;flex-wrap:wrap}input,select{padding:10px;background:#101923;color:inherit;border:1px solid #789;border-radius:6px}input{flex:1;min-width:200px}article{border-left:5px solid #5aab86}article[data-kind=failure]{border-left-color:#fa8b8b}article[data-kind=quality],article[data-kind=missing]{border-left-color:#f1c663}h2,h3{margin-top:0}.badge{font-size:.85rem;background:#33485b;padding:3px 9px;border-radius:6px}audio{width:min(100%,600px);display:block;margin:12px 0}dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}dt{font-size:.85rem;color:#b6c4d1}dd{margin:0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#101923;padding:14px;border-radius:6px}p{overflow-wrap:anywhere}[hidden]{display:none!important}.warning{color:#ffdb87}.caption{font-style:italic}
"""
_JS = """
const search=document.getElementById('search'),filter=document.getElementById('filter');
function apply(){let shown=0;document.querySelectorAll('article').forEach(card=>{const kind=filter.value;const match=(kind==='all'||(kind==='review'?card.dataset.kind!=='ok':kind==='quality'?card.dataset.quality==='true':card.dataset.kind===kind))&&card.textContent.toLowerCase().includes(search.value.toLowerCase());card.hidden=!match;if(match)shown++;});document.getElementById('visible').textContent=shown+' visible items';}
search.addEventListener('input',apply);filter.addEventListener('change',apply);
document.querySelectorAll('audio').forEach(player=>player.addEventListener('error',()=>{player.parentElement.querySelector('.playback-warning').hidden=false;}));apply();
"""


def review_report(
    results: PathLike | Sequence[PathLike | Mapping[str, Any]],
    output_path: PathLike,
    *,
    thresholds: ReviewThresholds | Mapping[str, Any] | None = None,
    replace: bool = False,
    title: str = "nakhashi review report",
) -> ReviewReportResult:
    """Build self-contained HTML from checkpoints/manifests, without audio processing.

    Media stays external and uses relative, URL-encoded links. Keep the report and
    media's relative directory layout when moving them. Different Windows drives
    cannot be represented by relative URLs and are reported explicitly.
    Replacing an HTML file requires replace=True and a matching report owner.
    """
    output = Path(output_path).resolve()
    if output.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Review report output must be .html or .htm.")
    limits = thresholds if isinstance(thresholds, ReviewThresholds) else ReviewThresholds(**dict(thresholds or {}))
    rows = []
    identities = []
    outcomes = {status: 0 for status in ("pending", "running", "completed", "failed", "saved")}
    inputs = [results] if isinstance(results, (str, Path)) else results
    for item in inputs:
        if isinstance(item, Mapping):
            rows.append({**item, "base": Path.cwd(), "record_type": item.get("record_type", "clip")})
            identities.append("inline:" + str(_resolve(item.get("path", item.get("source")), Path.cwd())))
            status = item.get("status", "saved")
            outcomes[status if status in outcomes else "saved"] += 1
        else:
            collected, owners, counts = _collect(Path(item).resolve())
            rows.extend(collected)
            identities.extend(owners)
            for key, count in counts.items():
                outcomes[key] += count
    owner = hashlib.sha256(json.dumps(sorted(set(identities))).encode()).hexdigest()
    marker = f"<!-- nakhashi-review-v1 owner={owner} -->"
    if output.exists():
        if not replace:
            raise FileExistsError(f"Report already exists; use replace=True to rebuild an owned report: {output}")
        with output.open(encoding="utf-8") as stream:
            if stream.readline().rstrip("\n") != marker:
                raise PermissionError("Refusing to replace HTML not owned by this report source/job.")
    counts = {**outcomes, "items": len(rows), "clips": 0, "quality_flags": 0, "missing_media": 0, "review_items": 0}
    counts["sources"] = len({str(_resolve(row.get("source", row.get("path")), row.get("base", Path.cwd()))) for row in rows})
    cards = []
    warnings = []
    durations = []
    for row in rows:
        base = row.get("base", Path.cwd())
        media = _resolve(next((row[key] for key in ("path", "audio_filepath", "audio_path", "file", "filename") if row.get(key)), None), base)
        source = _resolve(row.get("source"), base)
        metrics = row.get("metrics") or row.get("audit") or row
        if not isinstance(metrics, Mapping):
            metrics = {}
        reasons = _flags(metrics, row, limits)
        status = str(row.get("status", "saved"))
        link, warning = _media(media, output)
        output_warnings = row.get("output_warnings", [])
        if warning:
            warnings.append(f"{media or 'Unknown media'}: {warning}")
            counts["missing_media"] += 1
        if row.get("record_type") == "clip":
            counts["clips"] += 1
        if reasons:
            counts["quality_flags"] += 1
        kind = "failure" if status == "failed" else status if status in {"pending", "running"} else "missing" if warning or output_warnings else "quality" if reasons else "ok"
        counts["review_items"] += kind != "ok"
        label = media.name if media is not None else "Media unavailable"
        flags_html = "".join(f"<li>{html.escape(reason)}</li>" for reason in reasons)
        error = row.get("error")
        error_html = f"<h4>Processing error</h4><pre>{html.escape(json.dumps(error, ensure_ascii=False, indent=2))}</pre>" if error else ""
        caption = row.get("caption", row.get("description", row.get("text")))
        caption_label = "Supplied source caption" if row.get("caption_scope") == "supplied_for_source" else "Caption"
        caption_html = f'<p class="caption">{caption_label}: {html.escape(str(caption))}</p>' if caption is not None else '<p class="muted">Caption unavailable</p>'
        playback = ""
        if link is not None:
            href = html.escape(link, quote=True)
            mime = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".aac": "audio/aac", ".flac": "audio/flac"}.get(media.suffix.lower())
            if mime and not warning:
                playback = f'<audio controls preload="none" src="{href}">Your browser cannot play this audio.</audio><p class="playback-warning warning" hidden>Browser playback failed. Open the audio file in an audio application.</p>'
            else:
                playback = '<p class="warning">Browser playback is unavailable for this file. Use the file link.</p>'
            playback += f'<p><a href="{href}">Open audio file</a></p>'
        available = []
        for key, label_text, unit in (
            ("duration_sec", "Duration", "s"), ("sample_rate", "Sample rate", "Hz"),
            ("channels", "Channels", "channels"), ("bit_depth", "Bit depth", "bits"),
            ("clipping_pct", "Estimated clipping", "%"), ("silence_pct", "Estimated silence", "%"),
            ("hard_clip_pct", "Estimated hard clipping", "%"), ("flat_top_clip_pct", "Estimated flat-top clipping", "%"),
            ("snr_db", "Estimated SNR", "dB"), ("effective_sample_rate", "Estimated effective sample rate", "Hz"),
        ):
            value = _number(metrics.get(key, row.get(key)))
            display = f"{value:g} {unit}" if value is not None else "Unavailable"
            available.append(f"<div><dt>{label_text}</dt><dd>{display}</dd></div>")
        for key, label_text in (("format", "Format"), ("subtype", "Encoding subtype"), ("channel_type", "Channel layout"), ("clip_type", "Estimated clipping pattern")):
            value = metrics.get(key, row.get(key))
            display = html.escape(str(value)) if value is not None else "Unavailable"
            available.append(f"<div><dt>{label_text}</dt><dd>{display}</dd></div>")
        duration = _number(metrics.get("duration_sec", row.get("duration_sec")))
        if duration is not None and row.get("record_type") == "clip":
            durations.append(duration)
        provenance = {"source_recording": str(source) if source else "Unavailable", "start_sec": row.get("start_sec"),
                      "end_sec": row.get("end_sec"), "source_id": row.get("source_id"),
                      "processing": row.get("provenance", row.get("configuration", "Unavailable"))}
        start = row.get("start_sec")
        end = row.get("end_sec")
        timestamp = f"{start if start is not None else 'Unavailable'} → {end if end is not None else 'Unavailable'} s"
        record_type = html.escape(str(row.get("record_type", "clip")))
        cards.append(f'<article data-kind="{kind}" data-quality="{str(bool(reasons)).lower()}"><h3>{html.escape(label)} <span class="badge">{record_type}</span> <span class="badge">{html.escape(status)}</span> <span class="badge">{kind}</span></h3>'
                     f'<p class="muted">{html.escape(str(media or "Media unavailable"))}</p>{caption_html}<p>Source timestamps: {html.escape(timestamp)}</p>{playback}')
        if warning:
            cards[-1] += f'<p class="warning">{html.escape(warning)}</p>'
        cards[-1] += ''.join(f'<p class="warning">{html.escape(str(message))}</p>' for message in output_warnings)
        cards[-1] += f'<ul>{flags_html}</ul>{error_html}<dl>{"".join(available)}</dl><details><summary>Source and processing provenance</summary><pre>{html.escape(json.dumps(provenance, ensure_ascii=False, indent=2, default=str))}</pre></details></article>'
    known_duration = f"{sum(durations):g} s across {len(durations)} clips with known duration" if durations else "Unavailable"
    summary = "".join(f"<div><strong>{value}</strong><br>{key.replace('_', ' ')}</div>" for key, value in counts.items())
    rendered = f'''{marker}
<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' file:;"><title>{html.escape(title)}</title><style>{_CSS}</style></head>
<body><header><h1>{html.escape(title)}</h1><p>Processing failures, quality flags, and missing media are separate review categories. Heuristic measurements are estimates; unavailable values are never treated as zero.</p><p>Known clip duration: {html.escape(known_duration)}</p></header><section class="summary">{summary}</section>
<section class="controls"><label for="search">Search</label><input id="search" type="search" placeholder="Filename, caption, source, reason or error"><label for="filter">Filter</label><select id="filter"><option value="all">All items</option><option value="review">Needs review</option><option value="failure">Processing failures</option><option value="quality">Audio quality flags</option><option value="missing">Missing media</option><option value="pending">Pending</option><option value="running">Running</option><option value="ok">No flags</option></select><span id="visible" aria-live="polite"></span></section>
<details><summary>Review thresholds and report provenance</summary><pre>{html.escape(json.dumps({"thresholds": asdict(limits), "sources": identities}, ensure_ascii=False, indent=2))}</pre><p>Thresholds apply to saved metrics only. Audio was not reprocessed. Keep the relative report/media layout when moving this report. Browser codec support varies; file links remain available.</p></details>
<main>{''.join(cards) if cards else '<p>No saved audio items were found.</p>'}</main><script>{_JS}</script></body></html>'''
    atomic_text(output, rendered, replace=replace)
    return ReviewReportResult(output, counts, asdict(limits), tuple(warnings))
