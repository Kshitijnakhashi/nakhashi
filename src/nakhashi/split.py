"""Reproducible dataset splits that keep related audio in the same partition."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nakhashi.io import PathLike, load_audio, probe_audio
from nakhashi.records import RecordInput, load_records, write_json_files
from nakhashi.stats import _acoustic_fingerprint, _find_duplicates


@dataclass(frozen=True)
class DatasetSplitResult:
    records: tuple[dict[str, Any], ...]
    group_count: int
    counts: dict[str, int]
    duration_sec: dict[str, float]
    target_ratios: dict[str, float]
    actual_ratios: dict[str, float]
    relations: tuple[dict[str, str], ...]
    warnings: tuple[str, ...]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        assignments = {row["path"]: row["split"] for row in self.records}
        return dict(records=list(self.records), group_count=self.group_count, counts=self.counts,
                    duration_sec=self.duration_sec, target_ratios=self.target_ratios,
                    actual_ratios=self.actual_ratios, relations=list(self.relations),
                    warnings=list(self.warnings), seed=self.seed,
                    known_relation_crossings=sum(assignments[link["path_a"]] != assignments[link["path_b"]] for link in self.relations))


def dataset_split(
    data: RecordInput,
    output_dir: PathLike | None = None,
    *,
    audio_dir: PathLike | None = None,
    train: float = 0.8,
    validation: float = 0.1,
    test: float = 0.1,
    seed: int = 42,
    detect_near_duplicates: bool = True,
    duplicate_similarity: float = 0.985,
    duplicate_pairs: Sequence[tuple[PathLike, PathLike]] = (),
) -> DatasetSplitResult:
    """Group source tracks and transitive duplicate links, then split by duration.

    Accepts a folder, CSV/JSON/JSONL manifest, or records with ``path`` and optional
    ``source``, ``source_id``, ``track_id`` or ``group_id``. All clips from the same
    source stay together, including overlapping chunks and originals. Exact file
    duplicates are always grouped; acoustic near-duplicate matching is optional
    and approximate. External duplicate_pairs can supply stronger detectors.

    Seeded greedy allocation approximates duration ratios while keeping groups
    intact. Writes train/validation/test JSON manifests and split_report.json only
    when output_dir is given. Audio files are never copied or moved.
    """
    targets = {"train": train, "validation": validation, "test": test}
    if any(not math.isfinite(value) or value < 0 for value in targets.values()) or not math.isclose(sum(targets.values()), 1.0, abs_tol=1e-8):
        raise ValueError("Split ratios must be finite, non-negative, and sum to 1.")
    if not math.isfinite(duplicate_similarity) or not 0 < duplicate_similarity <= 1:
        raise ValueError("duplicate_similarity must be in (0, 1].")
    records = load_records(data, audio_dir)
    if not records:
        raise ValueError("Dataset contains no audio records.")
    paths = [Path(row["path"]) for row in records]
    by_path = {path: i for i, path in enumerate(paths)}
    parent = list(range(len(records)))
    relations: list[dict[str, str]] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int, reason: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            relations.append({"path_a": str(paths[a]), "path_b": str(paths[b]), "reason": reason})

    seen_keys: dict[tuple[str, str], int] = {}
    without_lineage = 0
    durations: list[float] = []
    fingerprints: list[tuple[Path, float, np.ndarray | None]] = []
    for index, (row, path) in enumerate(zip(records, paths)):
        duration = probe_audio(path).duration
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Cannot split empty or invalid audio: {path}")
        durations.append(duration)
        keys = [("source", str(path))]
        if row.get("source"):
            keys.append(("source", row["source"]))
        for name in ("source_id", "track_id", "group_id"):
            if row.get(name) not in (None, ""):
                keys.append((name, str(row[name])))
        if len(keys) == 1:
            without_lineage += 1
        for key in keys:
            if key in seen_keys:
                union(index, seen_keys[key], key[0])
            else:
                seen_keys[key] = index
        fingerprint = None
        if detect_near_duplicates:
            audio = load_audio(path)
            fingerprint = _acoustic_fingerprint(audio.samples, audio.sample_rate)
        fingerprints.append((path, duration, fingerprint))

    exact, near = _find_duplicates(fingerprints, dup_similarity=duplicate_similarity)
    for group in exact:
        for path in group[1:]:
            union(by_path[group[0]], by_path[path], "exact_duplicate")
    for pair in near:
        union(by_path[pair.path_a], by_path[pair.path_b], "near_duplicate")
    for pair in duplicate_pairs:
        if isinstance(pair, (str, Path)) or len(pair) != 2:
            raise ValueError("Each duplicate pair must contain exactly two audio paths.")
        a, b = pair
        def resolve_pair(raw: PathLike) -> Path:
            path = Path(raw)
            candidates = [path.resolve()]
            if audio_dir is not None:
                candidates.insert(0, (Path(audio_dir) / path).resolve())
            if isinstance(data, (str, Path)):
                origin = Path(data)
                candidates.insert(0, ((origin if origin.is_dir() else origin.parent) / path).resolve())
            result = next((candidate for candidate in candidates if candidate in by_path), None)
            if result is None:
                raise ValueError(f"Duplicate pair references a file outside this dataset: {raw}")
            return result
        union(by_path[resolve_pair(a)], by_path[resolve_pair(b)], "provided_duplicate")

    groups: dict[int, list[int]] = {}
    for index in range(len(records)):
        groups.setdefault(find(index), []).append(index)
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda group: -sum(durations[i] for i in group))
    total = sum(durations)
    actual = {name: 0.0 for name in targets}
    counts = {name: 0 for name in targets}
    enabled = [name for name, ratio in targets.items() if ratio > 0]
    for group in ordered:
        split = max(enabled, key=lambda name: total * targets[name] - actual[name])
        identity = "\n".join(str(paths[i]) for i in sorted(group))
        group_id = hashlib.sha256(identity.encode()).hexdigest()[:16]
        for index in group:
            records[index].update(split=split, group_id=group_id, duration_sec=durations[index])
            counts[split] += 1
            actual[split] += durations[index]

    warnings: list[str] = []
    if without_lineage:
        warnings.append(f"{without_lineage} record(s) have no source lineage; undetected related recordings may cross splits.")
    if detect_near_duplicates:
        warnings.append("Acoustic near-duplicate detection is approximate; review large groups and supply source IDs.")
    for name in enabled:
        if not counts[name]:
            warnings.append(f"Requested {name} split is empty because whole groups could not fill every partition.")
    result = DatasetSplitResult(tuple(records), len(groups), counts, actual, targets,
                                {name: actual[name] / total for name in targets}, tuple(relations), tuple(warnings), seed)
    if output_dir is not None:
        payloads = {f"{name}.json": [row for row in records if row["split"] == name] for name in targets}
        payloads["split_report.json"] = result.to_dict()
        write_json_files(output_dir, payloads)
    return result
