"""Flexible timestamp, duration, and range parsers for nakhashi."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union

TimeValue = Union[int, float, str]

_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(us|µs|μs|ms|s|sec|secs|m|min|mins|h|hr|hrs)?\s*$",
    re.IGNORECASE,
)

_UNIT_MULTIPLIERS: dict[str, float] = {
    "": 1.0,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
}


@dataclass(frozen=True)
class TimeRange:
    """A half-open time interval [start, end) in seconds with an optional label."""

    start: float
    end: float
    label: str | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"Timestamp start cannot be negative: {self.start}")
        if self.end <= self.start:
            raise ValueError(f"Timestamp end ({self.end}) must be greater than start ({self.start})")

    @property
    def duration(self) -> float:
        return self.end - self.start


def parse_timestamp(value: TimeValue) -> float:
    """Parse a timestamp or duration into seconds.

    Supported formats:
      - Numeric seconds: 12, 12.5
      - Unit strings: "500us", "250ms", "12.5s", "6m", "1.5h"
      - Clock strings: "MM:SS", "MM:SS.fff", "HH:MM:SS", "HH:MM:SS.fff"
    """
    if isinstance(value, bool):
        raise ValueError(f"Invalid timestamp value: {value!r}")

    if isinstance(value, (int, float)):
        val = float(value)
        if val < 0 or val != val:  # reject negative or NaN
            raise ValueError(f"Timestamp must be a non-negative number, got {value!r}")
        return val

    if not isinstance(value, str):
        raise ValueError(f"Unsupported timestamp type {type(value).__name__}: {value!r}")

    text = value.strip()
    if not text:
        raise ValueError("Empty timestamp string")

    if ":" in text:
        parts = text.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid clock timestamp '{text}'. Use MM:SS or HH:MM:SS.")
        try:
            nums = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Invalid clock timestamp '{text}'") from exc
        if any(n < 0 for n in nums):
            raise ValueError(f"Clock timestamp cannot contain negative components: '{text}'")
        if len(nums) == 2:
            minutes, seconds = nums
            return minutes * 60.0 + seconds
        hours, minutes, seconds = nums
        return hours * 3600.0 + minutes * 60.0 + seconds

    match = _UNIT_RE.match(text)
    if not match:
        raise ValueError(
            f"Cannot parse timestamp '{text}'. Expected seconds, unit string (e.g. '500us', '200ms', '6m'), "
            f"or clock string (e.g. '01:23.5')."
        )

    number = float(match.group(1))
    unit = (match.group(2) or "").lower()
    if number < 0:
        raise ValueError(f"Timestamp cannot be negative: '{text}'")
    return number * _UNIT_MULTIPLIERS[unit]


# Semantic alias for readability in duration parameters
parse_duration = parse_timestamp


def _parse_range_string(item: str) -> TimeRange:
    """Parse a single range string like '0:00-0:15' or '0:00-0:15|intro'."""
    text = item.strip()
    label: str | None = None
    if "|" in text:
        text, raw_label = text.split("|", 1)
        label = raw_label.strip() or None
        text = text.strip()

    # Support "start-end", "start..end", or "start to end"
    if ".." in text:
        start_str, end_str = text.split("..", 1)
    elif "-" in text:
        start_str, end_str = text.split("-", 1)
    else:
        raise ValueError(
            f"Invalid timestamp range '{item}'. Expected 'START-END' (e.g. '0:00-0:15' or '2.5-10.0')."
        )

    return TimeRange(
        start=parse_timestamp(start_str),
        end=parse_timestamp(end_str),
        label=label,
    )


def _load_timestamps_file(path: Path) -> list[TimeRange]:
    """Load timestamp ranges from a .csv, .json, or .txt file."""
    if not path.is_file():
        raise FileNotFoundError(f"Timestamps file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"JSON timestamps file '{path}' must contain a list of ranges.")
        return parse_timestamps(data)

    if suffix == ".csv":
        ranges: list[TimeRange] = []
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"CSV timestamps file '{path}' is empty.")
            fields = {name.strip().lower(): name for name in reader.fieldnames}
            start_col = fields.get("start") or fields.get("start_sec") or fields.get("start_time")
            end_col = fields.get("end") or fields.get("end_sec") or fields.get("end_time")
            label_col = fields.get("label") or fields.get("name") or fields.get("id")
            if not start_col or not end_col:
                raise ValueError(
                    f"CSV timestamps file '{path}' must have 'start' and 'end' columns. "
                    f"Found: {reader.fieldnames}"
                )
            for row in reader:
                s_val = (row.get(start_col) or "").strip()
                e_val = (row.get(end_col) or "").strip()
                if not s_val and not e_val:
                    continue
                lbl = (row.get(label_col) or "").strip() if label_col else None
                ranges.append(TimeRange(parse_timestamp(s_val), parse_timestamp(e_val), lbl or None))
        return ranges

    # Plain text file: one range per line, comments starting with # ignored
    ranges = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "-" in line or ".." in line:
            ranges.append(_parse_range_string(line))
        elif "," in line:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                raise ValueError(f"Invalid line in '{path}': {raw_line!r}")
            lbl = parts[2] if len(parts) >= 3 and parts[2] else None
            ranges.append(TimeRange(parse_timestamp(parts[0]), parse_timestamp(parts[1]), lbl))
        else:
            raise ValueError(f"Cannot parse line in '{path}': {raw_line!r}")
    return ranges


TimestampSpec = Union[
    str,
    Path,
    Iterable[Union[TimeRange, str, Sequence[TimeValue], Mapping[str, object]]],
]


def parse_timestamps(spec: TimestampSpec) -> list[TimeRange]:
    """Parse timestamps from a string, file path, or Python iterable into TimeRanges.

    Examples:
      - "0:00-0:15, 0:20-1:05"
      - ["0:00-0:15", "0:20-1:05|speaker2"]
      - [(0.0, 15.0), (20.0, 65.0, "intro")]
      - [{"start": "0:00", "end": "0:15", "label": "clip1"}]
      - Path("cuts.csv") / Path("cuts.json") / Path("cuts.txt")
    """
    if isinstance(spec, Path):
        return _load_timestamps_file(spec)

    if isinstance(spec, str):
        stripped = spec.strip()
        if not stripped:
            return []
        # Check if string is an existing file path
        possible_path = Path(stripped)
        if possible_path.suffix.lower() in {".csv", ".json", ".txt"} and possible_path.is_file():
            return _load_timestamps_file(possible_path)
        tokens = [tok.strip() for tok in re.split(r"[,;\n]+", stripped) if tok.strip()]
        return [_parse_range_string(tok) for tok in tokens]

    ranges: list[TimeRange] = []
    for item in spec:
        if isinstance(item, TimeRange):
            ranges.append(item)
        elif isinstance(item, str):
            for tok in re.split(r"[,;\n]+", item):
                tok = tok.strip()
                if tok:
                    ranges.append(_parse_range_string(tok))
        elif isinstance(item, Mapping):
            start = item.get("start", item.get("start_sec"))
            end = item.get("end", item.get("end_sec"))
            if start is None or end is None:
                raise ValueError(f"Timestamp dict must contain 'start' and 'end': {item!r}")
            label = item.get("label", item.get("name"))
            ranges.append(
                TimeRange(
                    start=parse_timestamp(start),  # type: ignore[arg-type]
                    end=parse_timestamp(end),  # type: ignore[arg-type]
                    label=str(label) if label is not None else None,
                )
            )
        elif isinstance(item, Sequence):
            if len(item) not in (2, 3):
                raise ValueError(f"Timestamp tuple/list must have 2 or 3 items, got {item!r}")
            label = str(item[2]) if len(item) == 3 and item[2] is not None else None
            ranges.append(TimeRange(parse_timestamp(item[0]), parse_timestamp(item[1]), label))
        else:
            raise ValueError(f"Unsupported timestamp entry: {item!r}")

    return ranges
