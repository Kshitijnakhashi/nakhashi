"""Tests for nakhashi.timeparse."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nakhashi.timeparse import TimeRange, parse_duration, parse_timestamp, parse_timestamps


def test_parse_timestamp_units_and_clock() -> None:
    assert parse_timestamp(0) == 0.0
    assert parse_timestamp(12.5) == 12.5
    assert parse_timestamp("500us") == pytest.approx(0.0005)
    assert parse_timestamp("500µs") == pytest.approx(0.0005)
    assert parse_timestamp("250ms") == pytest.approx(0.25)
    assert parse_timestamp("2s") == 2.0
    assert parse_timestamp("6m") == 360.0
    assert parse_timestamp("1.5h") == 5400.0
    assert parse_timestamp("01:30") == 90.0
    assert parse_timestamp("01:02:03.5") == pytest.approx(3723.5)
    assert parse_duration("6min") == 360.0


def test_parse_timestamp_invalid() -> None:
    for bad in [-1, "-5s", "", "abc", "1:2:3:4", True]:
        with pytest.raises(ValueError):
            parse_timestamp(bad)  # type: ignore[arg-type]


def test_parse_timestamps_strings_and_iterables() -> None:
    ranges = parse_timestamps("0:00-0:15, 0:20-1:05|speaker2")
    assert ranges == [
        TimeRange(0.0, 15.0, None),
        TimeRange(20.0, 65.0, "speaker2"),
    ]

    from_tuples = parse_timestamps([(0.0, 2.5), ("5s", "10.5s", "clip_b")])
    assert from_tuples == [
        TimeRange(0.0, 2.5, None),
        TimeRange(5.0, 10.5, "clip_b"),
    ]

    from_dicts = parse_timestamps([{"start": "0:01", "end": "0:04", "label": "intro"}])
    assert from_dicts == [TimeRange(1.0, 4.0, "intro")]


def test_parse_timestamps_files(tmp_path: Path) -> None:
    csv_file = tmp_path / "cuts.csv"
    csv_file.write_text("start,end,label\n0:00,0:03,intro\n0:05,0:10,main\n", encoding="utf-8")
    assert parse_timestamps(csv_file) == [
        TimeRange(0.0, 3.0, "intro"),
        TimeRange(5.0, 10.0, "main"),
    ]

    json_file = tmp_path / "cuts.json"
    json_file.write_text(
        json.dumps([{"start": "1s", "end": "4s", "label": "a"}, ["5s", "9s"]]),
        encoding="utf-8",
    )
    assert parse_timestamps(json_file) == [
        TimeRange(1.0, 4.0, "a"),
        TimeRange(5.0, 9.0, None),
    ]

    txt_file = tmp_path / "cuts.txt"
    txt_file.write_text("# comment\n0:00-0:02.5|first\n3, 6, second\n", encoding="utf-8")
    assert parse_timestamps(txt_file) == [
        TimeRange(0.0, 2.5, "first"),
        TimeRange(3.0, 6.0, "second"),
    ]
