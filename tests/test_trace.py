import csv
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_gestures import FPS, hand, moving, pinch

from handctl import app, gestures, mac
from handctl.app import TRACE_COLUMNS, replay, row
from handctl.gestures import Engine, Point


def test_trace_records_the_pinch_the_engine_keeps() -> None:
    engine = Engine()
    for i in range(5):
        engine.update(i / FPS, pinch(0.5))
    wider = pinch(0.5, gap=0.45)  # too wide to start a pinch, close enough to keep one
    engine.update(5 / FPS, wider)
    assert row(5 / FPS, wider, engine, [])[1] == "PINCH"


def record(frames: Sequence[list[Point] | None], path: Path) -> None:
    """Run frames through the engine and write the trace the app would."""
    engine = Engine()
    with path.open("w", newline="") as file:
        trace = csv.writer(file)
        trace.writerow(TRACE_COLUMNS)
        for i, frame in enumerate(frames):
            swipes = engine.update(i / FPS, frame)
            trace.writerow(row(i / FPS, frame, engine, swipes))


def test_a_trace_replays_to_what_was_recorded(tmp_path: Path) -> None:
    right = [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7)
    left = [hand(x=0.9)] * 50 + moving(0.9, 0.6, 7)  # after the lockout
    scroll = [pinch(0.5)] * 4 + [pinch(0.5, gap=0.45)] * 4 + [pinch(0.35, gap=0.45)] * 30
    path = tmp_path / "frames.csv"
    record([*right, None, *left, None, None, *scroll, None], path)

    counts = replay(path)
    assert counts["swipes right"] == (1, 1)
    assert counts["swipes left"] == (1, 1)
    replayed, recorded = counts["seconds scrolling"]
    assert replayed == recorded > 0.5


def test_replay_runs_from_the_command_line_without_camera_or_accessibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "frames.csv"
    record([hand(x=0.6)] * 5 + moving(0.6, 0.9, 7), path)

    def unavailable(*_: object) -> None:
        raise AssertionError("replay must not need the camera or Accessibility")

    monkeypatch.setattr(mac, "can_control", unavailable)
    monkeypatch.setattr(cv2, "VideoCapture", unavailable)
    app.main(["--replay", str(path)])

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["swipes", "right", "1", "1"]


def test_thresholds_can_be_changed_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "frames.csv"
    record([hand(x=0.6)] * 5 + moving(0.6, 0.9, 7), path)  # a swipe of 2 hand sizes
    monkeypatch.setattr(gestures, "SWIPE_DISTANCE", gestures.SWIPE_DISTANCE)  # restored after

    app.main(["--replay", str(path), "--swipe-distance", "3"])

    assert gestures.SWIPE_DISTANCE == 3
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["swipes", "right", "0", "1"]
    assert lines[-1] == "replayed with --swipe-distance 3 --dead-zone 0.3 --scroll-gain 1200"


def test_thresholds_cannot_be_negative() -> None:
    with pytest.raises(SystemExit):
        app.main(["--replay", "frames.csv", "--dead-zone", "-1"])


@pytest.mark.parametrize("contents", [None, "a,b\n1,2\n"])
def test_replay_explains_a_file_that_is_not_a_trace(
    tmp_path: Path, contents: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "frames.csv"
    if contents is not None:
        path.write_text(contents)

    with pytest.raises(SystemExit):
        app.main(["--replay", str(path)])

    assert "--replay:" in capsys.readouterr().err


def test_the_preview_shows_the_dead_zone_while_pinching() -> None:
    engine = Engine()
    for i in range(5):
        engine.update(i / FPS, pinch(0.5))
    assert engine.pose is gestures.Pose.PINCH and engine.anchor is not None
    assert engine.reading is not None
    frame = np.zeros((480, 640, 3), np.uint8)

    app.draw(frame, pinch(0.5), engine, 30.0)

    size = engine.reading.size
    for edge in (-1, 1):  # a line across the frame at each edge of the dead zone
        y = int((engine.anchor + edge * gestures.DEAD_ZONE * size) * 480)
        assert frame[y, 600].any()
