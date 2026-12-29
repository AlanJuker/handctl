"""The camera loop: frames → MediaPipe hand landmarks → gestures → macOS events."""

import argparse
import csv
import sys
import time
import urllib.request
from collections.abc import Sequence
from math import dist
from pathlib import Path
from typing import Protocol

import cv2
import mediapipe as mp
from cv2.typing import MatLike
from mediapipe.tasks.python import BaseOptions, vision

from handctl import gestures, mac

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)
MODEL = Path.home() / ".cache" / "handctl" / "hand_landmarker.task"
TUNABLE = {  # flag → constant in gestures.py, so thresholds can be tried without editing code
    "swipe-distance": ("SWIPE_DISTANCE", "hand sizes a swipe must cross"),
    "dead-zone": ("DEAD_ZONE", "hand sizes a pinch can drift without scrolling"),
    "scroll-gain": ("SCROLL_GAIN", "scroll pixels per second per hand size past the dead zone"),
}
TRACE_COLUMNS = [
    "t", "seen", "pose", "palm_x", "palm_y", "size", "pinch_gap", "scroll_speed", "swipe"
]  # fmt: skip

Frame = MatLike


class Landmark(Protocol):
    x: float  # 0 to 1 across the frame
    y: float  # 0 to 1 down the frame


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="handctl", description="Scroll and switch desktops with hand gestures."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print actions instead of doing them"
    )
    parser.add_argument(
        "--invert-scroll", action="store_true", help="if scrolling goes the wrong way"
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument(
        "--trace",
        type=Path,
        metavar="CSV",
        help="write each frame's pose, palm position and speed to a CSV (numbers only, no images)",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        metavar="CSV",
        help="run a --trace recording through the gesture engine and compare, without the camera",
    )
    for flag, (name, meaning) in TUNABLE.items():
        default = getattr(gestures, name)
        parser.add_argument(
            f"--{flag}",
            type=non_negative,
            default=default,
            metavar="N",
            help=f"{meaning} (default: {default:g})",
        )
    args = parser.parse_args(argv)
    for flag, (name, _) in TUNABLE.items():
        setattr(gestures, name, getattr(args, flag.replace("-", "_")))

    if args.replay:
        try:
            counts = replay(args.replay)
        except (OSError, ValueError) as error:
            parser.error(f"--replay: {error}")
        print(f"{'':18}{'replayed':>10}{'recorded':>10}")
        for label, (replayed, recorded) in counts.items():
            print(f"{label:18}{replayed:>10.0f}{recorded:>10.0f}")
        used = (f"--{flag} {getattr(gestures, name):g}" for flag, (name, _) in TUNABLE.items())
        print("replayed with", " ".join(used))
        return

    if not args.dry_run and not mac.can_control():
        sys.exit(
            "macOS won't accept the scroll and key events yet. Allow the app you run this from "
            "(Terminal, iTerm or VS Code) in System Settings → Privacy & Security → Accessibility, "
            "restart it, and run handctl again. Or try --dry-run first."
        )
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit(
            "Couldn't open the camera. Allow the app you run this from in System Settings → "
            "Privacy & Security → Camera, or pick another one with --camera."
        )

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    engine = gestures.Engine()
    scroller = None if args.dry_run else mac.Scroller().start()
    sign = -1 if args.invert_scroll else 1
    trace_file = args.trace.open("w", newline="") if args.trace else None
    trace = csv.writer(trace_file) if trace_file else None
    if trace:
        trace.writerow(TRACE_COLUMNS)
    start, last_ms, fps, shown_speed = time.monotonic(), -1, 0.0, 0.0
    print("Open palm: swipe sideways to switch desktops. Pinch: move up or down to scroll.")
    print("Press q in the preview window, or Ctrl+C here, to quit.")
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)  # a mirror: moving right moves right on screen
                t = time.monotonic() - start
                if last_ms >= 0:  # frames per second, smoothed from the first reading on
                    now_fps = 1 / max(t - last_ms / 1000, 1e-3)
                    fps = 0.9 * fps + 0.1 * now_fps if fps else now_fps
                last_ms = max(int(t * 1000), last_ms + 1)  # MediaPipe needs increasing timestamps
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms
                )
                hand = points(result.hand_landmarks[0], frame) if result.hand_landmarks else None

                swipes = engine.update(t, hand)
                for swipe in swipes:
                    print(swipe, flush=True)
                    if not args.dry_run:
                        mac.switch_desktop(swipe.direction)
                if scroller:
                    scroller.target = sign * engine.scroll_speed
                if round(engine.scroll_speed, -2) != shown_speed:  # print changes, in 100s
                    shown_speed = round(engine.scroll_speed, -2)
                    print(f"scroll {shown_speed:+.0f} px/s", flush=True)
                if trace:
                    trace.writerow(row(t, hand, engine, swipes))

                draw(frame, hand, engine, fps)
                cv2.imshow("handctl", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        except KeyboardInterrupt:  # Ctrl+C in the terminal quits like q, without a traceback
            pass
        finally:
            if scroller:
                scroller.target = 0.0
            if trace_file:
                trace_file.close()
            camera.release()
            cv2.destroyAllWindows()


def non_negative(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, not {text}")
    return value


def replay(path: Path) -> dict[str, tuple[float, float]]:
    """Feed a trace's readings to a fresh engine, with the current constants.

    Returns (replayed, recorded) for each count, so a tuning change shows up next to the recording.
    """
    engine = gestures.Engine()
    counts = {label: [0.0, 0.0] for label in ("swipes right", "swipes left", "seconds scrolling")}
    names = {1: "swipes right", -1: "swipes left"}
    last: tuple[float, float, float] | None = None  # (time, replayed speed, recorded speed)
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if missing := [c for c in TRACE_COLUMNS if c not in (reader.fieldnames or [])]:
            raise ValueError(f"{path} isn't a --trace recording (missing: {', '.join(missing)})")
        for r in reader:
            t = float(r["t"])
            if last is not None:  # a frame's speed lasts until the next frame
                counts["seconds scrolling"][0] += (t - last[0]) * (last[1] != 0)
                counts["seconds scrolling"][1] += (t - last[0]) * (last[2] != 0)
            reading = None
            if r["seen"]:
                palm = (float(r["palm_x"]), float(r["palm_y"]))
                reading = gestures.Reading(gestures.Pose[r["seen"]], palm, float(r["size"]))
            for swipe in engine.observe(t, reading):
                counts[names[swipe.direction]][0] += 1
            if r["swipe"]:
                counts[names[int(r["swipe"])]][1] += 1
            last = (t, engine.scroll_speed, float(r["scroll_speed"]))
    return {label: (replayed, recorded) for label, [replayed, recorded] in counts.items()}


def model() -> Path:
    """MediaPipe's hand landmark model (7.8 MB), downloaded once."""
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading the hand model to {MODEL}…")
        partial = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.rename(MODEL)
    return MODEL


def points(landmarks: Sequence[Landmark], frame: Frame) -> list[gestures.Point]:
    """Landmarks in units of the frame's height, so x and y distances compare."""
    height, width = frame.shape[:2]
    return [(lm.x * width / height, lm.y) for lm in landmarks]


def row(
    t: float,
    hand: list[gestures.Point] | None,
    engine: gestures.Engine,
    swipes: list[gestures.SwitchDesktop],
) -> list[object]:
    speed, swipe = round(engine.scroll_speed), swipes[0].direction if swipes else ""
    if not hand:
        return [f"{t:.3f}", "", engine.pose.name, "", "", "", "", speed, swipe]
    reading = engine.reading  # what the engine read, pinch hysteresis included
    assert reading is not None
    (x, y), size = reading.palm, reading.size
    gap = dist(hand[gestures.THUMB_TIP], hand[gestures.INDEX_TIP]) / size
    return [f"{t:.3f}", reading.pose.name, engine.pose.name, x, y, size, gap, speed, swipe]


def draw(
    frame: Frame, hand: list[gestures.Point] | None, engine: gestures.Engine, fps: float
) -> None:
    height, width = frame.shape[:2]
    green = (80, 220, 80)
    for x, y in hand or ():
        cv2.circle(frame, (int(x * height), int(y * height)), 4, green, -1)
    if engine.pose is gestures.Pose.PINCH and engine.anchor is not None and engine.reading:
        # the dead zone around where the pinch started: past these lines, scrolling starts
        for edge in (-1, 1):
            y = int((engine.anchor + edge * gestures.DEAD_ZONE * engine.reading.size) * height)
            cv2.line(frame, (0, y), (width, y), green, 1)
        px, py = engine.reading.palm  # the point that has to cross them
        cv2.circle(frame, (int(px * height), int(py * height)), 9, green, 2)
        speed = f"scroll {engine.scroll_speed:+.0f} px/s"
        cv2.putText(frame, speed, (16, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, green, 2)
    label = engine.pose.value if hand else "no hand"
    cv2.putText(frame, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, green, 2)
    cv2.putText(frame, f"{fps:.0f} fps", (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, green, 2)
