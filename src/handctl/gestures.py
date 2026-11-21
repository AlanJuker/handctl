"""Hand poses and movement → actions. Pure: no camera and no OS calls, so it can be tested.

Points are a hand's 21 MediaPipe landmarks in a mirrored frame, scaled so one unit is the frame's
height: x grows to the user's right, y grows down. Distances are measured in hand sizes (wrist to
middle knuckle), so gestures work the same near the camera and far from it.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import copysign, dist

Point = tuple[float, float]

WRIST = 0
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}  # (joint, tip)
PALM = (0, 5, 9, 13, 17)  # the wrist and the four knuckles
MIDDLE_KNUCKLE = 9

EXTENDED = 1.15  # a finger is up when its tip is this much farther from the wrist than its joint
STABLE_FRAMES = 3  # a pose counts once it's seen this many frames in a row
SMOOTHING = 0.5  # weight of the newest palm position

SWIPE_WINDOW = 0.35  # seconds a swipe has to happen in
SWIPE_DISTANCE = 1.5  # hand sizes the palm must cross in that time, mostly sideways
COOLDOWN = 0.6  # seconds after a swipe before another
RETURN_LOCKOUT = 1.2  # seconds after a swipe before the opposite one: bringing the hand back

DEAD_ZONE = 0.3  # hand sizes the palm can drift from where scrolling started without scrolling
SCROLL_GAIN = 1200.0  # pixels per second for each hand size past the dead zone
MAX_SCROLL = 3000.0  # pixels per second
MAX_STEP = 0.1  # seconds: a longer gap between frames (a stall) doesn't scroll further


class Pose(Enum):
    OPEN = "open palm"  # four fingers up: swipe sideways to switch desktops
    TWO = "two fingers"  # index and middle up: move up or down to scroll
    OTHER = "other"


@dataclass(frozen=True)
class Scroll:
    pixels: int  # positive scrolls up


@dataclass(frozen=True)
class SwitchDesktop:
    direction: int  # +1 is Ctrl+→, -1 is Ctrl+←


Action = Scroll | SwitchDesktop


def pose(hand: Sequence[Point]) -> Pose:
    wrist = hand[WRIST]
    up = {
        name: dist(hand[tip], wrist) > dist(hand[joint], wrist) * EXTENDED
        for name, (joint, tip) in FINGERS.items()
    }
    if all(up.values()):
        return Pose.OPEN
    if up["index"] and up["middle"] and not up["ring"] and not up["pinky"]:
        return Pose.TWO
    return Pose.OTHER


def palm(hand: Sequence[Point]) -> Point:
    xs, ys = zip(*(hand[i] for i in PALM), strict=True)
    return sum(xs) / len(xs), sum(ys) / len(ys)


def hand_size(hand: Sequence[Point]) -> float:
    return dist(hand[WRIST], hand[MIDDLE_KNUCKLE])


class Engine:
    """Feed it one frame at a time; it returns the actions that frame triggers."""

    def __init__(self) -> None:
        self.pose = Pose.OTHER  # the stable pose
        self._candidate, self._seen = Pose.OTHER, 0
        self._palm: Point | None = None
        self._trail: deque[tuple[float, Point]] = deque()  # recent palm positions, for swipes
        self._last_swipe: tuple[float, int] | None = None  # (time, direction)
        self._anchor: float | None = None  # palm height where scrolling started
        self._scrolled = 0.0  # pixels not sent yet
        self._last_t: float | None = None

    def update(self, t: float, hand: Sequence[Point] | None) -> list[Action]:
        dt = min(t - self._last_t, MAX_STEP) if self._last_t is not None else 0.0
        self._last_t = t
        if hand is None:
            self._set_pose(Pose.OTHER)
            self._palm = None
            return []

        self._settle(pose(hand))
        p = palm(hand)
        if self._palm is not None:
            (x, y), (px, py) = p, self._palm
            p = (SMOOTHING * x + (1 - SMOOTHING) * px, SMOOTHING * y + (1 - SMOOTHING) * py)
        self._palm = p
        size = hand_size(hand)

        if self.pose is Pose.OPEN:
            return self._swipe(t, p, size)
        if self.pose is Pose.TWO:
            return self._scroll(p, size, dt)
        return []

    def _settle(self, seen: Pose) -> None:
        """Change the stable pose only after STABLE_FRAMES identical frames: landmarks flicker."""
        if seen is self._candidate:
            self._seen += 1
        else:
            self._candidate, self._seen = seen, 1
        if self._seen >= STABLE_FRAMES and seen is not self.pose:
            self._set_pose(seen)

    def _set_pose(self, new: Pose) -> None:
        self.pose = new
        self._trail.clear()
        self._anchor = None
        self._scrolled = 0.0
        if new is Pose.OTHER:
            self._candidate, self._seen = Pose.OTHER, 0

    def _swipe(self, t: float, p: Point, size: float) -> list[Action]:
        self._trail.append((t, p))
        while self._trail and t - self._trail[0][0] > SWIPE_WINDOW:
            self._trail.popleft()
        dx = p[0] - self._trail[0][1][0]
        dy = p[1] - self._trail[0][1][1]
        if abs(dx) < SWIPE_DISTANCE * size or abs(dx) < 2 * abs(dy):
            return []
        direction = 1 if dx > 0 else -1
        if self._last_swipe is not None:
            since, last = t - self._last_swipe[0], self._last_swipe[1]
            if since < COOLDOWN or (direction == -last and since < RETURN_LOCKOUT):
                return []
        self._last_swipe = (t, direction)
        self._trail.clear()
        return [SwitchDesktop(direction)]

    def _scroll(self, p: Point, size: float, dt: float) -> list[Action]:
        if self._anchor is None:
            self._anchor = p[1]
            return []
        offset = (self._anchor - p[1]) / size  # positive when the hand is above where it started
        past = abs(offset) - DEAD_ZONE
        if past <= 0:
            return []
        speed = copysign(min(past * SCROLL_GAIN, MAX_SCROLL), offset)
        self._scrolled += speed * dt
        pixels = int(self._scrolled)
        self._scrolled -= pixels
        return [Scroll(pixels)] if pixels else []
