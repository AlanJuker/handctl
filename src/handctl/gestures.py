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

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE = 0, 4, 8, 9
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}  # (joint, tip)
PALM = (0, 5, 9, 13, 17)  # the wrist and the four knuckles

EXTENDED = 1.15  # a finger is up when its tip is this much farther from the wrist than its joint
PINCH_ON, PINCH_OFF = 0.35, 0.55  # thumb to index tip, in hand sizes; the gap stops flicker
STABLE_FRAMES = 3  # a pose counts once it's seen this many frames in a row
GRACE = 0.25  # seconds the hand can vanish (motion blur) without resetting anything
SMOOTHING = 0.5  # weight of the newest palm position

SWIPE_WINDOW = 0.35  # seconds a swipe has to happen in
SWIPE_DISTANCE = 1.0  # hand sizes the palm must cross in that time, mostly sideways
COOLDOWN = 0.6  # seconds after a swipe before another
RETURN_LOCKOUT = 1.2  # seconds after a swipe before the opposite one: bringing the hand back

DEAD_ZONE = 0.3  # hand sizes the palm can drift from where the pinch started without scrolling
SCROLL_GAIN = 1200.0  # pixels per second for each hand size past the dead zone
MAX_SCROLL = 3000.0  # pixels per second


class Pose(Enum):
    OPEN = "open palm"  # four fingers up: swipe sideways to switch desktops
    PINCH = "pinch"  # thumb on index: move up or down to scroll
    OTHER = "other"


@dataclass(frozen=True)
class SwitchDesktop:
    direction: int  # +1 is Ctrl+→, -1 is Ctrl+←


@dataclass(frozen=True)
class Reading:
    """What a frame says about the hand: all the engine needs, so a trace can be replayed."""

    pose: Pose
    palm: Point
    size: float


def pose(hand: Sequence[Point], pinching: bool = False) -> Pose:
    """`pinching`: whether the last frame was a pinch. Letting go takes a wider gap.

    A pinch also needs the index finger bent: on an open palm the thumb can sit as close as 0.45
    hand sizes to the index tip, and without this an open palm could stick as a pinch.
    """
    wrist = hand[WRIST]
    up = [
        dist(hand[tip], wrist) > dist(hand[joint], wrist) * EXTENDED
        for joint, tip in FINGERS.values()
    ]
    gap = dist(hand[THUMB_TIP], hand[INDEX_TIP]) / hand_size(hand)
    if not up[0] and gap < (PINCH_OFF if pinching else PINCH_ON):
        return Pose.PINCH
    return Pose.OPEN if all(up) else Pose.OTHER


def palm(hand: Sequence[Point]) -> Point:
    xs, ys = zip(*(hand[i] for i in PALM), strict=True)
    return sum(xs) / len(xs), sum(ys) / len(ys)


def hand_size(hand: Sequence[Point]) -> float:
    return dist(hand[WRIST], hand[MIDDLE_KNUCKLE])


class Engine:
    """Feed it one frame at a time. It returns the desktop switches that frame triggers, and keeps
    `scroll_speed` up to date: scrolling is continuous, so something else turns it into events."""

    def __init__(self) -> None:
        self.pose = Pose.OTHER  # the stable pose
        self.scroll_speed = 0.0  # pixels per second, positive up
        self.reading: Reading | None = None  # the last frame with a hand, before settling
        self._candidate, self._count = Pose.OTHER, 0
        self._palm: Point | None = None
        self._lost_at: float | None = None  # when the hand vanished
        self._trail: deque[tuple[float, Point]] = deque()  # recent palm positions, for swipes
        self._last_swipe: tuple[float, int] | None = None  # (time, direction)
        self._anchor: float | None = None  # palm height where the pinch started

    def update(self, t: float, hand: Sequence[Point] | None) -> list[SwitchDesktop]:
        if hand is None:
            return self.observe(t, None)
        pinching = self.reading is not None and self.reading.pose is Pose.PINCH
        reading = Reading(pose(hand, pinching), palm(hand), hand_size(hand))
        return self.observe(t, reading)

    def observe(self, t: float, reading: Reading | None) -> list[SwitchDesktop]:
        if reading is None:
            if self._lost_at is None:
                self._lost_at = t
            if t - self._lost_at > GRACE:
                self._set_pose(Pose.OTHER)
                self._candidate, self._count, self._palm = Pose.OTHER, 0, None
                self.reading = None  # a hand that comes back has to pinch fully again
            return []  # a short gap keeps the pose, the swipe trail and the scroll going
        self._lost_at = None
        self.reading = reading
        self._settle(reading.pose)

        p = reading.palm
        if self._palm is not None:
            (x, y), (px, py) = p, self._palm
            p = (SMOOTHING * x + (1 - SMOOTHING) * px, SMOOTHING * y + (1 - SMOOTHING) * py)
        self._palm = p

        if self.pose is Pose.PINCH:
            self._scroll(p, reading.size)
        if self.pose is Pose.OPEN:
            return self._swipe(t, p, reading.size)
        return []

    def _settle(self, seen: Pose) -> None:
        """Change the stable pose only after STABLE_FRAMES identical frames: landmarks flicker."""
        if seen is self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = seen, 1
        if self._count >= STABLE_FRAMES and seen is not self.pose:
            self._set_pose(seen)

    def _set_pose(self, new: Pose) -> None:
        self.pose = new
        self._trail.clear()
        self._anchor = None
        self.scroll_speed = 0.0

    def _swipe(self, t: float, p: Point, size: float) -> list[SwitchDesktop]:
        self._trail.append((t, p))
        while self._trail and t - self._trail[0][0] > SWIPE_WINDOW:
            self._trail.popleft()
        dx = p[0] - self._trail[0][1][0]
        dy = p[1] - self._trail[0][1][1]
        if abs(dx) < SWIPE_DISTANCE * size or abs(dx) < 2 * abs(dy):
            return []
        direction = 1 if dx > 0 else -1
        self._trail.clear()  # used or blocked: either way this movement can't fire again later
        if self._last_swipe is not None:
            since, last = t - self._last_swipe[0], self._last_swipe[1]
            if since < COOLDOWN or (direction == -last and since < RETURN_LOCKOUT):
                return []
        self._last_swipe = (t, direction)
        return [SwitchDesktop(direction)]

    def _scroll(self, p: Point, size: float) -> None:
        if self._anchor is None:
            self._anchor = p[1]
        offset = (self._anchor - p[1]) / size  # positive when the hand is above where it started
        past = max(abs(offset) - DEAD_ZONE, 0.0)
        self.scroll_speed = copysign(min(past * SCROLL_GAIN, MAX_SCROLL), offset) if past else 0.0
