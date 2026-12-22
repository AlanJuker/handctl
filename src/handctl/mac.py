"""Scroll and switch desktops on macOS by posting the same events a mouse and keyboard would."""

import threading
import time
from collections.abc import Callable

import ApplicationServices
import Quartz

LEFT_ARROW, RIGHT_ARROW = 123, 124
# Mission Control's "Move left/right a space" shortcut is stored as Control plus the fn flag that
# arrow keys carry (8650752). A synthetic Ctrl+→ without fn doesn't match it.
SPACE_FLAGS = Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskSecondaryFn

SCROLL_RATE = 120  # scroll events per second: smoother than one per camera frame (~30)
EASE = 0.12  # seconds to close most of the gap to a new speed, so starts and stops glide


def can_control() -> bool:
    """Whether this app has Accessibility permission; without it, macOS drops posted events."""
    return bool(ApplicationServices.AXIsProcessTrusted())


def scroll(pixels: int) -> None:
    """Positive scrolls up."""
    event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, pixels)
    Quartz.CGEventSetIntegerValueField(event, Quartz.kCGScrollWheelEventIsContinuous, 1)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def switch_desktop(direction: int) -> None:
    """Ctrl+→ for +1, Ctrl+← for -1."""
    key = RIGHT_ARROW if direction > 0 else LEFT_ARROW
    for down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(None, key, down)
        Quartz.CGEventSetFlags(event, SPACE_FLAGS)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


class Scroller:
    """Scrolls at `target` pixels per second, positive up, in small steps from its own thread.

    The camera gives a new hand position about 30 times a second; scrolling once per frame looks
    like a series of jumps. This posts SCROLL_RATE events a second instead, easing toward the
    speed the hand asks for.
    """

    def __init__(self, post: Callable[[int], None] = scroll) -> None:
        self.target = 0.0
        self._speed = 0.0
        self._owed = 0.0  # pixels not posted yet
        self._post = post

    def start(self) -> "Scroller":
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def tick(self, step: float) -> None:
        self._speed += (self.target - self._speed) * min(1.0, step / EASE)
        if self.target == 0 and abs(self._speed) < 1:
            self._speed, self._owed = 0.0, 0.0  # stop instead of creeping
        self._owed += self._speed * step
        pixels = int(self._owed)
        if pixels:
            self._owed -= pixels
            self._post(pixels)

    def _run(self, clock: Callable[[], float] = time.monotonic) -> None:
        last = clock()
        while True:
            time.sleep(1 / SCROLL_RATE)
            now = clock()
            self.tick(now - last)  # sleep runs ~20% long: use the time that passed
            last = now
