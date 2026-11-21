"""Scroll and switch desktops on macOS by posting the same events a mouse and keyboard would."""

import ApplicationServices
import Quartz

from handctl.gestures import Action, Scroll, SwitchDesktop

LEFT_ARROW, RIGHT_ARROW = 123, 124
# Mission Control's "Move left/right a space" shortcut is stored as Control plus the fn flag that
# arrow keys carry (8650752). A synthetic Ctrl+→ without fn doesn't match it.
SPACE_FLAGS = Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskSecondaryFn


def can_control() -> bool:
    """Whether this app has Accessibility permission; without it, macOS drops posted events."""
    return bool(ApplicationServices.AXIsProcessTrusted())


def perform(action: Action, invert_scroll: bool = False) -> None:
    match action:
        case Scroll(pixels):
            scroll(-pixels if invert_scroll else pixels)
        case SwitchDesktop(direction):
            switch_desktop(direction)


def scroll(pixels: int) -> None:
    """Positive scrolls up."""
    event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, pixels)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def switch_desktop(direction: int) -> None:
    """Ctrl+→ for +1, Ctrl+← for -1."""
    key = RIGHT_ARROW if direction > 0 else LEFT_ARROW
    for down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(None, key, down)
        Quartz.CGEventSetFlags(event, SPACE_FLAGS)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
