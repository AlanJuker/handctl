from collections.abc import Sequence

import pytest

from handctl.gestures import (
    Action,
    Engine,
    Point,
    Pose,
    Scroll,
    SwitchDesktop,
    hand_size,
    pose,
)

FPS = 30


def hand(x: float = 0.9, y: float = 0.5, size: float = 0.15, up: str = "imrp") -> list[Point]:
    """A hand with its knuckles at (x, y), fingers up: i, m, r, p say which are extended."""
    points: list[Point] = [(x, y + size)] + [(x - 0.3 * size, y + 0.6 * size)] * 4  # wrist, thumb
    for i, finger in enumerate("imrp"):
        fx = x + (i - 1.5) * 0.25 * size
        joint, tip = (y - 0.4 * size, y - 0.9 * size) if finger in up else (y - 0.3 * size, y)
        points += [(fx, y), (fx, joint), (fx, (joint + tip) / 2), (fx, tip)]
    return points


def run(
    engine: Engine, frames: Sequence[Sequence[Point] | None], start: float = 0.0
) -> list[Action]:
    actions: list[Action] = []
    for i, frame in enumerate(frames):
        actions += engine.update(start + i / FPS, frame)
    return actions


def moving(x0: float, x1: float, frames: int, up: str = "imrp") -> list[list[Point]]:
    return [hand(x=x0 + (x1 - x0) * i / (frames - 1), up=up) for i in range(frames)]


def test_hand_size_is_wrist_to_middle_knuckle() -> None:
    assert hand_size(hand(size=0.2)) == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize(
    ("up", "expected"),
    [
        ("imrp", Pose.OPEN),
        ("im", Pose.TWO),
        ("", Pose.OTHER),
        ("i", Pose.OTHER),
        ("imr", Pose.OTHER),
    ],
)
def test_poses(up: str, expected: Pose) -> None:
    assert pose(hand(up=up)) is expected


def test_a_pose_needs_a_few_steady_frames() -> None:
    engine = Engine()
    poses = []
    for i in range(3):
        engine.update(i / FPS, hand())
        poses.append(engine.pose)
    assert poses == [Pose.OTHER, Pose.OTHER, Pose.OPEN]


def test_swiping_right_switches_to_the_desktop_on_the_right() -> None:
    engine = Engine()
    # hold still to settle, then 2 hand sizes to the right in 0.2 s
    actions = run(engine, [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7))
    assert actions == [SwitchDesktop(1)]


def test_swiping_left() -> None:
    engine = Engine()
    assert run(engine, [hand(x=0.9)] * 5 + moving(0.9, 0.6, 7)) == [SwitchDesktop(-1)]


def test_a_slow_drift_is_not_a_swipe() -> None:
    engine = Engine()
    assert run(engine, [hand(x=0.6)] * 5 + moving(0.6, 0.9, 60)) == []  # 2 seconds


def test_swiping_needs_an_open_palm() -> None:
    engine = Engine()
    assert run(engine, [hand(x=0.6, up="")] * 5 + moving(0.6, 0.9, 7, up="")) == []


def test_bringing_the_hand_back_doesnt_swipe_back() -> None:
    engine = Engine()
    there = [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7)
    pause = [hand(x=0.9)] * 18  # 0.6 s: past the cooldown, inside the return lockout
    back = moving(0.9, 0.6, 7)
    assert run(engine, there + pause + back) == [SwitchDesktop(1)]


def test_swiping_back_after_the_lockout() -> None:
    engine = Engine()
    there = [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7)
    pause = [hand(x=0.9)] * 40  # 1.3 s
    back = moving(0.9, 0.6, 7)
    assert run(engine, there + pause + back) == [SwitchDesktop(1), SwitchDesktop(-1)]


def test_the_same_direction_again_after_the_cooldown() -> None:
    engine = Engine()
    first = [hand(x=0.3)] * 5 + moving(0.3, 0.6, 7)
    pause = [hand(x=0.6)] * 25  # 0.8 s
    second = moving(0.6, 0.9, 7)
    assert run(engine, first + pause + second) == [SwitchDesktop(1), SwitchDesktop(1)]


def scrolled(frames: Sequence[Sequence[Point] | None]) -> int:
    return sum(a.pixels for a in run(Engine(), frames) if isinstance(a, Scroll))


def test_two_fingers_above_where_they_started_scroll_up() -> None:
    settle = [hand(y=0.5, up="im")] * 4
    held_up = [hand(y=0.5 - 0.15, up="im")] * 30  # one hand size up, for a second
    pixels = scrolled(settle + held_up)
    # about (1 - dead zone) * gain per second
    assert pixels == pytest.approx(0.7 * 1200, rel=0.1)


def test_below_scrolls_down() -> None:
    pixels = scrolled([hand(y=0.5, up="im")] * 4 + [hand(y=0.65, up="im")] * 30)
    assert pixels < -700


def test_small_movements_inside_the_dead_zone_dont_scroll() -> None:
    assert scrolled([hand(y=0.5, up="im")] * 4 + [hand(y=0.53, up="im")] * 30) == 0


def test_scrolling_stops_when_the_pose_changes() -> None:
    engine = Engine()
    run(engine, [hand(y=0.5, up="im")] * 4 + [hand(y=0.35, up="im")] * 10)
    run(engine, [hand(y=0.35, up="")] * 3, start=1.0)  # the fist settles
    assert engine.pose is Pose.OTHER
    assert run(engine, [hand(y=0.35, up="")] * 10, start=2.0) == []


def test_losing_the_hand_stops_everything() -> None:
    engine = Engine()
    run(engine, [hand(up="im")] * 4)
    assert run(engine, [None] * 5, start=1.0) == []
    assert engine.pose is Pose.OTHER
