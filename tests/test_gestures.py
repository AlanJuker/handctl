from collections.abc import Sequence

import pytest

from handctl.gestures import GRACE, Engine, Point, Pose, SwitchDesktop, hand_size, pose

FPS = 30


def hand(
    x: float = 0.9, y: float = 0.5, size: float = 0.15, up: str = "imrp", gap: float | None = None
) -> list[Point]:
    """A hand with its knuckles at (x, y), fingers up: i, m, r, p say which are extended.

    `gap` puts the thumb tip that many hand sizes from the index tip: a pinch when it's small.
    """
    points: list[Point] = [(x, y + size)] + [(x - 0.3 * size, y + 0.6 * size)] * 4  # wrist, thumb
    for i, finger in enumerate("imrp"):
        fx = x + (i - 1.5) * 0.25 * size
        joint, tip = (y - 0.4 * size, y - 0.9 * size) if finger in up else (y - 0.3 * size, y)
        points += [(fx, y), (fx, joint), (fx, (joint + tip) / 2), (fx, tip)]
    if gap is not None:
        index_tip = points[8]
        points[4] = (index_tip[0] - gap * size, index_tip[1])
    return points


def pinch(y: float, gap: float = 0.1) -> list[Point]:
    return hand(y=y, up="", gap=gap)


def run(
    engine: Engine, frames: Sequence[Sequence[Point] | None], start: float = 0.0
) -> list[SwitchDesktop]:
    actions: list[SwitchDesktop] = []
    for i, frame in enumerate(frames):
        actions += engine.update(start + i / FPS, frame)
    return actions


def moving(x0: float, x1: float, frames: int, up: str = "imrp") -> list[list[Point]]:
    return [hand(x=x0 + (x1 - x0) * i / (frames - 1), up=up) for i in range(frames)]


def test_hand_size_is_wrist_to_middle_knuckle() -> None:
    assert hand_size(hand(size=0.2)) == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        (hand(up="imrp"), Pose.OPEN),
        (hand(up=""), Pose.OTHER),
        (hand(up="im"), Pose.OTHER),
        (pinch(0.5, gap=0.1), Pose.PINCH),
        (hand(up="mrp", gap=0.2), Pose.PINCH),  # an OK sign is a pinch too
        (hand(up="imrp", gap=0.3), Pose.OPEN),  # an open palm with the thumb close in isn't
    ],
)
def test_poses(frame: list[Point], expected: Pose) -> None:
    assert pose(frame) is expected


def test_letting_go_of_a_pinch_takes_a_wider_gap() -> None:
    almost = pinch(0.5, gap=0.45)  # between the pinch and release thresholds
    assert pose(almost) is Pose.OTHER
    assert pose(almost, pinching=True) is Pose.PINCH


def test_opening_the_hand_ends_a_pinch_even_with_the_thumb_close() -> None:
    assert pose(hand(up="imrp", gap=0.45), pinching=True) is Pose.OPEN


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
    assert run(engine, [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7)) == [SwitchDesktop(1)]


def test_swiping_left() -> None:
    engine = Engine()
    assert run(engine, [hand(x=0.9)] * 5 + moving(0.9, 0.6, 7)) == [SwitchDesktop(-1)]


def test_a_slow_drift_is_not_a_swipe() -> None:
    engine = Engine()
    assert run(engine, [hand(x=0.6)] * 5 + moving(0.6, 0.9, 60)) == []  # 2 seconds


def test_swiping_needs_an_open_palm() -> None:
    engine = Engine()
    assert run(engine, [hand(x=0.6, up="")] * 5 + moving(0.6, 0.9, 7, up="")) == []


def test_a_swipe_survives_the_hand_blurring_out_for_a_frame_or_two() -> None:
    engine = Engine()
    swipe: list[list[Point] | None] = list(moving(0.6, 0.9, 9))
    swipe[3:5] = [None, None]  # motion blur: no hand found
    frames: list[list[Point] | None] = [*[hand(x=0.6)] * 5, *swipe]
    assert run(engine, frames) == [SwitchDesktop(1)]


def test_bringing_the_hand_back_doesnt_swipe_back() -> None:
    engine = Engine()
    there = [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7)
    pause = [hand(x=0.9)] * 18  # 0.6 s: past the cooldown, inside the return lockout
    back = moving(0.9, 0.6, 7)
    assert run(engine, there + pause + back) == [SwitchDesktop(1)]


def test_a_long_way_back_doesnt_fire_when_the_lockout_ends() -> None:
    engine = Engine()
    there = [hand(x=0.6)] * 5 + moving(0.6, 0.9, 7)
    back = moving(0.9, 0.2, 36)  # still moving left when the lockout ends
    assert run(engine, there + back + [hand(x=0.2)] * 10) == [SwitchDesktop(1)]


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


def speed(frames: Sequence[Sequence[Point] | None]) -> float:
    engine = Engine()
    run(engine, frames)
    return engine.scroll_speed


def test_pinching_and_moving_up_scrolls_up() -> None:
    held_up = [pinch(0.5 - 0.15)] * 30  # one hand size above where the pinch started
    # (1 hand size - dead zone) * gain
    assert speed([pinch(0.5)] * 4 + held_up) == pytest.approx(0.7 * 1200, rel=0.02)


def test_moving_down_scrolls_down() -> None:
    assert speed([pinch(0.5)] * 4 + [pinch(0.65)] * 30) < -700


def test_small_movements_inside_the_dead_zone_dont_scroll() -> None:
    assert speed([pinch(0.5)] * 4 + [pinch(0.53)] * 30) == 0


def test_a_wobbly_pinch_keeps_scrolling() -> None:
    # the gap hovers between the thresholds: once pinching, it stays a pinch
    wobble = [pinch(0.35, gap=g) for g in (0.4, 0.5, 0.45, 0.5) * 8]
    assert speed([pinch(0.5)] * 4 + wobble) > 700


def test_letting_go_stops_scrolling() -> None:
    engine = Engine()
    run(engine, [pinch(0.5)] * 4 + [pinch(0.35)] * 10)
    assert engine.scroll_speed > 0
    run(engine, [hand(y=0.35, up="")] * 3, start=1.0)  # released
    assert (engine.pose, engine.scroll_speed) == (Pose.OTHER, 0)


def test_a_brief_dropout_doesnt_stop_scrolling() -> None:
    engine = Engine()
    run(engine, [pinch(0.5)] * 4 + [pinch(0.35)] * 10)
    run(engine, [None] * 6, start=1.0)  # 0.2 s
    assert engine.scroll_speed > 0


def test_losing_the_hand_stops_everything() -> None:
    engine = Engine()
    run(engine, [pinch(0.5)] * 4 + [pinch(0.35)] * 10)
    assert run(engine, [None] * 15, start=1.0) == []  # 0.5 s
    assert (engine.pose, engine.scroll_speed) == (Pose.OTHER, 0)


def test_a_hand_that_comes_back_needs_a_full_pinch_again() -> None:
    engine = Engine()
    run(engine, [pinch(0.5)] * 5)
    gone = int(GRACE * FPS) + 3
    back = [pinch(0.5, gap=0.45)] * 5  # loose enough only to keep a pinch, not to start one
    run(engine, [*[None] * gone, *back], start=5 / FPS)
    assert engine.pose is Pose.OTHER
