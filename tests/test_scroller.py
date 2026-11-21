import pytest

from handctl.mac import SCROLL_RATE, Scroller

STEP = 1 / SCROLL_RATE


def scroll_for(scroller: Scroller, seconds: float) -> list[int]:
    posted: list[int] = []
    scroller._post = posted.append
    for _ in range(round(seconds * SCROLL_RATE)):
        scroller.tick(STEP)
    return posted


def test_scrolls_at_the_target_speed_in_small_steps() -> None:
    scroller = Scroller()
    scroller.target = 600
    scroll_for(scroller, 1.0)  # get up to speed
    posted = scroll_for(scroller, 1.0)
    assert sum(posted) == pytest.approx(600, abs=2)
    assert max(posted) <= 6  # 120 small steps instead of 30 jumps


def test_eases_in_instead_of_jumping() -> None:
    scroller = Scroller()
    scroller.target = 600
    first_tenth = sum(scroll_for(scroller, 0.1))
    assert 0 < first_tenth < 600 * 0.1 / 2


def test_stops_when_the_target_is_zero() -> None:
    scroller = Scroller()
    scroller.target = -600
    scroll_for(scroller, 1.0)
    scroller.target = 0
    scroll_for(scroller, 1.0)  # glides to a stop
    assert scroll_for(scroller, 1.0) == []
