from handctl.app import row
from handctl.gestures import Engine
from test_gestures import FPS, pinch


def test_trace_records_the_pinch_the_engine_keeps() -> None:
    engine = Engine()
    for i in range(5):
        engine.update(i / FPS, pinch(0.5))
    wider = pinch(0.5, gap=0.45)  # too wide to start a pinch, close enough to keep one
    engine.update(5 / FPS, wider)
    assert row(5 / FPS, wider, engine, [])[1] == "PINCH"
