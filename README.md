# handctl

Scroll and switch macOS desktops with your hand, using the webcam.

| Gesture | Does |
|---|---|
| ✋ Open palm, swipe right | Ctrl+→: the desktop (Space) on the right |
| ✋ Open palm, swipe left | Ctrl+←: the desktop on the left |
| 🤏 Pinch (thumb on index finger), hand moved up | Scroll up, faster the further you move |
| 🤏 Pinch, hand moved down | Scroll down |
| ✊ Anything else, or no hand | Nothing |

Scrolling works like a joystick: where your hand is when you pinch is the neutral point, and a small dead
zone around it lets the hand drift without scrolling. Let go to stop.

## Run it

Needs macOS and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run handctl --dry-run   # prints what it would do; try the gestures first
uv run handctl             # does it
```

A preview window shows the hand points and the pose it sees. While you pinch, two lines mark the dead zone and a
circle marks your palm: scrolling starts when the circle crosses a line. Press `q` in it, or Ctrl+C in the terminal, to quit. The first run downloads
MediaPipe's hand model (7.8 MB) to `~/.cache/handctl`.

The app you run it from (Terminal, iTerm or VS Code) needs two permissions, in System Settings → Privacy &
Security:

- **Camera**, to see your hand. macOS asks the first time.
- **Accessibility**, to scroll and press keys. macOS doesn't ask for this one: add the app that runs handctl (your terminal or editor) yourself. handctl
  checks for it at startup, since macOS otherwise drops the events silently.

Options: `--invert-scroll` if scrolling goes the wrong way for you, `--camera 1` for another camera.
If swipes fire too easily or scrolling feels slow, `--swipe-distance`, `--dead-zone` and `--scroll-gain` change
the thresholds (see `uv run handctl --help` for what each means and its default).

If swipes print but the desktop doesn't change, turn on Mission Control's own shortcuts, which handctl presses:
System Settings → Keyboard → Keyboard Shortcuts → Mission Control → "Move left a space" and "Move right a
space". There also have to be at least two desktops (add one in Mission Control).

## How it works

```
camera frame → mirror → MediaPipe hand landmarks (21 points) → pose + palm position → gesture engine → macOS event
```

- **`gestures.py`** is pure logic, with no camera or OS calls, so it's unit-tested with synthetic hands. A
  finger counts as up when its tip is farther from the wrist than its middle joint. A pinch is a bent index
  finger with its tip within 0.35 hand sizes of the thumb's; letting go takes 0.55, so a wobbly pinch doesn't
  flicker. A pose has to hold for 3 frames before it counts, and the hand can vanish for a quarter of a second
  (motion blur on a fast swipe) without resetting anything.
- **Distances are in hand sizes** (wrist to middle knuckle), so the same gesture works close to the camera and
  far from it.
- **Bringing your hand back after a swipe doesn't swipe back.** After a swipe, another waits 0.6 s, and one in
  the opposite direction waits 1.2 s. A movement that was blocked can't fire later.
- **Scrolling glides.** The camera gives about 30 frames a second, so a scroll per frame looks like jumps.
  A separate thread posts 120 small scroll events a second, easing toward the speed your hand sets.
- **`mac.py`** posts the same events a mouse and keyboard would, with Quartz. Mission Control stores the
  desktop shortcut as Control plus the fn flag that arrow keys carry, so a synthetic Ctrl+→ needs both flags
  or macOS ignores it.

Thresholds such as swipe distance, dead zone and scroll speed are constants at the top of `gestures.py`. They
were tuned by replaying a 50-minute recording of hand positions through the engine. To do the same:

```bash
uv run handctl --dry-run --trace frames.csv   # records one row of numbers per frame, never images
uv run handctl --replay frames.csv            # change a constant, then replay: no camera needed
```

```
                    replayed  recorded
swipes right               1         1
swipes left                0         0
seconds scrolling          0         0
replayed with --swipe-distance 1 --dead-zone 0.3 --scroll-gain 1200
```

`--replay` runs the recorded hand readings (pose, palm position, hand size) through a fresh engine with the
current constants and prints what it gets next to what happened while recording. Add the threshold options to
try a value before changing it in `gestures.py`: `uv run handctl --replay frames.csv --swipe-distance 0.8`.

## Privacy

Frames are processed on your Mac and never saved or sent anywhere. The only network request is the model
download on the first run.

## Develop

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests
```

## License

[MIT](LICENSE)
