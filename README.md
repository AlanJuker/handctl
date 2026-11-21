# handctl

Scroll and switch macOS desktops with your hand, using the webcam.

| Gesture | Does |
|---|---|
| ✋ Open palm, swipe right | Ctrl+→: the desktop (Space) on the right |
| ✋ Open palm, swipe left | Ctrl+←: the desktop on the left |
| ✌️ Index and middle finger up, hand moved up | Scroll up, faster the further you move |
| ✌️ Same, hand moved down | Scroll down |
| ✊ Anything else, or no hand | Nothing |

Scrolling works like a joystick: where your hand is when you raise two fingers is the neutral point, and a
small dead zone around it lets the hand drift without scrolling.

## Run it

Needs macOS and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run handctl --dry-run   # prints what it would do; try the gestures first
uv run handctl             # does it
```

A preview window shows the hand points and the pose it sees. Press `q` in it to quit. The first run downloads
MediaPipe's hand model (7.8 MB) to `~/.cache/handctl`.

The app you run it from (Terminal, iTerm or VS Code) needs two permissions, in System Settings → Privacy &
Security:

- **Camera**, to see your hand. macOS asks the first time.
- **Accessibility**, to scroll and press keys. macOS doesn't ask for this one: add the app yourself. handctl
  checks for it at startup, since macOS otherwise drops the events silently.

Options: `--invert-scroll` if scrolling goes the wrong way for you, `--camera 1` for another camera.

## How it works

```
camera frame → mirror → MediaPipe hand landmarks (21 points) → pose + palm position → gesture engine → macOS event
```

- **`gestures.py`** is pure logic, with no camera or OS calls, so it's unit-tested with synthetic hands. A
  finger counts as up when its tip is farther from the wrist than its middle joint. A pose has to hold for 3
  frames before it counts, because landmarks flicker.
- **Distances are in hand sizes** (wrist to middle knuckle), so the same gesture works close to the camera and
  far from it.
- **Bringing your hand back after a swipe doesn't swipe back.** After a swipe, another waits 0.6 s, and one in
  the opposite direction waits 1.2 s.
- **`mac.py`** posts the same events a mouse and keyboard would, with Quartz. Mission Control stores the
  desktop shortcut as Control plus the fn flag that arrow keys carry, so a synthetic Ctrl+→ needs both flags
  or macOS ignores it.

Thresholds such as swipe distance, dead zone and scroll speed are constants at the top of `gestures.py`.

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
