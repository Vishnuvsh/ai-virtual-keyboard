3# AI Virtual Keyboard (DeepMind Edition)

A complete, real-time Virtual Keyboard built using **OpenCV**, **MediaPipe**, and **pynput**. It enables contactless typing using your webcam by tracking hand landmarks and detecting precision pinch gestures.

---

## ✨ Features & Requirements Fulfilled

1. **Webcam Video Capture**: Uses OpenCV to capture real-time video, automatically mirroring the feed for intuitive hand coordination and normalizing resolutions to 720p HD (`1280x720`).
2. **MediaPipe Landmark Tracking**: Accurately tracks 21 3D hand landmarks per hand with customized skeletal overlay rendering. Supports dual-hand typing!
3. **Ergonomic QWERTY Layout**: Draws a mechanical-style staggered QWERTY keyboard with special keys (`CAPS`, `SHIFT`, `BACKSPACE`, `ENTER`, `SPACE`, `CLEAR`).
4. **Dynamic Key Hovering**: When your Index Finger Tip (**Landmark 8**) hovers over any key, it highlights with a glowing Cyan-Blue border and background.
5. **Precision Pinch Trigger**: Measures the Euclidean distance between the Index Finger Tip (**Landmark 8**) and Middle Finger Tip (**Landmark 12**). When the distance drops below `40` pixels, the key is triggered via `pynput` and flashes vibrant Lime Green.
6. **Advanced Debouncing & Auto-Repeat**:
   - Implements a time-based debounce delay (`0.35s`) combined with a state machine requiring finger separation (unpinching) before triggering a new click.
   - Includes auto-repeat functionality if you hold a pinch over a key for longer than `0.65s` (repeating every `0.18s`).
7. **Dynamic Text Display HUD**: An interactive top banner renders the typed text in real-time with a blinking cursor, automatically truncating and scrolling when text exceeds screen width.
8. **OS-Level Integration**: Uses `pynput` to dispatch real OS keyboard events, allowing you to type into any active application (notepad, browser, terminal, etc.).

---

## 🚀 Getting Started

### 1. Install Dependencies
Open your terminal or command prompt in this directory and run:

```bash
pip install -r requirements.txt
```

*(Or install manually: `pip install opencv-python mediapipe pynput numpy`)*

### 2. Run the Virtual Keyboard
Execute the Python script:

```bash
python virtual_keyboard.py
```

### 3. How to Use
- **Position your hand** about 1 to 2 feet away from your webcam so your fingers are clearly visible.
- **Hover** over a key using your **Index Finger Tip** (marked with a Cyan pointer).
- **Pinch** your **Index Finger Tip** and **Middle Finger Tip** (marked with a Magenta marker) together until the connecting line turns **Green** and displays `CLICK!`.
- **Release** (separate your fingers) to reset for the next keystroke, or **hold** pinched over keys like `BACKSPACE` or `SPACE` for auto-repeat.
- Press **`q`** or **ESC** on your physical keyboard (or close the window) to exit cleanly.

---

## ⚙️ Configuration
You can easily adjust sensitivity and timing parameters at the top of [`virtual_keyboard.py`](file:///c:/Users/vishn/OneDrive/Desktop/proJET/New%20folder/virtual_keyboard.py):

```python
CAMERA_INDEX = 0             # Camera index (change to 1 or 2 if using external webcam)
CLICK_THRESHOLD = 40         # Distance (in pixels) between tips to trigger click
DEBOUNCE_DELAY = 0.35        # Cooldown between separate key presses
AUTO_REPEAT_DELAY = 0.65     # Hold duration before auto-repeat starts
```
