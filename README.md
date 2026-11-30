# VFXit

VFXit (Visual Effects Exit) is a Windows desktop project for real-time webcam effects in meetings. It can hide the live camera behind a GPU-rendered smoke puff and reveal a still of the empty room. The default output is **1080p at 60 fps**.

## Run on Windows

Start with this test pattern from the repository root in PowerShell. Use 64-bit Python 3.12 and an OpenGL 3.3 graphics driver.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vfxit.py --test-pattern --preview-only
```

If the `py` launcher is unavailable, use `python -m venv .venv` with Python 3.12 on your PATH. The pattern needs no camera or OBS. Omit `--test-pattern` for the webcam, add `--camera 1` for the second camera, and omit `--preview-only` to send video through Spout.

| Key in the preview window | Action |
| --- | --- |
| `F1` | Toggle between 1080p and 720p output |
| `F2` | Toggle between 60 and 30 fps output |
| `B` | Capture the empty room after a three-second countdown |
| `Space` | Vanish in smoke and hold the captured background |
| `R` | Return to live video or cancel a pending background capture |
| `Esc` | Quit |

Use `--resolution 720 --fps 30` to set the starting mode. The webcam negotiates its own capture mode when VFXit starts. A 30 fps webcam supplies up to 30 distinct camera frames per second even when VFXit renders at 60 fps.

## Try the smoke effect

The badge in the top left of the preview shows the current state and the next shortcut. It appears only in VFXit's preview, so the feed sent to OBS stays clean.

1. Run VFXit with your webcam. With the preview focused, press `B` and step out of frame during the **Capturing** countdown. When the badge returns to **Live** and shows **Space to vanish**, the background is ready.
2. Sit back down and press `Space`. The smoke covers the switch to the empty-room frame. Press `R` to return to live video, including while the puff is playing.
3. Capture the background again if the camera moves or the lighting changes. VFXit keeps the background in memory for the current session.

In `--test-pattern` mode, press `Space` immediately to try the effect with a built-in reveal.

## Try live-background vanish

This prototype tracks one person locally with MediaPipe. The smoke hides that person and the room outside their outline stays live. The saved room fills the area they block. Use a fixed camera and steady lighting.

Install the prototype in its own environment. These requirements use MediaPipe's OpenCV build.

```powershell
python -m venv .venv-live-background
.\.venv-live-background\Scripts\python.exe -m pip install -r requirements-live-background.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -OutFile 'models/pose_landmarker_lite.task'
.\.venv-live-background\Scripts\python.exe vfxit.py --live-background --preview-only --resolution 720 --fps 30
```

1. Press **B**, step entirely out of frame, and wait for **Background captured** in the terminal. Capture waits for an empty frame after the countdown.
2. Return to the camera and wait for **Live | Space to vanish**. Put something moving beside you, like a fan, where your body doesn't block it.
3. Press **Space**. While the badge says **Hidden**, the fan should keep moving. Press **R** to return.

If the tracker loses the subject or detects multiple people during the effect, **Tracking paused** appears and VFXit shows the saved room until it can track one person again. Keep only yourself in the frame for this prototype. If you move the camera, return to live video and capture the room again.

To try the effect without a camera or model, add **`--test-pattern`**. Press **Space** to remove the synthetic subject in the middle while the white bar keeps moving. To send the webcam version to OBS, leave off **`--preview-only`**.

## Send the feed to a meeting

1. Install the [OBS Spout2 plug-in](https://github.com/Off-World-Live/obs-spout2-plugin) and start OBS. On dual-GPU systems, use the same graphics adapter for OBS and VFXit.
2. Start VFXit without `--preview-only`. Add a **Spout2 Capture** source in OBS and select the `VFXit` sender.
3. If you are using the test pattern, check that the orange strip appears at the top. If it appears at the bottom, restart VFXit with `--flip-spout`.
4. Match the OBS video resolution and frame rate to the VFXit output. Start **OBS Virtual Camera**, then select it as your camera in the meeting app.

VFXit prints the active GPU, measured camera resolution and frame rate, output frame rate, missed output deadlines, and Spout send errors. In a test call, verify that the other participant sees motion in the live feed, the empty-room reveal, and the immediate return to live video.

## Fix `No module named 'cv2'` on Windows

Install the dependencies and launch VFXit with the same Python interpreter inside `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vfxit.py --test-pattern --preview-only
```

If `.venv` does not exist yet, run `python -m venv .venv` from the repository folder first.

If you launch VFXit with the **Run** button in VS Code, open the Command Palette with `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and select `.venv\Scripts\python.exe`.

## Pipeline

OpenCV captures webcam frames on a worker thread. The renderer pulls the newest available frame, uploads it once, and uses GPU shaders for scaling, colour conversion, and the smoke transition. Spout shares the finished texture with OBS.
