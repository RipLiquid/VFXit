# VFXit

VFXit (Visual Effects Exit) is a Windows desktop project for real-time webcam effects in meetings. It can hide the live camera behind a GPU-rendered smoke puff and reveal a still of the empty room. The default output is **1080p at 60 fps**.

## Run on Windows

Use 64-bit Python 3.12 and a graphics driver with OpenGL 3.3 support. From the repository folder in PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vfxit.py --test-pattern --preview-only
```

The moving test pattern lets you check the renderer without a webcam or OBS. Omit `--test-pattern` to use your webcam, or add `--camera 1` to try the second camera. Remove `--preview-only` to publish the feed to Spout.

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

1. Install the [OBS Spout2 plug-in](https://github.com/Off-World-Live/obs-spout2-plugin). On a dual-GPU PC, run OBS and VFXit on the same GPU.
2. Start VFXit without `--preview-only`. Add **Spout2 Capture** in OBS and choose the `VFXit` sender. If the test pattern's orange strip appears at the bottom, restart VFXit with `--flip-spout`.
3. Match the output resolution and frame rate in OBS. Start **OBS Virtual Camera** and select it in your meeting app.

## Fix missing OpenCV on Windows

With the standard environment from [Run on Windows](#run-on-windows), use the same interpreter to install and run.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vfxit.py --test-pattern --preview-only
```

In VS Code, choose **Python: Select Interpreter** and point it at `.venv\Scripts\python.exe`.

## Pipeline

OpenCV captures webcam frames on a worker thread. The renderer pulls the newest available frame, uploads it once, and uses GPU shaders for scaling, colour conversion, and the smoke transition. Spout shares the finished texture with OBS.
