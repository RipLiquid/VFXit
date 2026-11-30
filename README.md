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

1. Start the webcam preview. Focus it, press **B**, and step out of frame for the three-second capture. Wait for **Space to vanish**.
2. Return to frame and press **Space** to switch to the saved background behind the smoke. Press **R** to return to live video right away.
3. Recapture if the camera or lighting changes. The saved frame lasts for the current session.

In `--test-pattern` mode, press **Space** to try the built-in reveal immediately. Status badges appear in the preview only.

## Try live-background vanish

This prototype tracks one person. The saved room fills the area they block, while the rest of the webcam feed stays live. Use a fixed camera and steady lighting.

Create a separate `.venv-live-background` environment and use its Python for both the MediaPipe install and the launch.

```powershell
python -m venv .venv-live-background
.\.venv-live-background\Scripts\python.exe -m pip install -r requirements-live-background.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -OutFile 'models/pose_landmarker_lite.task'
.\.venv-live-background\Scripts\python.exe vfxit.py --live-background --preview-only --resolution 720 --fps 30
```

Press **B** and step out until **Background captured**. Return to view, wait for **Space to vanish**, and press **Space**. Motion beside you should continue. Press **R** to return to live video. If tracking loses the subject or sees multiple people, VFXit shows the saved room until one person is tracked again.

Add `--test-pattern` to check the effect without a camera or model. Remove `--preview-only` to send the webcam version to OBS.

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
