# VFXit Studio

VFXit Studio combines GPU webcam effects with MemeMorph's local facial expression, hand gesture, and body pose detection. It supports smoke vanish, adaptive live-room replacement, selecting a tracked person, background blur, experimental eye contact, and ten animated reactions. The original CLI defaults to 1080p/60 output. Start the desktop studio at 720p/30 when using AI effects.

## Install and launch the studio

Use Windows, 64-bit Python 3.12, and an OpenGL 3.3 graphics driver. Double-click **Install VFXit.cmd** from an extracted source package. Setup installs dependencies and downloads the three official MediaPipe models. It creates a VFXit Studio shortcut in your Start menu and installs under your local application data directory.

Developers can use a dedicated environment instead:

```powershell
py -3.12 -m venv .venv-studio
.\.venv-studio\Scripts\python.exe -m pip install -r requirements-studio.txt
New-Item -ItemType Directory -Force models | Out-Null
$root = 'https://storage.googleapis.com/mediapipe-models'
Invoke-WebRequest "$root/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" -OutFile models/pose_landmarker_lite.task
Invoke-WebRequest "$root/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" -OutFile models/face_landmarker.task
Invoke-WebRequest "$root/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile models/hand_landmarker.task
.\.venv-studio\Scripts\python.exe studio.py
```

The desktop control panel uses a GitHub-inspired dark theme. Pick a camera by its Windows device name (including virtual and phone camera devices if Windows lists them), choose resolution and effects, and click **Start camera**. **Refresh cameras** updates the list without opening any device. VFXit resolves the selected device again before capture and reports an error if it is unavailable rather than silently opening a different webcam. The separate preview window shows the outgoing feed with a local status badge and, when choosing from multiple people, a green target marker. Keep **Preview only** selected to test before using OBS. Stop the camera before changing startup options.

Enable **AI person removal** and capture an empty room. Press **Tab** or select **Select next person** to change the target when multiple people are detected, then vanish to lock the selection. Unobstructed areas can gradually refresh in the saved plate; capture again after moving the camera. If the lock is lost or ambiguous, the saved room is shown. Return live and reselect before trying again. The tracker is based on geometry rather than personal identity and cannot guarantee separation of heavily overlapping people.

**Background blur** uses the union of the detected person silhouettes to keep people sharp. **Eye contact** uses a conservative local iris warp from face landmarks and skips uncertain frames; look at the lens and click **Calibrate face** for a personalized reference. It is an experimental effect with a small useful range. **MemeMorph reactions** use face, hand and body landmarks, neutral calibration and animated overlays; click a number to try a reaction manually. The original custom GIF assets were not present in the source repository, so the studio ships original generated reaction graphics and supports optional GIFs as described in [MemeMorph's notice](meme_effects/NOTICE.md).

Enable **Global keyboard shortcuts** to use Ctrl+Alt+B for capture, Ctrl+Alt+V to vanish, and Ctrl+Alt+R to restore even with another window focused.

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
| `Tab` | Cycle the selected person while live |
| `H` | Toggle blur if tracking is enabled |
| `C` | Recalibrate enabled face effects |
| `0`–`9` | Trigger an enabled MemeMorph reaction |

Use `--resolution 720 --fps 30` to set the starting mode. The webcam negotiates its own capture mode when VFXit starts. A 30 fps webcam supplies up to 30 distinct camera frames per second even when VFXit renders at 60 fps.

## Try the smoke effect

1. Start the webcam preview. Focus it, press **B**, and step out of frame for the three-second capture. Wait for **Space to vanish**.
2. Return to frame and press **Space** to switch to the saved background behind the smoke. Press **R** to return to live video right away.
3. Recapture if the camera or lighting changes. The saved frame lasts for the current session.

In `--test-pattern` mode, press **Space** to try the built-in reveal immediately. Status badges appear in the preview only.

## Try live-background vanish

The selected person's silhouette is filled from the adaptive room plate while the rest of the webcam feed stays live. Use a fixed camera and steady lighting.

Create a separate `.venv-live-background` environment and use its Python for both the MediaPipe install and the launch.

```powershell
python -m venv .venv-live-background
.\.venv-live-background\Scripts\python.exe -m pip install -r requirements-live-background.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -OutFile 'models/pose_landmarker_lite.task'
.\.venv-live-background\Scripts\python.exe vfxit.py --live-background --preview-only --resolution 720 --fps 30
```

Press **B** and step out until **Background captured**. Return to view, select a target if needed, and press **Space**. Motion beside you should continue. Press **R** to return to live video and release the target lock.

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

OpenCV captures webcam frames on a worker thread. MediaPipe body inference returns matched camera frames and person masks. The optional face effects worker consumes bounded frame jobs and can reuse selected body landmarks for reactions. GPU shaders composite the selected-person cutout, blur, reaction overlays, and smoke, then Spout shares the final texture with OBS. The preview badge and target marker are local UI only.

MemeMorph's source and MIT license are preserved in [meme_effects](meme_effects/NOTICE.md). The integration also preserves its original Git history. Video and inference run locally.
