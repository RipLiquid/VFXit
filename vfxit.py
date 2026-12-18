"""VFXit real-time AI webcam effects for Windows."""

import argparse
import os
import sys
from math import ceil
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
from time import perf_counter

import cv2
import glfw
import moderngl
import numpy as np


GL_TEXTURE_2D = 0x0DE1
BACKGROUND_DELAY = 3.0
EMPTY_ROOM_CONFIRM = 0.35
SMOKE_DURATION = 0.9
STATUS_BADGE_SIZE = (254, 38)
VERTEX_SHADER = """
#version 330
out vec2 uv;
void main() {
    vec2 point = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = point;
    gl_Position = vec4(point * 2.0 - 1.0, 0.0, 1.0);
}
"""
COMPOSITE_SHADER = """
#version 330
uniform sampler2D camera;
uniform sampler2D background;
uniform sampler2D person_mask;
uniform sampler2D all_people_mask;
uniform sampler2D reaction_overlay;
uniform bool have_camera;
uniform bool test_pattern;
uniform bool live_background;
uniform bool mask_ready;
uniform bool blur_ready;
uniform bool overlay_ready;
uniform float camera_aspect;
uniform float background_aspect;
uniform float output_aspect;
uniform float time;
uniform float transition;
in vec2 uv;
out vec4 color;

vec2 camera_uv(float aspect) {
    vec2 scale = max(vec2(output_aspect / aspect, aspect / output_aspect), vec2(1.0));
    return (vec2(uv.x, 1.0 - uv.y) - 0.5) * scale + 0.5;
}

vec3 camera_image(sampler2D image, float aspect) {
    vec2 p = camera_uv(aspect);
    if (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) {
        return vec3(0.025, 0.035, 0.055);
    }
    return texture(image, p).bgr;
}

vec3 blur_background(vec3 live) {
    vec2 p = camera_uv(camera_aspect);
    if (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, vec2(1.0)))) return live;
    float person = smoothstep(0.15, 0.60, texture(all_people_mask, p).r);
    if (person >= 0.99) return live;
    vec2 spacing = 11.0 / vec2(textureSize(camera, 0));
    vec3 total = vec3(0.0);
    float weights = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            vec2 q = clamp(p + vec2(x, y) * spacing, vec2(0.0), vec2(1.0));
            float weight = exp(-0.30 * float(x*x + y*y))
                           * (1.0 - smoothstep(0.1, 0.4, texture(all_people_mask, q).r));
            total += texture(camera, q).bgr * weight;
            weights += weight;
        }
    }
    return mix(weights > 0.001 ? total / weights : live, live, person);
}

float hash(vec2 cell) {
    return fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 point) {
    vec2 cell = floor(point);
    vec2 f = smoothstep(vec2(0.0), vec2(1.0), fract(point));
    return mix(mix(hash(cell), hash(cell + vec2(1, 0)), f.x),
               mix(hash(cell + vec2(0, 1)), hash(cell + vec2(1, 1)), f.x), f.y);
}

void main() {
    vec3 live = vec3(0.025, 0.035, 0.055);
    // Swap to the cutout or the original still-room effect under the smoke.
    const float swap_time = 0.42;
    bool hidden = transition >= swap_time;
    if (test_pattern) {
        vec3 bars = 0.53 + 0.32 * cos(floor(uv.x * 8.0) + vec3(0, 2, 4));
        float marker = 1.0 - step(0.025, abs(uv.x - fract(time * 0.5)));
        live = mix(bars * (0.35 + uv.y * 0.65), vec3(1.0), marker);
        if (uv.y > 0.92) live = vec3(0.95, 0.32, 0.12);
        if (live_background && !hidden) {
            float subject = 1.0 - smoothstep(0.98, 1.0, length((uv - 0.5) / vec2(0.14, 0.32)));
            live = mix(live, vec3(0.08, 0.12, 0.20), subject);
        } else if (!live_background && hidden) {
            live = vec3(0.05, 0.10, 0.17) + vec3(0.04, 0.12, 0.13) * uv.y;
        }
    } else if (have_camera) {
        live = camera_image(camera, camera_aspect);
        if (!hidden && blur_ready) live = blur_background(live);
        if (hidden) {
            vec3 saved_room = camera_image(background, background_aspect);
            if (live_background && mask_ready) {
                float confidence = texture(person_mask, camera_uv(camera_aspect)).r;
                live = mix(live, saved_room, smoothstep(0.18, 0.45, confidence));
            } else {
                // Tracking is unavailable. Keep the person hidden using the saved room.
                live = saved_room;
            }
        }
        if (transition == 0.0 && overlay_ready) {
            vec2 p = camera_uv(camera_aspect);
            if (all(greaterThanEqual(p, vec2(0.0))) && all(lessThanEqual(p, vec2(1.0)))) {
                vec4 reaction = texture(reaction_overlay, p);
                live = mix(live, reaction.bgr, reaction.a);
            }
        }
    }

    if (transition > 0.0 && transition < 1.0) {
        vec2 p = (uv - 0.5) * vec2(output_aspect, 1.0);
        p.y -= 0.13 * transition;
        float clouds = 0.65 * noise(p * 9.0 - vec2(0, transition * 4.0))
                     + 0.35 * noise(p * 22.0 - vec2(0, transition * 6.0));
        float growth = smoothstep(0.0, swap_time, transition);
        float fade = smoothstep(swap_time, 1.0, transition);
        float radius = mix(0.04, 1.36, growth) + 0.2 * fade;
        float edge = radius - length(p) + 0.20 * (clouds - 0.5);
        float opacity = smoothstep(-0.07, 0.08, edge)
                      * smoothstep(0.0, 0.09, transition) * (1.0 - fade);
        vec3 smoke = mix(vec3(0.44, 0.49, 0.56), vec3(0.99, 0.98, 0.93), clouds);
        live = mix(live, smoke, opacity);
    }
    color = vec4(live, 1.0);
}
"""
PREVIEW_SHADER = """
#version 330
uniform sampler2D output_texture;
uniform sampler2D status_texture;
uniform vec2 preview_size;
uniform bool target_visible;
uniform vec2 target_position;
in vec2 uv;
out vec4 color;

void main() {
    vec2 size = vec2(textureSize(status_texture, 0));
    vec2 margin = vec2(12.0);
    vec2 fit = preview_size / (size + 2.0 * margin);
    float scale = min(1.0, min(fit.x, fit.y));
    vec2 point = (vec2(uv.x, 1.0 - uv.y) * preview_size / scale - margin) / size;
    if (all(greaterThanEqual(point, vec2(0.0))) && all(lessThan(point, vec2(1.0)))) {
        color = texture(status_texture, point);
    } else {
        color = texture(output_texture, uv);
        if (target_visible) {
            float radius = length((uv - target_position) * preview_size);
            float ring = smoothstep(13.0, 14.0, radius) * (1.0 - smoothstep(16.0, 17.0, radius));
            color.rgb = mix(color.rgb, vec3(0.34, 0.95, 0.66), ring);
        }
    }
}
"""


def preview_status(now, capture_at, transition, background_ready, have_frame,
                   tracking_ready=None, people=None):
    if capture_at is not None:
        remaining = ceil(capture_at - now)
        if remaining > 0:
            return f"Capturing in {remaining}s", (255, 196, 89)
        label = "Waiting for camera" if tracking_ready is None else "Step out to capture"
        return label, (255, 196, 89)
    if transition >= 1.0:
        if tracking_ready is False:
            return "Tracking paused  |  R", (255, 196, 89)
        return "Hidden  |  R to return", (137, 188, 255)
    if transition > 0.0:
        return "Vanishing...", (255, 196, 89)
    if not have_frame:
        return "Starting camera...", (255, 196, 89)
    if background_ready:
        if tracking_ready is False:
            return "Live  |  Step into view", (255, 196, 89)
        if people is not None and people > 1:
            return "Live | Tab to select", (104, 224, 157)
        return "Live  |  Space to vanish", (104, 224, 157)
    return "Live  |  B to capture", (104, 224, 157)


def draw_status_badge(label, accent):
    width, height = STATUS_BADGE_SIZE
    badge = np.empty((height, width, 3), dtype=np.uint8)
    badge[:] = (19, 26, 38)
    cv2.circle(badge, (16, 19), 5, accent, -1, cv2.LINE_AA)
    cv2.putText(badge, label, (30, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                (244, 247, 252), 1, cv2.LINE_AA)
    return badge


class Camera:
    def __init__(self, index, width, height, fps, backend="auto", identity=None):
        self.stop = Event()
        self.lock = Lock()
        self.latest = (0, None, 0.0, 0.0)
        self.error = None
        self.worker = Thread(target=self.capture, args=(index, width, height, fps, backend, identity), daemon=True)
        self.worker.start()

    def capture(self, index, width, height, fps, backend="auto", identity=None):
        from camera_devices import BACKENDS, resolve_camera

        device = None
        try:
            description = f"webcam {index}"
            if identity is not None:
                selected = resolve_camera(backend, identity)
                # The displayed index may have changed since camera detection.
                index = selected.index
                description = selected.name
            if backend == "auto":
                apis = (cv2.CAP_DSHOW, cv2.CAP_MSMF)
            else:
                apis = (BACKENDS[backend],)
            for api in apis:
                device = cv2.VideoCapture(index, api)
                if device.isOpened():
                    device.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    device.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    device.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    device.set(cv2.CAP_PROP_FPS, fps)
                    ok, frame = device.read()
                    if ok and frame is not None and frame.size:
                        break
                device.release()
                device = None
            else:
                if backend == "auto":
                    method = "DirectShow or Media Foundation"
                else:
                    method = "DirectShow" if backend == "dshow" else "Media Foundation"
                self.error = (f"No frames from {description} via {method}. "
                              "Check Windows camera access, close other camera apps, or select a different camera.")
                return
            print(f"Camera {description} via {device.getBackendName()}: "
                  f"{frame.shape[1]}x{frame.shape[0]}, driver reports "
                  f"{device.get(cv2.CAP_PROP_FPS):g} fps", flush=True)
            frames = 0
            start = perf_counter()
            input_fps = 0.0
            sequence = 0
            while not self.stop.is_set():
                sequence += 1
                frames += 1
                captured_at = perf_counter()
                elapsed = captured_at - start
                if elapsed >= 1.0:
                    input_fps = frames / elapsed
                    frames = 0
                    start = captured_at
                with self.lock:
                    self.latest = (sequence, frame, input_fps, captured_at)
                ok, frame = device.read()
                if not ok or frame is None or not frame.size:
                    if not self.stop.is_set():
                        self.error = "Webcam stopped delivering frames. Check the connection and restart."
                    return
        except (cv2.error, RuntimeError, ValueError, KeyError) as error:
            self.error = f"Camera error: {error}"
        finally:
            if device is not None:
                device.release()

    def snapshot(self):
        with self.lock:
            return self.latest

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2)


def run(args):
    if not glfw.init():
        raise RuntimeError("Could not initialize GLFW. Run VFXit in a Windows desktop session.")

    camera = None
    tracker = None
    effects = None
    hotkeys = None
    sender = None
    window = None
    try:
        live_background = getattr(args, "live_background", False)
        blur_enabled = getattr(args, "background_blur", False)
        if (live_background or blur_enabled) and not args.test_pattern:
            from background_model import BackgroundModel
            from person_tracker import PersonTracker

            tracker = PersonTracker(args.pose_model)
            plate = BackgroundModel()
            print("Local person tracking active. Tab cycles the target; Space locks it.", flush=True)
        if not args.test_pattern and (getattr(args, "reactions", False) or getattr(args, "eye_contact", False)):
            from frame_effects import FrameEffects

            effects = FrameEffects(args.pose_model.parent, reactions=args.reactions, gaze=args.eye_contact)
        if getattr(args, "global_hotkeys", False):
            from global_hotkeys import GlobalHotkeys

            hotkeys = GlobalHotkeys().start()
            for error in hotkeys.errors:
                print(f"Hotkey: {error}", flush=True)

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        window = glfw.create_window(960, 540, "VFXit Output", None, None)
        if window is None:
            raise RuntimeError("Could not create an OpenGL 3.3 window. Check your graphics driver.")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = moderngl.create_context(require=330)
        renderer = context.info["GL_RENDERER"]
        print(f"OpenGL renderer: {renderer}", flush=True)
        if any(name in renderer.lower() for name in ("llvmpipe", "softpipe", "software", "gdi generic")):
            raise RuntimeError("Software OpenGL detected. Select a hardware GPU and restart VFXit.")

        composite = context.program(vertex_shader=VERTEX_SHADER, fragment_shader=COMPOSITE_SHADER)
        preview = context.program(vertex_shader=VERTEX_SHADER, fragment_shader=PREVIEW_SHADER)
        composite_quad = context.vertex_array(composite, [])
        preview_quad = context.vertex_array(preview, [])
        camera_texture = context.texture((1, 1), 3)
        background_texture = context.texture((1, 1), 3)
        mask_texture = context.texture((1, 1), 1)
        mask_texture.repeat_x = mask_texture.repeat_y = False
        people_texture = context.texture((1, 1), 1)
        people_texture.repeat_x = people_texture.repeat_y = False
        overlay_texture = context.texture((1, 1), 4)
        overlay_texture.repeat_x = overlay_texture.repeat_y = False
        camera_texture.repeat_x = camera_texture.repeat_y = False
        status_texture = context.texture(STATUS_BADGE_SIZE, 3)
        displayed_status = None
        preview["output_texture"].value = 0
        preview["status_texture"].value = 2
        output_texture = None
        output_buffer = None
        width, height = (1920, 1080) if args.resolution == 1080 else (1280, 720)
        fps = args.fps
        transition_start = None
        capture_at = None
        empty_since = None
        background_ready = args.test_pattern
        tracked = None
        mask_ready = False
        blur_ready = False
        overlay_ready = False
        visible_since = perf_counter()
        composite["camera"].value = 0
        composite["background"].value = 1
        composite["person_mask"].value = 2
        composite["live_background"].value = live_background
        composite["all_people_mask"].value = 3
        composite["reaction_overlay"].value = 4

        if not args.preview_only:
            import SpoutGL

            sender = SpoutGL.SpoutSender()
            sender.setSenderName("VFXit")
            sender.setAutoShare(False)
            sender.setCPUshare(False)
        if not args.test_pattern:
            camera = Camera(args.camera, width, height, args.fps,
                            backend=getattr(args, "camera_backend", "auto"),
                            identity=getattr(args, "camera_id", None))

        def on_key(key_window, key, scancode, action, mods):
            nonlocal width, height, fps, transition_start, capture_at, empty_since, blur_enabled, visible_since, masked_sequence
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_F1:
                width, height = (1280, 720) if height == 1080 else (1920, 1080)
            elif key == glfw.KEY_F2:
                fps = 30 if fps == 60 else 60
            elif key == glfw.KEY_B and camera is not None:
                if transition_start is not None:
                    print("Return live with R before capturing a background.", flush=True)
                else:
                    capture_at = perf_counter() + BACKGROUND_DELAY
                    empty_since = None
                    print("Capturing the background in 3 seconds. Step out of frame.", flush=True)
            elif key == glfw.KEY_SPACE:
                if transition_start is not None:
                    return
                if capture_at is not None:
                    print("Wait for the background capture to finish.", flush=True)
                elif not background_ready:
                    print("Press B to capture the empty room first.", flush=True)
                elif live_background and tracker is not None and (
                        not mask_ready or not tracked.is_current(perf_counter()) or not tracker.lock_target()):
                    print("Wait for a valid target. Use Tab to select a person.", flush=True)
                else:
                    masked_sequence = 0
                    transition_start = perf_counter()
            elif key == glfw.KEY_TAB and tracker is not None and transition_start is None:
                tracker.cycle_target()
            elif key == glfw.KEY_H and tracker is not None:
                blur_enabled = not blur_enabled
                print(f"Background blur {'on' if blur_enabled else 'off'}.", flush=True)
            elif key == glfw.KEY_C and effects is not None and transition_start is None:
                effects.command("calibrate")
            elif effects is not None and glfw.KEY_0 <= key <= glfw.KEY_9 and transition_start is None:
                effects.command(chr(key))
            elif key == glfw.KEY_R:
                transition_start = None
                capture_at = None
                empty_since = None
                visible_since = perf_counter()
                masked_sequence = 0
                if tracker is not None:
                    tracker.unlock_target()
            elif key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(key_window, True)

        glfw.set_key_callback(window, on_key)
        commands = SimpleQueue()
        if getattr(args, "control_stdin", False):
            def receive_commands():
                pending = b""
                while True:
                    chunk = os.read(sys.stdin.fileno(), 256)
                    if not chunk:
                        return
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        commands.put(line.decode("ascii", errors="ignore").strip())
            Thread(target=receive_commands, daemon=True).start()
        command_keys = {"vanish": glfw.KEY_SPACE, "restore": glfw.KEY_R, "capture": glfw.KEY_B,
                        "select": glfw.KEY_TAB, "blur": glfw.KEY_H, "calibrate": glfw.KEY_C,
                        "quit": glfw.KEY_ESCAPE, **{str(i): glfw.KEY_0 + i for i in range(10)}}
        print("F1 resolution | F2 frame rate | B capture | Space vanish | R restore | Tab select | H blur | C calibrate | 0-9 reactions | Esc quit", flush=True)
        start = last_report = deadline = perf_counter()
        sequence = submitted_sequence = masked_sequence = 0
        refreshed_sequence = effect_sequence = 0
        uploaded_people_sequence = uploaded_overlay_sequence = None
        camera_key = None
        effect_status = ""
        rendered = missed = failed_sends = 0
        input_fps = 0.0
        worst_ms = 0.0
        spout_verified = False
        measured_mode = (width, height, fps)

        while not glfw.window_should_close(window):
            glfw.poll_events()
            if hotkeys is not None:
                for action in hotkeys.poll():
                    commands.put(action)
            while True:
                try:
                    command = commands.get_nowait()
                except Empty:
                    break
                key = command_keys.get(command)
                if key is not None:
                    on_key(window, key, 0, glfw.PRESS, 0)
            if glfw.window_should_close(window):
                break
            now = perf_counter()
            mode = (width, height, fps)
            if mode != measured_mode:
                measured_mode = mode
                last_report = deadline = now
                rendered = missed = failed_sends = 0
                worst_ms = 0.0
            if now < deadline:
                glfw.wait_events_timeout(deadline - now)
                continue
            period = 1 / fps
            skipped = int((now - deadline) / period)
            missed += skipped
            deadline += (skipped + 1) * period

            if camera is not None:
                if camera.error:
                    raise RuntimeError(camera.error)
                frame_sequence, frame, input_fps, captured_at = camera.snapshot()
                all_mask = None
                pose_result = None
                overlay = None
                processed = False
                capture_frame = frame if capture_at is not None and now >= capture_at else None
                if tracker is not None:
                    if frame_sequence != submitted_sequence:
                        tracker.submit(frame_sequence, captured_at, frame)
                        submitted_sequence = frame_sequence
                    tracked = tracker.snapshot()
                    current = tracked is not None and tracked.is_current(now)
                    capture_frame = None
                    if capture_at is not None and now >= capture_at:
                        if (current and tracked.captured_at >= capture_at and tracked.people == 0
                                and tracked.all_mask is not None):
                            if empty_since is None:
                                empty_since = tracked.captured_at
                            if tracked.captured_at - empty_since >= EMPTY_ROOM_CONFIRM:
                                capture_frame = tracked.frame
                        else:
                            empty_since = None

                if capture_frame is not None:
                    frame_height, frame_width = capture_frame.shape[:2]
                    if background_texture.size != (frame_width, frame_height):
                        background_texture.release()
                        background_texture = context.texture((frame_width, frame_height), 3)
                    if tracker is not None:
                        capture_frame = plate.capture(capture_frame)
                        refreshed_sequence = tracked.sequence
                    background_texture.write(memoryview(capture_frame), alignment=1)
                    capture_at = None
                    background_ready = True
                    print("Background captured. Press Space to vanish.", flush=True)

                if tracker is not None:
                    if (background_ready and transition_start is None and frame is not None
                            and background_texture.size != frame.shape[1::-1]):
                        background_ready = False
                    mask_ready = (current and tracked.mask is not None
                                  and tracked.frame.shape[1::-1] == background_texture.size)
                    if (live_background and background_ready and current
                            and tracked.sequence != refreshed_sequence and capture_at is None
                            and (transition_start is None or mask_ready)):
                        refreshed_sequence = tracked.sequence
                        refreshed = plate.refresh(tracked.frame, tracked.all_mask)
                        if refreshed is not None:
                            background_texture.write(memoryview(refreshed), alignment=1)
                    if (transition_start is not None and live_background and mask_ready):
                        # Render the frame that produced this mask, even if newer frames are waiting.
                        frame_sequence, frame, captured_at = tracked.sequence, tracked.frame, tracked.captured_at
                        if masked_sequence != tracked.sequence:
                            mask_size = tracked.mask.shape[::-1]
                            if mask_texture.size != mask_size:
                                mask_texture.release()
                                mask_texture = context.texture(mask_size, 1)
                                mask_texture.repeat_x = mask_texture.repeat_y = False
                            mask_texture.write(memoryview(tracked.mask), alignment=1)
                            masked_sequence = tracked.sequence
                    elif transition_start is None and current and (blur_enabled or effects is not None):
                        # Sharing the matched body result also avoids running pose detection twice.
                        frame_sequence, frame, captured_at = tracked.sequence, tracked.frame, tracked.captured_at
                        all_mask, pose_result = tracked.all_mask, tracked.pose_result

                if transition_start is None and frame is not None and effects is not None:
                    if effect_sequence != frame_sequence:
                        effects.submit(frame_sequence, captured_at, frame, all_mask, pose_result)
                        effect_sequence = frame_sequence
                    result = effects.snapshot()
                    if (result is not None and result.captured_at >= visible_since
                            and now - result.captured_at <= 0.35):
                        frame_sequence, frame, all_mask = result.sequence, result.frame, result.all_mask
                        overlay, processed = result.overlay, True
                        effect_status = result.status

                blur_ready = blur_enabled and transition_start is None and all_mask is not None
                if blur_ready and uploaded_people_sequence != frame_sequence:
                    mask_size = all_mask.shape[::-1]
                    if people_texture.size != mask_size:
                        people_texture.release()
                        people_texture = context.texture(mask_size, 1)
                        people_texture.repeat_x = people_texture.repeat_y = False
                    people_texture.write(memoryview(all_mask), alignment=1)
                    uploaded_people_sequence = frame_sequence

                overlay_ready = transition_start is None and overlay is not None
                if overlay_ready and uploaded_overlay_sequence != frame_sequence:
                    overlay_size = (overlay.shape[1], overlay.shape[0])
                    if overlay_texture.size != overlay_size:
                        overlay_texture.release()
                        overlay_texture = context.texture(overlay_size, 4)
                        overlay_texture.repeat_x = overlay_texture.repeat_y = False
                    overlay_texture.write(memoryview(overlay), alignment=1)
                    uploaded_overlay_sequence = frame_sequence

                new_key = (frame_sequence, processed)
                if frame is not None and new_key != camera_key:
                    frame_size = frame.shape[1::-1]
                    if camera_texture.size != frame_size:
                        camera_texture.release()
                        camera_texture = context.texture(frame_size, 3)
                        camera_texture.repeat_x = camera_texture.repeat_y = False
                    camera_texture.write(memoryview(frame), alignment=1)
                    sequence = frame_sequence
                    camera_key = new_key

            if output_texture is None or output_texture.size != (width, height):
                if output_buffer is not None:
                    output_buffer.release()
                    output_texture.release()
                output_texture = context.texture((width, height), 4)
                output_buffer = context.framebuffer(color_attachments=[output_texture])

            output_buffer.use()
            context.viewport = (0, 0, width, height)
            camera_texture.use(location=0)
            background_texture.use(location=1)
            mask_texture.use(location=2)
            people_texture.use(location=3)
            overlay_texture.use(location=4)
            composite["mask_ready"].value = mask_ready
            composite["blur_ready"].value = blur_ready
            composite["overlay_ready"].value = overlay_ready
            composite["test_pattern"].value = args.test_pattern
            composite["have_camera"].value = sequence > 0
            composite["camera_aspect"].value = camera_texture.width / camera_texture.height
            composite["background_aspect"].value = background_texture.width / background_texture.height
            composite["output_aspect"].value = width / height
            composite["time"].value = now - start
            transition = 0.0 if transition_start is None else min(1.0, (now - transition_start) / SMOKE_DURATION)
            status = preview_status(now, capture_at, transition, background_ready,
                                    args.test_pattern or sequence > 0,
                                    mask_ready if live_background and tracker is not None else None,
                                    tracked.people if tracked is not None else None)
            composite["transition"].value = transition
            composite_quad.render(moderngl.TRIANGLES, vertices=3)

            if sender is not None:
                sent = sender.sendTexture(
                    output_texture.glo, GL_TEXTURE_2D, width, height,
                    not args.flip_spout, output_buffer.glo,
                )
                if not sent:
                    failed_sends += 1
                elif not spout_verified:
                    if not sender.isGLDXReady() or sender.getCPUshare():
                        raise RuntimeError("Spout GPU texture sharing is unavailable. Select the same GPU in VFXit and OBS, or run --preview-only.")
                    print("Spout GPU texture sharing active: VFXit", flush=True)
                    spout_verified = True

            window_width, window_height = glfw.get_framebuffer_size(window)
            scale = min(window_width / width, window_height / height)
            fitted_width, fitted_height = int(width * scale), int(height * scale)
            if fitted_width > 0 and fitted_height > 0:
                context.screen.use()
                context.screen.clear(0.025, 0.035, 0.055)
                context.viewport = ((window_width - fitted_width) // 2, (window_height - fitted_height) // 2, fitted_width, fitted_height)
                if status != displayed_status:
                    status_texture.write(draw_status_badge(*status), alignment=1)
                    displayed_status = status
                output_texture.use(location=0)
                status_texture.use(location=2)
                preview["preview_size"].value = (fitted_width, fitted_height)
                target_visible = (tracker is not None and transition_start is None and tracked is not None
                                  and tracked.is_current(now) and tracked.people > 1
                                  and tracked.target_center is not None)
                preview["target_visible"].value = target_visible
                if target_visible:
                    target_x, target_y = tracked.target_center
                    output_aspect = width / height
                    camera_aspect = camera_texture.width / camera_texture.height
                    preview["target_position"].value = (
                        0.5 + (target_x - 0.5) / max(output_aspect / camera_aspect, 1.0),
                        0.5 - (target_y - 0.5) / max(camera_aspect / output_aspect, 1.0),
                    )
                preview_quad.render(moderngl.TRIANGLES, vertices=3)
                glfw.swap_buffers(window)

            rendered += 1
            finished = perf_counter()
            worst_ms = max(worst_ms, (finished - now) * 1000)
            elapsed = finished - last_report
            if elapsed >= 1.0:
                source = "test pattern" if args.test_pattern else f"camera {camera_texture.width}x{camera_texture.height} {input_fps:.1f} measured fps"
                report = f"{width}x{height}@{fps} | {source} | output {rendered / elapsed:.1f} fps | missed {missed} | worst render loop {worst_ms:.1f} ms"
                if sender is not None:
                    report += f" | Spout send errors {failed_sends}"
                if tracked is not None and tracked.target_index is not None:
                    report += f" | Target {tracked.target_index}/{tracked.people}"
                if effects is not None and transition_start is None and effect_status:
                    report += f" | {effect_status}"
                glfw.set_window_title(window, f"VFXit Output | {status[0]} | {report}")
                print(report, flush=True)
                last_report = finished
                rendered = missed = failed_sends = 0
                worst_ms = 0.0
            if args.seconds is not None and finished - start >= args.seconds:
                break
    finally:
        if hotkeys is not None:
            hotkeys.close()
        if effects is not None:
            effects.close()
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.close()
        if sender is not None:
            sender.releaseSender()
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Windows webcam index")
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto",
                        help="Camera backend (use an explicit backend for a named camera selection)")
    parser.add_argument("--camera-id", metavar="IDENTITY",
                        help="Stable path: or name: value from the camera list")
    parser.add_argument("--resolution", choices=(720, 1080), type=int, default=1080)
    parser.add_argument("--fps", choices=(30, 60), type=int, default=60)
    parser.add_argument("--test-pattern", action="store_true", help="Use an animated GPU test pattern in place of the webcam")
    parser.add_argument("--preview-only", action="store_true", help="Run without a Spout sender")
    parser.add_argument("--live-background", action="store_true", help="Hide only the tracked person")
    parser.add_argument("--background-blur", action="store_true", help="Start with AI background blur")
    parser.add_argument("--eye-contact", action="store_true", help="Experiment with local gaze correction")
    parser.add_argument("--reactions", action="store_true", help="Enable MemeMorph reaction overlays")
    parser.add_argument("--global-hotkeys", action="store_true", help="Register Windows Ctrl+Alt hotkeys")
    parser.add_argument("--control-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pose-model", type=Path,
                        default=Path(__file__).resolve().parent / "models" / "pose_landmarker_lite.task",
                        help="MediaPipe Pose Landmarker model for webcam tracking")
    parser.add_argument("--flip-spout", action="store_true", help="Reverse the default vertical orientation of the Spout stream")
    parser.add_argument("--seconds", type=float, help="Exit after this many seconds (for smoke testing)")
    args = parser.parse_args()
    if args.camera_id is not None and args.camera_backend == "auto":
        parser.error("--camera-id requires --camera-backend dshow or msmf")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    try:
        run(args)
    except (RuntimeError, ImportError, moderngl.Error) as error:
        print(f"VFXit: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
