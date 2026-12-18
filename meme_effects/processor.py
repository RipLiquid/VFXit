"""MemeMorph reactions on an existing camera frame, without a second webcam."""

from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from .app_config import load_local_config, load_mememorph_config
from .features import (
    BLENDSHAPE_NAMES, CALIBRATION_KEYS, GifPlayer, analyze_face, analyze_hands,
    build_neutral_baseline, calculate_face_delta, reaction_layer,
)
from .overlays import animated_reaction
from .reaction_engine import MANUAL_KEYS, REACTIONS, choose_reaction, configure_reaction_engine


DEFAULT_ASSETS = Path(__file__).resolve().parent / "assets" / "reactions"
MANUAL_REACTION_SECONDS = 3.0
VALIDATION_LIMITS = {
    "blink": 0.35, "squint": 0.25, "wide": 0.20, "brow_down": 0.25,
    "brow_inner_up": 0.25, "jaw_open": 0.18, "mouth_smile": 0.22,
    "mouth_frown": 0.22, "mouth_pucker": 0.28, "mouth_funnel": 0.24,
    "mouth_press": 0.25, "mouth_roll": 0.25, "side_eye": 0.24,
}


class NeutralCalibration:
    """Learn and validate a neutral baseline using MemeMorph's four phases."""

    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.phase = "warming"
        self.started_at = None
        self.samples = []
        self.candidate = None
        self.baseline = None

    def _advance(self, phase, now):
        self.phase = phase
        self.started_at = now
        self.samples.clear()

    def update(self, face, now):
        if self.baseline is not None:
            return
        if face is None:
            self.reset()
            return
        if self.started_at is None:
            self.started_at = now
        elapsed = now - self.started_at
        if self.phase == "warming":
            if elapsed >= float(self.settings["warmup_seconds"]):
                self._advance("capturing", now)
            return

        self.samples.append({key: face[key] for key in CALIBRATION_KEYS})
        if self.phase == "capturing":
            if elapsed >= float(self.settings["capture_seconds"]) and len(self.samples) >= int(self.settings["min_samples"]):
                self.candidate = build_neutral_baseline(self.samples)
                self._advance("validating", now)
        elif self.phase == "validating":
            if elapsed >= float(self.settings["validation_seconds"]):
                median = build_neutral_baseline(self.samples)
                stable = all(abs(median[key] - self.candidate[key]) <= limit
                             for key, limit in VALIDATION_LIMITS.items())
                if stable:
                    self._advance("arming", now)
                else:
                    self.reset()
        elif self.phase == "arming":
            if elapsed >= float(self.settings["arming_seconds"]) and len(self.samples) >= 16:
                self.baseline = build_neutral_baseline(self.samples)
                self._advance("ready", now)


class ReactionProcessor:
    """Single-worker face/hand/pose inference and straight-alpha BGRA overlays.

    Feed each unmodified BGR camera frame once, either via process_overlay()
    for a GPU compositor or process() for a CPU composition. A pose result
    from the same frame may be injected to share VFXit's body detector.
    """

    def __init__(self, models_dir, assets_dir=None, *, config=None, use_azure=False):
        import mediapipe as mp
        from .hand_tracker import HandTracker

        self.mp = mp
        self.models_dir = Path(models_dir)
        config = config if config is not None else (
            load_mememorph_config() if use_azure else load_local_config()
        )
        configure_reaction_engine(config)
        self.app = config["app"]
        self.calibration = NeutralCalibration(config["calibration"])
        self.reactions = dict(REACTIONS)
        self.players = {}
        assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS
        for reaction, settings in self.reactions.items():
            try:
                self.players[reaction] = GifPlayer(assets_dir / settings["file"])
            except (OSError, ValueError) as error:
                print(f"MemeMorph: can't read {settings['file']}, using built-in graphic: {error}", flush=True)

        self.face_detector = None
        self.hand_detector = None
        self.pose_detector = None
        try:
            self.face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self._model("face_landmarker.task"))),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_face_blendshapes=True,
                )
            )
            self.hand_detector = HandTracker(self._model("hand_landmarker.task"))
        except Exception:
            self.close()
            raise

        self.frame_counter = 0
        self.last_timestamp = -1
        self.face_result = None
        self.hand_result = None
        self.pose_result = None
        self.using_shared_pose = False
        self.face_landmarks = None
        self.status = "Reactions: look at camera"
        self.active = None
        self.candidate = None
        self.candidate_since = None
        self.last_seen = 0.0
        self.display = None
        self.display_started = 0.0
        self.manual = None
        self.manual_until = 0.0
        self.commands_lock = Lock()
        self.pending_manual = None
        self.pending_recalibrate = False

    def _model(self, name):
        path = self.models_dir / name
        if not path.is_file():
            raise RuntimeError(f"MemeMorph model missing at {path}. Install the vision models first.")
        return path

    def trigger(self, key_or_name):
        """Queue a three-second manual reaction from a key (0–9) or name."""
        reaction = MANUAL_KEYS.get(ord(key_or_name)) if isinstance(key_or_name, str) and len(key_or_name) == 1 else key_or_name
        if isinstance(reaction, int):
            reaction = MANUAL_KEYS.get(reaction)
        if reaction not in self.reactions:
            return False
        with self.commands_lock:
            self.pending_manual = reaction
        return True

    def recalibrate(self):
        with self.commands_lock:
            self.pending_recalibrate = True

    def _consume_commands(self, now):
        with self.commands_lock:
            reset = self.pending_recalibrate
            manual = self.pending_manual
            self.pending_recalibrate = False
            self.pending_manual = None
        if reset:
            self.calibration.reset()
            self.active = self.candidate = self.manual = None
            self.candidate_since = None
            self.last_seen = 0.0
        if manual:
            self.manual = manual
            self.manual_until = now + MANUAL_REACTION_SECONDS
            # A repeated manual trigger restarts an animation.
            self.display = None
        if now >= self.manual_until:
            self.manual = None

    def _should_detect(self, result, interval_key):
        return result is None or self.frame_counter % max(1, int(self.app[interval_key])) == 0

    def _detect(self, frame, pose_result):
        height, width = frame.shape[:2]
        ratio = min(1.0, int(self.app["detection_width"]) / width, int(self.app["detection_height"]) / height)
        image = frame if ratio == 1.0 else cv2.resize(
            frame, (max(1, int(width * ratio)), max(1, int(height * ratio))), interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        self.frame_counter += 1
        timestamp = max(self.last_timestamp + 1, int(perf_counter() * 1000))
        self.last_timestamp = timestamp

        if self._should_detect(self.face_result, "face_detection_every_n_frames"):
            self.face_result = self.face_detector.detect_for_video(mp_image, timestamp)
        if self._should_detect(self.hand_result, "hand_detection_every_n_frames"):
            self.hand_result = self.hand_detector.detect(mp_image, timestamp)
        if pose_result is not None:
            self.pose_result = pose_result
        else:
            if self.using_shared_pose:
                self.pose_result = None
            if self.pose_detector is None:
                from .pose_tracker import PoseTracker
                self.pose_detector = PoseTracker(self._model("pose_landmarker_lite.task"))
                self.pose_result = None
            if self._should_detect(self.pose_result, "pose_detection_every_n_frames"):
                self.pose_result = self.pose_detector.detect(mp_image, timestamp)
        self.using_shared_pose = pose_result is not None

        self.face_landmarks = self.face_result.face_landmarks[0] if self.face_result.face_landmarks else None
        values = {}
        if self.face_result.face_blendshapes:
            for category in self.face_result.face_blendshapes[0]:
                name = getattr(category, "category_name", "") or ""
                if name not in BLENDSHAPE_NAMES and 0 <= category.index < len(BLENDSHAPE_NAMES):
                    name = BLENDSHAPE_NAMES[category.index]
                if name in BLENDSHAPE_NAMES:
                    values[name] = category.score
        return analyze_face(values), analyze_hands(self.hand_result)

    def _update_reaction(self, now, detected):
        if self.active is not None:
            if detected == self.active:
                self.last_seen = now
            elif now - self.last_seen > self.reactions[self.active]["release"]:
                self.active = self.candidate = None
                self.candidate_since = None

        if self.active is not None:
            return
        if detected is None:
            self.candidate = self.candidate_since = None
        elif detected != self.candidate:
            self.candidate = detected
            self.candidate_since = now
        elif now - self.candidate_since >= self.reactions[detected]["hold"]:
            self.active = detected
            self.last_seen = now
            self.candidate = self.candidate_since = None

    def process_overlay(self, frame, *, pose_result=None):
        """Return a transparent or active straight-alpha BGRA overlay."""
        face, hands = self._detect(frame, pose_result)
        now = perf_counter()
        self._consume_commands(now)
        self.calibration.update(face if self.face_landmarks else None, now)
        if self.calibration.baseline is not None and self.face_landmarks:
            detected = choose_reaction(
                face, calculate_face_delta(face, self.calibration.baseline),
                self.face_landmarks, self.pose_result, hands,
            )
            self._update_reaction(now, detected)
        else:
            self.active = self.candidate = self.candidate_since = None

        display = self.manual or self.active
        if display != self.display:
            old_player = self.players.get(self.display)
            if old_player:
                old_player.stop()
            new_player = self.players.get(display)
            if new_player:
                new_player.start(now)
            self.display = display
            self.display_started = now

        if not display:
            self.status = (
                "Reactions: look at camera" if not self.face_landmarks
                else f"Reactions: {self.calibration.phase}"
            )
            return np.zeros((*frame.shape[:2], 4), dtype=np.uint8)

        self.status = self.reactions[display]["label"]
        scale = self.reactions[display]["overlay_scale"]
        player = self.players.get(display)
        if player and player.available() and self.face_landmarks:
            return reaction_layer(frame.shape, player.get_frame(now), self.face_landmarks, scale)
        return animated_reaction(frame.shape, display, self.face_landmarks, now - self.display_started, scale)

    def process(self, frame, *, pose_result=None):
        """Apply reactions with a CPU blend to a copy of the supplied frame."""
        layer = self.process_overlay(frame, pose_result=pose_result)
        alpha = layer[:, :, 3:4].astype(np.float32) / 255.0
        return (frame * (1.0 - alpha) + layer[:, :, :3] * alpha).round().astype(np.uint8)

    apply = process

    def close(self):
        for name in ("face_detector", "hand_detector", "pose_detector"):
            detector = getattr(self, name, None)
            if detector is not None:
                detector.close()
                setattr(self, name, None)
