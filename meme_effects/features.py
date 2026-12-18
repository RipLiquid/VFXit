"""Reusable analysis and overlay code from MemeMorph (MIT)."""

import math
import time

import cv2
import numpy as np
from PIL import Image, ImageSequence

from .app_config import load_local_config


CALIBRATION_KEYS = [
    "blink",
    "squint",
    "wide",
    "brow_down",
    "brow_inner_up",
    "brow_outer_left",
    "brow_outer_right",
    "brow_asymmetry",
    "jaw_open",
    "mouth_smile",
    "mouth_frown",
    "mouth_pucker",
    "mouth_funnel",
    "mouth_press",
    "mouth_roll",
    "look_left",
    "look_right",
    "side_eye",
]


BLENDSHAPE_NAMES = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
]


class GifPlayer:
    def __init__(self, path):
        self.frames = []
        self.durations = []
        self.total_duration = 0.0
        self.started_at = None
        self.load(path)

    def load(self, path):
        if not path.is_file():
            return

        with Image.open(path) as gif:
            for source_frame in ImageSequence.Iterator(gif):
                rgba = source_frame.convert("RGBA")
                bgra = cv2.cvtColor(np.array(rgba), cv2.COLOR_RGBA2BGRA)
                duration_ms = source_frame.info.get("duration", gif.info.get("duration", 80))
                duration_ms = max(int(duration_ms or 80), 20)
                self.frames.append(bgra)
                self.durations.append(duration_ms / 1000.0)

        self.total_duration = sum(self.durations)

        print(
            f"[LOADED] {path.name:<28} "
            f"{len(self.frames):>3} frame(s)"
        )

    def available(self):
        return bool(self.frames) and self.total_duration > 0

    def start(self, now=None):
        self.started_at = now if now is not None else time.perf_counter()

    def stop(self):
        self.started_at = None

    def get_frame(self, now=None):
        if not self.available():
            return None

        now = now if now is not None else time.perf_counter()

        if self.started_at is None:
            self.start(now)

        elapsed = (now - self.started_at) % self.total_duration
        accumulated = 0.0

        for index, duration in enumerate(self.durations):
            accumulated += duration
            if elapsed <= accumulated:
                return self.frames[index]

        return self.frames[-1]


def average(a, b):
    return (a + b) / 2.0


def get_value(values, name):
    return values.get(name, 0.0)


def ema(previous, new_value, alpha=0.18):
    """Exponential moving average for stable inference timing numbers."""
    if previous <= 0.0:
        return new_value
    return previous * (1.0 - alpha) + new_value * alpha


def point_xy(landmark):
    return np.array([landmark.x, landmark.y], dtype=np.float32)


def distance_landmarks(a, b):
    return float(np.linalg.norm(point_xy(a) - point_xy(b)))


def distance_points(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def joint_angle(a, b, c):
    ba = point_xy(a) - point_xy(b)
    bc = point_xy(c) - point_xy(b)

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator <= 1e-8:
        return 180.0

    cosine = float(np.dot(ba, bc) / denominator)
    cosine = np.clip(cosine, -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def get_face_bounds_normalized(face_landmarks):
    xs = [landmark.x for landmark in face_landmarks]
    ys = [landmark.y for landmark in face_landmarks]

    return min(xs), min(ys), max(xs), max(ys)


def get_face_box_pixels(face_landmarks, frame_width, frame_height):
    x1, y1, x2, y2 = get_face_bounds_normalized(face_landmarks)

    return (
        int(x1 * frame_width),
        int(y1 * frame_height),
        int(x2 * frame_width),
        int(y2 * frame_height),
    )


def reaction_layer(frame_shape, gif_frame, face_landmarks, scale):
    """
    Preserve the GIF's aspect ratio and center it on the head.
    """
    frame_height, frame_width = frame_shape[:2]
    overlay = np.zeros((frame_height, frame_width, 4), dtype=np.uint8)
    if gif_frame is None or not face_landmarks:
        return overlay

    face_x1, face_y1, face_x2, face_y2 = get_face_box_pixels(
        face_landmarks,
        frame_width,
        frame_height,
    )

    face_height = max(face_y2 - face_y1, 1)
    face_center_x = (face_x1 + face_x2) // 2
    face_center_y = (face_y1 + face_y2) // 2

    gif_height, gif_width = gif_frame.shape[:2]

    target_height = max(1, int(face_height * scale))
    target_width = max(1, int(target_height * gif_width / max(gif_height, 1)))

    # Prevent oversized overlays.
    max_width = max(1, int(frame_width * 0.55))
    max_height = max(1, int(frame_height * 0.72))

    if target_width > max_width:
        ratio = max_width / target_width
        target_width = max(1, int(target_width * ratio))
        target_height = max(1, int(target_height * ratio))

    if target_height > max_height:
        ratio = max_height / target_height
        target_width = max(1, int(target_width * ratio))
        target_height = max(1, int(target_height * ratio))

    center_y = int(face_center_y - face_height * 0.08)

    x1 = int(face_center_x - target_width / 2)
    y1 = int(center_y - target_height / 2)
    x2 = x1 + target_width
    y2 = y1 + target_height

    clipped_x1 = max(0, x1)
    clipped_y1 = max(0, y1)
    clipped_x2 = min(frame_width, x2)
    clipped_y2 = min(frame_height, y2)

    if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
        return overlay

    resized = cv2.resize(
        gif_frame,
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )

    source_x1 = clipped_x1 - x1
    source_y1 = clipped_y1 - y1
    source_x2 = source_x1 + (clipped_x2 - clipped_x1)
    source_y2 = source_y1 + (clipped_y2 - clipped_y1)

    overlay[clipped_y1:clipped_y2, clipped_x1:clipped_x2] = (
        resized[source_y1:source_y2, source_x1:source_x2]
    )
    return overlay


def analyze_face(values):
    blink = average(
        get_value(values, "eyeBlinkLeft"),
        get_value(values, "eyeBlinkRight"),
    )

    squint = average(
        get_value(values, "eyeSquintLeft"),
        get_value(values, "eyeSquintRight"),
    )

    wide = average(
        get_value(values, "eyeWideLeft"),
        get_value(values, "eyeWideRight"),
    )

    brow_down = average(
        get_value(values, "browDownLeft"),
        get_value(values, "browDownRight"),
    )

    brow_outer_left = get_value(values, "browOuterUpLeft")
    brow_outer_right = get_value(values, "browOuterUpRight")

    mouth_smile = average(
        get_value(values, "mouthSmileLeft"),
        get_value(values, "mouthSmileRight"),
    )

    mouth_frown = average(
        get_value(values, "mouthFrownLeft"),
        get_value(values, "mouthFrownRight"),
    )

    mouth_press = average(
        get_value(values, "mouthPressLeft"),
        get_value(values, "mouthPressRight"),
    )

    mouth_roll = average(
        get_value(values, "mouthRollLower"),
        get_value(values, "mouthRollUpper"),
    )

    look_left = average(
        get_value(values, "eyeLookOutLeft"),
        get_value(values, "eyeLookInRight"),
    )

    look_right = average(
        get_value(values, "eyeLookInLeft"),
        get_value(values, "eyeLookOutRight"),
    )

    return {
        "blink": blink,
        "squint": squint,
        "wide": wide,
        "brow_down": brow_down,
        "brow_inner_up": get_value(values, "browInnerUp"),
        "brow_outer_left": brow_outer_left,
        "brow_outer_right": brow_outer_right,
        "brow_asymmetry": abs(brow_outer_left - brow_outer_right),
        "jaw_open": get_value(values, "jawOpen"),
        "mouth_smile": mouth_smile,
        "mouth_frown": mouth_frown,
        "mouth_pucker": get_value(values, "mouthPucker"),
        "mouth_funnel": get_value(values, "mouthFunnel"),
        "mouth_press": mouth_press,
        "mouth_roll": mouth_roll,
        "look_left": look_left,
        "look_right": look_right,
        "side_eye": max(look_left, look_right),
    }


def build_neutral_baseline(samples):
    """Use the median so blinking/noise does not distort the neutral baseline."""
    if not samples:
        return None

    baseline = {}

    for key in CALIBRATION_KEYS:
        values = [sample[key] for sample in samples]
        baseline[key] = float(np.median(values))

    return baseline


def calculate_face_delta(face, baseline):
    """Return how much each current facial metric changed from neutral."""
    if baseline is None:
        return {key: 0.0 for key in CALIBRATION_KEYS}

    return {
        key: face.get(key, 0.0) - baseline.get(key, 0.0)
        for key in CALIBRATION_KEYS
    }


def hand_palm_center(landmarks):
    indices = [0, 5, 9, 13, 17]

    return (
        sum(landmarks[index].x for index in indices) / len(indices),
        sum(landmarks[index].y for index in indices) / len(indices),
    )


def hand_scale(landmarks):
    # Wrist -> middle-finger MCP.
    return max(distance_landmarks(landmarks[0], landmarks[9]), 0.02)


def finger_extended(landmarks, mcp_index, pip_index, tip_index):
    """
    More orientation tolerant than only comparing y-values.
    """
    angle = joint_angle(
        landmarks[mcp_index],
        landmarks[pip_index],
        landmarks[tip_index],
    )

    wrist = landmarks[0]
    tip_distance = distance_landmarks(wrist, landmarks[tip_index])
    pip_distance = distance_landmarks(wrist, landmarks[pip_index])

    return angle > 145 and tip_distance > pip_distance * 1.10


def non_thumb_extended_count(landmarks):
    fingers = [
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20),
    ]

    return sum(
        1
        for mcp, pip, tip in fingers
        if finger_extended(landmarks, mcp, pip, tip)
    )


def non_thumb_folded_count(landmarks):
    return 4 - non_thumb_extended_count(landmarks)


def thumb_extended(landmarks):
    wrist = landmarks[0]
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]

    return (
        distance_landmarks(wrist, thumb_tip)
        > distance_landmarks(wrist, thumb_ip) * 1.10
    )


def is_open_hand(landmarks):
    return non_thumb_extended_count(landmarks) >= 3


def is_thumb_point(landmarks):
    """
    Jerry point gesture:
      - thumb extended
      - thumb points mostly sideways
      - other fingers mostly folded
    """
    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    scale = hand_scale(landmarks)

    dx = thumb_tip.x - wrist.x
    dy = thumb_tip.y - wrist.y

    mostly_horizontal = abs(dx) > abs(dy) * 1.20
    enough_extension = abs(dx) > scale * 0.75

    return (
        thumb_extended(landmarks)
        and mostly_horizontal
        and enough_extension
        and non_thumb_folded_count(landmarks) >= 3
    )


def is_thumbs_up(landmarks):
    """
    Thumbs-up gesture:
      - thumb extended
      - thumb points upward
      - other fingers mostly folded
    """
    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    scale = hand_scale(landmarks)

    dx = thumb_tip.x - wrist.x
    dy = thumb_tip.y - wrist.y

    mostly_vertical = abs(dy) > abs(dx) * 0.90
    pointing_up = dy < -(scale * 0.65)

    return (
        thumb_extended(landmarks)
        and mostly_vertical
        and pointing_up
        and non_thumb_folded_count(landmarks) >= 3
    )


def analyze_hands(hand_result):
    data = {
        "count": 0,
        "open_hands": 0,
        "thumb_point": False,
        "thumbs_up": False,
        "palms": [],
    }

    if not hand_result or not hand_result.hand_landmarks:
        return data

    data["count"] = len(hand_result.hand_landmarks)

    for landmarks in hand_result.hand_landmarks:
        center = hand_palm_center(landmarks)
        open_hand = is_open_hand(landmarks)

        data["palms"].append(
            {
                "x": center[0],
                "y": center[1],
                "open": open_hand,
            }
        )

        if open_hand:
            data["open_hands"] += 1

        if is_thumb_point(landmarks):
            data["thumb_point"] = True

        if is_thumbs_up(landmarks):
            data["thumbs_up"] = True

    return data
