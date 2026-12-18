"""Local, conservative gaze correction using MediaPipe iris landmarks.

This is an image warp for modest eye movements. It cannot reconstruct an
occluded eye or rotate a turned face, and skips uncertain frames.
"""

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic_ns

import cv2
import numpy as np


CALIBRATION_FRAMES = 10
EYE_LANDMARKS = (
    (
        33, 133, 159, 145, 468,
        (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
        (469, 470, 471, 472),
    ),
    (
        362, 263, 386, 374, 473,
        (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382),
        (474, 475, 476, 477),
    ),
)


@dataclass(frozen=True)
class _Eye:
    center: np.ndarray
    horizontal: np.ndarray
    vertical: np.ndarray
    width: float
    height: float
    pupil: np.ndarray
    radius: float
    outline: np.ndarray
    offset: np.ndarray


def _eye_geometry(points, indexes):
    first, last, upper, lower, iris, contour, iris_ring = indexes
    a, b = points[first], points[last]
    width = float(np.linalg.norm(b - a))
    if width < 14:
        return None
    horizontal = (b - a) / width
    vertical = np.array((-horizontal[1], horizontal[0]), dtype=np.float32)
    height = float(np.dot(points[lower] - points[upper], vertical))
    if not 0.15 < height / width < 0.55 or height < 3:
        return None

    midpoint = (a + b) / 2
    lid_center = (points[upper] + points[lower]) / 2
    center = midpoint + np.dot(lid_center - midpoint, vertical) * vertical
    pupil = points[iris]
    radius = float(np.mean(np.linalg.norm(points[list(iris_ring)] - pupil, axis=1)))
    if not 0.06 < radius / width < 0.32 or radius < 1.5:
        return None

    relative = pupil - center
    offset = np.array((
        np.dot(relative, horizontal) / width,
        np.dot(relative, vertical) / height,
    ))
    outline = np.ascontiguousarray(points[list(contour)], dtype=np.float32)
    if (abs(offset[0]) > 0.34 or abs(offset[1]) > 0.55
            or cv2.pointPolygonTest(outline, tuple(map(float, pupil)), False) < 0):
        return None
    return _Eye(center, horizontal, vertical, width, height, pupil, radius, outline, offset)


def _eye_pair(points):
    if points.shape != (478, 2) or not np.isfinite(points).all():
        return None
    left, right = (_eye_geometry(points, indexes) for indexes in EYE_LANDMARKS)
    if left is None or right is None:
        return None

    axis = right.center - left.center
    separation = float(np.linalg.norm(axis))
    if separation < 35 or not 0.68 < left.width / right.width < 1.48:
        return None
    axis /= separation
    # Roll and asymmetric perspective make a simple 2-D correction unreliable.
    if abs(axis[1]) > 0.42:
        return None
    midpoint = (left.center + right.center) / 2
    nose_bias = float(np.dot(points[1] - midpoint, axis) / separation)
    if abs(nose_bias) > 0.19 or abs(left.offset[0] - right.offset[0]) > 0.22:
        return None
    return left, right


def _desired_shift(eye, baseline, strength):
    delta = baseline - eye.offset
    max_x = min(0.11 * eye.width, 0.72 * eye.radius)
    max_y = min(0.12 * eye.height, 0.4 * eye.radius)
    horizontal = np.clip(strength * delta[0] * eye.width, -max_x, max_x)
    vertical = np.clip(strength * 0.65 * delta[1] * eye.height, -max_y, max_y)
    return horizontal * eye.horizontal + vertical * eye.vertical


def _warp_eye(output, original, eye, shift):
    if np.linalg.norm(shift) < 0.3:
        return
    height, width = original.shape[:2]
    outline = eye.outline
    x0, y0 = np.maximum(np.floor(outline.min(axis=0) - 2).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(outline.max(axis=0) + 3).astype(int), (width, height))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return

    region = original[y0:y1, x0:x1]
    aperture = np.zeros(region.shape[:2], dtype=np.uint8)
    cv2.fillPoly(aperture, [np.rint(outline - (x0, y0)).astype(np.int32)], 255)
    interior = np.clip(cv2.distanceTransform(aperture, cv2.DIST_L2, 3) / max(1.5, 0.45 * eye.radius), 0, 1)

    # Translate the iris and nearby sclera with a smooth envelope which vanishes
    # at the eyelid. A backwards map samples only the original eye pixels.
    yy, xx = np.mgrid[0:y1-y0, 0:x1-x0].astype(np.float32)
    center = eye.pupil + shift / 2 - (x0, y0)
    relative_x = xx - center[0]
    relative_y = yy - center[1]
    along = relative_x * eye.horizontal[0] + relative_y * eye.horizontal[1]
    across = relative_x * eye.vertical[0] + relative_y * eye.vertical[1]
    weight = np.exp(-0.5 * (
        (along / (2.15 * eye.radius)) ** 2
        + (across / (1.6 * eye.radius)) ** 2
    )) * interior
    map_x = np.asarray(xx - shift[0] * weight, dtype=np.float32)
    map_y = np.asarray(yy - shift[1] * weight, dtype=np.float32)
    warped = cv2.remap(region, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sampled = cv2.remap(aperture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Discard samples which would pull skin or lashes into the eye opening.
    valid = (sampled >= 252) & (aperture != 0)
    result = output[y0:y1, x0:x1]
    result[valid] = warped[valid]


class GazeEffect:
    """Optional local camera-gaze adjustment. Feed one BGR frame at a time."""

    def __init__(self, model_path, strength=0.55):
        import mediapipe as mp

        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(f"Face model missing at {path}. See the VFXit model setup.")
        if not 0 <= strength <= 1:
            raise ValueError("Eye contact strength must be between 0 and 1.")
        self._mp = mp
        self._strength = float(strength)
        self._lock = RLock()
        self._timestamp = -1
        self._baseline = np.zeros((2, 2), dtype=np.float32)
        self._samples = None
        vision = mp.tasks.vision
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=2,
                min_face_detection_confidence=0.65,
                min_face_presence_confidence=0.65,
                min_tracking_confidence=0.65,
            ),
        )

    @property
    def calibrating(self):
        with self._lock:
            return self._samples is not None

    def request_calibration(self):
        """Collect the next ten stable, frontal samples while looking into the lens."""
        with self._lock:
            self._samples = []

    def _detect(self, frame, timestamp_ms):
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        image = frame
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        )
        supplied = monotonic_ns() // 1000000 if timestamp_ms is None else int(timestamp_ms)
        self._timestamp = max(supplied, self._timestamp + 1)
        result = self._landmarker.detect_for_video(image, self._timestamp)
        return result.face_landmarks[0] if len(result.face_landmarks) == 1 else None

    def apply(self, frame, timestamp_ms=None, landmarks=None):
        """Return a subtly corrected BGR image or the original frame when uncertain.

        An optional 478-point face landmark list from the current frame avoids
        running another model. Supply an empty list when no unambiguous face was found.
        """
        with self._lock:
            if self._landmarker is None:
                return frame
            if landmarks is None:
                landmarks = self._detect(frame, timestamp_ms)
            if landmarks is None or len(landmarks) < 478:
                return frame

            height, width = frame.shape[:2]
            points = np.asarray([
                (item.x * width, item.y * height) for item in landmarks[:478]
            ], dtype=np.float32)
            pair = _eye_pair(points)
            if pair is None:
                return frame

            if self._samples is not None:
                offsets = np.asarray([eye.offset for eye in pair])
                # Avoid calibrating large gaze deviations. Keep the previous baseline
                # until enough good samples are available.
                if (abs(offsets[:, 0]) < 0.22).all() and (abs(offsets[:, 1]) < 0.30).all():
                    self._samples.append(offsets)
                    if len(self._samples) >= CALIBRATION_FRAMES:
                        self._baseline = np.median(self._samples, axis=0)
                        self._samples = None
                return frame

            shifts = [
                _desired_shift(eye, baseline, self._strength)
                for eye, baseline in zip(pair, self._baseline)
            ]
            if all(np.linalg.norm(shift) < 0.3 for shift in shifts):
                return frame
            output = frame.copy()
            for eye, shift in zip(pair, shifts):
                _warp_eye(output, frame, eye, shift)
            return output

    def close(self):
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
