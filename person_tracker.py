"""Local pose inference, silhouette refinement and explicit person selection."""

from dataclasses import dataclass, replace
from math import hypot, log
from threading import Condition, Thread
from time import perf_counter

import cv2
import numpy as np


MAX_FRAME_AGE = 0.35
MAX_PEOPLE = 4
MAX_INFERENCE_SIZE = 640
LOSS_TIMEOUT = 0.7


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float
    visibility: float
    presence: float


@dataclass(frozen=True)
class PoseResult:
    """Selected pose data detached from MediaPipe's native result lifetime."""

    pose_landmarks: list[list[Landmark]]


@dataclass(frozen=True)
class Detection:
    index: int
    center: tuple[float, float]
    bounds: tuple[float, float, float, float]
    appearance: np.ndarray
    mask: np.ndarray
    pose_result: PoseResult


@dataclass(frozen=True)
class TrackedFrame:
    sequence: int
    captured_at: float
    frame: np.ndarray
    people: int
    mask: np.ndarray | None
    all_mask: np.ndarray | None = None
    target_center: tuple[float, float] | None = None
    target_locked: bool = False
    target_index: int | None = None
    pose_result: PoseResult | None = None

    def is_current(self, now):
        return now - self.captured_at <= MAX_FRAME_AGE


def refine_silhouette(confidence, guide):
    """Refine soft boundaries with local image detail and close tiny gaps."""
    if not np.isfinite(confidence).all() or confidence.max() < 0.5:
        return None

    raw = np.rint(np.clip(confidence, 0, 1) * 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    # Guided filtering follows local image edges within the matched frame.
    if hasattr(getattr(cv2, "ximgproc", None), "guidedFilter"):
        smooth = cv2.ximgproc.guidedFilter(guide, closed, 3, 180.0)
    else:
        smooth = cv2.bilateralFilter(closed, 5, 24, 2)
    limit = cv2.dilate(closed, kernel)
    edged = np.maximum(closed, np.minimum(smooth, limit))
    # A narrow confidence fringe covers wisps of hair and finger edges without
    # filling the large gaps between arms or separate people.
    fringe = (cv2.dilate(edged, kernel).astype(np.uint16) // 2).astype(np.uint8)
    return np.maximum(edged, fringe)


def appearance_histogram(hsv, mask, landmarks):
    """Describe visible torso colours, using the silhouette if the torso is cropped."""
    height, width = mask.shape
    core = np.where(mask >= 180, 255, 0).astype(np.uint8)
    if cv2.countNonZero(core) < 64:
        core = np.where(mask >= 128, 255, 0).astype(np.uint8)
    torso = [landmarks[i] for i in (11, 12, 23, 24) if landmarks[i].visibility > 0.45]
    if len(torso) >= 3:
        points = np.array([(p.x * width, p.y * height) for p in torso], dtype=np.int32)
        region = np.zeros_like(core)
        cv2.fillConvexPoly(region, cv2.convexHull(points), 255)
        region = cv2.bitwise_and(core, region)
        if cv2.countNonZero(region) >= 64:
            core = region

    chroma = cv2.calcHist([hsv], [0, 1], core, [16, 12], [0, 180, 0, 256]).ravel()
    luminance = cv2.calcHist([hsv], [2], core, [16], [0, 256]).ravel()
    chroma /= max(float(chroma.sum()), 1.0)
    luminance /= max(float(luminance.sum()), 1.0)
    return np.concatenate((0.65 * chroma, 0.35 * luminance)).astype(np.float32)


def make_detection(index, mask, pose, hsv):
    height, width = mask.shape
    core = np.where(mask >= 128, 255, 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(core)
    if not w or not h:
        return None

    landmarks = [
        Landmark(float(p.x), float(p.y), float(p.z or 0),
                 float(p.visibility or 0), float(p.presence or 0))
        for p in pose
    ]
    torso = [landmarks[i] for i in (11, 12, 23, 24) if landmarks[i].visibility > 0.45]
    if len(torso) >= 2:
        center = (float(np.clip(sum(p.x for p in torso) / len(torso), 0, 1)),
                  float(np.clip(sum(p.y for p in torso) / len(torso), 0, 1)))
    else:
        center = ((x + w / 2) / width, (y + h / 2) / height)

    return Detection(index, center, (x / width, y / height, w / width, h / height),
                     appearance_histogram(hsv, mask, landmarks), mask, PoseResult([landmarks]))


class TargetSelector:
    """Associate the selected person by location, size and clothing colour.

    Selection in a multi-person frame is explicit. Once armed, a target is
    never replaced by the default center-most detection if association fails.
    A prolonged loss or ambiguous crossing requires a new selection.
    """

    def __init__(self):
        self.detections = []
        self.selected = None
        self.reference = None
        self.last_target = None
        self.last_seen = 0.0
        self.locked = False
        self.lost = False

    def lock(self, now):
        if self.selected is None:
            return False
        if not self.locked:
            self.reference = self.selected
            self.last_target = self.selected
            self.last_seen = now
            self.locked = True
        return True

    def unlock(self):
        self.locked = False
        self.lost = False
        self.reference = None
        self.last_target = self.selected
        if self.selected is None and self.detections:
            self.selected = self._center_target(self.detections)
            self.last_target = self.selected

    def cycle(self):
        if self.locked or not self.detections:
            return False
        ordered = sorted(self.detections, key=lambda candidate: candidate.center[0])
        current = next((i for i, candidate in enumerate(ordered) if candidate is self.selected), -1)
        self.selected = ordered[(current + 1) % len(ordered)]
        self.last_target = self.selected
        return True

    @staticmethod
    def _center_target(detections):
        return min(detections, key=lambda d: hypot(d.center[0] - 0.5, d.center[1] - 0.5))

    @staticmethod
    def _appearance_distance(first, second):
        return float(cv2.compareHist(first.appearance, second.appearance, cv2.HISTCMP_BHATTACHARYYA))

    def _rank(self, candidate):
        previous = self.last_target
        _, _, old_w, old_h = previous.bounds
        _, _, new_w, new_h = candidate.bounds
        gate = max(0.09, min(0.25, max(old_w, old_h) * 0.45))
        distance = hypot(candidate.center[0] - previous.center[0], candidate.center[1] - previous.center[1])
        if distance > gate:
            return None

        appearance = self._appearance_distance(previous, candidate)
        size_change = abs(log(max(new_h * new_w, 1e-5) / max(old_h * old_w, 1e-5)))
        if appearance > 0.62 or size_change > 1.5:
            return None

        if self.locked:
            reference_distance = self._appearance_distance(self.reference, candidate)
            if reference_distance > 0.58:
                return None
            appearance = 0.6 * appearance + 0.4 * reference_distance

        return distance / gate + appearance + 0.15 * size_change

    def update(self, detections, now):
        self.detections = list(detections)
        if self.locked and (self.lost or now - self.last_seen > LOSS_TIMEOUT):
            self.lost = True
            self.selected = None
            return None

        scores = []
        if self.last_target is not None:
            for candidate in self.detections:
                score = self._rank(candidate)
                if score is not None:
                    scores.append((score, candidate))
            scores.sort(key=lambda item: item[0])

        ambiguous = len(scores) > 1 and scores[1][0] - scores[0][0] < 0.18
        if self.locked and ambiguous:
            self.lost = True
            self.selected = None
        elif scores:
            self.selected = scores[0][1]
        elif not self.locked and self.detections:
            self.selected = self._center_target(self.detections)
        else:
            self.selected = None

        if self.selected is not None:
            self.last_target = self.selected
            self.last_seen = now
        elif self.locked and now - self.last_seen > LOSS_TIMEOUT:
            self.lost = True
        elif not self.locked:
            self.last_target = None

        return self.selected

    def selected_mask(self):
        if self.selected is None:
            return None
        target = self.selected.mask
        others = np.zeros_like(target)
        for candidate in self.detections:
            if candidate is not self.selected:
                np.maximum(others, candidate.mask, out=others)
        # In an overlapping silhouette, protect the other person and pause if
        # removing our target would require guessing which person is visible.
        overlap = np.count_nonzero((target >= 128) & (others >= 96))
        if overlap > max(24, np.count_nonzero(target >= 128) * 0.12):
            if self.locked:
                self.lost = True
                self.selected = None
            return None
        return np.minimum(target, 255 - others)


class PersonTracker:
    def __init__(self, model_path):
        if not model_path.is_file():
            raise RuntimeError(f"Pose model missing at {model_path}. See the live-background setup in README.md.")

        import mediapipe as mp

        vision = mp.tasks.vision
        self.mp = mp
        self.landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=MAX_PEOPLE,
                output_segmentation_masks=True,
            )
        )
        self.condition = Condition()
        self.pending = None
        self.latest = None
        self.error = None
        self.stopped = False
        self.selector = TargetSelector()
        self.worker = Thread(target=self.track, daemon=True)
        self.worker.start()

    def submit(self, sequence, captured_at, frame):
        with self.condition:
            # Keep just the newest camera frame if inference falls behind.
            self.pending = (sequence, captured_at, frame)
            self.condition.notify()

    def snapshot(self):
        with self.condition:
            if self.error is not None:
                raise RuntimeError(f"Person tracking failed: {self.error}") from self.error
            return self.latest

    def _selected_frame(self, frame):
        mask = self.selector.selected_mask() if frame.all_mask is not None else None
        target = self.selector.selected
        return replace(frame, mask=mask, target_center=target.center if target else None,
                       target_locked=self.selector.locked, target_index=target.index if target else None,
                       pose_result=target.pose_result if target else None)

    def lock_target(self):
        with self.condition:
            now = perf_counter()
            if self.latest is None or not self.latest.is_current(now) or self.latest.mask is None:
                return False
            if not self.selector.lock(now):
                return False
            self.latest = self._selected_frame(self.latest)
            if self.latest.mask is not None:
                return True
            self.selector.unlock()
            self.latest = self._selected_frame(self.latest)
            return False

    def unlock_target(self):
        with self.condition:
            self.selector.unlock()
            if self.latest is not None:
                self.latest = self._selected_frame(self.latest)

    def cycle_target(self):
        with self.condition:
            if self.latest is None or not self.latest.is_current(perf_counter()) or not self.selector.cycle():
                return False
            self.latest = self._selected_frame(self.latest)
            return True

    def _detections(self, image, result):
        people = len(result.pose_landmarks)
        if not people:
            return [], None if result.segmentation_masks else np.zeros(image.shape[:2], dtype=np.uint8)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        detections = []
        all_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for i, segment in enumerate(result.segmentation_masks or []):
            if i >= people:
                break
            confidence = segment.numpy_view().reshape(segment.height, segment.width)
            if confidence.shape != gray.shape:
                confidence = cv2.resize(confidence, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = refine_silhouette(confidence, gray)
            if mask is None:
                continue
            detection = make_detection(i + 1, mask, result.pose_landmarks[i], hsv)
            if detection is not None:
                detections.append(detection)
                np.maximum(all_mask, mask, out=all_mask)

        # An incomplete result cannot establish which pixels are safe to
        # learn as background, or which belongs exclusively to the target.
        return detections, all_mask if len(detections) == people else None

    def track(self):
        timestamp_ms = -1
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                    if self.stopped:
                        return
                    sequence, captured_at, frame = self.pending
                    self.pending = None

                height, width = frame.shape[:2]
                scale = min(1.0, MAX_INFERENCE_SIZE / max(width, height))
                image = frame
                if scale < 1.0:
                    size = (max(1, round(width * scale)), max(1, round(height * scale)))
                    image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                timestamp_ms = max(timestamp_ms + 1, int(captured_at * 1000))
                result = self.landmarker.detect_for_video(
                    self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), timestamp_ms,
                )
                detections, all_mask = self._detections(image, result)
                with self.condition:
                    self.selector.update(detections if all_mask is not None or not self.selector.locked else [],
                                         captured_at)
                    tracked = TrackedFrame(sequence, captured_at, frame, len(result.pose_landmarks), None,
                                           all_mask=all_mask)
                    self.latest = self._selected_frame(tracked)
        except Exception as error:
            with self.condition:
                self.error = error
        finally:
            self.landmarker.close()

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.worker.join(timeout=2)
