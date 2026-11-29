"""Local pose inference for the live-background prototype."""

from dataclasses import dataclass
from threading import Condition, Thread

import cv2
import numpy as np


MAX_FRAME_AGE = 0.35


@dataclass(frozen=True)
class TrackedFrame:
    sequence: int
    captured_at: float
    frame: np.ndarray
    people: int
    mask: np.ndarray | None

    def is_current(self, now):
        return now - self.captured_at <= MAX_FRAME_AGE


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
                num_poses=2,
                output_segmentation_masks=True,
            )
        )
        self.condition = Condition()
        self.pending = None
        self.latest = None
        self.error = None
        self.stopped = False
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
                scale = min(1.0, 640 / max(width, height))
                image = frame
                if scale < 1.0:
                    size = (max(1, round(width * scale)), max(1, round(height * scale)))
                    image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                timestamp_ms = max(timestamp_ms + 1, int(captured_at * 1000))
                result = self.landmarker.detect_for_video(
                    self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), timestamp_ms,
                )
                people = len(result.pose_landmarks)
                mask = None
                if people == 1 and result.segmentation_masks:
                    segment = result.segmentation_masks[0]
                    confidence = segment.numpy_view().reshape(segment.height, segment.width)
                    if confidence.max() >= 0.5:
                        mask = np.rint(np.clip(confidence, 0, 1) * 255).astype(np.uint8)
                with self.condition:
                    self.latest = TrackedFrame(sequence, captured_at, frame, people, mask)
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
