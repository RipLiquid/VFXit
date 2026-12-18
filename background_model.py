"""Adaptive clean plate. Learn only pixels repeatedly visible outside people."""

from collections import deque
from time import perf_counter

import cv2
import numpy as np


class BackgroundModel:
    def __init__(self, refresh_interval=0.18):
        self.image = None
        self.refresh_interval = refresh_interval
        self._last_refresh = -float("inf")
        self._protected = deque(maxlen=4)
        self._previous = None
        self._stable = None

    def capture(self, frame):
        """Start from an independently confirmed empty camera frame."""
        self.image = np.ascontiguousarray(frame).copy()
        self._last_refresh = -float("inf")
        self._protected.clear()
        self._previous = None
        self._stable = None
        return self.image

    def refresh(self, frame, all_mask):
        """Return the updated plate, or None when no safe update was made.

        all_mask is the union of detected people, not just the selected person.
        A missing/incomplete inference never supplies learning samples. Keep
        several recent union masks to quarantine recently occluded areas.
        """
        if self.image is None or frame.shape != self.image.shape:
            return None
        if all_mask is None or all_mask.ndim != 2 or all_mask.size == 0:
            self._previous = None
            self._stable = None
            return None

        height, width = all_mask.shape
        frame_height, frame_width = frame.shape[:2]
        if abs(width / height - frame_width / frame_height) > 0.04 * frame_width / frame_height:
            return None

        now = perf_counter()
        if now - self._last_refresh < self.refresh_interval:
            return None
        self._last_refresh = now

        protected = np.where(all_mask >= 12, 255, 0).astype(np.uint8)
        margin = max(2, round(min(height, width) * 0.012))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        protected = cv2.dilate(protected, kernel)
        sample = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        if self._previous is None or self._previous.shape != sample.shape:
            self._previous = sample
            self._stable = np.zeros((height, width), dtype=np.uint8)
            # Keep quarantine when inference briefly failed, unless the mask
            # resolution changed and the old geometry is no longer usable.
            if self._protected and self._protected[0].shape != protected.shape:
                self._protected.clear()
            self._protected.append(protected)
            return None

        self._protected.append(protected)
        blocked = np.zeros_like(protected)
        for recent in self._protected:
            cv2.bitwise_or(blocked, recent, dst=blocked)

        difference = np.max(cv2.absdiff(self._previous, sample), axis=2)
        stable = (difference <= 12) & (blocked == 0)
        self._stable = np.where(stable, np.minimum(self._stable + 1, 6), 0).astype(np.uint8)
        self._previous = sample

        plate_sample = cv2.resize(self.image, (width, height), interpolation=cv2.INTER_AREA)
        plate_difference = np.max(cv2.absdiff(plate_sample, sample), axis=2)
        # Slow-ramp larger changes (for example, a newly uncovered area) and
        # keep moving edges out of the clean plate until they settle.
        required = np.where(plate_difference > 35, 4, 2)
        valid = (self._stable >= required) & (plate_difference > 2)
        if not np.any(valid):
            return None

        safe = cv2.resize(valid.astype(np.uint8) * 255, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
        blended = cv2.addWeighted(self.image, 0.75, frame, 0.25, 0)
        cv2.copyTo(blended, safe, self.image)
        return self.image
