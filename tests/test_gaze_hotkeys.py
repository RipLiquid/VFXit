import ctypes
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import gaze_effect
import global_hotkeys


def face_fixture(blink=False):
    frame = np.full((160, 220, 3), 145, dtype=np.uint8)
    points = np.zeros((478, 2), dtype=np.float32)
    points[1] = (110, 95)
    aperture = np.zeros(frame.shape[:2], dtype=np.uint8)
    for x, indexes in zip((65, 155), gaze_effect.EYE_LANDMARKS):
        _, _, _, _, iris, contour, iris_ring = indexes
        angle = np.linspace(np.pi, 3 * np.pi, len(contour), endpoint=False)
        outline = np.column_stack((x + 25 * np.cos(angle), 70 + (1 if blink else 10) * np.sin(angle)))
        points[list(contour)] = outline
        points[iris] = (x + 8, 70)
        for index, delta in zip(iris_ring, ((7, 0), (0, 7), (-7, 0), (0, -7))):
            points[index] = points[iris] + delta
        region = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(region, [np.rint(outline).astype(np.int32)], 255)
        aperture |= region
        frame[region != 0] = 235
        cv2.circle(frame, (x + 8, 70), 6, (25, 25, 25), thickness=-1)
    landmarks = [SimpleNamespace(x=x / frame.shape[1], y=y / frame.shape[0]) for x, y in points]
    return frame, landmarks, aperture


def _landmarker_module(fake_landmarker):
    vision = SimpleNamespace(
        FaceLandmarker=SimpleNamespace(create_from_options=lambda _: fake_landmarker),
        FaceLandmarkerOptions=lambda **options: options,
        RunningMode=SimpleNamespace(VIDEO="video"),
    )
    return SimpleNamespace(tasks=SimpleNamespace(vision=vision, BaseOptions=lambda **kwargs: kwargs))


class GazeTests(unittest.TestCase):
    def test_corrects_only_visible_eye_opening(self):
        frame, landmarks, aperture = face_fixture()
        landmarker = Mock()
        with patch.dict("sys.modules", {"mediapipe": _landmarker_module(landmarker)}):
            effect = gaze_effect.GazeEffect(Path(__file__), strength=0.9)
        try:
            output = effect.apply(frame, landmarks=landmarks)
            self.assertIsNot(output, frame)
            self.assertTrue(np.array_equal(output[aperture == 0], frame[aperture == 0]))
            for x in (65, 155):
                original_x = np.nonzero(frame[50:90, x-24:x+24, 0] < 65)[1].mean()
                shifted_x = np.nonzero(output[50:90, x-24:x+24, 0] < 65)[1].mean()
                self.assertLess(shifted_x, original_x - 1)
            # Shared landmarks bypass the internal model.
            landmarker.detect_for_video.assert_not_called()
        finally:
            effect.close()
        landmarker.close.assert_called_once()

    def test_blinks_leave_frame_untouched_and_calibration_is_optional(self):
        landmarker = Mock()
        with patch.dict("sys.modules", {"mediapipe": _landmarker_module(landmarker)}):
            effect = gaze_effect.GazeEffect(Path(__file__))
        try:
            blink, blink_points, _ = face_fixture(blink=True)
            self.assertIs(effect.apply(blink, landmarks=blink_points), blink)
            frame, landmarks, _ = face_fixture()
            effect.request_calibration()
            self.assertTrue(effect.calibrating)
            for _ in range(gaze_effect.CALIBRATION_FRAMES):
                self.assertIs(effect.apply(frame, landmarks=landmarks), frame)
            self.assertFalse(effect.calibrating)
            self.assertIs(effect.apply(frame, landmarks=landmarks), frame)
        finally:
            effect.close()


class HotkeyTests(unittest.TestCase):
    def test_dispatches_registered_shortcuts_and_cleans_up_partial_failure(self):
        service = global_hotkeys.GlobalHotkeys()
        registered = []
        unregistered = []
        messages = iter((1, 2, 3, None))
        user32 = SimpleNamespace(
            PeekMessageW=lambda *_: True,
            RegisterHotKey=lambda _window, hotkey_id, *_: registered.append(hotkey_id) or hotkey_id != 2,
            UnregisterHotKey=lambda _window, hotkey_id: unregistered.append(hotkey_id) or True,
        )

        def get_message(pointer, *_):
            hotkey_id = next(messages)
            if hotkey_id is None:
                return 0
            message = ctypes.cast(pointer, ctypes.POINTER(global_hotkeys.wintypes.MSG)).contents
            message.message = global_hotkeys.WM_HOTKEY
            message.wParam = hotkey_id
            return 1

        user32.GetMessageW = get_message
        kernel32 = SimpleNamespace(GetCurrentThreadId=lambda: 1)
        with patch.object(global_hotkeys, "_windows_api", return_value=(user32, kernel32)):
            with patch.object(ctypes, "get_last_error", return_value=1409, create=True):
                service._run()
        self.assertEqual(registered, [1, 2, 3])
        self.assertEqual(unregistered, [1, 3])
        self.assertEqual(service.poll(), ["vanish", "capture"])
        self.assertEqual(service.poll(), [])
        self.assertTrue(any("Ctrl+Alt+R" in error for error in service.errors))
        self.assertIsNone(service._thread_id)


if __name__ == "__main__":
    unittest.main()
