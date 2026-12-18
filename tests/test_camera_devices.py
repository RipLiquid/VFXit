import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2

import camera_devices
import vfxit


def fake_info(index, backend, name, path=None):
    return SimpleNamespace(index=index, backend=backend, name=name, path=path)


class CameraDiscoveryTests(unittest.TestCase):
    def test_discovery_uses_backend_local_indices_and_never_opens_devices(self):
        def discover(backend):
            if backend == cv2.CAP_DSHOW:
                return [
                    fake_info(0, backend, "Desk webcam", "device:desk"),
                    fake_info(1, backend, "Mobile camera", "device:phone"),
                ]
            return [
                fake_info(0, backend, "Mobile camera", "device:phone"),
                fake_info(1, backend, "Desk webcam", "device:desk"),
            ]

        package = SimpleNamespace(enumerate_cameras=Mock(side_effect=discover))
        with patch.dict("sys.modules", {"cv2_enumerate_cameras": package}):
            with patch.object(cv2, "VideoCapture") as capture:
                cameras = camera_devices.enumerate_cameras()
                media_foundation = camera_devices.enumerate_cameras("msmf")
        capture.assert_not_called()
        self.assertEqual(
            [(camera.index, camera.backend, camera.name) for camera in cameras + media_foundation],
            [(0, cv2.CAP_DSHOW, "Desk webcam"), (1, cv2.CAP_DSHOW, "Mobile camera"),
             (0, cv2.CAP_MSMF, "Mobile camera"), (1, cv2.CAP_MSMF, "Desk webcam")],
        )
        self.assertEqual(cameras[0].identity, "path:device:desk")
        self.assertIn("DirectShow", cameras[0].label)
        self.assertEqual(media_foundation[1].backend_key, "msmf")

    def test_interface_paths_deduplicate_across_apis_without_grouping_by_name(self):
        capture_class, video_class = camera_devices._CAMERA_INTERFACE_CLASSES

        def discover(backend):
            if backend == cv2.CAP_DSHOW:
                return [
                    fake_info(0, backend, "USB Camera", "instanceA" + capture_class + "/source"),
                    fake_info(1, backend, "USB Camera", "instanceB" + capture_class + "/source"),
                ]
            return [
                fake_info(0, backend, "USB Camera", "@device:pnp:INSTANCEA" + video_class + "/SOURCE"),
                fake_info(1, backend, "USB Camera", "instanceA" + video_class + "/other-source"),
                fake_info(2, backend, "USB Camera", "instanceC" + video_class + "/source"),
            ]

        package = SimpleNamespace(enumerate_cameras=discover)
        with patch.dict("sys.modules", {"cv2_enumerate_cameras": package}):
            devices = camera_devices.enumerate_cameras()
        self.assertEqual(
            [(device.backend_key, device.index) for device in devices],
            [("dshow", 0), ("dshow", 1), ("msmf", 1), ("msmf", 2)],
        )

    def test_selected_identity_follows_index_change_on_the_same_backend(self):
        desktop = camera_devices.CameraDevice(0, cv2.CAP_DSHOW, "Desk webcam", "device:desk")
        mobile = camera_devices.CameraDevice(1, cv2.CAP_DSHOW, "Mobile camera", "device:phone")
        moved = camera_devices.CameraDevice(2, cv2.CAP_DSHOW, "Desk webcam", "DEVICE:DESK")
        with patch.object(camera_devices, "enumerate_cameras", return_value=[mobile, moved]) as enumerate_mock:
            result = camera_devices.resolve_camera(desktop.backend_key, desktop.identity)
        enumerate_mock.assert_called_once_with("dshow")
        self.assertEqual(result.index, 2)
        self.assertEqual(result.backend, cv2.CAP_DSHOW)

    def test_disconnected_and_ambiguous_name_are_rejected(self):
        same_name = [
            camera_devices.CameraDevice(0, cv2.CAP_DSHOW, "USB Camera", None),
            camera_devices.CameraDevice(1, cv2.CAP_DSHOW, "USB Camera", None),
        ]
        with patch.object(camera_devices, "enumerate_cameras", return_value=same_name):
            with self.assertRaisesRegex(RuntimeError, "disconnected or ambiguous"):
                camera_devices.resolve_camera("dshow", "path:device:missing")
            with self.assertRaisesRegex(RuntimeError, "disconnected or ambiguous"):
                camera_devices.resolve_camera("dshow", "name:USB Camera")


class CameraCaptureTests(unittest.TestCase):
    def test_unavailable_named_camera_does_not_try_a_second_backend(self):
        selected = camera_devices.CameraDevice(3, cv2.CAP_DSHOW, "Desk webcam", "device:desk")
        device = Mock()
        device.isOpened.return_value = False
        camera = object.__new__(vfxit.Camera)
        with patch.object(camera_devices, "resolve_camera", return_value=selected):
            with patch.object(cv2, "VideoCapture", return_value=device) as capture:
                camera.capture(0, 1280, 720, 30, "dshow", selected.identity)
        capture.assert_called_once_with(3, cv2.CAP_DSHOW)
        device.release.assert_called_once()
        self.assertIn("Desk webcam via DirectShow", camera.error)

    def test_disconnected_named_camera_never_opens_a_fallback_device(self):
        camera = object.__new__(vfxit.Camera)
        with patch.object(camera_devices, "resolve_camera", side_effect=RuntimeError("Camera disconnected")):
            with patch.object(cv2, "VideoCapture") as capture:
                camera.capture(0, 1280, 720, 30, "msmf", "path:device:missing")
        capture.assert_not_called()
        self.assertIn("Camera disconnected", camera.error)


if __name__ == "__main__":
    unittest.main()
