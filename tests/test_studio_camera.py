import unittest
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

from studio import Studio


class Variable:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def device(name, index, identity):
    return SimpleNamespace(name=name, index=index, backend_key="dshow",
                           label=f"{name} (DirectShow {index})", identity=identity)


class CameraSelectionTests(unittest.TestCase):
    def setUp(self):
        self.webcam = device("Desktop webcam", 0, "path:webcam")
        self.phone = device("Phone camera", 1, "path:phone")
        self.app = Studio.__new__(Studio)
        self.app.process = None
        self.app.camera_refreshing = False
        self.app.camera_devices = {self.webcam.label: self.webcam, self.phone.label: self.phone}
        self.app.camera = Variable(self.webcam.label)
        self.app.resolution = Variable("720")
        self.app.fps = Variable("30")
        self.app.settings = {"test-pattern": Variable(False)}
        self.app.status = Variable("")
        self.app.camera_results = Queue()
        self.app.camera_dropdown = Mock()
        self.app.refresh_button = Mock()
        self.app.start_button = Mock()
        self.app.stop_button = Mock()
        self.app.start_options = []
        self.app.buttons = []

    def test_refresh_retains_device_identity_when_index_changes(self):
        updated = device(self.webcam.name, 3, self.webcam.identity)
        self.app.camera_results.put(([self.phone, updated], None))
        self.app.receive_cameras()
        self.assertEqual(updated.label, self.app.camera.get())

    def test_refresh_requires_reselection_when_camera_disappears(self):
        self.app.camera_results.put(([self.phone], None))
        self.app.receive_cameras()
        self.assertEqual("Select a camera", self.app.camera.get())
        self.app.start_button.configure.assert_called_with(state="disabled")

    @patch("studio.Thread")
    @patch("studio.subprocess.Popen")
    def test_start_passes_exact_selected_device(self, popen, thread):
        self.app.camera.set(self.phone.label)
        self.app.start()
        command = popen.call_args.args[0]
        self.assertEqual("1", command[command.index("--camera") + 1])
        self.assertEqual("dshow", command[command.index("--camera-backend") + 1])
        self.assertEqual("path:phone", command[command.index("--camera-id") + 1])

    @patch("studio.Thread")
    @patch("studio.subprocess.Popen")
    def test_test_pattern_does_not_select_or_open_a_camera(self, popen, thread):
        self.app.camera_devices.clear()
        self.app.camera.set("No cameras available")
        self.app.settings["test-pattern"].set(True)
        self.app.start()
        command = popen.call_args.args[0]
        self.assertIn("--test-pattern", command)
        self.assertNotIn("--camera", command)


if __name__ == "__main__":
    unittest.main()
