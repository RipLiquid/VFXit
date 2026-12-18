"""Discover Windows camera names and resolve a selection without opening a feed."""

from dataclasses import dataclass

import cv2


BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
}

_BACKEND_LABELS = {
    cv2.CAP_DSHOW: "DirectShow",
    cv2.CAP_MSMF: "Media Foundation",
}

# The same Windows camera can expose separate capture and video-camera
# interfaces with the identical device instance and trailing reference name.
_CAMERA_INTERFACE_CLASSES = (
    "#{65e8773d-8f56-11d0-a3b9-00a0c9223196}",
    "#{e5323777-f976-4f5b-9b55-b94699c46e44}",
)


def _physical_path(path):
    normalized = path.casefold().removeprefix("@device:pnp:")
    for interface in _CAMERA_INTERFACE_CLASSES:
        normalized = normalized.replace(interface, "#{camera}")
    return normalized


@dataclass(frozen=True)
class CameraDevice:
    index: int
    backend: int
    name: str
    path: str | None

    @property
    def backend_key(self):
        return next(key for key, value in BACKENDS.items() if value == self.backend)

    @property
    def label(self):
        return f"{self.name} ({_BACKEND_LABELS[self.backend]}, {self.index})"

    @property
    def identity(self):
        if self.path:
            return "path:" + self.path
        return "name:" + self.name


def enumerate_cameras(backend=None):
    """Read Windows device metadata, keeping each backend's index namespace.

    This deliberately uses the OS device enumerators rather than probing camera
    indices with VideoCapture. Some phones start streaming when opened.
    """
    try:
        from cv2_enumerate_cameras import enumerate_cameras as discover
    except ImportError as error:
        raise RuntimeError(
            "Camera detection is unavailable. Install requirements-studio.txt."
        ) from error

    if backend is None:
        keys = tuple(BACKENDS)
    else:
        if backend not in BACKENDS:
            raise ValueError(f"Unknown camera backend: {backend}")
        keys = (backend,)

    devices = []
    errors = []
    for key in keys:
        api = BACKENDS[key]
        try:
            # An explicit backend returns its local index, not the encoded CAP_ANY index.
            cameras = discover(api)
            devices.extend(
                CameraDevice(
                    index=info.index,
                    backend=api,
                    name=info.name or "Unnamed camera",
                    path=info.path or None,
                )
                for info in cameras if info.backend == api
            )
        except (OSError, RuntimeError, NotImplementedError) as error:
            errors.append(f"{_BACKEND_LABELS[api]}: {error}")
    if errors and not devices:
        raise RuntimeError("Camera detection failed. " + " | ".join(errors))
    if backend is None:
        # Prefer DirectShow for a device present in both APIs. Do not group by
        # friendly name because two separate cameras may have identical names.
        directshow_paths = {
            _physical_path(device.path)
            for device in devices if device.backend == cv2.CAP_DSHOW and device.path
        }
        devices = [
            device for device in devices
            if device.backend != cv2.CAP_MSMF or not device.path
            or _physical_path(device.path) not in directshow_paths
        ]
    return devices


def resolve_camera(backend, identity):
    """Resolve a chosen device against its backend's current enumeration.

    Device indices can change after connecting or disconnecting a camera. Use
    the OS path to find the same device. If the backend does not provide a path,
    accept its friendly name only when exactly one device has that name.
    """
    if backend not in BACKENDS:
        raise ValueError("A named camera selection requires an explicit camera backend.")
    kind, separator, value = identity.partition(":")
    if separator != ":" or kind not in ("path", "name") or not value:
        raise ValueError("Invalid camera identity. Refresh camera detection and select again.")
    if kind == "name" and value == "Unnamed camera":
        raise RuntimeError("The selected camera has no usable identifier. Choose a named camera.")

    choices = enumerate_cameras(backend)
    if kind == "path":
        matches = [device for device in choices if device.path and device.path.casefold() == value.casefold()]
    else:
        matches = [device for device in choices if device.name.casefold() == value.casefold()]
    if len(matches) != 1:
        raise RuntimeError(
            "The selected camera is disconnected or ambiguous. Refresh the camera list and choose it again."
        )
    return matches[0]
