"""Windows keyboard shortcuts which work outside the VFXit preview."""

import ctypes
import sys
from ctypes import wintypes
from queue import Empty, SimpleQueue
from threading import Event, Thread


WM_QUIT = 0x0012
WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000

# Distinct combinations avoid taking ordinary typing away from focused apps.
HOTKEYS = (
    (1, "vanish", ord("V")),
    (2, "restore", ord("R")),
    (3, "capture", ord("B")),
)


def _windows_api():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
    ]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.GetMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
    ]
    user32.GetMessageW.restype = ctypes.c_int
    user32.PostThreadMessageW.argtypes = [
        wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
    ]
    user32.PostThreadMessageW.restype = wintypes.BOOL
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    return user32, kernel32


class GlobalHotkeys:
    """Owns registrations on a message-queue thread and yields actions to the UI."""

    def __init__(self):
        self.errors = []
        self._actions = SimpleQueue()
        self._ready = Event()
        self._stop = Event()
        self._thread = None
        self._thread_id = None
        self._user32 = None

    def start(self):
        if self._thread is not None or self._stop.is_set():
            return self
        if sys.platform != "win32":
            self.errors.append("Global shortcuts are available on Windows only.")
            self._ready.set()
            return self
        self._thread = Thread(target=self._run, name="VFXit hotkeys", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=2):
            self.errors.append("Global shortcut registration did not finish in time.")
        return self

    def poll(self):
        actions = []
        while True:
            try:
                actions.append(self._actions.get_nowait())
            except Empty:
                return actions

    def _run(self):
        registered = {}
        user32 = None
        try:
            user32, kernel32 = _windows_api()
            # A thread gets its message queue on its first PeekMessage/GetMessage.
            # Publish the thread ID only after the queue exists, so close() can wake it.
            message = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
            self._user32 = user32
            self._thread_id = kernel32.GetCurrentThreadId()

            modifiers = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
            for hotkey_id, action, key in HOTKEYS:
                if user32.RegisterHotKey(None, hotkey_id, modifiers, key):
                    registered[hotkey_id] = action
                else:
                    error = ctypes.get_last_error()
                    self.errors.append(f"Ctrl+Alt+{chr(key)} could not be registered (Windows error {error}).")
            self._ready.set()

            while registered and not self._stop.is_set():
                result = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
                if result == -1:
                    self.errors.append(f"Global shortcut loop failed (Windows error {ctypes.get_last_error()}).")
                    break
                if result == 0:
                    break
                if message.message == WM_HOTKEY and message.wParam in registered:
                    self._actions.put(registered[message.wParam])
        except (OSError, AttributeError) as error:
            self.errors.append(f"Global shortcuts unavailable: {error}")
        finally:
            if user32 is not None:
                for hotkey_id in registered:
                    user32.UnregisterHotKey(None, hotkey_id)
            self._thread_id = None
            self._ready.set()

    def close(self):
        self._stop.set()
        thread_id = self._thread_id
        if thread_id is not None and self._user32 is not None:
            self._user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=2)
