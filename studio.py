"""Desktop control panel for the VFXit camera and effects process."""

from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import ttk


ROOT = Path(__file__).resolve().parent
COLORS = {
    "background": "#0d1117",
    "panel": "#161b22",
    "field": "#21262d",
    "hover": "#30363d",
    "border": "#30363d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "disabled": "#6e7681",
    "accent": "#58a6ff",
    "green": "#238636",
    "green_hover": "#2ea043",
}


def configure_dark_theme(root):
    """Apply one dark palette to the window, native controls and dropdown menus."""
    c = COLORS
    root.configure(background=c["background"])
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=c["background"], foreground=c["text"],
                    bordercolor=c["border"], lightcolor=c["border"], darkcolor=c["border"],
                    font=("Segoe UI", 10))
    style.configure("TFrame", background=c["background"])
    style.configure("TLabel", background=c["background"], foreground=c["text"])
    style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
    style.configure("Muted.TLabel", foreground=c["muted"])
    style.configure("TLabelframe", background=c["panel"], bordercolor=c["border"], relief="solid")
    style.configure("TLabelframe.Label", background=c["panel"], foreground=c["text"],
                    font=("Segoe UI", 10, "bold"))
    style.configure("Panel.TLabel", background=c["panel"])
    style.configure("Panel.TCheckbutton", background=c["panel"], foreground=c["text"],
                    indicatorcolor=c["field"], padding=(2, 2))
    style.map("Panel.TCheckbutton",
              background=[("active", c["panel"])],
              foreground=[("disabled", c["disabled"])],
              indicatorcolor=[("selected", c["green"]), ("active", c["hover"])])
    style.configure("TButton", background=c["field"], foreground=c["text"], padding=(8, 4),
                    bordercolor=c["border"], focuscolor=c["accent"])
    style.map("TButton", background=[("disabled", c["panel"]), ("pressed", c["hover"]),
                                    ("active", c["hover"])],
              foreground=[("disabled", c["disabled"])])
    style.configure("Primary.TButton", background=c["green"], foreground="#ffffff",
                    bordercolor=c["green"], font=("Segoe UI", 10, "bold"))
    style.map("Primary.TButton",
              background=[("disabled", c["panel"]), ("pressed", c["green_hover"]),
                          ("active", c["green_hover"])],
              foreground=[("disabled", c["disabled"])])
    style.configure("TCombobox", fieldbackground=c["field"], background=c["field"], foreground=c["text"],
                    arrowcolor=c["text"], selectbackground=c["hover"], selectforeground=c["text"],
                    padding=5, focuscolor=c["accent"])
    style.map("TCombobox",
              fieldbackground=[("disabled", c["panel"]), ("readonly", c["field"])],
              foreground=[("disabled", c["disabled"]), ("readonly", c["text"])],
              background=[("active", c["hover"])])
    style.configure("Vertical.TScrollbar", background=c["field"], troughcolor=c["panel"],
                    arrowcolor=c["muted"])
    root.option_add("*TCombobox*Listbox.background", c["field"])
    root.option_add("*TCombobox*Listbox.foreground", c["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["hover"])
    root.option_add("*TCombobox*Listbox.selectForeground", c["text"])
    if sys.platform == "win32":
        # Dark non-client title bars are available on supported Windows builds.
        try:
            import ctypes
            from ctypes import wintypes
            root.update_idletasks()
            get_parent = ctypes.windll.user32.GetParent
            get_parent.argtypes = [wintypes.HWND]
            get_parent.restype = wintypes.HWND
            hwnd = get_parent(root.winfo_id()) or root.winfo_id()
            value = ctypes.c_int(1)
            set_attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
            set_attribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
            if set_attribute(hwnd, 20, ctypes.byref(value), ctypes.sizeof(value)) != 0:
                set_attribute(hwnd, 19, ctypes.byref(value), ctypes.sizeof(value))
        except (AttributeError, OSError, tk.TclError):
            pass


class Studio:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.messages = Queue()
        self.camera_results = Queue()
        self.camera_refreshing = False
        self.camera_devices = {}
        self.start_options = []
        self.root.title("VFXit Studio")
        initial_height = min(820, max(640, self.root.winfo_screenheight() - 100))
        self.root.geometry(f"760x{initial_height}")
        self.root.minsize(660, 640)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        configure_dark_theme(root)

        body = ttk.Frame(root, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="VFXit Studio", style="Title.TLabel").pack(anchor="w")
        self.status = tk.StringVar(value="Camera stopped")
        ttk.Label(body, textvariable=self.status, style="Muted.TLabel").pack(anchor="w", pady=(2, 12))

        options = ttk.LabelFrame(body, text="Camera and video", padding=10)
        options.pack(fill="x")
        self.camera = tk.StringVar(value="Discovering cameras…")
        self.resolution = tk.StringVar(value="720")
        self.fps = tk.StringVar(value="30")
        options.columnconfigure(0, weight=1)
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text="Camera", style="Panel.TLabel").grid(row=0, column=0, sticky="w", padx=4)
        self.camera_dropdown = ttk.Combobox(options, textvariable=self.camera, values=(), width=40, state="disabled")
        self.camera_dropdown.grid(row=1, column=0, sticky="ew", padx=4, pady=(3, 9))
        self.camera_dropdown.bind("<<ComboboxSelected>>", lambda _: self.update_camera_controls())
        self.refresh_button = ttk.Button(options, text="Refresh cameras", command=self.refresh_cameras)
        self.refresh_button.grid(row=1, column=1, sticky="w", padx=4, pady=(3, 9))
        for column, (label, variable, values) in enumerate((
                ("Height", self.resolution, ["720", "1080"]),
                ("FPS", self.fps, ["30", "60"]))):
            ttk.Label(options, text=label, style="Panel.TLabel").grid(row=2, column=column, sticky="w", padx=4)
            combo = ttk.Combobox(options, textvariable=variable, values=values, width=12, state="readonly")
            combo.grid(row=3, column=column, sticky="w", padx=4, pady=(3, 8))
            self.start_options.append((combo, "readonly"))
        self.settings = {}
        flags = (
            ("live-background", "AI person removal", True),
            ("background-blur", "Background blur", False),
            ("eye-contact", "Eye contact (experimental)", False),
            ("reactions", "MemeMorph reactions", False),
            ("global-hotkeys", "Global keyboard shortcuts", True),
            ("preview-only", "Preview only (disable OBS)", True),
            ("test-pattern", "Use test pattern instead of webcam", False),
        )
        for index, (flag, label, initial) in enumerate(flags):
            variable = tk.BooleanVar(value=initial)
            self.settings[flag] = variable
            check = ttk.Checkbutton(options, text=label, variable=variable, style="Panel.TCheckbutton")
            check.grid(row=4 + index // 2, column=index % 2, sticky="w", pady=3, padx=4)
            self.start_options.append((check, "normal"))

        session = ttk.Frame(body)
        session.pack(fill="x", pady=8)
        self.start_button = ttk.Button(session, text="Start camera", style="Primary.TButton", command=self.start,
                                       state="disabled")
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(session, text="Stop camera", command=lambda: self.send("quit"), state="disabled")
        self.stop_button.pack(side="left", padx=7)

        controls = ttk.LabelFrame(body, text="Live controls", padding=10)
        controls.pack(fill="x")
        self.buttons = []
        for index, (label, action) in enumerate((
                ("Capture room", "capture"), ("Vanish", "vanish"), ("Return live", "restore"),
                ("Select next person", "select"), ("Toggle blur", "blur"), ("Calibrate face", "calibrate"))):
            button = ttk.Button(controls, text=label, command=lambda key=action: self.send(key), state="disabled")
            button.grid(row=index // 3, column=index % 3, padx=3, pady=3, sticky="ew")
            controls.columnconfigure(index % 3, weight=1)
            self.buttons.append(button)
        ttk.Label(controls, text="Global keys: Ctrl+Alt+B capture, V vanish, R return", style="Panel.TLabel").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        reactions = ttk.Frame(body)
        reactions.pack(fill="x", pady=6)
        ttk.Label(reactions, text="Manual reactions").pack(side="left")
        for digit in "1234567890":
            button = ttk.Button(reactions, text=digit, width=2, state="disabled",
                                command=lambda key=digit: self.send(key))
            button.pack(side="left", padx=2)
            self.buttons.append(button)

        output = ttk.LabelFrame(body, text="Session status", padding=6)
        output.pack(fill="both", expand=True)
        self.log = tk.Text(output, height=6, wrap="word", state="disabled", font=("Consolas", 10),
                           background=COLORS["background"], foreground=COLORS["text"],
                           insertbackground=COLORS["text"], selectbackground=COLORS["hover"],
                           selectforeground=COLORS["text"], relief="flat", borderwidth=0,
                           padx=8, pady=6)
        self.log.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(output, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.settings["test-pattern"].trace_add("write", lambda *_: self.update_camera_controls())
        root.after(0, self.refresh_cameras)
        root.after(100, self.poll)

    def update_camera_controls(self):
        running = self.process is not None
        test_pattern = self.settings["test-pattern"].get()
        selected = self.camera.get() in self.camera_devices
        self.camera_dropdown.configure(
            state="readonly" if self.camera_devices and not running and not self.camera_refreshing else "disabled"
        )
        self.refresh_button.configure(state="disabled" if running or self.camera_refreshing else "normal")
        self.start_button.configure(state="normal" if not running and (test_pattern or (
            selected and not self.camera_refreshing)) else "disabled")
        for widget, normal_state in self.start_options:
            widget.configure(state="disabled" if running else normal_state)

    def refresh_cameras(self):
        if self.camera_refreshing or self.process is not None:
            return
        self.camera_refreshing = True
        self.status.set("Discovering Windows camera devices…")
        self.update_camera_controls()

        def discover():
            try:
                from camera_devices import enumerate_cameras
                self.camera_results.put((enumerate_cameras(), None))
            except Exception as error:
                self.camera_results.put(([], str(error)))

        Thread(target=discover, name="Windows camera discovery", daemon=True).start()

    def receive_cameras(self):
        try:
            devices, error = self.camera_results.get_nowait()
        except Empty:
            return
        previous = self.camera_devices.get(self.camera.get())
        self.camera_devices = {device.label: device for device in devices}
        self.camera_dropdown.configure(values=list(self.camera_devices))
        # Keep the same named physical device when refreshing, even if its index changes.
        retained = next((device for device in devices
                         if previous is not None and device.backend_key == previous.backend_key
                         and device.identity == previous.identity), None)
        if retained is not None:
            self.camera.set(retained.label)
        elif previous is not None and devices:
            self.camera.set("Select a camera")
        elif devices:
            self.camera.set(devices[0].label)
        else:
            self.camera.set("No cameras available")
        self.camera_refreshing = False
        if self.process is None:
            if error:
                self.status.set(f"Camera discovery failed: {error}")
            elif devices:
                self.status.set(f"{len(devices)} camera options available. Choose the device by name."
                                if previous is None or retained is not None
                                else "The previous camera is no longer listed. Select a device.")
            else:
                self.status.set("No cameras found. Connect a camera or use the test pattern.")
        self.update_camera_controls()

    def start(self):
        if self.process is not None:
            return
        test_pattern = self.settings["test-pattern"].get()
        device = self.camera_devices.get(self.camera.get())
        if not test_pattern and (device is None or self.camera_refreshing):
            self.status.set("Choose a detected Windows camera before starting.")
            return
        command = [sys.executable, "-u", str(ROOT / "vfxit.py"), "--control-stdin",
                   "--resolution", self.resolution.get(), "--fps", self.fps.get()]
        if not test_pattern:
            command.extend(("--camera", str(device.index), "--camera-backend", device.backend_key,
                            "--camera-id", device.identity))
        command.extend(f"--{flag}" for flag, var in self.settings.items() if var.get())
        # pythonw.exe is suitable for the launcher; use python.exe for the child's redirected streams.
        if Path(command[0]).name.lower() == "pythonw.exe":
            command[0] = str(Path(command[0]).with_name("python.exe"))
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), bufsize=1)
        except OSError as error:
            self.status.set(str(error))
            return
        self.status.set("Starting test pattern…" if test_pattern else f"Starting {device.name}…")
        self.update_camera_controls()
        self.stop_button.configure(state="normal")
        for button in self.buttons:
            button.configure(state="normal")
        Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def read_output(self, process):
        for line in process.stdout:
            self.messages.put(line.rstrip())

    def send(self, command):
        if self.process is None or self.process.poll() is not None:
            return
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except OSError:
            pass

    def poll(self):
        self.receive_cameras()
        try:
            while True:
                line = self.messages.get_nowait()
                self.log.configure(state="normal")
                self.log.insert("end", line + "\n")
                if int(self.log.index("end-1c").split(".")[0]) > 300:
                    self.log.delete("1.0", "50.0")
                self.log.see("end")
                self.log.configure(state="disabled")
                if " | output " in line or "Background captured" in line:
                    self.status.set(line[:110])
        except Empty:
            pass
        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
            self.status.set("Camera stopped" if code == 0 else f"Camera stopped with error {code}. See session status.")
            self.update_camera_controls()
            self.stop_button.configure(state="disabled")
            for button in self.buttons:
                button.configure(state="disabled")
        self.root.after(100, self.poll)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.send("quit")
            self.status.set("Closing camera…")
            self.root.after(100, lambda: self.finish_close(0))
        else:
            self.root.destroy()

    def finish_close(self, attempts):
        if self.process is None or self.process.poll() is not None:
            self.root.destroy()
        elif attempts >= 30:
            self.process.terminate()
            self.root.destroy()
        else:
            self.root.after(100, lambda: self.finish_close(attempts + 1))


if __name__ == "__main__":
    main_window = tk.Tk()
    Studio(main_window)
    main_window.mainloop()
