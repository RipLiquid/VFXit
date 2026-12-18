"""Desktop control panel for the VFXit camera and effects process."""

from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import ttk


ROOT = Path(__file__).resolve().parent


class Studio:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.messages = Queue()
        self.root.title("VFXit Studio")
        self.root.geometry("680x680")
        self.root.minsize(560, 560)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))

        body = ttk.Frame(root, padding=20)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="VFXit Studio", style="Title.TLabel").pack(anchor="w")
        self.status = tk.StringVar(value="Camera stopped")
        ttk.Label(body, textvariable=self.status).pack(anchor="w", pady=(2, 16))

        options = ttk.LabelFrame(body, text="Camera and video", padding=10)
        options.pack(fill="x")
        self.camera = tk.StringVar(value="0")
        self.resolution = tk.StringVar(value="720")
        self.fps = tk.StringVar(value="30")
        for column, (label, variable, values) in enumerate((
                ("Camera", self.camera, [str(i) for i in range(5)]),
                ("Height", self.resolution, ["720", "1080"]),
                ("FPS", self.fps, ["30", "60"]))):
            ttk.Label(options, text=label).grid(row=0, column=column, sticky="w", padx=4)
            ttk.Combobox(options, textvariable=variable, values=values, width=12,
                         state="readonly").grid(row=1, column=column, sticky="w", padx=4, pady=3)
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
            ttk.Checkbutton(options, text=label, variable=variable).grid(
                row=2 + index // 2, column=index % 2, columnspan=1, sticky="w", pady=3, padx=4)

        session = ttk.Frame(body)
        session.pack(fill="x", pady=12)
        self.start_button = ttk.Button(session, text="Start camera", command=self.start)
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
        ttk.Label(controls, text="Global keys: Ctrl+Alt+B capture, V vanish, R return").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        reactions = ttk.Frame(body)
        reactions.pack(fill="x", pady=8)
        ttk.Label(reactions, text="Manual reactions").pack(side="left")
        for digit in "1234567890":
            button = ttk.Button(reactions, text=digit, width=2, state="disabled",
                                command=lambda key=digit: self.send(key))
            button.pack(side="left", padx=2)
            self.buttons.append(button)

        output = ttk.LabelFrame(body, text="Session status", padding=6)
        output.pack(fill="both", expand=True)
        self.log = tk.Text(output, height=8, wrap="word", state="disabled", font=("Consolas", 10))
        self.log.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(output, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        root.after(100, self.poll)

    def start(self):
        if self.process is not None:
            return
        command = [sys.executable, "-u", str(ROOT / "vfxit.py"), "--control-stdin",
                   "--camera", self.camera.get(), "--resolution", self.resolution.get(), "--fps", self.fps.get()]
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
        self.status.set("Starting camera and effects…")
        self.start_button.configure(state="disabled")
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
            self.start_button.configure(state="normal")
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
