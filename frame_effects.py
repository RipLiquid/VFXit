"""Bounded worker for local face effects, separate from the render loop."""

from dataclasses import dataclass
from threading import Condition, Thread


@dataclass(frozen=True)
class EffectFrame:
    sequence: int
    captured_at: float
    frame: object
    all_mask: object
    overlay: object
    status: str


class FrameEffects:
    def __init__(self, models_dir, reactions=False, gaze=False):
        self.reactions = None
        self.gaze = None
        try:
            if reactions:
                from meme_effects import ReactionProcessor
                self.reactions = ReactionProcessor(models_dir)
            if gaze:
                from gaze_effect import GazeEffect
                self.gaze = GazeEffect(models_dir / "face_landmarker.task")
        except Exception:
            if self.reactions is not None:
                self.reactions.close()
            raise
        self.condition = Condition()
        self.pending = None
        self.commands = []
        self.latest = None
        self.error = None
        self.stopped = False
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, sequence, captured_at, frame, all_mask=None, pose_result=None):
        with self.condition:
            self.pending = (sequence, captured_at, frame, all_mask, pose_result)
            self.condition.notify()

    def command(self, action):
        with self.condition:
            self.commands.append(action)
            self.condition.notify()

    def snapshot(self):
        with self.condition:
            if self.error is not None:
                raise RuntimeError(f"Face effects failed: {self.error}") from self.error
            return self.latest

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None or self.commands)
                    if self.stopped:
                        break
                    job, self.pending = self.pending, None
                    commands, self.commands = self.commands, []
                for action in commands:
                    if action == "calibrate":
                        if self.reactions is not None:
                            self.reactions.recalibrate()
                        if self.gaze is not None:
                            self.gaze.request_calibration()
                    elif self.reactions is not None:
                        self.reactions.trigger(action)
                if job is None:
                    continue
                sequence, captured_at, frame, all_mask, pose_result = job
                overlay = None
                if self.reactions is not None:
                    overlay = self.reactions.process_overlay(frame, pose_result=pose_result)
                if self.gaze is not None:
                    landmarks = ((self.reactions.face_landmarks or []) if self.reactions is not None else None)
                    frame = self.gaze.apply(frame, landmarks=landmarks)
                status = str(self.reactions.status) if self.reactions is not None else ""
                if self.gaze is not None and self.gaze.calibrating:
                    status += " | Calibrating gaze"
                with self.condition:
                    self.latest = EffectFrame(sequence, captured_at, frame, all_mask, overlay, status)
        except Exception as error:
            with self.condition:
                self.error = error
        finally:
            if self.gaze is not None:
                self.gaze.close()
            if self.reactions is not None:
                self.reactions.close()

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.thread.join(timeout=3)
