"""Original animated reaction graphics when no licensed GIF was supplied."""

import math

import cv2
import numpy as np

from .features import get_face_box_pixels
from .reaction_engine import REACTION_METADATA


COLORS = {
    "speed": (90, 174, 255),
    "eyebrow": (235, 202, 100),
    "surprised": (92, 223, 255),
    "sad": (255, 180, 102),
    "side_eye": (240, 157, 225),
    "jerry_laugh": (84, 223, 192),
    "jerry_point": (102, 211, 255),
    "facepalm": (137, 174, 255),
    "thumbs_up": (133, 228, 112),
    "absolute_cinema": (237, 211, 155),
}


def _draw_icon(sprite, reaction, accent):
    """Draw our own expression or gesture symbols, with no external media."""
    fg = (40, 36, 34, 255)
    cv2.circle(sprite, (52, 50), 29, (*accent, 255), -1, cv2.LINE_AA)
    if reaction == "thumbs_up":
        points = np.array([(34, 47), (44, 47), (52, 33), (57, 35), (56, 46),
                           (68, 46), (71, 51), (66, 65), (42, 65), (42, 55), (34, 55)])
        cv2.fillPoly(sprite, [points], fg, cv2.LINE_AA)
        return
    if reaction == "absolute_cinema":
        for x, sign in ((34, 1), (70, -1)):
            for y, direction in ((35, 1), (65, -1)):
                cv2.line(sprite, (x, y), (x + 10 * sign, y), fg, 3, cv2.LINE_AA)
                cv2.line(sprite, (x, y), (x, y + 9 * direction), fg, 3, cv2.LINE_AA)
        cv2.circle(sprite, (52, 50), 8, fg, -1, cv2.LINE_AA)
        return

    for x in (42, 62):
        if reaction in {"speed", "jerry_laugh", "jerry_point"}:
            cv2.line(sprite, (x - 5, 45), (x + 5, 45), fg, 3, cv2.LINE_AA)
        else:
            offset = 3 if reaction == "side_eye" else 0
            cv2.circle(sprite, (x + offset, 46), 4, fg, -1, cv2.LINE_AA)
    if reaction == "eyebrow":
        cv2.line(sprite, (36, 34), (47, 30), fg, 3, cv2.LINE_AA)
        cv2.line(sprite, (57, 38), (67, 38), fg, 3, cv2.LINE_AA)
    if reaction == "surprised":
        cv2.ellipse(sprite, (52, 59), (5, 7), 0, 0, 360, fg, -1, cv2.LINE_AA)
    elif reaction == "sad":
        cv2.ellipse(sprite, (52, 64), (10, 5), 0, 180, 360, fg, 2, cv2.LINE_AA)
        cv2.ellipse(sprite, (65, 56), (2, 5), 0, 0, 360, (255, 193, 55, 255), -1, cv2.LINE_AA)
    else:
        cv2.ellipse(sprite, (52, 55), (13, 9), 0, 0, 180, fg, 3, cv2.LINE_AA)
    if reaction == "facepalm":
        cv2.line(sprite, (34, 54), (62, 34), (220, 236, 250, 255), 6, cv2.LINE_AA)
        cv2.line(sprite, (31, 47), (60, 29), (220, 236, 250, 255), 4, cv2.LINE_AA)
    if reaction == "jerry_point":
        cv2.arrowedLine(sprite, (56, 71), (77, 65), fg, 2, cv2.LINE_AA)


def animated_reaction(frame_shape, reaction, face_landmarks, elapsed, scale=1.0):
    height, width = frame_shape[:2]
    overlay = np.zeros((height, width, 4), np.uint8)
    label = REACTION_METADATA[reaction]["label"]
    accent = COLORS[reaction]
    sprite = np.zeros((100, 314, 4), np.uint8)
    cv2.rectangle(sprite, (8, 13), (305, 86), (24, 25, 32, 247), -1)
    cv2.rectangle(sprite, (8, 13), (305, 86), (*accent, 255), 2)
    _draw_icon(sprite, reaction, accent)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = min(0.57, 214 / max(1, cv2.getTextSize(label, font, 1, 1)[0][0]))
    cv2.putText(sprite, label, (93, 56), font, font_scale, (248, 248, 248, 255), 1, cv2.LINE_AA)
    phase = elapsed * 3.0
    for i in range(5):
        angle = phase + i * math.tau / 5.0
        x = int(52 + 39 * math.cos(angle))
        y = int(50 + 39 * math.sin(angle))
        cv2.circle(sprite, (x, y), 2, (*accent, 255), -1, cv2.LINE_AA)

    if face_landmarks:
        x1, y1, x2, y2 = get_face_box_pixels(face_landmarks, width, height)
        center = (x1 + x2) // 2
        ref = max(1, x2 - x1) * 1.35 * scale / 1.45
        card_width = max(1, int(min(width * 0.84, max(width * 0.24, ref))))
        top = y1 - int(height * 0.025)
    else:
        center = width // 2
        card_width = max(1, int(width * 0.37 * scale / 1.45))
        top = int(height * 0.25)
        y2 = top

    bounce = 1.0 + math.sin(elapsed * 5.0) * 0.035
    target_width = min(width, max(1, int(card_width * bounce)))
    target_height = min(height, max(1, round(target_width * sprite.shape[0] / sprite.shape[1])))
    x = min(width - target_width, max(0, center - target_width // 2))
    y = top - target_height if top >= target_height else y2
    y = min(height - target_height, max(0, y))
    overlay[y:y + target_height, x:x + target_width] = cv2.resize(
        sprite, (target_width, target_height), interpolation=cv2.INTER_LINEAR,
    )
    return overlay
