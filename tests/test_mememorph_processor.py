"""Regression checks for the shared-camera integration and overlay alpha."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from meme_effects.features import CALIBRATION_KEYS, GifPlayer, reaction_layer
from meme_effects.overlays import animated_reaction
from meme_effects.processor import NeutralCalibration
from meme_effects.reaction_engine import REACTION_METADATA


class ReactionOverlayTests(unittest.TestCase):
    def test_built_in_graphics_are_animated_and_keep_transparent_background(self):
        for name in REACTION_METADATA:
            with self.subTest(reaction=name):
                first = animated_reaction((360, 640, 3), name, None, 0.1)
                second = animated_reaction((360, 640, 3), name, None, 0.6)
                self.assertEqual(first.shape, (360, 640, 4))
                self.assertEqual(first.dtype, np.uint8)
                self.assertEqual(int(first[0, 0, 3]), 0)
                self.assertGreater(int(first[:, :, 3].max()), 0)
                self.assertFalse(np.array_equal(first, second))

    def test_custom_graphic_preserves_straight_alpha(self):
        # The shader expects original color and a separate alpha channel.
        rgba = np.full((20, 20, 4), (70, 120, 230, 90), dtype=np.uint8)
        face = [
            SimpleNamespace(x=0.4, y=0.3),
            SimpleNamespace(x=0.6, y=0.7),
        ]
        overlay = reaction_layer((360, 640, 3), rgba, face, 1.25)
        np.testing.assert_array_equal(overlay[180, 320], rgba[0, 0])
        self.assertFalse(overlay[0, 0].any())

    def test_gif_override_reads_color_and_transparency(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.gif"
            image = Image.new("RGBA", (8, 8), (222, 100, 20, 255))
            image.putpixel((0, 0), (0, 0, 0, 0))
            image.save(path, transparency=0, duration=80)
            player = GifPlayer(path)
            self.assertTrue(player.available())
            layer = player.get_frame(0.0)
            self.assertEqual(layer.shape, (8, 8, 4))
            # Check that the decoder retains a transparent pixel and at
            # least one opaque pixel (GIF supports binary transparency).
            self.assertEqual(int(layer[:, :, 3].min()), 0)
            self.assertEqual(int(layer[:, :, 3].max()), 255)


class CalibrationStateTests(unittest.TestCase):
    def test_neutral_capture_requires_stability_and_full_arming(self):
        settings = dict(warmup_seconds=0.1, capture_seconds=0.2,
                        validation_seconds=0.2, arming_seconds=0.2, min_samples=3)
        calibration = NeutralCalibration(settings)
        neutral = {key: 0.1 for key in CALIBRATION_KEYS}
        for step in range(50):
            calibration.update(neutral, step * 0.05)
        self.assertEqual(calibration.phase, "ready")
        self.assertEqual(calibration.baseline, neutral)

        calibration.reset()
        for step in range(8):
            calibration.update(neutral, step * 0.05)
        calibration.update(None, 0.5)
        self.assertEqual(calibration.phase, "warming")
        self.assertIsNone(calibration.baseline)


if __name__ == "__main__":
    unittest.main()
