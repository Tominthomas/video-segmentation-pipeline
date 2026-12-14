import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from silhouette import EDGE_BLUR, boxes_of, draw_frames, layers, mask_height, paint_mask, smooth_edges  # noqa: E402


class MaskBounds(unittest.TestCase):
    def test_only_visible_players_count_toward_the_median_height(self):
        masks = np.zeros((3, 3, 40, 64), bool)
        masks[0, 0, 0:20, 0:12] = True
        masks[1, 1, 10:, 32:50] = True
        masks[1, 2, 2:4, 2:4] = True
        self.assertEqual(mask_height(["player", "player", "ball"], masks), 25)
        self.assertEqual(mask_height(["hoop", "hoop", "ball"], masks), 10)
        self.assertEqual(boxes_of(masks), [(0, 0, 11, 19), (2, 2, 49, 39), None])


class Paint(unittest.TestCase):
    def test_patch_matches_a_full_layer_at_the_frame_edge_and_across_a_gap(self):
        mask = np.zeros((98, 142), bool)
        mask[0:15, 2:14] = True
        mask[12:44, 41:68] = True
        mask[15:40, 44:68] = False
        color = (255, 122, 26)
        for blur in (0.8, EDGE_BLUR, 3.2):
            with self.subTest(blur=blur):
                actual = np.full((*mask.shape, 3), 90, np.float32)
                paint_mask(actual, color, mask, blur)
                alpha = smooth_edges(mask, mask.shape[::-1], blur)
                expected = 90 + (np.asarray(color, np.float32) - 90) * alpha[..., None]
                np.testing.assert_array_equal(actual, expected)

    def test_gray_compositing_matches_rgb_with_overlap_empty_masks_and_black_bars(self):
        masks = np.zeros((2, 4, 72, 66), bool)
        kinds = ["player", "hoop", "player", "player"]
        masks[1, 0, 2:53, 16:42] = True
        masks[1, 1, :24, 30:56] = True
        masks[1, 2, 30:, 22:] = True
        render = {"follow": "full", "mystery": [0], "frames": [1, 2]}
        (frame,) = draw_frames(kinds, masks, render)
        expected = np.zeros((72, 128, 3), np.float32)
        region = expected[:, 31:97]
        for i, color in layers(kinds, [0]):
            alpha = smooth_edges(masks[1, i], (66, 72))
            region += (np.asarray(color, np.float32) - region) * alpha[..., None]
        np.testing.assert_array_equal(np.asarray(frame), expected.round().astype(np.uint8))
