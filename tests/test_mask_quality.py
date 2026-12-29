import contextlib
import io
import os
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clips  # noqa: E402
import corrections  # noqa: E402
import motion  # noqa: E402
import qc  # noqa: E402
from silhouette import Shape, draw_frames, motion_patches  # noqa: E402


class MaskDips(unittest.TestCase):
    def test_smaller_losses_need_a_prompt_and_frames_keep_their_clip_numbers(self):
        area = np.array([2500, 2500, 2350, 2500, 2500, 1250, 2500])
        all_frames = qc.mask_dips(area, 1, [2], None)
        self.assertEqual(all_frames[0], {"check": "raw mask dip", "objects": [1], "frames": [2, 2], "worst": 0.06})
        self.assertEqual(all_frames[1]["worst"], 0.5)
        self.assertEqual(qc.mask_dips(area, 1, [], None), all_frames[1:])
        self.assertEqual(qc.mask_dips(area, 1, [2], [3, 7]), all_frames[1:])
        self.assertEqual(qc.mask_dips(area, 1, [2], [2, 3]), all_frames[:1])

    def test_two_frame_hole_recovers_but_a_sustained_step_does_not(self):
        self.assertEqual(qc.mask_dips(np.array([4000, 4000, 2000, 2000]), 0, [], None), [])
        pair = qc.mask_dips(np.array([4000, 3100, 3000, 4000]), 0, [], None)
        self.assertEqual(pair, [{"check": "raw mask dip", "objects": [0], "frames": [1, 2], "worst": 0.25}])

    def test_thresholds_exclude_noise_and_require_two_visible_neighbors(self):
        for values in ([2000, 1600, 2000], [1000, 0, 1000], [0, 0, 3000], [3000, 0, 0], [4000, 0]):
            self.assertEqual(qc.mask_dips(np.array(values), 0, [], None), [])
        self.assertEqual(qc.mask_dips(np.array([2000, 1900, 2000]), 0, [1], None), [])

    def test_only_the_mystery_player_gets_checked_for_dips(self):
        masks = np.ones((3, 2, 48, 64), bool)
        masks[1] = False
        with np.errstate(invalid="ignore", divide="ignore"):
            flags = qc.flags(["player", "player"], masks, [1])
        self.assertEqual([f["objects"] for f in flags if f["check"] == "raw mask dip"], [[1]])


class MotionRepair(unittest.TestCase):
    def setUp(self):
        self.kinds = ["player", "player"]
        self.masks = np.zeros((5, 2, 144, 256), bool)
        self.masks[:, 1, 20:120, 80:150] = True
        self.masks[2, 1, 60:] = False
        self.masks[2, 0, 95:, 120:160] = True
        self.spec = {"mystery": [1], "follow": "full", "motion_repairs": [2], "frames": [1, 4]}
        img = np.zeros((144, 256, 3), np.uint8)
        self.images = {1: img, 3: img}

    def test_invalid_frame_lists_and_ambiguous_players(self):
        player = {"kind": "player", "mystery": True}
        clip = clips.Clip(id="test", player="p", title="t", url="u")
        for invalid in ([True], [1.5], [0], [2, 2], [3, 2], "2", None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(SystemExit, "motion_repairs"):
                clips.render_spec(clip, {"objects": [player], "motion_repairs": invalid}, 1)
        for objects in ([], [player, player], [{"kind": "ball", "mystery": True}]):
            with self.assertRaisesRegex(SystemExit, "one mystery player"):
                clips.render_spec(clip, {"objects": objects, "motion_repairs": [2]}, 1)

    def test_repair_needs_a_rendered_frame_and_two_source_neighbors(self):
        for frame in (0, 4, 99):
            with self.assertRaisesRegex(SystemExit, "both neighbors"):
                motion_patches(Path("clip.mp4"), {**self.spec, "motion_repairs": [frame]}, self.kinds, self.masks, None)

    def test_opencv_is_only_required_when_repairing(self):
        with patch.object(motion, "version", side_effect=motion.PackageNotFoundError):
            self.assertEqual(motion_patches(None, {}, self.kinds, self.masks, None), {})
            with self.assertRaisesRegex(SystemExit, "opencv-python-headless"):
                motion_patches(Path("clip.mp4"), self.spec, self.kinds, self.masks, None)

    @unittest.skipUnless(find_spec("cv2"), "motion repair needs OpenCV")
    def test_restore_only_the_hole_without_moving_the_crop_or_painting_another_player(self):
        saved = self.masks.copy()
        original = list(draw_frames(self.kinds, self.masks, {**self.spec, "motion_repairs": []}))
        with patch.object(motion, "frames_at", return_value=self.images) as read:
            repaired = list(draw_frames(self.kinds, self.masks, self.spec, Path("clip.mp4")))
        read.assert_called_once_with(Path("clip.mp4"), [1, 3])
        for i in (0, 2):
            self.assertEqual(original[i].tobytes(), repaired[i].tobytes())
        self.assertEqual(repaired[1].getpixel((100, 90)), (255, 255, 255))
        self.assertEqual(repaired[1].getpixel((130, 105)), (90, 90, 90))
        np.testing.assert_array_equal(self.masks, saved)

    @unittest.skipUnless(find_spec("cv2"), "motion repair needs OpenCV")
    def test_motion_moves_a_mask_half_the_displacement(self):
        before = self.masks[1, 1]
        flow = np.zeros((*before.shape, 2), np.float32)
        flow[..., 0] = 22
        np.testing.assert_array_equal(motion.halfway(before, flow) > 0, np.roll(before, 11, axis=1))

    @unittest.skipUnless(find_spec("cv2"), "motion repair needs OpenCV")
    def test_uses_rendered_shape_including_fallback_and_refuses_an_absent_neighbor(self):
        def layer(f, his, _others, _box, _size):
            if f == 2:
                return None
            alpha = his.astype(np.float32)
            alpha[60:90, 50:85] = 1
            return alpha

        data = Mock()
        shaped = Shape(data, layer, 0)
        with patch.object(motion, "frames_at", return_value=self.images):
            data.frames.return_value = range(1, 4)
            extra = motion_patches(Path("clip.mp4"), self.spec, self.kinds, self.masks, shaped)[2]
        self.assertTrue(extra[80, 60])
        self.assertFalse((extra & self.masks[2].any(axis=0)).any())
        data.frames.return_value = range(2, 3)
        with patch.object(motion, "frames_at", return_value=self.images):
            trimmed = {**self.spec, "frames": [2, 3]}
            extra = motion_patches(Path("clip.mp4"), trimmed, self.kinds, self.masks, shaped)[2]
        self.assertFalse(extra[80, 60])
        self.assertTrue(extra[80, 100])
        self.masks[3, 1] = False
        with self.assertRaisesRegex(SystemExit, "neighboring frame 3"):
            motion_patches(Path("clip.mp4"), self.spec, self.kinds, self.masks, None)


class Corrections(unittest.TestCase):
    def test_gain_cannot_cancel_a_loss(self):
        before = np.zeros((128, 960), bool)
        before[10:70, 300:400] = True
        after = np.roll(before, 10, axis=1)
        canvas = Image.new("RGB", (960, 128))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            corrections.mark(canvas, before, after, 42, 1, ImageFont.load_default(18))
        self.assertIn("CHECK object 1", log.getvalue())
        self.assertIn("lost 600 px (10.0%), added 600 px", log.getvalue())
        self.assertEqual(canvas.getpixel((302, 15)), corrections.LOST)
        self.assertEqual(canvas.getpixel((405, 15)), corrections.ADDED)
        self.assertEqual(canvas.getpixel((320, 15)), (0, 0, 0))

    def test_full_track_uses_prior_player_by_index_and_skips_stale_inputs(self):
        masks = np.zeros((4, 2, 8, 17), bool)
        masks[:, 1] = True
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
            art = clips.Artifacts(Path(tmp))
            video = art.folder / "clip.mp4"
            video.touch()
            path = art.folder / "masks.npz"
            path.touch()
            caches = art.folder / "objects"
            caches.mkdir()
            old = caches / "one.npz"
            np.savez(old, shape=masks[:, 1].shape, bits=np.packbits(masks[:, 1], axis=-1))
            objects = [
                {"kind": "player", "cache": str(caches / "two.npz")},
                {"kind": "player", "cache": str(old), "mystery": True},
            ]
            clip = clips.Clip(id="c", player="p", title="t", url="u", track={"objects": objects})
            art.ledger.update({"clip.mp4": "source", "masks.npz": clips.recipe_key(clips.mask_recipe(objects))})
            updated = [objects[0], {**objects[1], "cache": str(caches / "new.npz")}]
            self.assertEqual(clips.prior_cache(art, updated, 1), old)
            self.assertIsNone(clips.prior_cache(art, objects[::-1], 1))
            clips.remember_player(art, objects, [1])
            self.assertIsNone(clips.prior_cache(art, objects[::-1], 1))
            self.assertIsNone(clips.prior_cache(art, objects, 0))
            self.assertEqual(clips.prior_cache(art, updated, 1), old)
            spec = clips.comparison(clip, art, video, updated)
            assert spec
            masks[2, 1] = False
            corrections.warn_losses(spec, updated, masks.shape, lambda frame: masks[frame, 1])
            self.assertIn("CHECK frame 2: object 1 lost 100.0%", log.getvalue())
            self.assertEqual(list(corrections.previous(spec, updated, [2], (1, 2, 8, 17))), [])
            art.ledger["clip.mp4"] = "changed"
            self.assertIsNone(clips.prior_cache(art, updated, 1))
            os.utime(path, (1, 1))
            self.assertIsNone(clips.comparison(clip, art, video, updated))
