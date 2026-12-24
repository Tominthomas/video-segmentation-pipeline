import contextlib
import io
import itertools
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if find_spec("sam2"):
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    import track
    from corrections import ADDED, LOST


@unittest.skipUnless(find_spec("sam2"), "the pinned SAM predictor is installed in the local SAM venv")
class FrameFeatures(unittest.TestCase):
    def test_the_cache_yields_to_tracking_and_the_slot_memory_floor(self):
        gib = 1024**3
        memory = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 20 * gib // 4096}
        with (
            mock.patch.object(track.os, "sysconf", side_effect=memory.__getitem__),
            mock.patch.object(track, "free_memory", side_effect=[40, 55, 70, 55]),
            mock.patch.object(track, "MIN_FREE", 30),
        ):
            self.assertEqual(track.feature_budget(), 0)
            self.assertEqual(track.feature_budget(), gib)
            self.assertEqual(track.feature_budget(), 2 * gib)
            with mock.patch.object(track, "MIN_FREE", 60):
                self.assertEqual(track.feature_budget(), 0)

    def test_the_predictor_reuses_only_frames_that_fit_and_keeps_them_after_a_miss(self):
        # Exercise the pinned predictor's cache lookup and replacement on CPU, without weights or video.
        class Predictor(SAM2VideoPredictor):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.num_feature_levels = 1
                self.encoded = []

            def forward_image(self, img_batch):
                self.encoded.append(int(img_batch.item()))
                return {"backbone_fpn": [img_batch + 10], "vision_pos_enc": [torch.ones_like(img_batch)]}

        predictor = Predictor()
        images = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1, 1)
        state = {"device": torch.device("cpu"), "images": images, "cached_features": {}}

        def lookup(frame: int) -> None:
            _, _, maps, _, _ = predictor._get_image_feature(state, frame, 1)
            self.assertEqual(maps[0].item(), frame + 10)

        lookup(0)  # init_state's warmup
        cache = track.FrameFeatures(state, 2 * images.element_size())
        # Frames 0 and 1 fit. Beyond them, successive prompts still share SAM's last frame.
        for frame in (1, 0, 2, 2, 1, 3, 3, 2, 0):
            lookup(frame)
            cache.remember(state)
        self.assertEqual(predictor.encoded, [0, 1, 2, 3, 2])
        self.assertIs(cache.frames[0][1]["vision_pos_enc"], cache.frames[1][1]["vision_pos_enc"])


class RecurrentPredictor:
    """Stands in for SAM. Each frame's mask depends on the outputs the real predictor would read at that frame."""

    num_maskmem = 7
    max_obj_ptrs_in_encoder = 16

    def __init__(self):
        self.tracked = []

    def reset_state(self, state):
        for key in track.OBJECT_STATE:
            state[key] = {}

    def add_new_points_or_box(self, state, frame_idx, obj_id, **_):
        outputs = state["output_dict_per_obj"].setdefault(
            obj_id, {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        )
        outputs["cond_frame_outputs"][frame_idx] = frame_idx + obj_id + 1
        return frame_idx, [obj_id], torch.ones(1, 1, 4, 5)

    def propagate_in_video(self, state, start, count, *, reverse):
        step = -1 if reverse else 1
        for frame in range(start, start + step * (count + 1), step):
            logits = []
            for obj_id, outputs in state["output_dict_per_obj"].items():
                cond, rest = outputs["cond_frame_outputs"], outputs["non_cond_frame_outputs"]
                if frame not in cond:
                    past = [rest.get(frame - step * k, 0) for k in range(1, self.max_obj_ptrs_in_encoder)]
                    memory = sum(k * p for k, p in enumerate(past, start=1))
                    rest[frame] = (sum(cond.values()) + memory) * 31 % 1009 + obj_id
                value = cond.get(frame, rest.get(frame))
                logits.append(torch.tensor([(value >> bit & 1) - 0.5 for bit in range(20)]).reshape(1, 4, 5))
            self.tracked.append(frame)
            yield frame, list(state["output_dict_per_obj"]), torch.stack(logits)


@unittest.skipUnless(find_spec("sam2"), "track imports the pinned SAM predictor")
class PausedTrack(unittest.TestCase):
    def track(self, pause_every: int = 0) -> tuple[np.ndarray, list[int], int]:
        """Track two objects first prompted at frame 25 of 60, and return the masks, the frames tracked and how often
        it paused."""
        prompts = [{"frame": f, "points": [[1, 1]], "avoid": []} for f in (25, 40)]
        group = [{"cache": "a", "prompts": prompts[:1]}, {"cache": "b", "prompts": prompts}]
        predictor: Any = RecurrentPredictor()
        pauses = 0
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stderr(io.StringIO()),
            mock.patch.object(track, "MIN_TURN", 0),
        ):
            while True:
                state = {"video_height": 4, "video_width": 5, "device": torch.device("cpu")}
                turn = track.Turn(Path(tmp) / "paused.pt")
                waiting = (n == pause_every for n in itertools.count(1))
                with mock.patch.object(track, "quick_waiting", side_effect=waiting):
                    try:
                        return track.propagate(predictor, state, group, range(60), turn=turn), predictor.tracked, pauses
                    except SystemExit as stopped:
                        self.assertEqual(stopped.code, track.PAUSED)
                        pauses += 1

    def test_pausing_anywhere_changes_no_mask_and_repeats_no_frame(self):
        masks, tracked, _ = self.track()
        for every in (1, 7, 20):
            with self.subTest(pause_every=every):
                resumed, frames, pauses = self.track(every)
                self.assertGreater(pauses, 1)
                np.testing.assert_array_equal(resumed, masks)
                self.assertEqual(frames, tracked)

    def test_a_group_that_lost_an_object_to_another_build_starts_over(self):
        prompt = {"frame": 25, "points": [[1, 1]], "avoid": []}
        group = [{"cache": name, "prompts": [prompt]} for name in "ab"]
        state = {"video_height": 4, "video_width": 5, "device": torch.device("cpu")}
        predictor: Any = RecurrentPredictor()
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stderr(io.StringIO()),
            mock.patch.object(track, "MIN_TURN", 0),
            mock.patch.object(track, "quick_waiting", side_effect=[False, True, *[False] * 200]),
        ):
            alone = track.propagate(predictor, state, group[1:], range(60))
            turn = track.Turn(Path(tmp) / "paused.pt")
            with self.assertRaises(SystemExit):
                track.propagate(predictor, state, group, range(60), turn=turn)
            np.testing.assert_array_equal(track.propagate(predictor, state, group[1:], range(60), turn=turn), alone)

    def test_a_build_keeps_the_slot_early_in_its_turn_and_when_orphaned(self):
        turn = track.Turn(Path("unused"))
        with mock.patch.object(track, "quick_waiting", return_value=True):
            self.assertFalse(turn.over())
            turn.started -= track.MIN_TURN
            self.assertTrue(turn.over())
            with mock.patch.object(track.os, "getppid", return_value=1):
                self.assertFalse(turn.over())
                turn.parent = 1
                self.assertFalse(turn.over())


@unittest.skipUnless(find_spec("sam2"), "track imports the pinned SAM predictor")
class CorrectionWindow(unittest.TestCase):
    def test_top_edge_label_stays_visible_and_clear_of_the_raised_hand(self):
        mask = np.zeros((360, 640), bool)
        mask[:190, 434:490] = True
        tile = Image.new("RGB", (640, 360))
        track.label_above(ImageDraw.Draw(tile), mask, "0 player", ImageFont.load_default(40), "white", 14, 3)
        box = tile.getbbox()
        assert box
        self.assertGreater(box[1], 0)
        self.assertLess(box[2], 434)

    def test_a_coarse_window_still_shows_a_loss_between_the_requested_frames(self):
        objects = [{"kind": "player", "prompts": [{"frame": 0, "points": [[64, 64]], "avoid": []}]}]
        state = {"num_frames": 4, "video_width": 640, "video_height": 360}
        spec = {"objects": [0], "frames": [1, 3]}
        before = np.zeros((360, 640), bool)
        before[80:280, 200:300] = True
        tracked = np.stack([before, np.roll(before, 25, axis=1), before])
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(track, "propagate", return_value=[tracked]),
            mock.patch.object(track, "previous", return_value=[(2, before)]),
            contextlib.redirect_stdout(io.StringIO()) as log,
        ):
            folder = Path(tmp)
            for frame in (1, 2, 3):
                Image.new("RGB", (640, 360)).save(folder / f"{frame:05d}.jpg")
            out = folder / "window.png"
            track.window(mock.Mock(), state, objects, spec, folder, out, {"player": 0})
            self.assertIn("frame 2: CHECK object 0", log.getvalue())
            with Image.open(out) as sheet:
                self.assertEqual(sheet.width, 3 * track.TILE)
                self.assertEqual(sheet.getpixel((track.TILE + 210, 120)), LOST)
                self.assertEqual(sheet.getpixel((track.TILE + 310, 120)), ADDED)
