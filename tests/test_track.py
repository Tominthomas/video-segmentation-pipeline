import contextlib
import io
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if find_spec("sam2"):
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    from sam2.utils.misc import load_video_frames

    import feature_cache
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


@unittest.skipUnless(find_spec("sam2"), "the pinned SAM predictor is installed in the local SAM venv")
class SavedFeatures(unittest.TestCase):
    """The pinned predictor's own feature lookup on CPU, with a stand-in for the image encoder."""

    def setUp(self):
        class Predictor(SAM2VideoPredictor):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.num_feature_levels = 2
                self.layer = torch.nn.Parameter(torch.ones(2, 2), requires_grad=False)
                self.encoded = []

            def forward_image(self, img_batch):
                frame = int(img_batch.max())
                self.encoded.append(frame)
                half = torch.full((1, 2, 4, 4), frame + 0.5, dtype=torch.bfloat16)
                full = torch.full((1, 2, 2, 2), frame + 0.1)
                return {
                    "backbone_fpn": [half, full],
                    "vision_pos_enc": [torch.ones(1, 2, 4, 4), torch.ones(1, 2, 2, 2)],
                }

        self.predictor = Predictor()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clip = self.tmp / "clip.mp4"
        self.clip.write_bytes(b"clip")
        paths = [self.tmp / f"{n:05d}.jpg" for n in range(4)]
        for n, path in enumerate(paths):
            path.write_bytes(b"%d" % n)
        self.images = mock.MagicMock(paths=paths)
        self.images.__getitem__.side_effect = lambda n: torch.full((3, 4, 4), n)

        def open_cache(key: str) -> feature_cache.FeatureCache:
            return feature_cache.FeatureCache(key, self.tmp / "cache", 10**9, 0)

        self.enterContext(mock.patch.multiple(track, FeatureCache=mock.Mock(side_effect=open_cache), CAP=10**9))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def run_over(self, frames: tuple[int, ...], budget: int = 0) -> tuple[list[int], list[torch.Tensor]]:
        """The frames a fresh run encodes after SAM's warmup on frame zero, and the maps it got for each lookup."""
        state = {"device": torch.device("cpu"), "images": self.images, "cached_features": {}}
        self.predictor.__dict__.pop("_get_image_feature", None)
        self.predictor._get_image_feature(state, 0, 1)
        self.predictor.encoded.clear()
        maps = []
        with track.saved_features(self.predictor, state, self.clip):
            shared = track.FrameFeatures(state, budget) if budget else None
            for frame in frames:
                maps += self.predictor._get_image_feature(state, frame, 1)[2]
                if shared:
                    shared.remember(state)
        return list(self.predictor.encoded), maps

    def test_a_later_run_reads_every_frame_an_earlier_one_encoded(self):
        encoded, first = self.run_over((1, 2, 2, 3, 0))
        self.assertEqual(encoded, [1, 2, 3, 0])
        encoded, second = self.run_over((1, 2, 2, 3, 0))
        self.assertEqual(encoded, [])
        for a, b in zip(first, second, strict=True):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(torch.equal(a, b))

    def test_new_weights_under_the_same_model_name_miss(self):
        self.run_over((1,))
        self.predictor.layer.add_(1)
        self.assertEqual(self.run_over((1,))[0], [1])

    def test_frames_shared_across_groups_come_from_disk_once(self):
        self.run_over((1, 2, 3))
        with mock.patch.object(feature_cache, "unpack", side_effect=feature_cache.unpack) as unpack:
            encoded, _ = self.run_over((1, 2, 3, 1, 2, 3), budget=10**6)
        self.assertEqual((encoded, unpack.call_count), ([], 3))

    def test_a_pause_exit_still_saves_the_frames_it_encoded(self):
        with self.assertRaises(SystemExit):
            state = {"device": torch.device("cpu"), "images": self.images, "cached_features": {}}
            self.predictor.__dict__.pop("_get_image_feature", None)
            self.predictor._get_image_feature(state, 0, 1)
            with track.saved_features(self.predictor, state, self.clip):
                self.predictor._get_image_feature(state, 1, 1)
                sys.exit(75)
        self.assertEqual(self.run_over((1, 2))[0], [2])

    def test_turned_off_or_unusable_it_leaves_sam_alone(self):
        for name, value in (("CAP", 0), ("FeatureCache", mock.Mock(side_effect=OSError("read-only")))):
            with mock.patch.object(track, name, value):
                self.assertEqual(self.run_over((1, 2, 1))[0], [1, 2, 1])
        self.assertFalse((self.tmp / "cache").exists())


@unittest.skipUnless(find_spec("sam2"), "the pinned SAM loader is installed in the local SAM venv")
class TrackMemory(unittest.TestCase):
    def test_frames_decoded_on_demand_match_sams_own_loader(self):
        noise = np.random.default_rng(0).integers(0, 256, (3, 72, 128, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            for i, pixels in enumerate(noise):
                Image.fromarray(pixels).save(Path(tmp) / f"{i:05d}.jpg")
            theirs, _, _ = load_video_frames(tmp, 64, offload_video_to_cpu=True)
            ours = track.Frames(Path(tmp), 64)
            self.assertEqual(len(ours), len(theirs))
            for i, image in enumerate(theirs):
                self.assertTrue(torch.equal(ours[i], image))

    def test_forget_keeps_every_frame_a_later_one_reads(self):
        predictor = mock.Mock(max_obj_ptrs_in_encoder=16)
        memory = {}
        state = {"output_dict_per_obj": {0: {"non_cond_frame_outputs": memory}}}
        start, end = 20, 99
        for reverse, order in ((False, range(start + 1, end + 1)), (True, range(start - 1, -1, -1))):
            for frame in order:
                back = range(frame + 1, frame + 16) if reverse else range(frame - 15, frame)
                read = [f for f in back if f <= end and f != start and (reverse or f > start)]
                self.assertLessEqual(set(read), set(memory))
                memory[frame] = frame
                track.forget(predictor, state, frame, start, reverse)
        self.assertLess(len(memory), 50)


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
            mock.patch.object(track, "propagate", return_value=track.Packed(np.packbits(tracked[None], axis=-1), 640)),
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
