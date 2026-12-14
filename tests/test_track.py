import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if find_spec("sam2"):
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    import track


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
