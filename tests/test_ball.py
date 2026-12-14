import contextlib
import io
import unittest

import numpy as np

from silhouette import fill_ball_masks, hide_ball


class BallRendering(unittest.TestCase):
    def setUp(self):
        self.kinds = ["player", "ball"]
        self.masks = np.zeros((15, 2, 96, 160), bool)
        self.masks[:, 0, 5:90, 4:30] = True
        self.ys, self.xs = np.ogrid[:96, :160]

    def circle(self, x, radius):
        return (self.xs - x) ** 2 + (self.ys - 50) ** 2 <= radius**2

    def render(self, **spec):
        masks = self.masks.copy()
        with contextlib.redirect_stdout(io.StringIO()), np.errstate(divide="ignore", invalid="ignore"):
            track = fill_ball_masks(self.kinds, masks, spec)
        assert track is not None
        hide_ball(self.kinds, masks, track)
        return masks[:, 1], track

    def test_adaptive_size_follows_local_masks_but_preserves_observations(self):
        self.masks[:5, 1] = self.circle(70, 10)
        self.masks[-5:, 1] = self.circle(70, 4)
        keys = [[f, 70, 50] for f in (5, 7, 9)]
        fixed, _ = self.render(ball_keys=keys)
        scaled, track = self.render(ball_keys=keys, ball_adaptive=True)
        np.testing.assert_array_equal(fixed[5], fixed[9])
        np.testing.assert_array_equal(scaled[:5], self.masks[:5, 1])
        np.testing.assert_array_equal(scaled[-5:], self.masks[-5:, 1])
        self.assertGreater(scaled[5].sum(), scaled[7].sum())
        self.assertGreater(scaled[7].sum(), scaled[9].sum())
        self.assertAlmostEqual(track.radius[7], 7, delta=0.2)

    def test_a_clipped_mask_and_one_size_spike_do_not_inflate_the_next_disc(self):
        self.masks[:, 1] = self.circle(70, 5)
        self.masks[6, 1] = self.circle(70, 14)
        self.masks[7, 1] = self.circle(0, 12)
        self.masks[8, 1] = False
        masks, _ = self.render(ball_adaptive=True)
        self.assertAlmostEqual(masks[8].sum(), self.circle(70, 5).sum(), delta=5)

    def test_overridden_masks_cannot_set_the_adaptive_radius(self):
        self.masks[:, 1] = self.circle(70, 4)
        self.masks[5:10, 1] = self.circle(80, 12)
        _, track = self.render(ball_adaptive=True, ball_hidden=[[5, 6]], ball_keys=[[f, 70, 50] for f in range(7, 10)])
        np.testing.assert_allclose(track.radius[5:10], 4, atol=0.1)

    def test_manual_position_works_without_any_size_samples(self):
        masks, _ = self.render(ball_adaptive=True, ball_keys=[[3, 80, 50], [6, -200, -200]])
        self.assertTrue(masks[3, 50, 80])
        self.assertFalse(masks[6].any())

    def test_occlusion_only_suppresses_inferred_balls_and_reveals_them_when_clear(self):
        self.masks[:, 1] = self.circle(70, 5)
        self.masks[6:9, 1] = False
        self.masks[4:8, 0, 30:70, 50:90] = True
        fixed, _ = self.render()
        masks, track = self.render(ball_occlusion=True)
        self.assertTrue(fixed[6].any())
        self.assertTrue(masks[5].any())
        self.assertFalse(masks[6:8].any())
        self.assertTrue(masks[8].any())
        self.assertTrue(masks[9].any())
        self.assertFalse(track.shown()[6])
        keyed, _ = self.render(ball_occlusion=True, ball_keys=[[6, 70, 50]])
        self.assertTrue(keyed[6, 50, 70])

    def test_hiding_an_inclusive_range_keeps_the_centers_for_the_crop(self):
        self.masks[:, 1] = self.circle(70, 5)
        masks, track = self.render(ball_hidden=[[2, 5]], ball_keys=[[4, 80, 50]])
        self.assertTrue(masks[1].any() and masks[6].any())
        self.assertFalse(masks[2:6].any())
        self.assertEqual(tuple(track.xy[4]), (80, 50))
        self.assertFalse(track.shown()[4])

    def test_reject_invalid_ranges_and_settings(self):
        for spans in ([[1, 15]], [[3, 1]], [[-1, 2]], [[False, 2]], ["invalid"]):
            with self.subTest(spans=spans), self.assertRaises(SystemExit):
                self.render(ball_hidden=spans)
        with self.assertRaises(SystemExit):
            self.render(ball_occlusion="yes")
