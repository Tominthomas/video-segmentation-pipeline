import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sheets import as_rendered, ball_drawn, ball_suspects, body_suspects, clear, spans

KINDS = ["player", "player", "ball"]


class Suspects(unittest.TestCase):
    """The spans sheets.py prints are the ones a reviewer is told to check first."""

    def setUp(self):
        self.masks = np.zeros((30, 3, 90, 160), bool)
        self.masks[:, 0, 10:80, 10:40] = True
        self.masks[:, 1, 10:80, 100:130] = True

    def put_ball(self, x, frames=range(30)):
        ys, xs = np.ogrid[:90, :160]
        self.masks[frames, 2] = (xs - x) ** 2 + (ys - 45) ** 2 <= 36

    def ball(self, mystery=(0,), frames=range(30), wanted=range(30), **render):
        with contextlib.redirect_stdout(io.StringIO()):
            track, crops = as_rendered(KINDS, self.masks, {"follow": "full", "mystery": list(mystery), **render})
        assert track is not None
        return spans(ball_suspects(KINDS, self.masks, track, crops, frames, list(mystery)), set(wanted))

    def test_hidden_and_inferred_balls_are_listed_only_on_the_frames_shown(self):
        self.put_ball(70, [*range(10), *range(12, 30)])
        self.assertEqual(self.ball(ball_hidden=[[20, 22]]), ["no ball drawn 20-22", "ball position inferred 10-11"])
        self.assertEqual(self.ball(ball_hidden=[[20, 22]], wanted=range(21, 30)), ["no ball drawn 21-22"])

    def test_a_ball_on_another_player_is_listed_but_not_on_any_mystery_player(self):
        self.put_ball(115)
        self.assertEqual(self.ball(frames=range(5, 30)), ["ball drawn over another player 5-29"])
        self.assertEqual(self.ball(wanted=[7]), ["ball drawn over another player 7"])
        self.assertEqual(self.ball(mystery=(0, 1)), [])

    def test_only_what_the_crop_shows_counts_as_overlap(self):
        self.put_ball(98)
        track, _ = as_rendered(KINDS, self.masks, {"follow": "full", "mystery": [0]})
        self.masks[:, 1, :, :104] = False
        self.masks[:, 1, 30:60, 96:104] = True
        assert track is not None
        for width, held in ((160, True), (96, False)):
            crops = np.tile([0, 0, width, 90], (30, 1))
            found = ball_suspects(KINDS, self.masks, track, crops, range(30), [0])
            self.assertEqual(bool(found["ball drawn over another player"]), held)

    def test_a_ball_outside_the_render_crop_is_not_drawn(self):
        self.put_ball(70)
        ball = self.masks[:2, 2]
        np.testing.assert_array_equal(ball_drawn(ball, np.array([[0, 0, 160, 90], [90, 0, 70, 90]])), [True, False])

    def test_a_mask_that_takes_in_a_limb_is_listed(self):
        his = self.masks[:, 0]
        self.assertEqual(spans(body_suspects(KINDS, self.masks, his, range(30), [0]), set(range(30))), [])
        his[12:14, 20:50, 40:70] = True
        self.assertEqual(
            spans(body_suspects(KINDS, self.masks, his, range(30), [0]), set(range(30))),
            ["his SAM mask may hold another player's limb 12-13"],
        )


class Clear(unittest.TestCase):
    def test_it_deletes_only_earlier_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("balls-0000-0039.jpg", "pair-0084-0093.jpg", "body-2026-12-notes.jpg", "notes.jpg"):
                (Path(tmp) / name).touch()
            clear(Path(tmp))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["body-2026-12-notes.jpg", "notes.jpg"])


if __name__ == "__main__":
    unittest.main()
