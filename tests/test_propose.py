import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clips  # noqa: E402


class Frames(unittest.TestCase):
    def test_one_run_takes_a_frame_list_or_the_old_single_frame(self):
        for given, expected in (("--frames=0-40:20,55", [0, 20, 40, 55]), ("--frame=7", [7])):
            args = clips.command_line().parse_args(["propose", "sample", given])
            self.assertEqual(args.frames, expected)


@unittest.skipUnless(find_spec("torchvision"), "propose imports the pinned torchvision")
class Sheets(unittest.TestCase):
    def test_each_frame_gets_its_own_detections_from_one_detector_run(self):
        import propose  # noqa: PLC0415

        def one_player(x: int) -> list[dict]:
            return [{"kind": "player", "box": [x, 10, x + 20, 60], "score": 0.9}]

        blank = np.zeros((90, 160, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            spec, out = Path(tmp) / "spec.json", Path(tmp) / "proposals"
            spec.write_text('{"frames": [20, 5, 20]}')
            with (
                mock.patch.object(sys, "argv", ["propose.py", "clip.mp4", str(spec), str(out)]),
                mock.patch.object(propose, "frames_at", return_value={5: blank, 20: blank}) as decode,
                mock.patch.object(propose, "detect", return_value=[one_player(5), one_player(20)]) as detect,
                mock.patch("builtins.print"),
            ):
                propose.main()
            decode.assert_called_once_with(Path("clip.mp4"), [5, 20])
            detect.assert_called_once()
            self.assertEqual(
                sorted(p.name for p in out.iterdir()), ["00005.json", "00005.png", "00020.json", "00020.png"]
            )
            self.assertIn('"box": [\n      20,', (out / "00020.json").read_text())


if __name__ == "__main__":
    unittest.main()
