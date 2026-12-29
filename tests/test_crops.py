import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import which

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crops import frames_at  # noqa: E402


@unittest.skipUnless(which("ffmpeg"), "decoding a clip needs ffmpeg")
class FrameNumbers(unittest.TestCase):
    def test_a_late_video_keeps_the_trackers_frame_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, tracked = Path(tmp) / "clip.mp4", Path(tmp) / "tracked"
            tracked.mkdir()
            ffmpeg = ["ffmpeg", "-v", "error"]
            video = ["-itsoffset", "0.0333", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=30:duration=1"]
            audio = ["-f", "lavfi", "-i", "sine=duration=1"]
            subprocess.run([*ffmpeg, *video, *audio, "-pix_fmt", "yuv420p", str(clip)], check=True)
            # track.py hands SAM the frames as ffmpeg numbers them on the way to image files.
            subprocess.run([*ffmpeg, "-i", str(clip), "-start_number", "0", str(tracked / "%d.png")], check=True)
            for frame, image in frames_at(clip, [0, 5, 20]).items():
                with self.subTest(frame=frame):
                    np.testing.assert_array_equal(image, np.asarray(Image.open(tracked / f"{frame}.png")))


if __name__ == "__main__":
    unittest.main()
