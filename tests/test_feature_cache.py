import contextlib
import errno
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import feature_cache  # noqa: E402
from feature_cache import FeatureCache  # noqa: E402

# Random bytes don't compress, so each frame takes a little over its raw size on disk.
FRAME_BYTES = 10_000
ROOMY = 10**12


class Cache(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.tmp / "cache"
        # The free space with the cache empty, and what deleting a clip fails to give back.
        self.disk, self.stuck = ROOMY, 0
        usage = mock.patch.object(feature_cache.shutil, "disk_usage", side_effect=lambda _: mock.Mock(free=self.free()))
        self.enterContext(usage)
        self.log = self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def free(self) -> int:
        return self.disk - self.stuck - sum(file.stat().st_size for file in self.root.glob("*/*"))

    def frame(self, n: int) -> Path:
        path = self.tmp / f"{n:05d}.jpg"
        path.write_bytes(b"pixels %d" % n)
        return path

    def maps(self, n: int) -> list[np.ndarray]:
        noise = np.random.default_rng(n)
        return [noise.integers(-(2**15), 2**15, (1, 2, 500), np.int16), noise.random((1, 4, 500), np.float32)]

    def open(self, key: str, cap: int = ROOMY, floor: int = 0) -> FeatureCache:
        cache = FeatureCache(key, self.root, cap, floor)
        self.addCleanup(cache.close)
        return cache

    def fill(self, key: str, frames: range, used_at: int | None = None, **limits: int) -> None:
        cache = self.open(key, **limits)
        for n in frames:
            cache.save(self.frame(n), self.maps(n))
        cache.close()
        if used_at is not None:
            os.utime(cache.folder, (used_at, used_at))

    def held(self) -> dict[str, int]:
        """How many frames each clip has on disk."""
        return {folder.name: len(list(folder.iterdir())) for folder in self.root.iterdir()}

    def test_a_saved_frame_reads_back_bit_for_bit_in_a_later_run(self):
        self.fill("clip", range(3))
        cache = self.open("clip")
        for n in range(3):
            found = cache.load(self.frame(n))
            assert found
            for got, want in zip(found, self.maps(n), strict=True):
                self.assertEqual((got.dtype, got.shape, got.tobytes()), (want.dtype, want.shape, want.tobytes()))

    def test_changed_pixels_or_a_changed_clip_miss(self):
        self.fill("clip", range(1))
        self.assertIsNone(self.open("other").load(self.frame(0)))
        changed = self.frame(0)
        changed.write_bytes(b"other pixels")
        self.assertIsNone(self.open("clip").load(changed))

    def test_a_torn_or_corrupt_file_misses_and_is_saved_again(self):
        self.fill("clip", range(1))
        (file,) = (self.root / "clip").iterdir()
        whole = file.read_bytes()
        flipped = bytearray(whole)
        flipped[len(whole) // 2] ^= 1
        for damaged in (b"", whole[: len(whole) // 2], whole[:-1], bytes(flipped)):
            file.write_bytes(damaged)
            self.assertIsNone(self.open("clip").load(self.frame(0)))
        self.fill("clip", range(1))
        self.assertEqual(file.read_bytes(), whole)

    def test_the_least_recently_used_clips_go_first_at_the_cap(self):
        for used_at, key in enumerate(("oldest", "older", "recent"), start=1):
            self.fill(key, range(2), used_at)
        # Reading a clip counts as using it.
        self.open("oldest").close()
        self.fill("new", range(2), cap=7 * FRAME_BYTES)
        self.assertEqual(self.held(), {"oldest": 2, "recent": 2, "new": 2})

    def test_a_clip_over_the_cap_keeps_the_frames_that_fit(self):
        self.fill("other", range(1), used_at=1)
        self.fill("clip", range(5), cap=3 * FRAME_BYTES + FRAME_BYTES // 2)
        self.assertEqual(self.held(), {"clip": 3})

    def test_a_low_disk_takes_the_space_back_and_stops_writes_but_not_reads(self):
        self.fill("other", range(2), used_at=1)
        self.fill("clip", range(1))
        self.disk = 7 * FRAME_BYTES
        cache = self.open("clip", floor=5 * FRAME_BYTES + FRAME_BYTES // 2)
        self.assertEqual(self.held(), {"clip": 1})
        # Removing the other clip freed enough to get back over the floor, but not for one more frame.
        self.assertTrue(cache.writing)
        cache.save(self.frame(1), self.maps(1))
        cache.close()
        self.assertFalse(cache.writing)
        self.assertEqual(self.held(), {"clip": 1})
        self.assertIsNotNone(cache.load(self.frame(0)))

    def test_space_that_eviction_does_not_give_back_is_not_written_to(self):
        self.fill("other", range(2), used_at=1)
        self.disk, self.stuck = 6 * FRAME_BYTES, 2 * FRAME_BYTES
        self.fill("clip", range(1), floor=3 * FRAME_BYTES + FRAME_BYTES // 2)
        self.assertEqual(self.held(), {"clip": 0})

    def test_a_replaced_file_counts_once(self):
        cache = self.open("clip")
        for _ in range(3):
            cache.save(self.frame(0), self.maps(0))
        cache.close()
        self.assertEqual(cache.used, self.disk - self.free())

    def test_a_full_disk_stops_writing_and_leaves_no_partial_file(self):
        cache = self.open("clip")
        frames = [self.frame(n) for n in range(5)]

        def full(path: Path, blob: bytes) -> None:
            with path.open("wb") as f:
                f.write(blob[: len(blob) // 2])
            raise OSError(errno.ENOSPC, "No space left on device")

        with mock.patch.object(Path, "write_bytes", autospec=True, side_effect=full):
            for frame in frames:
                cache.save(frame, self.maps(0))
            cache.close()
        self.assertFalse(cache.writing)
        self.assertEqual(self.held(), {"clip": 0})
        self.assertIn("No space left", self.log.getvalue())

    def test_a_writer_killed_mid_write_leaves_nothing_a_later_run_reads(self):
        code = f"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
from feature_cache import FeatureCache
Path.replace = lambda *_: (os.kill(os.getpid(), 9), time.sleep(9))
cache = FeatureCache("clip", Path({str(self.root)!r}), {ROOMY}, 0)
cache.save(Path({str(self.frame(0))!r}), [np.zeros(9)])
cache.close()
"""
        self.assertEqual(subprocess.run([sys.executable, "-c", code], check=False).returncode, -9)
        self.assertEqual(self.held(), {"clip": 1})
        cache = self.open("another")
        self.assertEqual(self.held(), {"clip": 0, "another": 0})
        self.assertEqual(cache.used, 0)

    def test_the_key_follows_the_clip_the_model_the_pins_and_the_device(self):
        clip, pins, script = self.tmp / "clip.mp4", self.tmp / "pins.txt", self.tmp / "track.py"

        def key(
            video: bytes = b"video",
            pinned: str = "torch==1",
            model: str = "large",
            device: str = "mps",
            weights: bytes = b"1",
        ) -> str:
            clip.write_bytes(video)
            pins.write_text(pinned)
            script.write_text(f"MODEL = {model!r}\ndef session():\n    return MODEL\n")
            return feature_cache.clip_key(clip, device, weights)

        with mock.patch.multiple(feature_cache, SAM_PINS=pins, TRACK=script):
            keys = [
                key(),
                key(video=b"cut"),
                key(pinned="torch==2"),
                key(model="small"),
                key(device="cpu"),
                key(weights=b"2"),
            ]
            self.assertEqual(len(set(keys)), 6)
            self.assertEqual(key(), keys[0])
