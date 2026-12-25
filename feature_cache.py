"""Keep SAM's image features on disk between track.py runs (docs/SPEC.md#frame-features-on-disk).

One folder per clip holds one file per frame. The least recently used clips go first when the cache reaches its cap or
the disk runs low. Only the SAM slot's holder opens the cache, so it takes no lock of its own.
"""

import hashlib
import json
import os
import shutil
import sys
from collections import deque
from compression import zstd
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from platform import platform

import numpy as np

from clips import SAM_PINS, TRACK, model_code

ROOT = Path.home() / ".cache" / "bagwork" / "sam-features"
CAP = int(float(os.environ.get("BAGWORK_FEATURE_CACHE_GB", "4")) * 1e9)
# The cache never writes when less than this would stay free on the disk.
FLOOR = 4 * 10**9
# Frames that may wait for the writer thread, at about 10 MB each, before the tracker waits for it.
PENDING = 2


def clip_key(clip: Path, device: str, weights: bytes) -> str:
    """A name for everything but a frame's own JPEG that decides its features: the clip, the model's weights and the
    code that feeds it, the pinned packages, and the system and device that run it."""
    parts = [clip.read_bytes(), model_code(TRACK, "session").encode(), SAM_PINS.read_bytes()]
    parts += [platform().encode(), device.encode(), weights]
    return hashlib.sha256(b"".join(hashlib.sha256(part).digest() for part in parts)).hexdigest()[:16]


def pack(arrays: list[np.ndarray]) -> bytes:
    """The arrays compressed without loss. Grouping each number's high bytes together is what lets Zstd shrink them,
    and its checksum is what lets unpack refuse a damaged file."""
    header = json.dumps([[array.dtype.str, array.shape] for array in arrays]).encode() + b"\n"
    planes = [np.ascontiguousarray(a).reshape(-1).view(np.uint8).reshape(-1, a.itemsize).T.tobytes() for a in arrays]
    options: dict[int, int] = {
        zstd.CompressionParameter.compression_level: 1,
        zstd.CompressionParameter.checksum_flag: 1,
    }
    return zstd.compress(b"".join([header, *planes]), options=options)


def unpack(blob: bytes) -> list[np.ndarray]:
    data = zstd.decompress(blob)
    offset = data.index(b"\n") + 1
    arrays = []
    for kind, shape in json.loads(data[:offset]):
        dtype = np.dtype(kind)
        size = int(np.prod(shape)) * dtype.itemsize
        planes = np.frombuffer(data, np.uint8, size, offset).reshape(dtype.itemsize, -1)
        arrays.append(np.ascontiguousarray(planes.T).reshape(-1).view(dtype).reshape(shape))
        offset += size
    return arrays


class FeatureCache:
    """One clip's features on disk. A frame it can't read is a miss, and the first write that fails or doesn't fit
    ends writing for the run, so the cache never fails a track."""

    def __init__(self, key: str, root: Path = ROOT, cap: int = CAP, floor: int = FLOOR):
        self.folder, self.cap, self.floor = root / key, cap, floor
        self.folder.mkdir(parents=True, exist_ok=True)
        # A folder's modified time is when its clip was last used.
        os.utime(self.folder)
        for left_by_a_killed_writer in root.glob("*/*.tmp"):
            left_by_a_killed_writer.unlink()
        sizes = {
            folder: sum(file.stat().st_size for file in folder.iterdir())
            for folder in root.iterdir()
            if folder.is_dir()
        }
        self.used = sum(sizes.values())
        del sizes[self.folder]
        self.others = deque(sorted(sizes.items(), key=lambda item: item[0].stat().st_mtime))
        self.writing = self.make_room(0)
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.writes: deque[Future] = deque()

    def make_room(self, size: int) -> bool:
        """Whether size more bytes fit, after evicting as many other clips as that takes."""
        short = max(self.used + size - self.cap, self.floor + size - shutil.disk_usage(self.folder).free)
        while short > 0 and self.others:
            folder, freed = self.others.popleft()
            shutil.rmtree(folder)
            self.used -= freed
            short -= freed
        if self.used + size > self.cap:
            return False
        # Something else, such as a local Time Machine snapshot, can hold on to the space of a deleted file.
        return shutil.disk_usage(self.folder).free - size >= self.floor

    def load(self, frame: Path) -> list[np.ndarray] | None:
        try:
            return unpack(self.file(frame).read_bytes())
        except OSError, ValueError, zstd.ZstdError:
            return None

    def save(self, frame: Path, arrays: list[np.ndarray]) -> None:
        """Queue the frame for the writer thread."""
        self.settle(PENDING - 1)
        if self.writing:
            self.writes.append(self.writer.submit(self.write, frame, arrays))

    def file(self, frame: Path) -> Path:
        return self.folder / hashlib.sha256(frame.read_bytes()).hexdigest()[:32]

    def write(self, frame: Path, arrays: list[np.ndarray]) -> None:
        file, blob = self.file(frame), pack(arrays)
        if not self.make_room(len(blob)):
            self.writing = False
            return
        replaced = file.stat().st_size if file.exists() else 0
        tmp = file.with_suffix(".tmp")
        try:
            tmp.write_bytes(blob)
            tmp.replace(file)
        finally:
            tmp.unlink(missing_ok=True)
        self.used += len(blob) - replaced

    def settle(self, pending: int) -> None:
        """Wait until at most this many writes are unfinished."""
        while len(self.writes) > pending:
            if error := self.writes.popleft().exception():
                self.writing = False
                print(f"stopped saving frame features: {error}", file=sys.stderr, flush=True)

    def close(self) -> None:
        self.settle(0)
        self.writer.shutdown()
