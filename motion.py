"""Fill a reviewed hole in the mystery player's mask from the two frames beside it."""

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from crops import frames_at
from silhouette import Shape, others_of

# This pin affects only repaired renders. Changing the tracking pins would invalidate every object's cache.
OPENCV = "5.0.0.93"
MARGIN = 48


def halfway(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Signed distance to the player's edge halfway along the flow from this frame to its opposite neighbor."""
    import cv2  # noqa: PLC0415

    grid = np.indices(mask.shape, dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    # Flow lives at the departure pixel. Invert its half step to find where each output pixel came from.
    source = grid - 0.5 * flow
    for _ in range(2):
        source = grid - 0.5 * cv2.remap(
            flow, source[..., 0], source[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    inside = mask.astype(np.uint8)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
    return cv2.remap(distance, source[..., 0], source[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def midpoint(before: np.ndarray, after: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Estimate the middle mask from the neighboring masks and their RGB frames, even if a flash hid the middle."""
    import cv2  # noqa: PLC0415

    def flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        estimator = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        estimator.setFinestScale(1)
        return estimator.calc(a, b, np.empty(0, np.float32))

    y, x = np.nonzero(before | after)
    box = np.s_[max(0, y.min() - MARGIN) : y.max() + MARGIN + 1, max(0, x.min() - MARGIN) : x.max() + MARGIN + 1]
    a = cv2.cvtColor(left[box], cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(right[box], cv2.COLOR_RGB2GRAY)
    estimate = np.zeros_like(before)
    estimate[box] = halfway(before[box], flow(a, b)) + halfway(after[box], flow(b, a)) > 0
    return estimate


def additions(
    clip: Path, frames: list[int], kinds: list[str], masks: np.ndarray, player: int, shaped: Shape | None
) -> dict[int, np.ndarray]:
    """Pixels missing from the selected layer and unclaimed by other players. Never feed a repair into another."""
    try:
        installed = version("opencv-python-headless")
    except PackageNotFoundError:
        installed = None
    if installed != OPENCV:
        sys.exit(f"motion repair needs {sys.executable} -m pip install --no-deps opencv-python-headless=={OPENCV}")
    import cv2  # noqa: PLC0415

    cv2.setNumThreads(2)

    def layer(f: int) -> np.ndarray:
        his = masks[f, player]
        h, w = his.shape
        # The crop pass covers only the trim. A neighbor just outside it still has a tracked mask.
        if shaped and f in shaped.data.frames():
            alpha = shaped.layer(f, his, others_of(kinds, masks[f], player), (0, 0, w, h), (w, h))
            if alpha is not None:
                return alpha >= 0.5
        return his

    neighbors = sorted({n for frame in frames for n in (frame - 1, frame + 1)})
    visible = {n: layer(n) for n in neighbors}
    for n in neighbors:
        if not visible[n].any():
            sys.exit(f"motion repair needs the player visible on neighboring frame {n}")
    images = frames_at(clip, neighbors)
    patches = {}
    for f in frames:
        estimate = midpoint(visible[f - 1], visible[f + 1], images[f - 1], images[f + 1])
        patches[f] = estimate & ~layer(f) & ~others_of(kinds, masks[f], player)
        print(f"  motion repair frame {f}: {np.count_nonzero(patches[f])} new mask pixels")
    return patches
