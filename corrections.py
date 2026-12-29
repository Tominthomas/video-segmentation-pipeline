"""Compare a proposed SAM mask with the same player index in the last build."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from clips import Artifacts, prior_cache

# Count losses on their own. A larger shoe can hide a missing hand in the net change.
WARN_LOSS = 0.05
LOST = (255, 65, 145)
ADDED = (30, 238, 255)


def previous(
    spec: dict, objects: list[dict], frames: Iterable[int], shape: tuple[int, ...]
) -> Iterator[tuple[int, np.ndarray]]:
    """Read one object's cache and unpack a frame at a time, including during a full re-track."""
    art = Artifacts(Path(spec["masks"]).parent)
    path = prior_cache(art, objects, spec["player"])
    if path is None:
        print("  couldn't match the previous player to a cache, skipping the mask comparison")
        return
    with np.load(path) as data:
        if tuple(data["shape"]) != (shape[0], *shape[2:]):
            print("  video dimensions changed, skipping the mask comparison")
            return
        bits = data["bits"]
    for frame in frames:
        yield frame, np.unpackbits(bits[frame], axis=-1, count=shape[-1]).view(bool)


def loss(before: np.ndarray, after: np.ndarray) -> float:
    """The fraction of the previous silhouette missing in the proposed mask."""
    return np.count_nonzero(before & ~after) / max(1, np.count_nonzero(before))


def warn_losses(
    spec: dict, objects: list[dict], shape: tuple[int, ...], player_mask: Callable[[int], np.ndarray]
) -> None:
    """Check every frame on a full re-track, including frames no preview showed. shape is that of masks.npz."""
    player = spec["player"]
    for frame, old in previous(spec, objects, range(shape[0]), shape):
        share = loss(old, player_mask(frame))
        if share >= WARN_LOSS:
            print(f"  CHECK frame {frame}: object {player} lost {share:.1%} of its last mask")


def mark(canvas: Image.Image, before: np.ndarray, after: np.ndarray, frame: int, player: int, font) -> None:
    """Color all missing and added pixels, keeping the source and the unchanged part of the player visible."""
    removed, gained = before & ~after, after & ~before
    if not (removed.any() or gained.any()):
        return
    share = loss(before, after)
    prefix = "CHECK " if share >= WARN_LOSS else ""
    lost = f"{prefix}object {player} vs last build: lost {np.count_nonzero(removed)} px ({share:.1%})"
    added = f"added {np.count_nonzero(gained)} px"
    print(f"  frame {frame}: {lost}, {added}")
    canvas.paste(LOST, mask=Image.fromarray(removed))
    canvas.paste(ADDED, mask=Image.fromarray(gained))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, canvas.height - 12), lost, font=font, fill=LOST, anchor="lb", stroke_width=3, stroke_fill="black")
    draw.text(
        (canvas.width - 12, canvas.height - 12),
        added,
        font=font,
        fill=ADDED,
        anchor="rb",
        stroke_width=3,
        stroke_fill="black",
    )
