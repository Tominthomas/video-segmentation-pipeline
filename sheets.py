"""Write labeled still sheets of every rendered frame, so an agent that can't watch video can review a clip.

Run by clips.py with the SAM venv's python:  python sheets.py <clip.mp4> <sheets.json> <folder>
sheets.json is {"masks", "render", "silhouette", "frames"}: the clip's masks.npz, the render spec silhouette.py draws,
the video it made, and the clip frames to show, or null for all that render. It writes these JPEGs and prints the spans
to look at first:

- balls-*.jpg is the source around the ball on every frame. A ring marks its position and size in the review page's
  source colors. On a mask frame the render draws SAM's own shape, which can be less than the ring. HIDDEN means the
  render draws no ball, and the dashed gray ring is only where the track would put it. OUT OF CROP means the render's
  crop leaves it out. An orange line on these and the body sheets is the crop's edge.
- body-*.jpg is the source around the mystery player with everything drawn white as him outlined in magenta and every
  other player's gray outlined in cyan. Another player's limb inside the magenta is drawn as him.
- render-*.jpg is the finished silhouette. With chosen frames it is pair-*.jpg instead, the source beside
  the silhouette.

The sheets show the source video, so they stay on this machine.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review import HIDDEN_COLOR, SOURCE_COLORS, frames_of
from silhouette import (
    EDGE_BLUR,
    Track,
    dilate,
    fill_ball_masks,
    hide_ball,
    load,
    load_shape,
    mask_height,
    motion_patches,
    player_layer,
    runs,
    shapes,
    windows,
)

BALL_TILE, BALL_GRID = 236, (8, 5)
BODY_TILE, BODY_GRID = 460, (4, 3)
RENDER_WIDE, RENDER_GRID = 320, (6, 6)
PAIR_WIDE, PAIR_GRID = 480, (2, 5)
# The ball tile spans this many ball diameters, and at least this share of the frame's height, so a ball that the
# track has lost is still in view.
BALL_SPAN, BALL_MIN = 6, 0.25
HIS, THEIRS = (255, 0, 255), (0, 230, 255)
CROP_COLOR = "#ff8c00"
DIGITS = "[0-9]" * 4  # How a sheet's file name writes a frame, as a glob.
# A drawn ball this far inside another player's mask, for this many frames, is probably in his hands.
HELD_SHARE, HELD_FRAMES = 0.5, 4
# His area over the median of the frames around it, and the pixels he shares with another player as a share of his.
GROWTH, SHARED = 1.12, 0.015
REACH = 8


def others(kinds: list[str], masks: np.ndarray, mystery: list[int]) -> np.ndarray:
    """The union of every player's mask but the mystery players', in one frame's [object, h, w] masks."""
    return masks[[i for i, kind in enumerate(kinds) if kind == "player" and i not in mystery]].any(axis=0)


def in_crop(mask: np.ndarray, window: np.ndarray) -> np.ndarray:
    """The part of a [..., h, w] mask that the render's (x, y, width, height) crop shows."""
    x, y, cw, ch = window
    return mask[..., y : y + ch, x : x + cw]


def ball_drawn(ball: np.ndarray, crops: np.ndarray) -> np.ndarray:
    """Per frame, whether any of the ball falls inside the crop the render shows."""
    return np.array([in_crop(b, window).any() for b, window in zip(ball, crops, strict=True)])


def ball_suspects(
    kinds: list[str], masks: np.ndarray, track: Track, crops: np.ndarray, frames: range, mystery: list[int]
) -> dict[str, list[int]]:
    """The frames where the drawn ball is inferred, missing or on another player, which is where it is usually wrong.
    The masks hold the ball as the render draws it."""
    drawn = ball_drawn(masks[:, kinds.index("ball")], crops)
    observed = track.seen()
    held = []
    for f in frames:
        if drawn[f]:
            shown = in_crop(masks[f], crops[f])
            ball = shown[kinds.index("ball")]
            if (ball & others(kinds, shown, mystery)).sum() >= HELD_SHARE * ball.sum():
                held.append(f)
    return {
        "no ball drawn": [f for f in frames if not drawn[f]],
        "ball position inferred": [f for f in frames if drawn[f] and not observed[f]],
        "ball drawn over another player": [
            f for a, b in runs(np.array(held)) if b - a + 1 >= HELD_FRAMES for f in range(a, b + 1)
        ],
    }


def body_suspects(
    kinds: list[str], masks: np.ndarray, his: np.ndarray, frames: range, mystery: list[int]
) -> dict[str, list[int]]:
    """The frames where his SAM mask overlaps another player's or suddenly grows, which is where it takes in a limb."""
    area = his.sum(axis=(1, 2)).astype(float)
    suspect = []
    for f in frames:
        if not area[f]:
            continue
        near = area[max(frames.start, f - REACH) : min(frames.stop, f + REACH + 1)]
        shared = (his[f] & others(kinds, masks[f], mystery)).sum()
        if area[f] > GROWTH * np.median(near) or shared > SHARED * area[f]:
            suspect.append(f)
    return {"his SAM mask may hold another player's limb": suspect}


def spans(suspects: dict[str, list[int]], wanted: set[int]) -> list[str]:
    """A line for each run of suspect frames among the ones the sheets show."""
    return [
        f"{why} {span(run)}"
        for why, frames in suspects.items()
        for run in runs(np.array([f for f in frames if f in wanted]))
    ]


def span(run: tuple[int, int]) -> str:
    return f"{run[0]}" if run[0] == run[1] else f"{run[0]}-{run[1]}"


def outline(mask: np.ndarray) -> np.ndarray:
    return dilate(mask, 2) & ~mask


def crop(
    image: Image.Image, center: tuple[float, float], side: float, tile: int
) -> tuple[Image.Image, float, float, float]:
    """A square of the frame around the center, black past the frame's edge, with its origin and scale."""
    x0, y0 = center[0] - side / 2, center[1] - side / 2
    picture = image.transform(
        (tile, tile), Image.Transform.EXTENT, (x0, y0, x0 + side, y0 + side), Image.Resampling.BICUBIC
    )
    return picture, x0, y0, tile / side


def mark_crop(pen: ImageDraw.ImageDraw, window: np.ndarray, x0: float, y0: float, scale: float) -> None:
    """The edge of what the render shows, on a tile with this origin and scale."""
    x, y, cw, ch = window
    pen.rectangle(
        ((x - x0) * scale, (y - y0) * scale, (x + cw - x0) * scale, (y + ch - y0) * scale), outline=CROP_COLOR, width=2
    )


def ball_tile(
    image: np.ndarray, frame: int, track: Track, drawn: bool, window: np.ndarray | None, side: float, font
) -> Image.Image:
    x, y = track.xy[frame]
    picture, x0, y0, scale = crop(Image.fromarray(image), (x, y), side, BALL_TILE)
    pen = ImageDraw.Draw(picture)
    if window is not None:
        mark_crop(pen, window, x0, y0, scale)
    cx, cy, r = (x - x0) * scale, (y - y0) * scale, (track.radius[frame] + 2) * scale
    ring = (cx - r, cy - r, cx + r, cy + r)
    if drawn:
        pen.ellipse(ring, outline=SOURCE_COLORS[track.source[frame]], width=2)
        label = f"{frame} {track.source[frame]}"
    else:
        for start in range(0, 360, 40):
            pen.arc(ring, start, start + 14, fill=HIDDEN_COLOR, width=2)
        label = f"{frame} OUT OF CROP" if track.shown()[frame] else f"{frame} HIDDEN"
    pen.rectangle((0, 0, BALL_TILE, 17), fill="black" if drawn else "#a00")
    pen.text((3, 1), label, font=font, fill="white")
    pen.rectangle((0, 0, BALL_TILE - 1, BALL_TILE - 1), outline="#444")
    return picture


def inside(at: float, side: float, length: int) -> float:
    """The center moved so that a side-long crop stays in the frame, or the frame's middle when it can't."""
    return min(max(at, side / 2), length - side / 2) if side < length else length / 2


def body_tile(
    image: np.ndarray, frame: int, him: np.ndarray, theirs: np.ndarray, box, window: np.ndarray | None, side, font
) -> Image.Image:
    marked = image.copy()
    marked[outline(theirs)] = THEIRS
    marked[outline(him)] = HIS
    center = inside((box[0] + box[2]) / 2, side, image.shape[1]), inside((box[1] + box[3]) / 2, side, image.shape[0])
    picture, x0, y0, scale = crop(Image.fromarray(marked), center, side, BODY_TILE)
    pen = ImageDraw.Draw(picture)
    shown = window is None or in_crop(him, window).any()
    if window is not None:
        mark_crop(pen, window, x0, y0, scale)
    pen.rectangle((0, 0, 40 if shown else BODY_TILE, 17), fill="black" if shown else "#a00")
    pen.text((3, 1), str(frame) if shown else f"{frame} OUT OF CROP", font=font, fill="white")
    pen.rectangle((0, 0, BODY_TILE - 1, BODY_TILE - 1), outline="#444")
    return picture


class Sheets:
    """Fills one named set of sheets tile by tile, saving each as it fills."""

    def __init__(self, folder: Path, name: str, grid: tuple[int, int]):
        self.folder, self.name, self.grid = folder, name, grid
        self.tiles: list[tuple[int, Image.Image]] = []

    def add(self, frame: int, picture: Image.Image) -> None:
        self.tiles.append((frame, picture))
        if len(self.tiles) == self.grid[0] * self.grid[1]:
            self.flush()

    def flush(self) -> None:
        if not self.tiles:
            return
        columns = self.grid[0]
        rows = -(-len(self.tiles) // columns)
        wide, tall = self.tiles[0][1].size
        sheet = Image.new("RGB", (columns * wide, rows * tall))
        for n, (_, picture) in enumerate(self.tiles):
            sheet.paste(picture, (n % columns * wide, n // columns * tall))
        out = self.folder / f"{self.name}-{self.tiles[0][0]:04d}-{self.tiles[-1][0]:04d}.jpg"
        sheet.save(out, quality=88)
        print(f"    {out.name}")
        self.tiles = []


def render_tile(frame: int, silhouette: np.ndarray, font, source: np.ndarray | None = None) -> Image.Image:
    """The finished frame, with the source to its left when given. A cropped render shows less than the source does."""
    wide = PAIR_WIDE if source is not None else RENDER_WIDE
    pictures = [Image.fromarray(i) for i in ([] if source is None else [source]) + [silhouette]]
    pictures = [p.resize((wide, round(p.height * wide / p.width))) for p in pictures]
    tile = Image.new("RGB", (wide * len(pictures), max(p.height for p in pictures)))
    for n, picture in enumerate(pictures):
        tile.paste(picture, (n * wide, 0))
    pen = ImageDraw.Draw(tile)
    pen.rectangle((0, 0, 40, 17), fill="black")
    pen.text((3, 1), str(frame), font=font, fill="white")
    pen.rectangle((0, 0, tile.width - 1, tile.height - 1), outline="#a60")
    return tile


def coverage(clip: Path, kinds: list[str], masks: np.ndarray, render: dict) -> Callable[[int], np.ndarray]:
    """What the render paints white as the mystery players on a frame, in clip pixels: his matte, detail pass or SAM
    mask, plus any motion repair. The few pixels a detail render fills between him and the ball are left out."""
    shaped = load_shape(render)
    patches = motion_patches(clip, render, kinds, masks, shaped)
    h, w = masks.shape[2:]

    def him(frame: int) -> np.ndarray:
        white = np.zeros((h, w), bool)
        for i in render["mystery"]:
            alpha = player_layer(
                frame, i, kinds, masks[frame], shaped, patches.get(frame), (0, 0, w, h), (w, h), EDGE_BLUR
            )
            white |= masks[frame, i] if alpha is None else alpha >= 0.5
        return white

    return him


def as_rendered(kinds: list[str], masks: np.ndarray, render: dict) -> tuple[Track | None, np.ndarray]:
    """The ball track and each frame's crop. Leaves the masks holding the ball exactly as silhouette.py draws it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        track = fill_ball_masks(kinds, masks, render)
    _, crops = windows(kinds, masks, render, track)
    if track:
        hide_ball(kinds, masks, track)
    return track, crops


def clear(folder: Path) -> None:
    """Make the folder and delete the sheets of an earlier run, so none outlives the render it shows."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("balls", "body", "render", "pair"):
        for old in folder.glob(f"{name}-{DIGITS}-{DIGITS}.jpg"):
            old.unlink()


def main() -> None:
    clip, spec_path, folder = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    spec = json.loads(spec_path.read_text())
    render, mystery = spec["render"], spec["render"]["mystery"]
    kinds, masks = load(Path(spec["masks"]))
    h, w = masks.shape[2:]
    first, end = render.get("frames", (0, len(masks)))
    frames = range(first, min(end, len(masks)))
    wanted = set(frames) if spec["frames"] is None else set(spec["frames"]) & set(frames)
    if not wanted:
        sys.exit(f"none of those frames render; the clip renders {frames.start}-{frames.stop - 1}")

    track, crops = as_rendered(kinds, masks, render)
    him = coverage(clip, kinds, masks, render)
    his = masks[:, mystery[0]] if len(mystery) == 1 else masks[:, mystery].any(axis=1)

    suspects = ball_suspects(kinds, masks, track, crops, frames, mystery) if track else {}
    lines = spans(suspects | body_suspects(kinds, masks, his, frames, mystery), wanted)
    print("\n    ".join(["  look at these frames first:", *lines]) if lines else "  no suspect spans")
    print(f"  sheets in {folder}:")
    clear(folder)
    font = ImageFont.load_default(size=13)
    balls, bodies = Sheets(folder, "balls", BALL_GRID), Sheets(folder, "body", BODY_GRID)
    paired = spec["frames"] is not None
    finals = Sheets(folder, "pair", PAIR_GRID) if paired else Sheets(folder, "render", RENDER_GRID)
    ball = ball_drawn(masks[:, kinds.index("ball")], crops) if track else None
    side = max(mask_height(["player"], his[:, None]) * 1.35, 160) if his.any() else 0
    missing = set(wanted)
    silhouettes = enumerate(frames_of(Path(spec["silhouette"])), frames.start)
    for frame, image in enumerate(frames_of(clip)):
        if frame not in wanted:
            continue
        silhouette = next((picture for n, picture in silhouettes if n == frame), None)
        if silhouette is None:
            break
        missing.remove(frame)
        finals.add(frame, render_tile(frame, silhouette, font, image if paired else None))
        window = crops[frame] if tuple(crops[frame]) != (0, 0, w, h) else None
        if track and ball is not None and not np.isnan(track.xy[frame]).any():
            wide = max(BALL_SPAN * 2 * track.radius[frame], BALL_MIN * h)
            balls.add(frame, ball_tile(image, frame, track, ball[frame], window, wide, font))
        white = him(frame)
        if white.any():
            box = shapes(white[None])[1][0]
            tall = max(side, (box[2] - box[0]) * 1.1, (box[3] - box[1]) * 1.1)
            theirs = others(kinds, masks[frame], mystery)
            bodies.add(frame, body_tile(image, frame, white, theirs, box, window, tall, font))
    for _ in silhouettes:  # ffmpeg complains about a closed pipe unless it is read to the end
        pass
    for sheet in (balls, bodies, finals):
        sheet.flush()
    if missing:
        gone = ", ".join(map(span, runs(np.array(sorted(missing)))))
        sys.exit(f"{clip.name} or {Path(spec['silhouette']).name} ends before frames {gone}")


if __name__ == "__main__":
    main()
