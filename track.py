"""Track prompted players, the ball and the hoop through a clip with SAM 2.1 and save their masks.

Run by clips.py with the SAM venv's python:  python track.py <clip.mp4> <track.json> <masks.npz>
With --preview first, it only adds the prompts and writes one overlay PNG per prompted frame into the
directory given in place of masks.npz, which takes seconds instead of a full track.
With --window first, track.json also holds "window": {"objects", "frames"}. It tracks those objects over the span of
those frames only and writes a sheet of the frames to the PNG given in place of masks.npz, so a refine is checked
without a full track. It writes no masks.
track.json lists objects as {"kind", "prompts", "cache"}. Each prompt is {"frame", "points", "avoid"} and may
add "box" [x0, y0, x1, y1]. The first places the object and later ones pull its mask back after it drifts.
"cache" is the object's own mask file, named by clips.py from a hash of its prompts, so an unchanged object is
never tracked again.
A build's track.json also names a "paused" file. When a short check waits for the SAM slot, the build saves its
progress there and exits with clips.PAUSED, and the next run with the same track.json carries on from it.
On the Apple GPU, a build with several prompt groups reuses the image encoder's work across groups when
memory permits. Tracking memory stays separate for each object.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sam2.sam2_video_predictor import SAM2VideoPredictor

from clips import MIN_FREE, PAUSED, free_memory, quick_waiting
from corrections import WARN_LOSS, loss, mark, previous, warn_losses
from feature_cache import CAP, FeatureCache, clip_key
from sam import load_predictor
from silhouette import TINTS, load

# A refine with more than this share of its keep points, or of the mask it makes, on another object's mask is
# probably filed under the wrong object.
MISFILED = 0.5
# A window sheet's tiles are half the 720p frame, three across, so a 30-frame window at every third frame is one
# screen tall.
TILE = 640
COLUMNS = 3
# Leave room for a large track (docs/SPEC.md#tracking-model) before retaining any extra feature maps.
TRACK_RESERVE = 10 * 1024**3
FEATURE_BYTES = 2 * 1024**3
# A build holds the slot at least this many seconds before it pauses for a short check, so reloading SAM stays a small
# share of its time.
MIN_TURN = 60
# The state SAM keeps per object, everything a paused track needs besides the frames and their image features.
OBJECT_STATE = (
    "point_inputs_per_obj",
    "mask_inputs_per_obj",
    "obj_id_to_idx",
    "obj_idx_to_id",
    "obj_ids",
    "output_dict_per_obj",
    "temp_output_dict_per_obj",
    "frames_tracked_per_obj",
    "constants",
)


class Packed(NamedTuple):
    """Masks at one bit a pixel, as the mask files hold them. A clip's masks unpacked take gigabytes."""

    bits: np.ndarray
    width: int

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.bits.shape[:-1], self.width)

    def unpack(self, *index: int) -> np.ndarray:
        """The masks at index as bools, such as one frame's or one object's."""
        return np.unpackbits(self.bits[index], axis=-1, count=self.width).view(bool)


def save(path: Path, masks: Packed, **extra) -> None:
    """Write packed masks through a temp file, so a killed run never leaves a half-written one."""
    tmp = path.with_name(f".tmp-{path.name}")
    np.savez_compressed(tmp, bits=masks.bits, shape=np.asarray(masks.shape), **extra)
    tmp.replace(path)


def load_packed(path: Path) -> Packed:
    with np.load(path) as data:
        return Packed(data["bits"], int(data["shape"][-1]))


class Frames:
    """A folder of numbered JPEGs as the normalized images SAM reads, each decoded when SAM asks for it.

    SAM's own loader decodes the whole clip first and holds it as float32, 12 MiB a frame. It reads one frame at a
    time, so nothing needs the rest in memory. The arithmetic is the loader's, so the pixels match it bit for bit.
    """

    MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
    STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]

    def __init__(self, folder: Path, size: int):
        self.paths = sorted(folder.glob("*.jpg"))
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, frame: int) -> torch.Tensor:
        with Image.open(self.paths[frame]) as image:
            pixels = np.array(image.convert("RGB").resize((self.size, self.size)))
        return (torch.from_numpy(pixels / 255.0).permute(2, 0, 1).float() - self.MEAN) / self.STD


def open_state(predictor: SAM2VideoPredictor, folder: Path, offload_state: bool) -> dict:
    """SAM's state over a folder of frames named 00000.jpg and up, with the frames decoded on demand."""
    images = Frames(folder, predictor.image_size)
    # init_state decodes every frame it finds, so it gets the first one alone and the whole clip after.
    with tempfile.TemporaryDirectory() as first:
        shutil.copy(images.paths[0], first)
        state = predictor.init_state(first, offload_video_to_cpu=True, offload_state_to_cpu=offload_state)
    state["images"], state["num_frames"] = images, len(images)
    return state


def first_frame(obj: dict) -> int:
    return min(p["frame"] for p in obj["prompts"])


@contextmanager
def session(clip: Path, offload_state: bool):
    """Decode the clip and load SAM over it, yielding (predictor, state, frames dir) inside SAM's precision mode.

    An offloaded state saves memory on long tracks, but SAM then copies each prompted mask to the CPU without
    waiting, so the mask add_new_points_or_box returns can be read before it lands. Preview keeps it on device.
    """
    device = os.environ.get("SAM_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    with tempfile.TemporaryDirectory() as tmp:
        frames = Path(tmp) / "%05d.jpg"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(clip), "-q:v", "2", "-start_number", "0", str(frames)], check=True
        )
        predictor = load_predictor(device)
        # The predictor always stores its memory as bfloat16, so the whole run must autocast to match it.
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            state = open_state(predictor, Path(tmp), offload_state)
            with saved_features(predictor, state, clip):
                yield predictor, state, Path(tmp)


@contextmanager
def saved_features(predictor: SAM2VideoPredictor, state: dict, clip: Path):
    """Have SAM look for a frame's features on disk before it encodes the frame, and save the ones it does encode.

    A frame read from disk lands in cached_features just as SAM leaves one it encoded, so FrameFeatures works the same
    on both. Frame zero is encoded by every run, because init_state warms up on it.
    """
    # The first number of each layer tells two sets of weights apart without hashing hundreds of megabytes.
    weights = torch.cat([layer.flatten()[:1] for layer in predictor.parameters()]).cpu().numpy().tobytes()
    try:
        cache = FeatureCache(clip_key(clip, state["device"].type, weights)) if CAP else None
    except OSError as error:
        print(f"not saving frame features: {error}", file=sys.stderr, flush=True)
        cache = None
    if cache is None:
        yield
        return
    encode, device, images = predictor._get_image_feature, state["device"], state["images"]
    positions = state["cached_features"][0][1]["vision_pos_enc"]
    counts = {"read": 0, "encoded": 0}

    def lookup(inference_state, frame_idx, batch_size):
        if frame_idx in inference_state["cached_features"]:
            return encode(inference_state, frame_idx, batch_size)
        if maps := cache.load(images.paths[frame_idx]):
            counts["read"] += 1
            # numpy has no bfloat16, so those maps are stored as the int16 with the same bits.
            tensors = [torch.from_numpy(m) for m in maps]
            tensors = [(t.view(torch.bfloat16) if t.dtype == torch.int16 else t).to(device) for t in tensors]
            # One blank pixel stands in for the image, as in FrameFeatures.
            output = {"backbone_fpn": tensors, "vision_pos_enc": positions}
            inference_state["cached_features"] = {frame_idx: (torch.empty(1, 1, 1, 1), output)}
            return encode(inference_state, frame_idx, batch_size)
        counts["encoded"] += 1
        found = encode(inference_state, frame_idx, batch_size)
        if cache.writing:
            tensors = [t.cpu() for t in inference_state["cached_features"][frame_idx][1]["backbone_fpn"]]
            maps = [(t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy() for t in tensors]
            cache.save(images.paths[frame_idx], maps)
        return found

    predictor._get_image_feature = lookup
    try:
        yield
    finally:
        cache.close()
        print("frame features: {read} read from disk, {encoded} encoded".format(**counts), file=sys.stderr, flush=True)


def feature_budget() -> int:
    """On the Mac, spend only memory above both the SAM slot's threshold and the measured tracking peak."""
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    reserve = max(TRACK_RESERVE, total * MIN_FREE // 100)
    return min(FEATURE_BYTES, max(0, total * free_memory() // 100 - reserve))


class FrameFeatures:
    """Retain SAM's image features across prompt groups in one clip, never the objects' tracking memory."""

    def __init__(self, state: dict, budget: int):
        self.frames = {}
        self.remaining = budget
        self.transient: int | None = None
        # init_state warms the encoder on frame zero. Position encodings depend only on the grid size.
        self.positions = state["cached_features"][0][1]["vision_pos_enc"]
        self.remember(state)

    def remember(self, state: dict) -> None:
        """On a miss SAM replaces cached_features with a one-frame dict. Put the shared dict back after each
        prompt and propagation step so the next lookup can hit any retained frame."""
        latest = state["cached_features"]
        if latest is self.frames:
            return
        state["cached_features"] = self.frames
        frame, (_, output) = next(iter(latest.items()))
        if frame in self.frames:
            return
        if self.transient is not None:
            del self.frames[self.transient]
            self.transient = None
        size = sum(t.nbytes for t in output["backbone_fpn"])
        if size > self.remaining:
            # Preserve SAM's usual one-frame cache for consecutive prompts even when the budget is full.
            self.frames.update(latest)
            self.transient = frame
        else:
            # The pinned predictor expands the image but consumes only the feature maps and position encodings, so
            # one blank pixel stands in for it.
            self.frames[frame] = (torch.empty(1, 1, 1, 1), {**output, "vision_pos_enc": self.positions})
            self.remaining -= size


def add_prompts(
    predictor: SAM2VideoPredictor, state: dict, obj_id: int, obj: dict, features: FrameFeatures | None = None
) -> list[tuple[int, np.ndarray]]:
    """Prompt one object and return its mask on each prompted frame, the masks propagation conditions on."""
    shown = []
    for prompt in obj["prompts"]:
        keep, avoid = prompt["points"], prompt["avoid"]
        clicks = keep + avoid
        frame, obj_ids, logits = predictor.add_new_points_or_box(
            state,
            frame_idx=prompt["frame"],
            obj_id=obj_id,
            points=np.asarray(clicks, dtype=np.float32) if clicks else None,
            labels=np.asarray([1] * len(keep) + [0] * len(avoid), dtype=np.int32) if clicks else None,
            box=prompt.get("box"),
        )
        shown.append((frame, (logits[obj_ids.index(obj_id), 0] > 0).cpu().numpy()))
        if features is not None:
            features.remember(state)
    return shown


def groups(objects: list[dict]) -> list[list[int]]:
    """Indices of the objects grouped by their earliest prompt frame, which SAM starts both passes from.

    SAM starts both propagation passes at the earliest prompt of any object in the state, so an object prompted later
    would never be tracked backward from its own prompt. Objects are therefore tracked in groups that share an
    earliest prompt frame. SAM 2.1 tracks each object independently.
    """
    order = sorted(range(len(objects)), key=lambda i: first_frame(objects[i]))
    return [list(group) for _, group in groupby(order, key=lambda i: first_frame(objects[i]))]


class Turn:
    """A build's turn on the SAM slot. It ends early when a short check is waiting, by saving the group's progress to
    path and exiting with PAUSED. The next run resumes the group if it still has the same objects to track."""

    def __init__(self, path: Path):
        self.path = path
        self.started = time.monotonic()
        self.parent = os.getppid()

    def over(self) -> bool:
        # With the build that started it gone, no one would resume, so an orphan, which init adopts, runs on and caches
        # its objects.
        attended = os.getppid() == self.parent != 1
        return time.monotonic() - self.started >= MIN_TURN and attended and quick_waiting()

    def pause(self, predictor: SAM2VideoPredictor, state: dict, group: list[dict], masks: Packed, passes: list) -> None:
        """Save what the remaining (start, count, reverse) passes read, then exit."""
        # SAM looks back at most this many frames from the one it is on. A later backward pass starts beside frames
        # the forward pass tracked, so each pass's start counts.
        reach = max(predictor.num_maskmem, predictor.max_obj_ptrs_in_encoder)
        for outputs in state["output_dict_per_obj"].values():
            tracked = outputs["non_cond_frame_outputs"]
            for frame in [f for f in tracked if all(abs(f - start) > reach for start, _, _ in passes)]:
                del tracked[frame]
        if state["device"].type == "mps":
            # An offloaded state's copies to the CPU may still be in flight.
            torch.mps.synchronize()
        progress = {
            "caches": [obj["cache"] for obj in group],
            "state": {k: state[k] for k in OBJECT_STATE},
            "masks": torch.from_numpy(masks.bits),
            "passes": passes,
        }
        torch.save(progress, self.path)
        print(f"paused for a short check before frame {passes[0][0]}", file=sys.stderr, flush=True)
        sys.exit(PAUSED)

    def resume(self, state: dict, group: list[dict]) -> tuple[Packed, list] | None:
        """Restore the group into state and return its masks so far and its remaining passes, if it was the one that
        paused. Another build can cache some of its objects meanwhile. The rest then start over."""
        if not self.path.exists():
            return None
        progress = torch.load(self.path)
        self.path.unlink()
        if progress["caches"] != [obj["cache"] for obj in group]:
            return None
        state.update(progress["state"])
        return Packed(progress["masks"].numpy(), state["video_width"]), progress["passes"]


def forget(predictor: SAM2VideoPredictor, state: dict, frame: int, start: int, reverse: bool) -> None:
    """Drop the object memory that no later frame reads, after a pass that began at start has tracked frame.

    SAM looks back at most max_obj_ptrs_in_encoder frames but keeps every frame's memory. The backward pass begins
    beside the prompt and looks at the forward pass's frames there, so those stay. Prompted frames are kept apart.
    """
    reach = predictor.max_obj_ptrs_in_encoder
    stale = frame + reach if reverse else frame - reach
    if reverse or stale > start + reach:
        for output in state["output_dict_per_obj"].values():
            output["non_cond_frame_outputs"].pop(stale, None)


def propagate(
    predictor: SAM2VideoPredictor,
    state: dict,
    group: list[dict],
    frames: range,
    features: FrameFeatures | None = None,
    turn: Turn | None = None,
) -> Packed:
    """Prompt a group that shares an earliest prompt and return its [object, frame, h, w] masks over the frames.

    Frames from that prompt on are tracked forward and earlier ones backward, as a full track does. Each pass starts at
    the prompt, or at the edge of the frames when the prompt lies outside them, so a window differs from a full track
    only in the memory it starts with.
    """
    predictor.reset_state(state)
    if turn and (progress := turn.resume(state, group)):
        masks, passes = progress
    else:
        for obj_id, obj in enumerate(group):
            add_prompts(predictor, state, obj_id, obj, features)
        width = state["video_width"]
        bits = np.zeros((len(group), len(frames), state["video_height"], (width + 7) // 8), np.uint8)
        masks = Packed(bits, width)
        passes = plan_passes(first_frame(group[0]), frames)
    while passes:
        start, count, reverse = passes.pop(0)
        for frame, obj_ids, logits in predictor.propagate_in_video(state, start, count, reverse=reverse):
            if features is not None:
                features.remember(state)
            forget(predictor, state, frame, start, reverse)
            if frame in frames:
                for i, obj_id in enumerate(obj_ids):
                    mask = (logits[i, 0] > 0).cpu().numpy()
                    masks.bits[obj_id, frame - frames.start] = np.packbits(mask, axis=-1)
            rest = (frame + (-1 if reverse else 1), count - abs(frame - start) - 1, reverse)
            # SAM skips a backward pass that starts at frame 0, so frame 0 stays with the frame before it.
            resumable = rest[1] >= 0 and not (reverse and rest[0] == 0)
            if turn and resumable and turn.over():
                turn.pause(predictor, state, group, masks, [rest, *passes])
    return masks


def plan_passes(first: int, frames: range) -> list[tuple[int, int, bool]]:
    """The (start, count, reverse) passes that track the frames from a group's earliest prompt."""
    passes = []
    if frames.stop > first:
        start = max(frames.start, first)
        passes.append((start, frames.stop - 1 - start, False))
    if frames.start < first:
        # SAM skips a backward pass that starts at frame 0, so a span of frame 0 alone starts one frame later.
        start = max(min(frames.stop - 1, first), 1)
        passes.append((start, start - frames.start, True))
    return passes


def track(predictor: SAM2VideoPredictor, state: dict, objects: list[dict], turn: Turn | None = None) -> None:
    """Track each object and write its [frame, h, w] masks to its cache file as soon as its group finishes."""
    found = groups(objects)
    budget = feature_budget() if len(found) > 1 and state["device"].type == "mps" else 0
    features = FrameFeatures(state, budget) if budget else None
    for n, indices in enumerate(found, start=1):
        group = [objects[i] for i in indices]
        kinds = ", ".join(obj["kind"] for obj in group)
        stamp = time.strftime("%X")
        print(
            f"tracking group {n} of {len(found)} from frame {first_frame(group[0])}: {kinds}, started {stamp}",
            file=sys.stderr,
            flush=True,
        )
        masks = propagate(predictor, state, group, range(state["num_frames"]), features, turn)
        for obj, bits in zip(group, masks.bits, strict=True):
            save(Path(obj["cache"]), Packed(bits, masks.width))
    # The caller keeps state alive while it assembles the full clip's masks.
    if features is not None:
        features.frames.clear()


def misfiled(objects: list[dict], i: int, prompt: dict, mask: np.ndarray, others: dict[int, np.ndarray]) -> list[str]:
    """Why a refine of object i looks filed under the wrong object: its keep points, or the mask it gave, mostly
    on another object's mask. A ball held or going through the net sits inside a player's or the hoop's mask, so a
    ball refine is checked only against other balls.
    """
    found = []
    for j, other in others.items():
        if j == i or (objects[i]["kind"] == "ball" and objects[j]["kind"] != "ball"):
            continue
        h, w = other.shape
        keep = [other[min(int(y), h - 1), min(int(x), w - 1)] for x, y in prompt["points"]]
        shares = {"keep points": np.mean(keep) if keep else 0, "mask": (mask & other).sum() / max(mask.sum(), 1)}
        for what, share in shares.items():
            if share > MISFILED:
                found.append(f"{share:.0%} of its {what} on object {j} ({objects[j]['kind']})")
    return found


def label_above(draw: ImageDraw.ImageDraw, mask: np.ndarray, text: str, font, color, lift: int, stroke: int) -> bool:
    """Write text centered just above the mask, or return False when the mask is empty."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return False
    x, y = int(xs.mean()), int(ys.min()) - lift
    left, top, right, _ = draw.textbbox((0, 0), text, font=font, anchor="mm", stroke_width=stroke)
    width = mask.shape[1]
    if y + top < 0:
        # A hand can reach the top of the frame. Label beside the player so his fingers stay visible.
        y = lift - top
        x = int(xs.min()) - right - lift if x > width // 2 else int(xs.max()) - left + lift
    x = min(max(x, -left), width - right)
    draw.text((x, y), text, font=font, fill=color, stroke_width=stroke, stroke_fill="black", anchor="mm")
    return True


def draw_prompt(draw: ImageDraw.ImageDraw, prompt: dict, name: str, color, font) -> None:
    """Draw a prompt's box, its keep points as green dots and avoid points as red ones, and its name."""
    if "box" in prompt:
        draw.rectangle(prompt["box"], outline=color, width=2)
    for fill, points in (("lime", prompt["points"]), ("red", prompt["avoid"])):
        for x, y in points:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=fill, outline=color, width=2)
    at = prompt["box"][:2] if "box" in prompt else prompt["points"][0]
    draw.text((at[0], at[1] - 4), name, font=font, fill=color, stroke_width=2, stroke_fill="black", anchor="lb")


def preview(
    predictor: SAM2VideoPredictor,
    state: dict,
    objects: list[dict],
    frames: Path,
    out_dir: Path,
    compare: dict | None = None,
) -> None:
    """Write one PNG per prompted frame: the dimmed source frame with each object's mask tinted and labeled.

    Each mask and each prompt is labeled with the object's index in the manifest and its kind, refines with their
    number, all in the object's tint. Keep points are green dots and avoid points red ones, so a bad click shows
    beside its mask. On a refine's frame every other object's mask from its last track, where cached, is drawn
    faint, and a refine that lands mostly on another object is reported as likely misfiled.
    """
    prompted: dict[int, list[tuple[int, int, dict, np.ndarray]]] = {}
    for i, obj in enumerate(objects):
        for k, (prompt, (frame, mask)) in enumerate(
            zip(obj["prompts"], add_prompts(predictor, state, i, obj), strict=True)
        ):
            prompted.setdefault(frame, []).append((i, k, prompt, mask))
    refined = sorted(f for f, entries in prompted.items() if any(k for _, k, _, _ in entries))
    tracked = {
        i: dict(zip(refined, load(Path(obj["cache"]), refined)[1], strict=True))
        for i, obj in enumerate(objects)
        if Path(obj["cache"]).exists()
    }
    player = compare["player"] if compare else None
    shape = (state["num_frames"], len(objects), state["video_height"], state["video_width"])
    requested = (p["frame"] for p in objects[player]["prompts"]) if player is not None else []
    baseline = dict(previous(compare, objects, requested, shape)) if compare else {}
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=28)
    small = ImageFont.load_default(size=18)
    for frame, entries in sorted(prompted.items()):
        masks = {i: mask for i, _, _, mask in entries}
        faint = {j: m[frame] for j, m in tracked.items() if j not in masks and frame in m}
        image = np.asarray(Image.open(frames / f"{frame:05d}.jpg").convert("RGB"), dtype=np.float32) * 0.5
        for j, mask in faint.items():
            image[mask] = image[mask] * 0.7 + np.asarray(TINTS[j % len(TINTS)]) * 0.3
        for i, mask in masks.items():
            image[mask] = image[mask] * 0.3 + np.asarray(TINTS[i % len(TINTS)]) * 0.7
        canvas = Image.fromarray(image.astype(np.uint8))
        if player is not None and frame in baseline:
            mark(canvas, baseline[frame], masks[player], frame, player, font)
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), f"frame {frame}", font=font, fill="white", stroke_width=3, stroke_fill="black")
        for j, mask in faint.items():
            label_above(draw, mask, str(j), small, TINTS[j % len(TINTS)], lift=10, stroke=2)
        for i, k, prompt, mask in entries:
            color = TINTS[i % len(TINTS)]
            name = f"{i} {objects[i]['kind']}" + (f" refine {k}" if k else "")
            if k:
                others = {**faint, **{j: m for j, m in masks.items() if j != i}}
                reasons = misfiled(objects, i, prompt, mask, others)
                for why in reasons:
                    print(f"  frame {frame}: object {name} has {why}; is it filed under the right object?")
                name += " ?" if reasons else ""
            draw_prompt(draw, prompt, name, color, small)
        for i, mask in masks.items():
            # Above the mask rather than on it, so a ball held against a body keeps its own label.
            if not label_above(draw, mask, f"{i} {objects[i]['kind']}", font, TINTS[i % len(TINTS)], lift=14, stroke=3):
                print(f"  frame {frame}: object {i} ({objects[i]['kind']}) has an empty mask")
        canvas.save(out_dir / f"{frame:05d}.png")
        print(f"  {out_dir / f'{frame:05d}.png'}")


def window(
    predictor: SAM2VideoPredictor,
    state: dict,
    objects: list[dict],
    spec: dict,
    frames: Path,
    out: Path,
    compare: dict | None = None,
) -> None:
    """Track the window's objects over the span of its frames and write a sheet of those frames to out.

    Each tile is the dimmed frame with each object's mask tinted and labeled like a preview, and every prompt on that
    frame drawn, so a refine shows beside the masks that follow it. The sheet adds the objects' prompted frames inside
    the span, so a step over a refine still shows it. The span is tracked without the memory a full track brings in
    from frames outside it, so its masks can differ slightly from a full track's (docs/SPEC.md#window).
    """
    chosen, listed = spec["objects"], spec["frames"]
    if max(listed) >= state["num_frames"]:
        sys.exit(f"the clip has {state['num_frames']} frames, so frame {max(listed)} is past its end")
    span = range(min(listed), max(listed) + 1)
    prompted = {p["frame"] for i in chosen for p in objects[i]["prompts"] if p["frame"] in span}
    listed = sorted(set(listed) | prompted)
    started = time.monotonic()
    tracked = {}
    for indices in groups([objects[i] for i in chosen]):
        group = [chosen[j] for j in indices]
        masks = propagate(predictor, state, [objects[i] for i in group], span)
        tracked.update({i: masks.unpack(n) for n, i in enumerate(group)})
    seconds = time.monotonic() - started
    print(f"  tracked {len(chosen)} objects over frames {span.start}-{span.stop - 1} in {seconds:.1f}s")
    player = compare["player"] if compare else None
    shape = (state["num_frames"], len(objects), state["video_height"], state["video_width"])
    baseline = dict(previous(compare, objects, span, shape)) if compare and player in chosen else {}
    # A coarse step must not skip a frame where the refine cut away part of the player.
    losses = {f for f, old in baseline.items() if loss(old, tracked[player][f - span.start]) >= WARN_LOSS}
    listed = sorted(set(listed) | losses)
    font = ImageFont.load_default(size=40)
    small = ImageFont.load_default(size=24)
    tiles = []
    for frame in listed:
        masks = {i: tracked[i][frame - span.start] for i in chosen}
        image = np.asarray(Image.open(frames / f"{frame:05d}.jpg").convert("RGB"), dtype=np.float32) * 0.5
        for i, mask in masks.items():
            image[mask] = image[mask] * 0.3 + np.asarray(TINTS[i % len(TINTS)]) * 0.7
        canvas = Image.fromarray(image.astype(np.uint8))
        if player is not None and frame in baseline:
            mark(canvas, baseline[frame], masks[player], frame, player, small)
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), f"frame {frame}", font=font, fill="white", stroke_width=3, stroke_fill="black")
        for i, mask in masks.items():
            name, color = f"{i} {objects[i]['kind']}", TINTS[i % len(TINTS)]
            for k, prompt in enumerate(objects[i]["prompts"]):
                if prompt["frame"] == frame:
                    draw_prompt(draw, prompt, name + (f" refine {k}" if k else ""), color, small)
            if not label_above(draw, mask, name, font, color, lift=14, stroke=3):
                print(f"  frame {frame}: object {name} has an empty mask")
        tiles.append(canvas.resize((TILE, TILE * canvas.height // canvas.width)))
    rows = -(-len(tiles) // COLUMNS)
    sheet = Image.new("RGB", (TILE * min(COLUMNS, len(tiles)), tiles[0].height * rows))
    for n, tile in enumerate(tiles):
        sheet.paste(tile, (n % COLUMNS * TILE, n // COLUMNS * tile.height))
    sheet.save(out)
    print(f"  {out}")


def main() -> None:
    mode = sys.argv.pop(1) if sys.argv[1].startswith("--") else None
    clip, spec_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    spec = json.loads(spec_path.read_text())
    objects = spec["objects"]
    if mode == "--preview":
        with session(clip, offload_state=False) as (predictor, state, frames):
            preview(predictor, state, objects, frames, out, spec.get("compare"))
        return
    if mode == "--window":
        with session(clip, offload_state=False) as (predictor, state, frames):
            window(predictor, state, objects, spec["window"], frames, out, spec.get("compare"))
        return
    missing = [obj for obj in objects if not Path(obj["cache"]).exists()]
    if missing:
        turn = Turn(Path(spec["paused"])) if "paused" in spec else None
        with session(clip, offload_state=True) as (predictor, state, _):
            track(predictor, state, missing, turn)
    print(f"  tracked {len(missing)} of {len(objects)} objects, the rest were cached")
    caches = [load_packed(Path(obj["cache"])) for obj in objects]
    masks = Packed(np.stack([cache.bits for cache in caches], axis=1), caches[0].width)
    kinds = [obj["kind"] for obj in objects]
    for kind, share in zip(kinds, masks.bits.any(axis=(2, 3)).mean(axis=0), strict=True):
        print(f"  {kind}: visible in {share:.0%} of frames")
    if compare := spec.get("compare"):
        warn_losses(compare, objects, masks.shape, lambda frame: masks.unpack(frame, compare["player"]))
    save(out, masks, kinds=np.asarray(kinds))


if __name__ == "__main__":
    main()
