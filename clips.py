#!/usr/bin/env python3
"""Fetch NBA highlight clips and render them as silhouette clues for Bagwork.

  python3 clips.py scout <url>                         frames every second, to pick start/end
  python3 clips.py add --manifest FILE <url> --player NAME [--id ID]   scout, then add a manifest stub
  python3 clips.py build [--manifest FILE] [id ...]    fetch, track, render the silhouette, verify
  python3 clips.py approve [--manifest FILE] id ...    check each silhouette.mp4 against Bagwork's render contract,
                                                       then copy it to $BAGWORK_CONTENT/approved/<id>.mp4
  python3 clips.py clean [--manifest FILE] id ...      delete a finished clip's sheets and previews to free disk
  python3 clips.py preview [--manifest FILE] id        each prompt's mask, before a full track
  python3 clips.py window [--manifest FILE] id --frames 140-170:3 --objects 11
                                                                objects tracked over a few frames, to check a refine
  python3 clips.py propose [--manifest FILE] id --frames 0-180:20,195
                                                                numbered player and ball boxes to prompt by
  python3 clips.py review [--manifest FILE] id         build, then a local review.html with overlay and QC
  python3 clips.py review --edit --manifest FILE id   mark, preview and save a mystery player correction
  python3 clips.py crops [--manifest FILE] id --frames 140-160:4,171 --box x0,y0,x1,y1
                                                                gridded zooms of a region, to read ball_keys off
  python3 clips.py crops [--manifest FILE] id --frames 40-70:3 --detail
                                                                the detail pass's crops, to read detail refines off

The manifest defaults to fixtures/clips.json, the public sample clips. Real puzzles keep theirs outside the repo, so
add and review --edit require an explicit --manifest.

Needs yt-dlp and ffmpeg on PATH. Output goes to media/, which is git-ignored.
"""

import argparse
import ast
import copy
import fcntl
import hashlib
import html
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise, zip_longest
from pathlib import Path
from typing import IO, Any

import editor

ROOT = Path(__file__).resolve().parent
SAMPLE_MANIFEST = ROOT / "fixtures" / "clips.json"
MEDIA = ROOT / "media"

HEIGHT = 720
FPS = 30
SCALE = f"scale=-2:{HEIGHT},fps={FPS}"
ENCODE = [
    "-c:v",
    "libx264",
    "-preset",
    "medium",
    "-crf",
    "20",
    "-pix_fmt",
    "yuv420p",
    "-g",
    str(FPS // 2),
    "-movflags",
    "+faststart",
    "-map_metadata",
    "-1",
    "-map_chapters",
    "-1",
]

# SAM 2 and every pipeline script run in one venv outside the checkout, so every worktree shares one install.
SAM_VENV = Path.home() / ".local" / "share" / "bagwork" / "sam" / "venv"
SAM_PYTHON = SAM_VENV / "bin" / "python"
SAM_PINS = ROOT / "sam-requirements.txt"
TRACK = ROOT / "track.py"
SILHOUETTE = ROOT / "silhouette.py"
QC = ROOT / "qc.py"
PROPOSE = ROOT / "propose.py"
REVIEW = ROOT / "review.py"
CROPS = ROOT / "crops.py"
MATTE = ROOT / "matte.py"
DETAIL = ROOT / "detail.py"
# MatAnyone 2 lives outside the checkout, in its own venv, so every worktree shares one install (docs/SPEC.md#matting).
MATTE_HOME = Path.home() / ".local" / "share" / "bagwork" / "matte"
MATTE_PYTHON = MATTE_HOME / "venv" / "bin" / "python"
MATANYONE = MATTE_HOME / "MatAnyone2"
MATANYONE_COMMIT = "0079197acd6d16a741f71558809c06c586c579e0"
MATTE_WEIGHTS = MATTE_HOME / "matanyone2.pth"
MATTE_WEIGHTS_SHA256 = "5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914"
TRACK_KEYS = ("frame", "objects")
BALL_FIELDS = ("ball_keys", "ball_hidden", "ball_adaptive", "ball_occlusion")
# Part of every tracked object's cache key. Bump it when a track.py or sam-requirements.txt change alters the masks it
# writes, a change of SAM model included. tests/test_clips.py fails when the pins change and it does not.
TRACK_VERSION = 2
# How the mystery player's shape is drawn (docs/SPEC.md#python-clip-pipeline). "auto" picks "detail" or "matte" by
# his size.
SHAPES = ("auto", "detail", "matte", "sam")
# SAM shares one GPU and most of the memory, so tracking runs one job at a time and only with this much free.
# The lock lives outside the checkout so builds from every worktree on the machine share it.
SAM_LOCK = Path.home() / ".local" / "state" / "bagwork" / "sam.lock"
# Waiters open the lock with "w", which truncates it, so the holder says who it is in a file of its own.
SAM_HOLDER = SAM_LOCK.with_name("sam-holder.json")
SAM_QUEUE = SAM_LOCK.with_name("sam-queue")
QUICK_LIMIT = 32
# track.py's exit code when it saved its progress to let a short check have the slot (docs/SPEC.md#the-sam-slot).
PAUSED = 75
WAIT_REPORT = 30
MIN_FREE = int(os.environ.get("BAGWORK_MIN_FREE", "30"))

# The best rendition fetch downloads. add reports its size, so a source is judged by what the build will use. A direct
# link to a video file reports no height, so it falls through to the file itself.
FETCH_FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/b"
# How far, in seconds, a video's length may be from the length asked for.
LENGTH_TOLERANCE = 0.25
SCENE_SCORE_CUT = 0.4
TOOLS = ("ffmpeg", "ffprobe", "yt-dlp")


@dataclass(frozen=True)
class Clip:
    id: str
    player: str
    title: str
    url: str
    start: float | None = None
    end: float | None = None
    track: dict | None = None


# An id names the clip's folder and its approved file, so it must be one plain path component.
CLIP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def load_manifest(path: Path, original: bytes | None = None) -> list[Clip]:
    if not path.is_file():
        sys.exit(f"no manifest at {path}")
    try:
        raw = json.loads(original if original is not None else path.read_bytes())
    except json.JSONDecodeError as e:
        sys.exit(f"{path}: {e}")
    clips = []
    for i, entry in enumerate(raw):
        try:
            fields: dict[str, Any] = {
                **entry,
                # Sorted keys, so a render recipe built from the spec doesn't change with the manifest's key order.
                "track": json.loads(json.dumps(entry["track"], sort_keys=True)) if "track" in entry else None,
            }
            clip = Clip(**fields)
        except TypeError as e:
            sys.exit(f"{path.name} entry {i}: {e}")
        if not CLIP_ID.fullmatch(clip.id):
            sys.exit(
                f"{path.name} entry {i}: id {clip.id!r} may hold only letters, digits, dots, hyphens and underscores"
            )
        if clip.track is not None and not clip.track.get("objects"):
            sys.exit(f"{clip.id}: track needs at least one object")
        if (clip.start is None) != (clip.end is None):
            sys.exit(f"{clip.id}: give both start and end, or neither for the whole video")
        if clip.start is not None and clip.end is not None and not 0 <= clip.start < clip.end:
            sys.exit(f"{clip.id}: start must be >= 0 and before end")
        clips.append(clip)
    ids = [c.id for c in clips]
    if len(ids) != len(set(ids)):
        sys.exit(f"{path.name} has duplicate ids")
    return clips


def run(cmd: list[str]) -> str:
    """Run a command and return its stdout, exiting with its stderr when it fails."""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{result.stderr[-2000:]}")
    return result.stdout


def probe(path: Path) -> dict:
    """ffprobe's JSON for the file. It raises CalledProcessError on a file ffprobe can't read, so approve can refuse
    that one render and go on to the next."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams", "-show_chapters", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


def recipe_key(recipe: list) -> str:
    return hashlib.sha256(json.dumps(recipe).encode()).hexdigest()


def lock_folder(folder: Path) -> int:
    """Wait for the clip's folder and return the fd that holds its lock until closed. It is a flock on the folder
    itself, so the kernel drops it however the command ends."""
    held = os.open(folder, os.O_RDONLY)
    reported = float("-inf")
    while not try_flock(held):
        if time.monotonic() - reported >= WAIT_REPORT:
            print(f"  waiting for another command on {folder.name}", flush=True)
            reported = time.monotonic()
        time.sleep(0.1)
    return held


class Artifacts:
    """Rebuilds an output only when its recipe changed.

    It writes through a temp file so a crash never leaves a half-written artifact.

    A command holds the folder's lock while it reads or writes there, and never while it waits for or holds the SAM
    slot (docs/SPEC.md#one-command-at-a-time-in-a-clips-folder).
    """

    def __init__(self, folder: Path):
        self.folder = folder
        self.ledger_path = folder / "build.json"
        self.ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {}
        self.held: int | None = None

    def lock(self) -> None:
        """Lock the clip's folder and load what the last command recorded."""
        self.held = lock_folder(self.folder)
        self.ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {}

    def unlock(self) -> None:
        if self.held is not None:
            os.close(self.held)
            self.held = None

    def relock(self, *inputs: str) -> None:
        """Lock the folder again after a SAM step, exiting if another command remade an input the step read."""
        before = self.ledger
        self.lock()
        if changed := [name for name in inputs if self.ledger.get(name) != before.get(name)]:
            sys.exit(
                f"{self.folder.name}: another command changed {' and '.join(changed)} while this one used SAM, so its "
                "result was dropped. Run it again"
            )

    @contextmanager
    def lent(self):
        """Unlock the folder for a SAM step, yielding its files as they are now, hard-linked in a temp folder that
        also takes the step's output. Another command can replace the originals meanwhile."""
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            inputs = self.pin(Path(tmp))
            self.unlock()
            yield inputs

    def pin(self, folder: Path) -> Artifacts:
        (folder / "objects").mkdir()
        (folder / "build.json").write_text(json.dumps(self.ledger))
        for name in ("source.mp4", "clip.mp4", "masks.npz"):
            if (self.folder / name).exists():
                (folder / name).hardlink_to(self.folder / name)
        for masks in (self.folder / "objects").glob("[!.]*.npz"):
            (folder / "objects" / masks.name).hardlink_to(masks)
        return Artifacts(folder)

    def record(self) -> None:
        """Write the ledger through a temp file, so a kill can't leave half of it."""
        tmp = self.ledger_path.with_name(".tmp-build.json")
        tmp.write_text(json.dumps(self.ledger, indent=2))
        tmp.replace(self.ledger_path)

    def current(self, name: str, recipe: list) -> bool:
        return (self.folder / name).exists() and self.ledger.get(name) == recipe_key(recipe)

    def make(self, name: str, recipe: list, build) -> Path:
        target = self.folder / name
        if self.current(name, recipe):
            return target
        for left_by_a_killed_build in self.folder.glob(f".tmp-*-{name}"):
            left_by_a_killed_build.unlink()
        # A killed build's worker can live on and write to its own temp file, so each build names its own.
        tmp = target.with_name(f".tmp-{os.getpid()}-{name}")
        build(tmp)
        # Forget the old recipe first, or a build killed between the swap and its record would pass the new file off as
        # the old recipe's.
        if self.ledger.pop(name, None):
            self.record()
        tmp.replace(target)
        self.ledger[name] = recipe_key(recipe)
        self.record()
        print(f"  built {name}")
        return target

    def clear(self) -> None:
        """Forget every artifact, and delete the object masks, which are current for as long as they exist."""
        if (objects := self.folder / "objects").exists():
            shutil.rmtree(objects)
        self.ledger = {}
        self.ledger_path.unlink(missing_ok=True)


def fetch(clip: Clip, out: Path) -> None:
    window = (
        [] if clip.start is None else ["--download-sections", f"*{clip.start}-{clip.end}", "--force-keyframes-at-cuts"]
    )
    run(
        [
            "yt-dlp",
            "--quiet",
            "--no-warnings",
            "--no-playlist",
            "-f",
            FETCH_FORMAT,
            *window,
            "--merge-output-format",
            "mp4",
            "-o",
            str(out),
            clip.url,
        ]
    )
    if problem := short_window(clip, out):
        sys.exit(
            f"{clip.id}: {problem}. Either the download was cut off, so run it again, or the window runs past the end "
            "of the video"
        )


def short_window(clip: Clip, source: Path) -> str | None:
    """What a fetched window asked for and what arrived, if its video is short, or None. yt-dlp and ffmpeg exit 0 when
    the connection drops partway. The audio can still be whole, so only the video stream's length counts."""
    if clip.start is None or clip.end is None:
        return None
    info = probe(source)
    lengths = [
        s.get("duration", info["format"].get("duration", 0)) for s in info["streams"] if s["codec_type"] == "video"
    ]
    wanted, got = clip.end - clip.start, float(lengths[0]) if lengths else 0.0
    if lengths and wanted - got <= LENGTH_TOLERANCE:
        return None
    return f"asked for {wanted:.2f}s of video, {clip.start}s to {clip.end}s, and got {got:.2f}s"


def encode(src: Path, out: Path, vf: str) -> None:
    audio = ["-c:a", "aac", "-b:a", "128k"]
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, *ENCODE, *audio, "-f", "mp4", str(out)])


def venv_step(
    clip: Clip,
    script: Path,
    src: Path,
    spec: dict,
    out: Path,
    log: Path | None = None,
    flags: tuple[str, ...] = (),
    slot: int | None = None,
    python: Path | None = None,
) -> bool:
    """Run a pipeline script in a venv, the SAM venv by default, exiting on failure. A held SAM slot's fd passes to
    the script. False means track.py paused and needs another run to finish."""
    python = python or sam_python(clip)
    with tempfile.TemporaryDirectory() as tmp, Path(log or os.devnull).open("a") as log_file:
        spec_path = Path(tmp) / "spec.json"
        spec_path.write_text(json.dumps(spec))
        cmd = [str(python), str(script), *flags, str(src), str(spec_path), str(out)]
        stderr = log_file if log else None
        code = subprocess.run(cmd, stderr=stderr, pass_fds=() if slot is None else (slot,), check=False).returncode
    if code not in (0, PAUSED):
        sys.exit(f"{clip.id}: {script.name} failed" + (f", see {log}" if log else ""))
    return code == 0


def free_memory() -> int:
    """The percentage of memory free, from memory_pressure on macOS and /proc/meminfo on Linux."""
    if sys.platform == "darwin":
        last = run(["memory_pressure"]).splitlines()[-1]
        return int(last.rsplit(" ", 1)[1].rstrip("%"))
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(100 * int(info["MemAvailable"].split()[0]) / int(info["MemTotal"].split()[0]))


def track_progress(log: Path) -> str:
    """The last group a track log says it started and how far that group's latest SAM pass has run, or the last line
    of a log with no groups, such as a matte's."""
    lines = re.split(r"[\r\n]+", log.read_text(errors="replace"))
    marks = [i for i, line in enumerate(lines) if line.startswith("tracking group")]
    if not marks:
        return next((line for line in reversed(lines) if line.strip()), "loading")
    bars = [
        m
        for line in lines[marks[-1] :]
        if (m := re.search(r"propagate in video:.*?(\d+/\d+) \[[\d:]+<([\d:?]+)", line))
    ]
    return lines[marks[-1]] + (f", pass at {bars[-1][1]} frames, {bars[-1][2]} left" if bars else "")


def sam_holder() -> str:
    """Who holds the SAM slot, from the record it left in SAM_HOLDER, with its track log's progress."""
    if not SAM_HOLDER.exists():
        return "a job that left no record"
    holder = json.loads(SAM_HOLDER.read_text())
    try:
        os.kill(holder["pid"], 0)
        pid = f"pid {holder['pid']}"
    except ProcessLookupError:
        pid = f"pid {holder['pid']} gone, its tracker still holds the slot"
    minutes, seconds = divmod(int(time.time() - holder["started"]), 60)
    log = Path(holder["log"]) if holder["log"] else None
    progress = f"; {track_progress(log)}" if log and log.exists() else ""
    return f"{holder['clip']} {holder['command']} ({pid}) for {minutes}m{seconds:02d}s{progress}"


def try_flock(file: IO | int) -> bool:
    """Take the file's exclusive flock if no other open of it holds one, and say whether it did."""
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@dataclass(frozen=True, order=True)
class Ticket:
    path: Path

    def waiting(self) -> bool:
        """Whether its waiter is alive and still in line. The waiter holds a flock on its ticket, which ends with it.
        The pid would not tell: once reused, a killed waiter's pid would keep its ticket alive and block the line."""
        try:
            with self.path.open() as f:
                return not try_flock(f)
        except FileNotFoundError:
            return False


@contextmanager
def queue_lock(queue: Path):
    queue.mkdir(parents=True, exist_ok=True)
    with queue.with_name(f"{queue.name}.join").open("w") as joining:
        reported = time.monotonic()
        while not try_flock(joining):
            if time.monotonic() - reported >= WAIT_REPORT:
                print(f"  waiting to join the SAM queue: a job holds {joining.name} and may be suspended", flush=True)
                reported = time.monotonic()
            time.sleep(0.05)
        yield


@contextmanager
def take_ticket(queue: Path, *, quick: bool = False, resumed: bool = False):
    """Join the line. A resumed job already had its turn cut short, so it goes ahead of its group."""
    with queue_lock(queue):
        last = max((int(path.name.split("-")[0]) for path in queue.glob("[0-9]*")), default=0)
        lane = "quick" if quick else "batch"
        ticket = Ticket(queue / f"{0 if resumed else last + 1:020d}-{os.getpid()}-{lane}")
        tmp = queue / f".tmp-{ticket.path.name}"
        f = tmp.open("w")
        try:
            # Locked before it gets its name, so no one finds it unlocked and takes its waiter for dead.
            fcntl.flock(f, fcntl.LOCK_EX)
            tmp.rename(ticket.path)
        except BaseException:
            f.close()
            raise
    with f:
        try:
            yield ticket
        finally:
            ticket.path.unlink(missing_ok=True)


def quick_waiting() -> bool:
    """Whether a short check would get the SAM slot next if a build gave it up. A ticket without a group puts the line
    in arrival order, where it might not."""
    waiting = [path.name for path in SAM_QUEUE.glob("[0-9]*") if Ticket(path).waiting()]
    return any(name.endswith("-quick") for name in waiting) and all(
        name.endswith(("-quick", "-batch")) for name in waiting
    )


def tickets_ahead(ticket: Ticket) -> int:
    waiting = []
    for other in sorted(Ticket(path) for path in ticket.path.parent.glob("[0-9]*")):
        if other.waiting():
            waiting.append(other)
        else:
            other.path.unlink(missing_ok=True)
    quick = [t for t in waiting if t.path.name.endswith("-quick")]
    batch = [t for t in waiting if t.path.name.endswith("-batch")]
    legacy_waiter = len(quick) + len(batch) != len(waiting)
    if legacy_waiter or not quick or not batch:
        return waiting.index(ticket)
    last_quick = SAM_HOLDER.exists() and json.loads(SAM_HOLDER.read_text()).get("quick")
    lanes = (batch, quick) if last_quick else (quick, batch)
    order = [t for pair in zip_longest(*lanes) for t in pair if t is not None]
    return order.index(ticket)


@contextmanager
def sam_slot(clip: Clip, command: str, log: Path | None = None, *, quick: bool = False, resumed: bool = False):
    """Pass the yielded fd to the worker so it keeps the slot if we die."""
    SAM_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with SAM_LOCK.open("w") as lock:
        with take_ticket(SAM_QUEUE, quick=quick, resumed=resumed) as ticket:
            reported = float("-inf")
            while True:
                ahead = tickets_ahead(ticket)
                if not ahead and try_flock(lock):
                    ahead = tickets_ahead(ticket)
                    if not ahead:
                        break
                    fcntl.flock(lock, fcntl.LOCK_UN)
                if time.monotonic() - reported >= WAIT_REPORT:
                    held = "" if ahead else f", held by {sam_holder()}"
                    print(f"  waiting for SAM, {ahead} ahead{held}", flush=True)
                    reported = time.monotonic()
                time.sleep(1)
            record = {
                "clip": clip.id,
                "command": command,
                "quick": quick,
                "pid": os.getpid(),
                "started": time.time(),
                "log": log,
            }
            tmp = SAM_HOLDER.with_name(f".tmp-{SAM_HOLDER.name}")
            tmp.write_text(json.dumps(record, default=str))
            tmp.replace(SAM_HOLDER)
        while (free := free_memory()) < MIN_FREE:
            print(f"  waiting for memory: {free}% free, need {MIN_FREE}%", flush=True)
            time.sleep(30)
        yield lock.fileno()


def sam_python(clip: Clip) -> Path:
    """The SAM venv's python, exiting when the venv differs from sam-requirements.txt."""
    if reason := sam_missing(SAM_VENV):
        sys.exit(f"{clip.id}: {reason}. README.md#install-sam installs it")
    return SAM_PYTHON


def pin(line: str) -> tuple[str, str]:
    """A pip freeze line as its package's normalized name and the rest, such as ("torch", "==2.15.0")."""
    name = re.split(r"[=@ ]", line, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower(), line[len(name) :]


def sam_missing(venv: Path) -> str | None:
    """Why the SAM venv can't run, or None when it holds every package at the version sam-requirements.txt pins."""
    cfg = venv / "pyvenv.cfg"
    if not (venv / "bin" / "python").exists() or not cfg.exists():
        return f"no SAM venv at {venv}"
    # Read the site-packages of the python the venv was made with, not every lib/python* left in it.
    version = re.search(r"^version\s*=\s*(\d+\.\d+)", cfg.read_text(), re.MULTILINE)
    site = venv / "lib" / f"python{version[1] if version else ''}" / "site-packages"
    installed = {}
    for dist in importlib.metadata.distributions(path=[str(site)]):
        url = json.loads(dist.read_text("direct_url.json") or "{}")
        vcs = url.get("vcs_info")
        # An install from a URL or a local dir, editable ones included, never matches a == pin.
        source = f" @ {vcs['vcs']}+{url['url']}@{vcs['commit_id']}" if vcs else f" @ {url['url']}" if url else None
        installed[pin(dist.metadata["Name"])[0]] = source or f"=={dist.version}"
    for line in SAM_PINS.read_text().splitlines():
        name, wanted = pin(line)
        if (have := installed.get(name)) != wanted:
            found = f"has {name}{have}" if have else f"has no {name}"
            return f"{venv} {found}, but sam-requirements.txt pins {name}{wanted}"
    return None


def track_objects(spec: dict, folder: Path, clip_recipe_hash: str) -> list[dict]:
    """Each object's kind, its prompts in order, and the cache file named by everything that shapes its masks."""
    objects = []
    for i, obj in enumerate(spec["objects"]):
        # A box joins the prompt only when given, so objects prompted by points alone keep their cache keys.
        first = {
            "frame": obj.get("frame", spec["frame"]),
            "points": obj.get("points", []),
            "avoid": obj.get("avoid", []),
        }
        if "box" in obj:
            first["box"] = obj["box"]
        prompts = [first, *({"points": [], "avoid": [], **refine} for refine in obj.get("refine", []))]
        if not all(p["points"] or "box" in p for p in prompts):
            sys.exit(f"object {i}: every prompt needs points or a box")
        key = hashlib.sha256(
            json.dumps([TRACK_VERSION, clip_recipe_hash, prompts], sort_keys=True).encode()
        ).hexdigest()
        objects.append({"kind": obj["kind"], "prompts": prompts, "cache": str(folder / "objects" / f"{key[:16]}.npz")})
    return objects


def mask_recipe(objects: list[dict]) -> list[list[str]]:
    """The ordered cache files that made masks.npz."""
    return [[obj["kind"], Path(obj["cache"]).name] for obj in objects]


def track_masks(clip: Clip, art: Artifacts, video: Path, objects: list[dict], out: Path) -> None:
    """Run track.py under the SAM slot when an object needs tracking, and record what the run cost in build.json."""
    # Fail before queueing for the slot; venv_step checks again once the slot is held.
    sam_python(clip)
    missing = sum(not Path(obj["cache"]).exists() for obj in objects)
    log = art.folder / "track.log"
    # A fresh log per masks build, so the last run's progress never reads as this one's.
    if not missing:
        log.write_text(f"{time.strftime('%X')} all {len(objects)} objects cached, nothing to track\n")
        venv_step(clip, TRACK, video, {"objects": objects, "compare": comparison(clip, art, video, objects)}, out)
        return
    log.write_text(f"{time.strftime('%X')} queued, waiting for the SAM slot\n")
    print(f"  tracking {missing} of {len(objects)} objects, progress in {log}", flush=True)
    seconds, turns, finished = 0.0, 0, False
    with art.lent() as inputs:
        pinned, made = inputs.folder / video.name, inputs.folder / out.name
        spec = {
            "objects": objects,
            "compare": comparison(clip, inputs, pinned, objects),
            "paused": str(inputs.folder / "paused.pt"),
        }
        while not finished:
            with sam_slot(clip, "build", log, resumed=turns > 0) as slot:
                with log.open("a") as f:
                    f.write(
                        f"{time.strftime('%X')} slot acquired, loading SAM for {missing} of {len(objects)} objects\n"
                    )
                started = time.monotonic()
                finished = venv_step(clip, TRACK, pinned, spec, made, log, slot=slot)
                seconds += time.monotonic() - started
            turns += 1
            if not finished:
                print("  paused tracking for a short check, next in line to resume", flush=True)
        art.relock("source.mp4", "clip.mp4")
        made.replace(out)
    seconds = round(seconds, 1)
    with log.open("a") as f:
        f.write(f"{time.strftime('%X')} finished tracking in {seconds}s\n")
    frames = int(next(s for s in probe(video)["streams"] if s["codec_type"] == "video")["nb_frames"])
    art.ledger["track"] = {"seconds": seconds, "frames": frames, "objects": missing}


# Keys in definitions() for a module's statements other than its definitions, and for all of its statements.
INIT = "<init>"


EVERYTHING = "*"


def definitions(path: Path) -> dict[str, list[ast.AST]]:
    """Each top-level name a module binds, by every statement that binds it, with docstrings dropped. INIT holds its
    other top-level statements, which run whenever it loads, less its __main__ block, and EVERYTHING all of them."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node, clean=False):
            node.body = node.body[1:] or [ast.Pass()]
    found: dict[str, list[ast.AST]] = {INIT: [], EVERYTHING: list(tree.body)}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
            # A call runs on import whether or not its name is reached, so it counts like any other statement.
            if node.value and any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
                names.append(INIT)
        elif isinstance(node, ast.ImportFrom) and all(alias.name != "*" for alias in node.names):
            names = [alias.asname or alias.name for alias in node.names]
        elif ast.unparse(node).startswith("if __name__ == '__main__':"):
            names = []
        else:
            names = [INIT]
        for name in names:
            found.setdefault(name, []).append(node)
    return found


def references(node: ast.AST, module: str, folder: Path) -> tuple[list[tuple[str, str]], set[str]]:
    """The (module, name) pairs the node's code in module refers to, a plain or star import of a module in folder as
    all of it, and the attribute names it reads."""
    found, attributes = [], set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.append((module, sub.id))
        elif isinstance(sub, ast.Attribute):
            attributes.add(sub.attr)
        elif isinstance(sub, ast.Import):
            found += [(alias.name, EVERYTHING) for alias in sub.names if (folder / f"{alias.name}.py").exists()]
        elif isinstance(sub, ast.ImportFrom) and (folder / f"{sub.module}.py").exists():
            found += [(str(sub.module), EVERYTHING if a.name == "*" else a.name) for a in sub.names]
    return found, attributes


def model_code(script: Path, entry: str) -> str:
    """A hash of the code a model step runs: entry in script, and every definition it reaches in the modules beside
    it, as ast.unparse writes them without docstrings.

    The render rules in matte.py and detail.py sit beside their model steps but are never reached from them, so
    tuning one leaves the step's artifact current, and a change the step does reach needs no version bump. It errs
    toward a re-run: a reached module's other top-level statements count, a plain or star import of a module beside
    it counts all of that module, and a reached class counts its header and dunder methods, and any method whose
    name reached code reads as an attribute. Third-party code is out, so its pins belong in the recipe.
    """
    modules: dict[str, dict[str, list[ast.AST]]] = {}
    seen: set[tuple[str, str]] = set()
    reached: dict[tuple[str, str], str] = {}
    attributes: set[str] = set()
    methods: dict[tuple[str, str], ast.AST] = {}

    def local(module: str | None) -> bool:
        return bool(module) and (script.parent / f"{module}.py").exists()

    def unparse_and_queue(node: ast.AST, module: str, name: str) -> str:
        """The node's text as reached by name. Queues what it refers to on todo as a side effect."""
        if isinstance(node, ast.ImportFrom) and name not in (INIT, EVERYTHING):
            original = next(a.name for a in node.names if (a.asname or a.name) == name)
            todo.extend([(str(node.module), original)] if local(node.module) else [])
            return f"from {node.module} import {original}"
        if isinstance(node, ast.ClassDef) and name != EVERYTHING:
            calls = [m for m in node.body if isinstance(m, ast.FunctionDef)]
            methods.update({(module, f"{node.name}.{m.name}"): m for m in calls})
            todo.extend((module, f"{node.name}.{m.name}") for m in calls if m.name.startswith("__"))
            node = copy.copy(node)
            node.body = [b for b in node.body if b not in calls] or [ast.Pass()]
        refs, attrs = references(node, module, script.parent)
        todo.extend(refs)
        attributes.update(attrs)
        return ast.unparse(node)

    def methods_now_reached() -> list[tuple[str, str]]:
        """Unvisited methods whose name the reached code reads as an attribute. Only known once todo runs dry."""
        return [key for key in methods if key[1].split(".")[1] in attributes and key not in seen]

    todo = [(script.stem, entry)]
    while todo or (todo := methods_now_reached()):
        module, name = todo.pop()
        if (module, name) in seen:
            continue
        seen.add((module, name))
        if module not in modules:
            modules[module] = definitions(script.parent / f"{module}.py")
            todo.append((module, INIT))
        found = [methods[module, name]] if (module, name) in methods else modules[module].get(name, [])
        if found:
            reached[module, name] = "\n".join(unparse_and_queue(node, module, name) for node in found)
    return hashlib.sha256(json.dumps(sorted(reached.items())).encode()).hexdigest()


@cache
def file_sha256(path: Path, size: int, mtime_ns: int) -> str:  # noqa: ARG001 the stat is only the cache's key
    """The file's sha256, read once per process while its size and mtime stay the same."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matte_missing() -> str | None:
    """Why this machine can't matte, or None when MatAnyone 2 is installed at its pinned commit and weights."""
    if not MATTE_PYTHON.exists():
        return f"no MatAnyone 2 venv at {MATTE_PYTHON.parent.parent}"
    head = subprocess.run(
        ["git", "-C", str(MATANYONE), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if head.stdout.strip() != MATANYONE_COMMIT:
        return f"{MATANYONE} is not at commit {MATANYONE_COMMIT[:7]}"
    if not MATTE_WEIGHTS.exists():
        return f"no weights at {MATTE_WEIGHTS}"
    stat = MATTE_WEIGHTS.stat()
    if file_sha256(MATTE_WEIGHTS, stat.st_size, stat.st_mtime_ns) != MATTE_WEIGHTS_SHA256:
        return f"{MATTE_WEIGHTS} does not match sha256 {MATTE_WEIGHTS_SHA256[:8]}"
    return None


def matte_step(clip: Clip, art: Artifacts, source: Path, spec: dict, out: Path) -> None:
    """Run matte.py under the SAM slot, which it shares the GPU with, logging to matte.log."""
    log = art.folder / "matte.log"
    log.write_text(f"{time.strftime('%X')} queued, waiting for the SAM slot\n")
    print(f"  matting the mystery player, progress in {log}", flush=True)
    with art.lent() as inputs:
        made = inputs.folder / out.name
        spec = {**spec, "clip": str(inputs.folder / "clip.mp4"), "masks": str(inputs.folder / "masks.npz")}
        with sam_slot(clip, "matte", log) as slot:
            started = time.monotonic()
            venv_step(clip, MATTE, inputs.folder / source.name, spec, made, log, slot=slot, python=MATTE_PYTHON)
        art.relock("source.mp4", "clip.mp4", "masks.npz")
        made.replace(out)
    with log.open("a") as f:
        f.write(f"{time.strftime('%X')} finished matting in {time.monotonic() - started:.1f}s\n")


def detail_step(clip: Clip, art: Artifacts, source: Path, spec: dict, out: Path) -> None:
    """Run detail.py under the SAM slot, logging to detail.log."""
    log = art.folder / "detail.log"
    log.write_text(f"{time.strftime('%X')} queued, waiting for the SAM slot\n")
    print(f"  tracking the mystery player in detail, progress in {log}", flush=True)
    with art.lent() as inputs:
        made = inputs.folder / out.name
        spec = {**spec, "clip": str(inputs.folder / "clip.mp4"), "masks": str(inputs.folder / "masks.npz")}
        with sam_slot(clip, "detail", log) as slot:
            started = time.monotonic()
            venv_step(clip, DETAIL, inputs.folder / source.name, spec, made, log, slot=slot)
        art.relock("source.mp4", "clip.mp4", "masks.npz")
        made.replace(out)
    with log.open("a") as f:
        f.write(f"{time.strftime('%X')} finished the detail pass in {time.monotonic() - started:.1f}s\n")


def auto_shape(clip: Clip, art: Artifacts, spec: dict) -> dict:
    """The clip's shape.json, {"shape", "share"}: the pass "auto" picks and the size it went by."""

    def made() -> Path:
        return art.make(
            "shape.json",
            [model_code(DETAIL, "choose_main"), art.ledger["masks.npz"], spec],
            lambda out: venv_step(clip, DETAIL, art.folder / "masks.npz", spec, out, flags=("--choose",)),
        )

    try:
        return json.loads(made().read_text())
    except ValueError:
        # It takes seconds to make, so an unreadable one is made again instead of failing every build until deleted.
        (art.folder / "shape.json").unlink()
        return json.loads(made().read_text())


def shape_of(clip: Clip, art: Artifacts, render: dict) -> str:
    """How the mystery player is drawn: the track spec's "shape", "auto" resolved by his size, or "sam" without one
    mystery player."""
    shape = render.get("shape", "auto")
    if shape not in SHAPES:
        sys.exit(f'{clip.id}: "shape" must be one of {", ".join(SHAPES)}, not {shape!r}')
    if len(render["mystery"]) != 1:
        return "sam"
    if shape != "auto":
        return shape
    chosen = auto_shape(clip, art, {"mystery": render["mystery"][0], "frames": render.get("frames")})
    print(f"  shape: {chosen['shape']}, by his median height, {chosen['share']:.0%} of the clip's")
    return chosen["shape"]


def prepare_shape(clip: Clip, art: Artifacts, source: Path, render: dict, objects: list[dict]) -> dict:
    """The render spec without "shape", and with "matte" or "detail" set to the artifact that draws the mystery
    player, made first if its recipe changed. Without either, his mask in masks.npz draws him."""
    shape = shape_of(clip, art, render)
    render = {k: v for k, v in render.items() if k != "shape"}
    if shape == "matte":
        return with_matte(clip, art, source, render, objects)
    if shape == "detail":
        return with_detail(clip, art, source, render, objects)
    return render


def with_detail(clip: Clip, art: Artifacts, source: Path, render: dict, objects: list[dict]) -> dict:
    """The render spec with "detail" set to the clip's detail.npz, made first if its recipe changed."""
    assert clip.track is not None, "only a tracked clip has a render spec"
    mystery = render["mystery"][0]
    spec = {
        "mystery": mystery,
        "frames": render.get("frames"),
        "refines": clip.track["objects"][mystery].get("detail", []),
    }
    # Avoid points and seeds come from the other players' masks, so they are inputs too.
    players = [Path(obj["cache"]).name for obj in objects if obj["kind"] == "player"]
    recipe = [
        model_code(DETAIL, "make"),
        TRACK_VERSION,
        art.ledger["source.mp4"],
        Path(objects[mystery]["cache"]).name,
        players,
        spec["frames"],
        spec["refines"],
    ]
    detail = art.make("detail.npz", recipe, lambda out: detail_step(clip, art, source, spec, out))
    return {**render, "detail": str(detail)}


def with_matte(clip: Clip, art: Artifacts, source: Path, render: dict, objects: list[dict]) -> dict:
    """The render spec with "matte" set to the clip's matte.npz, made first if its recipe changed, or without it when
    this machine can't matte."""
    if reason := matte_missing():
        print(f"  matte: off, {reason}; rendering SAM's silhouette. docs/SPEC.md#matting installs it")
        return render
    spec = {
        "mystery": render["mystery"][0],
        "frames": render.get("frames"),
        "weights": str(MATTE_WEIGHTS),
    }
    # Seeds avoid the other players, so their masks are inputs too. The ball's and hoop's are not.
    players = [Path(obj["cache"]).name for obj in objects if obj["kind"] == "player"]
    recipe = [
        model_code(MATTE, "main"),
        art.ledger["source.mp4"],
        Path(objects[spec["mystery"]]["cache"]).name,
        players,
        spec["frames"],
        MATANYONE_COMMIT,
        MATTE_WEIGHTS_SHA256,
    ]
    matte = art.make("matte.npz", recipe, lambda out: matte_step(clip, art, source, spec, out))
    return {**render, "matte": str(matte)}


def shape_inputs(art: Artifacts, shape_path: str | None) -> list:
    """What qc.json and silhouette.mp4 take from the matte.npz or detail.npz that draws the mystery player, if one
    does: its recipe, and the rules in matte.py and detail.py that qc.py and silhouette.py apply to it. The artifact
    holds only model output, so a change to those rules re-renders without re-running the model."""
    return [art.ledger[Path(shape_path).name], MATTE.read_text(), DETAIL.read_text()] if shape_path else []


def window_seconds(clip: Clip, source: Path) -> float:
    """Length of the fetched window, which every variant except a trimmed silhouette matches."""
    if clip.start is not None and clip.end is not None:
        return clip.end - clip.start
    return float(probe(source)["format"]["duration"])


def render_spec(clip: Clip, spec: dict, seconds: float) -> dict:
    """What silhouette.py renders: the track spec without its prompts, the mystery players, and any trim as frames."""
    render = {k: v for k, v in spec.items() if k not in TRACK_KEYS}
    render["mystery"] = [i for i, obj in enumerate(spec["objects"]) if obj.get("mystery")]
    repairs = render.get("motion_repairs", [])
    if not isinstance(repairs, list) or any(type(f) is not int or f < 1 for f in repairs):
        sys.exit(f"{clip.id}: motion_repairs needs a list of positive frame numbers")
    if repairs:
        if len(render["mystery"]) != 1 or spec["objects"][render["mystery"][0]]["kind"] != "player":
            sys.exit(f"{clip.id}: motion_repairs needs one mystery player")
        if any(b - a < 2 for a, b in pairwise(sorted(repairs))):
            sys.exit(f"{clip.id}: motion_repairs needs isolated frames, with no duplicates or adjacent frames")
    # Trim cuts only the render, so tightening it never re-fetches, re-tracks or shifts prompt frames.
    if "trim" in render:
        t0, t1 = render.pop("trim")
        if not 0 <= t0 < t1 <= seconds:
            sys.exit(f"{clip.id}: trim must be [t0, t1] within the {seconds:.2f}s fetch window")
        render["frames"] = [round(t0 * FPS), round(t1 * FPS)]
    return render


def silhouette(clip: Clip, masks: Path, render: dict, out: Path) -> None:
    venv_step(clip, SILHOUETTE, masks, render, out, flags=("--encode",))


def check_masks(clip: Clip, art: Artifacts, render: dict, objects: list[dict], shaped: list) -> None:
    """Report raw mask defects even on a frame the reviewer chose to repair."""
    mystery = render["mystery"]
    prompts = [p["frame"] for i in mystery for p in objects[i]["prompts"]]
    spec = {"mystery": mystery, "prompts": prompts, "frames": render.get("frames")}
    shape = render.get("matte") or render.get("detail")
    qc = art.make(
        "qc.json",
        [QC.read_text(), SILHOUETTE.read_text(), spec, art.ledger["masks.npz"], *shaped],
        lambda out: run(
            [str(sam_python(clip)), str(QC), str(art.folder / "masks.npz"), json.dumps(spec), str(out)]
            + ([shape] if shape else [])
        ),
    )
    for flag in json.loads(qc.read_text())["flags"]:
        first, last = flag["frames"]
        indices = " and ".join(map(str, flag["objects"])) or "none"
        print(f"  qc: {flag['check']}, object {indices}, frames {first}-{last}, worst {flag['worst']}")


def contact_sheet(variants: dict[Path, float], out: Path) -> None:
    """Six evenly spaced frames from each variant, one row per variant, given each variant's length in seconds."""
    inputs, chains = [], []
    for i, (path, seconds) in enumerate(variants.items()):
        inputs += ["-i", str(path)]
        chains.append(f"[{i}:v]fps={6 / seconds:.4f},scale=240:-2,tile=6x1[r{i}]")
    stack = "".join(f"[r{i}]" for i in range(len(variants)))
    # vstack needs two inputs, and a clip without a track has only clip.mp4.
    combine = f"vstack=inputs={len(variants)}" if len(variants) > 1 else "null"
    graph = ";".join(chains) + f";{stack}{combine}"
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-frames:v", "1", "-f", "image2", str(out)])


# Bagwork's render contract, copied from MAX_CLIP_BYTES, RENDER_TAGS and renderProblem in tools/bagwork/library.ts in
# the private bagwork repo, which wins when the two disagree.
MAX_RENDER_BYTES = 2_000_000


RENDER_TAGS = {
    "major_brand": re.compile(r"[a-z0-9]{4}"),
    "minor_version": re.compile(r"\d+", re.ASCII),
    "compatible_brands": re.compile(r"[a-z0-9]+"),
    "encoder": re.compile(r"Lav[fc][\d.]*( libx264)?", re.ASCII),
    "handler_name": re.compile(r"VideoHandler"),
    "language": re.compile(r"[a-z]{3}"),
    "vendor_id": re.compile(r"\[0\]\[0\]\[0\]\[0\]"),
}


def render_problem(info: dict, size: int) -> str | None:
    """Why Bagwork would refuse a render, given its ffprobe JSON with chapters and its size in bytes, or None.

    It checks in Bagwork's order and words each refusal the way Bagwork does, so the two can be compared directly.
    """
    if size >= MAX_RENDER_BYTES:
        return f"{size} bytes, over the {MAX_RENDER_BYTES} limit"
    kinds = [s["codec_type"] for s in info["streams"]]
    if "audio" in kinds:
        return "it has an audio stream"
    if kinds != ["video"]:
        return f"it has {len(kinds)} streams, not one video stream"
    if info["chapters"]:
        return f"it has {len(info['chapters'])} chapters"
    for part in [info["format"], *info["streams"]]:
        for tag, value in part.get("tags", {}).items():
            allowed = RENDER_TAGS.get(tag)
            if allowed is None or not allowed.fullmatch(value):
                return f"it carries a {tag} tag"
    return None


def verify(outputs: dict[str, Path], lengths: dict[str, float]) -> list[str]:
    problems = []
    for name, path in outputs.items():
        info = probe(path)
        video = [s for s in info["streams"] if s["codec_type"] == "video"]
        audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
        duration = float(info["format"]["duration"])
        tags = info["format"].get("tags", {})
        if len(video) != 1 or video[0]["height"] != HEIGHT:
            problems.append(f"{name}: expected one {HEIGHT}p video stream")
        if abs(duration - lengths[name]) > LENGTH_TOLERANCE:
            problems.append(f"{name}: duration {duration:.2f}s, expected {lengths[name]:.2f}s")
        if name != "clip.mp4" and audio:
            problems.append(f"{name}: clue variants must have no audio")
        if any(k.lower() in ("title", "comment", "description", "artist") for k in tags):
            problems.append(f"{name}: identifying metadata tags {sorted(tags)}")
        if name == "silhouette.mp4" and (problem := render_problem(info, path.stat().st_size)):
            problems.append(f"{name}: {problem}")
    return problems


def normalized(clip: Clip) -> tuple[Artifacts, Path, Path]:
    """The clip's artifacts, its fetched source, and the 720p 30 fps clip.mp4 that tracking and the variants read, with
    the clip's folder locked."""
    folder = MEDIA / "clips" / clip.id
    folder.mkdir(parents=True, exist_ok=True)
    art = Artifacts(folder)
    art.lock()
    window = [clip.url, clip.start, clip.end]
    if art.current("source.mp4", window) and (problem := short_window(clip, folder / "source.mp4")):
        # Every other recipe holds source.mp4's recipe, not its content, so a new fetch alone would leave them current.
        print(f"  fetching again, the cached source.mp4 is short: {problem}")
        art.clear()
    source = art.make("source.mp4", window, lambda out: fetch(clip, out))
    video = art.make(
        "clip.mp4",
        ["clip", SCALE, ENCODE, art.ledger["source.mp4"]],
        lambda out: encode(source, out, SCALE),
    )
    return art, source, video


def build_clip(clip: Clip) -> tuple[Artifacts, bool]:
    """Make the clip's outputs, returning its artifacts with the folder still locked, and whether they verify."""
    print(clip.id)
    art, source, video = normalized(clip)
    folder = art.folder
    expected = window_seconds(clip, source)
    outputs = {"clip.mp4": video}
    trimmed = {}
    if clip.track:
        spec = clip.track
        render = render_spec(clip, spec, expected)
        if "frames" in render:
            trimmed["silhouette.mp4"] = (render["frames"][1] - render["frames"][0]) / FPS
        objects = track_objects(spec, folder, art.ledger["clip.mp4"])
        (folder / "objects").mkdir(exist_ok=True)
        masks = art.make(
            "masks.npz",
            mask_recipe(objects),
            lambda out: track_masks(clip, art, outputs["clip.mp4"], objects, out),
        )
        remember_player(art, objects, render["mystery"])
        render = prepare_shape(clip, art, source, render, objects)
        shape_path = next((render[k] for k in ("matte", "detail") if k in render), None)
        shaped = shape_inputs(art, shape_path)
        check_masks(clip, art, render, objects, shaped)
        motion = []
        if render.get("motion_repairs"):
            motion = [(ROOT / "motion.py").read_text(), CROPS.read_text(), art.ledger["clip.mp4"]]
            print(f"  motion repair: frames {render['motion_repairs']}")
        outputs["silhouette.mp4"] = art.make(
            "silhouette.mp4",
            [render, SILHOUETTE.read_text(), ENCODE, art.ledger["masks.npz"], *shaped, *motion],
            lambda out: silhouette(clip, masks, render, out),
        )
    lengths = {name: trimmed.get(name, expected) for name in outputs}
    art.make(
        "contact.png",
        [art.ledger[n] for n in outputs],
        lambda out: contact_sheet({outputs[n]: lengths[n] for n in outputs}, out),
    )
    problems = verify(outputs, lengths)
    for p in problems:
        print(f"  FAIL {p}")
    if not problems:
        print(f"  ok: {', '.join(outputs)} verified, sheet at {folder / 'contact.png'}")
    return art, not problems


def build(clips: list[Clip]) -> bool:
    ok = True
    for clip in clips:
        art, verified = build_clip(clip)
        ok = ok and verified
        art.unlock()
    return ok


def approve(clips: list[Clip], approved: Path) -> bool:
    """Copy each clip's silhouette.mp4 to approved/<id>.mp4 if Bagwork's render contract accepts it.

    A render that fails is reported and not copied. An approved/<id>.mp4 from an earlier run stays as it was.
    """
    approved.mkdir(exist_ok=True)
    ok = True
    for clip in clips:
        render = MEDIA / "clips" / clip.id / "silhouette.mp4"
        if not render.is_file():
            print(f"{clip.id}: FAIL no {render}; build it first")
            ok = False
            continue
        dest = approved / f"{clip.id}.mp4"
        # The check reads the copy, so a build that rewrites silhouette.mp4 mid-approve can't slip past it.
        tmp = approved / f".tmp-{os.getpid()}-{clip.id}.mp4"
        shutil.copyfile(render, tmp)
        try:
            problem = render_problem(probe(tmp), tmp.stat().st_size)
        except subprocess.CalledProcessError as e:
            problem = f"ffprobe cannot read it: {e.stderr.strip()}"
        if problem:
            tmp.unlink()
            print(f"{clip.id}: FAIL {problem}")
            ok = False
            continue
        tmp.replace(dest)
        print(f"{clip.id}: ok, {dest.stat().st_size} bytes, copied to {dest}")
    return ok


# What clean deletes: the sheets, previews and clue variants no later step reads. A rebuild or the command that made
# one makes it again from what stays, with no download and no tracking.
SCRATCH = (
    "contact.png",
    "crops.png",
    "detail.png",
    "preview",
    "proposals",
    "review",
    "review.html",
    "window.png",
    "thermal.mp4",  # Older builds made one.
)


def clean(clips: list[Clip]) -> bool:
    """Delete each clip's SCRATCH. Its footage, masks, model passes and silhouette.mp4 stay."""
    for clip in clips:
        folder = MEDIA / "clips" / clip.id
        held = lock_folder(folder) if folder.exists() else None
        freed = 0
        for path in (folder / name for name in SCRATCH):
            if path.is_dir():
                freed += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                shutil.rmtree(path)
            elif path.exists():
                freed += path.stat().st_size
                path.unlink()
        if held is not None:
            os.close(held)
        print(f"{clip.id}: freed {freed / 1e6:.1f} MB")
    return True


def remember_player(art: Artifacts, objects: list[dict], mystery: list[int]) -> None:
    """Keep the previous player cache identifiable when several prompts change together."""
    player = None
    if len(mystery) == 1:
        i = mystery[0]
        player = {
            "index": i,
            "cache": Path(objects[i]["cache"]).name,
            "clip": art.ledger["clip.mp4"],
            "masks": art.ledger["masks.npz"],
        }
    if art.ledger.get("player") != player:
        art.ledger["player"] = player
        art.record()


def prior_cache(art: Artifacts, objects: list[dict], player: int) -> Path | None:
    """Find the old player's own cache. Older builds recorded only the hash of the whole ordered mask recipe."""
    folder = art.folder / "objects"
    previous = art.ledger.get("player")
    if "player" not in art.ledger:
        # With only one object edited, the other keys still match. A reorder or a second edit fails closed.
        recipe = mask_recipe(objects)
        for candidate in folder.glob("*.npz"):
            recipe[player][1] = candidate.name
            if recipe_key(recipe) == art.ledger.get("masks.npz"):
                return candidate
        return None
    if not previous or previous["index"] != player or previous["clip"] != art.ledger["clip.mp4"]:
        return None
    if previous["masks"] != art.ledger["masks.npz"]:
        return None
    cache = folder / previous["cache"]
    if any(i != player and Path(obj["cache"]) == cache for i, obj in enumerate(objects)):
        return None
    return cache if cache.is_file() else None


def comparison(clip: Clip, art: Artifacts, video: Path, objects: list[dict]) -> dict | None:
    """Compare the mystery player at the same object index in the last build, never across a footage change."""
    assert clip.track is not None
    marked = [i for i, obj in enumerate(clip.track["objects"]) if obj.get("mystery")]
    if len(marked) != 1 or objects[marked[0]]["kind"] != "player":
        return None
    masks = art.folder / "masks.npz"
    if not masks.exists() or masks.stat().st_mtime_ns < video.stat().st_mtime_ns:
        print("  no previous masks on this footage for comparison")
        return None
    return {"player": marked[0], "masks": str(masks)}


def preview(clip: Clip) -> None:
    """Write each prompted frame with its masks to the clip's preview/ folder, without tracking."""
    if not clip.track:
        sys.exit(f"{clip.id} has no track prompts to preview")
    art, _, video = normalized(clip)
    with art.lent() as inputs:
        preview_masks(clip, inputs, inputs.folder / video.name, art.folder / "preview")


def preview_masks(clip: Clip, art: Artifacts, video: Path, out: Path) -> None:
    assert clip.track is not None
    objects = track_objects(clip.track, art.folder, art.ledger["clip.mp4"])
    spec = {"objects": objects, "compare": comparison(clip, art, video, objects)}
    prompts = sum(len(obj["prompts"]) for obj in objects)
    with sam_slot(clip, "preview", quick=prompts <= QUICK_LIMIT) as slot:
        # The slot also keeps two previews of one clip out of each other's folder.
        shutil.rmtree(out, ignore_errors=True)
        venv_step(clip, TRACK, video, spec, out, flags=("--preview",), slot=slot)


def propose(clip: Clip, frames: list[int]) -> None:
    """Write a numbered sheet of the players and ball a detector finds on each frame, to the proposals/ folder."""
    art, _, video = normalized(clip)
    venv_step(clip, PROPOSE, video, {"frames": frames}, art.folder / "proposals")


def window(clip: Clip, frames: list[int], chosen: list[int]) -> None:
    """Track the chosen objects over the span of the frames and write window.png in the clip's folder, a sheet of the
    frames, so a refine is checked in seconds instead of a full track. It writes no masks, so masks.npz and the object
    caches stay as they were."""
    if not clip.track:
        sys.exit(f"{clip.id} has no track prompts to window")
    art, _, video = normalized(clip)
    objects = track_objects(clip.track, art.folder, art.ledger["clip.mp4"])
    if not frames or not chosen:
        sys.exit("window needs at least one frame and one object")
    if unknown := [i for i in chosen if not 0 <= i < len(objects)]:
        sys.exit(f"{clip.id} has objects 0 to {len(objects) - 1}, not {', '.join(map(str, unknown))}")
    selected = sorted(set(chosen))
    work = (max(frames) - min(frames) + 1) * len(selected)
    with art.lent() as inputs:
        pinned = inputs.folder / video.name
        spec = {
            "objects": objects,
            "window": {"objects": selected, "frames": frames},
            "compare": comparison(clip, inputs, pinned, objects),
        }
        with sam_slot(clip, "window", quick=work <= QUICK_LIMIT) as slot:
            venv_step(clip, TRACK, pinned, spec, art.folder / "window.png", flags=("--window",), slot=slot)


def crops(clip: Clip, frames: list[int], box: list[int] | None, detail: bool) -> None:
    """Write crops.png in the clip's folder: the box at each frame, gridded in clip.mp4 pixels, for ball_keys.

    The drawn ball from the last build's masks, after the manifest's ball_keys, is ringed where it would render.
    Masks older than clip.mp4 were tracked on other footage, so they are left out. With detail, it writes
    detail.png instead: each frame's crop from the detail pass, for detail refines (docs/SPEC.md#detail).
    """
    art, source, video = normalized(clip)
    masks = art.folder / "masks.npz"
    current = masks.exists() and masks.stat().st_mtime >= video.stat().st_mtime
    if masks.exists() and not current:
        print(f"  masks.npz predates clip.mp4, so no drawn ball; build {clip.id} to place it")
    spec = clip.track or {}
    ball = {k: spec[k] for k in BALL_FIELDS if k in spec}
    sheet = {"frames": frames, "box": box, **ball, "masks": str(masks) if current else None, "detail": None}
    if detail:
        found = art.folder / "detail.npz"
        # The detail pass reads the players' masks only, so a re-tracked ball or hoop leaves it current.
        players = [
            Path(obj["cache"])
            for obj in track_objects(spec, art.folder, art.ledger["clip.mp4"])
            if obj["kind"] == "player"
        ]
        made = found.stat().st_mtime if found.exists() else 0
        if not (current and made and all(p.exists() and made >= p.stat().st_mtime for p in players)):
            sys.exit(f'{clip.id} has no detail pass over its current masks; build it with "shape": "detail"')
        mystery = next(i for i, obj in enumerate(spec["objects"]) if obj.get("mystery"))
        refines = spec["objects"][mystery].get("detail", [])
        sheet["detail"] = {"path": str(found), "source": str(source), "mystery": mystery, "refines": refines}
    elif box is None:
        sys.exit("crops needs --box, or --detail for the detail pass's own crops")
    venv_step(clip, CROPS, video, sheet, art.folder / ("detail.png" if detail else "crops.png"))


def review(clip: Clip, target: editor.Target | None = None) -> None:
    """Build the clip, then write review.html in its folder. The page shows source video, so it stays local."""
    if not clip.track:
        sys.exit(f"{clip.id} has no track to review")
    art, verified = build_clip(clip)
    if not verified:
        sys.exit(1)
    source, video = art.folder / "source.mp4", art.folder / "clip.mp4"
    spec = clip.track
    render = render_spec(clip, spec, window_seconds(clip, source))
    objects = track_objects(spec, art.folder, art.ledger["clip.mp4"])
    render = prepare_shape(clip, art, source, render, objects)
    flags = json.loads((art.folder / "qc.json").read_text())["flags"]
    venv_step(clip, REVIEW, video, {"render": render, "flags": flags}, art.folder)
    if target is None:
        return
    stream = probe(art.folder / "review" / "overlay.mp4")["streams"][0]
    first = render.get("frames", [0])[0]
    frames = range(first, first + int(stream["nb_frames"]))
    size = stream["width"], stream["height"]

    with tempfile.TemporaryDirectory(dir=art.folder) as tmp:
        baseline = {k: v for k, v in render.items() if k not in BALL_FIELDS}
        for name in ("matte", "detail"):
            if name in baseline:
                original = Path(baseline[name])
                pinned = Path(tmp) / original.name
                pinned.hardlink_to(original)
                baseline[name] = str(pinned)
        # A later build can replace the same clip's files while the editor is open.
        inputs = art.pin(Path(tmp))

        def render_preview(track: dict, frame: int) -> bytes:
            with tempfile.TemporaryDirectory() as out:
                preview_masks(replace(clip, track=track), inputs, inputs.folder / "clip.mp4", Path(out))
                return (Path(out) / f"{frame:05d}.png").read_bytes()

        def render_ball(track: dict) -> bytes:
            if free_memory() < MIN_FREE:
                raise ValueError("Not enough free memory to render. Try again when other jobs finish.")
            options = {k: track[k] for k in BALL_FIELDS if k in track}
            with tempfile.TemporaryDirectory() as out:
                video_path = Path(out) / "preview.mp4"
                silhouette(clip, inputs.folder / "masks.npz", {**baseline, **options}, video_path)
                return video_path.read_bytes()

        session = editor.Editor(target, frames, size, render_preview, render_ball)
        server, url = editor.server(session, editor.review_page(art.folder, target.player))
        art.unlock()
        with server:
            print(f"  Open {url} to correct the mask. Press Ctrl+C to stop.")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("  Editor stopped.")


def scout(url: str) -> Path:
    """Download a small copy of the post and write a sheet of one frame per second, returning the scout folder."""
    video_id = run(["yt-dlp", "--no-warnings", "--print", "id", url]).strip()
    folder = MEDIA / "scout" / video_id
    frames = folder / "frames"
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)
    video = folder / "video.mp4"
    if not video.exists():
        tmp = folder / ".tmp-video.mp4"
        run(
            [
                "yt-dlp",
                "--quiet",
                "--no-warnings",
                "--no-playlist",
                "-f",
                "bv*[height<=480]+ba/b[height<=480]/b",
                "--merge-output-format",
                "mp4",
                "-o",
                str(tmp),
                url,
            ]
        )
        tmp.replace(video)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            "fps=1,scale=320:-2",
            "-start_number",
            "0",
            str(frames / "%04d.jpg"),
        ]
    )
    cells = "".join(
        f'<figure><img src="{f}"><figcaption>{int(f.stem)}s</figcaption></figure>' for f in sorted(frames.glob("*.jpg"))
    )
    sheet = folder / "sheet.html"
    sheet.write_text(
        f"<!doctype html><meta charset=utf-8><title>{html.escape(video_id)}</title>"
        "<style>body{font:13px system-ui;display:grid;"
        "grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:6px}"
        "figure{margin:0}img{width:100%;display:block}</style>" + cells
    )
    print(f"{len(list(frames.glob('*.jpg')))} frames, one per second: {sheet}")
    return folder


def scene_cuts(video: Path) -> list[float]:
    """Seconds into the video where ffmpeg's scene score says the shot changes."""
    log = subprocess.run(
        ["ffmpeg", "-i", str(video), "-vf", f"select='gt(scene,{SCENE_SCORE_CUT})',showinfo", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", log)]


def add(manifest: Path, url: str, player: str, clip_id: str | None) -> None:
    """Scout a post, print what decides whether it can make a clip, and append a stub for it to the manifest.

    The stub holds only id, player, title and url. Prompts, the window and the trim come after scouting.
    """
    original = manifest.read_bytes() if manifest.exists() else None
    entries = json.loads(original) if original is not None else []
    info = json.loads(run(["yt-dlp", "--no-warnings", "--no-playlist", "-f", FETCH_FORMAT, "-j", url]))
    clip_id = clip_id or f"{player.rsplit(maxsplit=1)[-1].lower()}-{info['id']}"
    if not CLIP_ID.fullmatch(clip_id):
        sys.exit(f"id {clip_id!r} may hold only letters, digits, dots, hyphens and underscores; pass --id")
    if any(entry["id"] == clip_id for entry in entries):
        sys.exit(f"{manifest} already has {clip_id}; pass a different --id")
    video = scout(url) / "video.mp4"
    # A direct link to a video file reports no size, and its scout copy is that file.
    scouted = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    width, height = info.get("width") or scouted["width"], info.get("height") or scouted["height"]
    shape = "landscape" if width > height else "portrait" if height > width else "square"
    cuts = ", ".join(f"{t:.1f}s" for t in scene_cuts(video)) or "none"
    print(f"{float(probe(video)['format']['duration']):.1f}s, {width}x{height} {shape}, scene cuts: {cuts}")
    entries.append({"id": clip_id, "player": player, "title": info["title"], "url": url})
    try:
        editor.replace_manifest_if_unchanged(manifest, original, entries)
    except editor.Conflict as error:
        sys.exit(str(error))
    print(f"added {clip_id} to {manifest}")


def frame_list(text: str) -> list[int]:
    """Frames from a comma list of numbers and first-last[:step] ranges, such as "140-160:4,171"."""
    frames = []
    for part in text.split(","):
        span, _, step = part.partition(":")
        first, _, last = span.partition("-")
        frames += range(int(first), int(last or first) + 1, int(step or 1))
    return frames


def command_line() -> argparse.ArgumentParser:
    """The argument parser, kept out of main so main reads as the dispatch it is."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scout").add_argument("url")
    add_cmd = sub.add_parser("add")
    add_cmd.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="the manifest to append to; keep manifests for real puzzles outside the repo",
    )
    add_cmd.add_argument("url")
    add_cmd.add_argument("--player", required=True)
    add_cmd.add_argument("--id")
    build_cmd = sub.add_parser("build")
    build_cmd.add_argument("--manifest", type=Path, default=SAMPLE_MANIFEST)
    build_cmd.add_argument("ids", nargs="*")
    clean_cmd = sub.add_parser("clean")
    clean_cmd.add_argument("--manifest", type=Path, default=SAMPLE_MANIFEST)
    clean_cmd.add_argument("ids", nargs="+")
    approve_cmd = sub.add_parser("approve")
    approve_cmd.add_argument("--manifest", type=Path, default=SAMPLE_MANIFEST)
    approve_cmd.add_argument("ids", nargs="+")
    for name in ("preview", "propose", "review"):
        one = sub.add_parser(name)
        one.add_argument("--manifest", type=Path, default=SAMPLE_MANIFEST)
        one.add_argument("id")
        if name == "review":
            one.set_defaults(manifest=None)
            one.add_argument("--edit", action="store_true", help="serve a local mask editor, needs --manifest")
        if name == "propose":
            one.add_argument("--frames", "--frame", type=frame_list, required=True, help="frames to number")
    crops_cmd = sub.add_parser("crops")
    crops_cmd.add_argument("--manifest", type=Path, default=SAMPLE_MANIFEST)
    crops_cmd.add_argument("id")
    crops_cmd.add_argument("--frames", type=frame_list, required=True)
    crops_cmd.add_argument("--box", type=lambda text: [int(v) for v in text.split(",")])
    crops_cmd.add_argument("--detail", action="store_true", help="each frame's detail crop with his owned mask")
    window_cmd = sub.add_parser("window")
    window_cmd.add_argument("--manifest", type=Path, default=SAMPLE_MANIFEST)
    window_cmd.add_argument("id")
    window_cmd.add_argument("--frames", type=frame_list, required=True, help="the frames to show; tracks their span")
    window_cmd.add_argument("--objects", type=frame_list, required=True, help="object indices, as preview labels them")
    return parser


def main() -> None:
    args = command_line().parse_args()
    # The venv steps print straight to the terminal, so ours must flush per line to stay in order around them.
    sys.stdout.reconfigure(line_buffering=True)  # ty: ignore[missing-union-attribute] a TextIOWrapper at run time
    if missing := [tool for tool in TOOLS if not shutil.which(tool)]:
        sys.exit(f"{', '.join(missing)} not on PATH; brew install ffmpeg yt-dlp installs them")

    if args.command == "scout":
        scout(args.url)
        return
    if args.command == "add":
        add(args.manifest, args.url, args.player, args.id)
        return
    content = os.environ.get("BAGWORK_CONTENT", "")
    if args.command == "approve" and not (content and Path(content).is_dir()):
        sys.exit("approve copies into $BAGWORK_CONTENT/approved; set BAGWORK_CONTENT to an existing folder")
    editing = args.command == "review" and args.edit
    if editing and (args.manifest is None or not args.manifest.is_file()):
        sys.exit("review --edit needs an existing --manifest FILE")
    original = args.manifest.read_bytes() if editing else None
    clips = load_manifest(args.manifest or SAMPLE_MANIFEST, original)
    one_clip = {
        "preview": preview,
        "propose": lambda clip: propose(clip, args.frames),
        "review": review,
        "crops": lambda clip: crops(clip, args.frames, args.box, args.detail),
        "window": lambda clip: window(clip, args.frames, args.objects),
    }
    if args.command in one_clip:
        clip = next((c for c in clips if c.id == args.id), None)
        if clip is None:
            sys.exit(f"unknown clip id: {args.id}")
        if original is None:
            one_clip[args.command](clip)
            return
        try:
            target = editor.Target.select(args.manifest, original, clips.index(clip))
        except ValueError as error:
            sys.exit(str(error))
        review(clip, target)
        return
    if args.ids:
        unknown = set(args.ids) - {c.id for c in clips}
        if unknown:
            sys.exit(f"unknown clip ids: {', '.join(sorted(unknown))}")
        clips = [c for c in clips if c.id in args.ids]
    many_clips = {
        "approve": lambda clips: approve(clips, Path(content) / "approved"),
        "build": build,
        "clean": clean,
    }
    sys.exit(0 if many_clips[args.command](clips) else 1)


if __name__ == "__main__":
    main()
