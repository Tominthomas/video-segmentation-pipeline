import base64
import fcntl
import json
import os
import re
import secrets
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import groupby
from pathlib import Path


class Conflict(Exception):
    pass


def replace_manifest_if_unchanged(path: Path, original: bytes | None, entries: list[dict]) -> bytes:
    path = path.resolve()
    data = (json.dumps(entries, indent=2, ensure_ascii=False) + "\n").encode()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / path.name
        draft.write_bytes(data)
        # Replacing the manifest changes its inode. Lock the containing directory across the read and rename.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            if (path.read_bytes() if path.exists() else None) != original:
                raise Conflict("The manifest changed. Restart with the latest version.")
            if original is not None:
                draft.chmod(path.stat().st_mode)
            draft.replace(path)
        finally:
            os.close(directory)
    return data


@dataclass
class Correction:
    frame: int
    keep: list[list[int]]
    avoid: list[list[int]]

    @classmethod
    def parse(cls, body: dict, frames: range, size: tuple[int, int]) -> Correction:
        frame, clicks = body.get("frame"), body.get("clicks")
        if type(frame) is not int or frame not in frames:
            raise ValueError("Choose a frame in the review.")
        if not isinstance(clicks, list) or not clicks:
            raise ValueError("Mark at least one point.")
        edit = cls(frame, [], [])
        width, height = size
        for click in clicks:
            match click:
                case ["keep" | "avoid" as mode, x, y] if (
                    type(x) is int and type(y) is int and 0 <= x < width and 0 <= y < height
                ):
                    (edit.keep if mode == "keep" else edit.avoid).append([x, y])
                case _:
                    raise ValueError("Choose Keep or Avoid and click inside the source frame.")
        return edit

    def prompt_for(self, track: dict, player: int) -> dict:
        obj = track["objects"][player]
        for refine in reversed(obj.get("refine", [])):
            if refine["frame"] == self.frame:
                return refine
        if obj.get("frame", track["frame"]) == self.frame:
            return obj
        prompt = {"frame": self.frame}
        obj.setdefault("refine", []).append(prompt)
        return prompt

    def apply(self, track: dict, player: int) -> None:
        prompt = self.prompt_for(track, player)
        changed = False
        for key, clicks in (("points", self.keep), ("avoid", self.avoid)):
            for point in clicks:
                if point not in prompt.setdefault(key, []):
                    prompt[key].append(point)
                    changed = True
        if not changed:
            raise ValueError("Those points are already in the prompt.")
        if not prompt.get("points") and "box" not in prompt:
            raise ValueError("Add a Keep point on the player before excluding a region on a new frame.")
        if any(point in prompt.get("avoid", []) for point in prompt.get("points", [])):
            raise ValueError("One point cannot be both Keep and Avoid.")


def manual_hides(track: dict) -> set[int]:
    return {f for a, b in track.get("ball_hidden", []) for f in range(a, b + 1)}


def hidden_ranges(frames: set[int]) -> list[list[int]]:
    ranges = []
    for _, group in groupby(enumerate(sorted(frames)), key=lambda item: item[1] - item[0]):
        run = [f for _, f in group]
        ranges.append([run[0], run[-1]])
    return ranges


@dataclass(frozen=True)
class BallEdit:
    action: str
    frames: range
    point: tuple[int, int] | None
    adaptive: bool
    occlusion: bool

    @classmethod
    def parse(cls, body: dict, frames: range, size: tuple[int, int]) -> BallEdit:
        action = body.get("action")
        if action not in ("place", "hide", "reset", "settings"):
            raise ValueError("Unknown ball action.")
        adaptive, occlusion = body.get("adaptive"), body.get("occlusion")
        if type(adaptive) is not bool or type(occlusion) is not bool:
            raise ValueError("Choose ball size and occlusion settings.")
        first = body.get("frame")
        last = body.get("last") if action in ("hide", "reset") else first
        if type(first) is not int or type(last) is not int or not frames.start <= first <= last < frames.stop:
            raise ValueError("Choose a frame or range in the review.")
        point = None
        if action == "place":
            x, y = body.get("x"), body.get("y")
            if type(x) is not int or type(y) is not int or not (0 <= x < size[0] and 0 <= y < size[1]):
                raise ValueError("Click the ball inside the source frame.")
            point = x, y
        return cls(action, range(first, last + 1), point, adaptive, occlusion)

    def apply(self, track: dict) -> None:
        if self.action != "settings":
            hidden = manual_hides(track)
            if self.action == "hide":
                hidden.update(self.frames)
            else:
                hidden.difference_update(self.frames)
                keys = [key for key in track.get("ball_keys", []) if key[0] not in self.frames]
                if self.point is not None:
                    keys.append([self.frames.start, *self.point])
                    keys.sort(key=lambda key: key[0])
                track["ball_keys"] = keys
            track["ball_hidden"] = hidden_ranges(hidden)
        track["ball_adaptive"] = self.adaptive
        track["ball_occlusion"] = self.occlusion


@dataclass
class Draft:
    entries: list[dict]
    token: str


@dataclass(frozen=True)
class Target:
    path: Path
    original: bytes
    index: int
    player: int

    @classmethod
    def select(cls, path: Path, original: bytes, index: int) -> Target:
        track = json.loads(original)[index].get("track") or {}
        objects = track.get("objects", [])
        marked = [i for i, obj in enumerate(objects) if obj.get("mystery")]
        if len(marked) != 1 or objects[marked[0]]["kind"] != "player":
            raise ValueError("Editing needs exactly one mystery player.")
        return cls(path, original, index, marked[0])


class Editor:
    def __init__(
        self,
        target: Target,
        frames: range,
        size: tuple[int, int],
        render: Callable[[dict, int], bytes],
        render_ball: Callable[[dict], bytes] | None = None,
    ):
        self.target = target
        self.original = target.original
        self.frames = frames
        self.size = size
        self.render = render
        self.render_ball = render_ball
        self.latest_preview: Draft | None = None
        self.lock = threading.Lock()

    def ball_state(self) -> dict | None:
        track = json.loads(self.original)[self.target.index]["track"]
        if self.render_ball is None or sum(obj["kind"] == "ball" for obj in track["objects"]) != 1:
            return None
        keys = {f: (x, y) for f, x, y in track.get("ball_keys", [])}
        hidden = manual_hides(track)
        hidden.update(f for f, (x, y) in keys.items() if x < 0 and y < 0)
        return {
            "stale": track["objects"] != json.loads(self.target.original)[self.target.index]["track"]["objects"],
            "adaptive": track.get("ball_adaptive", False),
            "occlusion": track.get("ball_occlusion", False),
            "hidden": hidden_ranges(hidden),
            "keys": [f for f in keys if f not in hidden],
        }

    def preview(self, body: dict) -> tuple[str, bytes]:
        with self.lock:
            self.latest_preview = None
            entries = json.loads(self.original)
            track = entries[self.target.index]["track"]
            if body.get("kind", "player") == "player":
                correction = Correction.parse(body, self.frames, self.size)
                correction.apply(track, self.target.player)
                image = self.render(track, correction.frame)
            elif body.get("kind") == "ball":
                state = self.ball_state()
                if state is None or self.render_ball is None:
                    raise ValueError("Ball corrections need one tracked ball.")
                if state["stale"]:
                    raise Conflict("Rebuild the changed player mask before previewing the ball.")
                edit = BallEdit.parse(body, self.frames, self.size)
                edit.apply(track)
                image = self.render_ball(track)
            else:
                raise ValueError("Unknown correction type.")
            self.latest_preview = Draft(entries, secrets.token_urlsafe())
            return self.latest_preview.token, image

    def save(self, token: str) -> None:
        with self.lock:
            if self.latest_preview is None or self.latest_preview.token != token:
                raise Conflict("Preview this correction again before saving.")
            self.original = replace_manifest_if_unchanged(self.target.path, self.original, self.latest_preview.entries)
            self.latest_preview = None


def review_page(folder: Path, player: int) -> bytes:

    def embed(match: re.Match) -> str:
        path = folder / match[1]
        kind = "video/mp4" if path.suffix == ".mp4" else "image/png"
        return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"

    page = (folder / "review.html").read_text()
    embeddable_media = r"silhouette\.mp4|review/(?:overlay\.mp4|[0-9]+-(?:silhouette|overlay)\.png)"
    page = re.sub(rf"""(?<=src=["'])({embeddable_media})(?=["'])""", embed, page)
    controls = Path(__file__).with_name("editor.html").read_text()
    return (page + controls.replace("{player}", str(player))).encode()


def request_body(request: BaseHTTPRequestHandler) -> dict:
    length = int(request.headers.get("Content-Length", "0"))
    if not 0 < length <= 16384:
        raise ValueError("Send between 1 and 16384 bytes.")
    body = json.loads(request.rfile.read(length))
    if not isinstance(body, dict):
        raise ValueError("Expected a correction.")
    return body


def server(editor: Editor, page: bytes) -> tuple[ThreadingHTTPServer, str]:
    route = "/" + secrets.token_urlsafe() + "/"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def reply(self, status: int, data: bytes, mime: str = "text/plain", token: str | None = None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            if token:
                self.send_header("X-Preview", token)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if (self.headers.get("Host"), self.path) != (host, route):
                return self.send_error(404)
            state = json.dumps(editor.ball_state()).replace("<", "\\u003c").encode()
            return self.reply(200, page.replace(b"{ballState}", state), "text/html; charset=utf-8")

        def do_POST(self):
            if (self.headers.get("Host"), self.headers.get("Origin")) != (host, origin):
                return self.send_error(403)
            if self.path not in (route + "preview", route + "save"):
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                body = request_body(self)
                if self.path == route + "save":
                    editor.save(body.get("token", ""))
                    self.reply(200, json.dumps(editor.ball_state()).encode(), "application/json")
                else:
                    token, image = editor.preview(body)
                    mime = "video/mp4" if body.get("kind") == "ball" else "image/png"
                    self.reply(200, image, mime, token)
            except Conflict as error:
                self.reply(409, str(error).encode())
            except (ValueError, RecursionError) as error:
                self.reply(400, str(error).encode())
            except (OSError, SystemExit) as error:
                print(error, flush=True)
                self.reply(500, b"Could not finish. Check the terminal and try again.")

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{http.server_port}"
    origin = "http://" + host
    return http, origin + route
