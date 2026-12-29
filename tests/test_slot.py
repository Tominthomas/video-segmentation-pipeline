import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clips  # noqa: E402
from clips import sam_slot, take_ticket, tickets_ahead  # noqa: E402

CLIP = clips.Clip(id="sample", player="p", title="t", url="u")
QUEUE_AND_HANG = """
import sys, time
from pathlib import Path
from clips import take_ticket
with take_ticket(Path(sys.argv[1])):
    print("queued", flush=True)
    time.sleep(60)
"""


LOCK_AND_HANG = """
import sys, time
from pathlib import Path
from clips import Artifacts
Artifacts(Path(sys.argv[1])).lock()
print("locked", flush=True)
time.sleep(60)
"""


def until(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError
        time.sleep(0.01)


class SlotCase(unittest.TestCase):
    """Points the slot at a temp folder, so no test touches the machine's real lock, holder record or queue."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.queue = self.state / "sam-queue"
        patch = mock.patch.multiple(
            clips,
            SAM_LOCK=self.state / "sam.lock",
            SAM_HOLDER=self.state / "sam-holder.json",
            SAM_QUEUE=self.queue,
            free_memory=lambda: 100,
        )
        patch.start()
        self.addCleanup(patch.stop)
        self.out = io.StringIO()
        redirect = contextlib.redirect_stdout(self.out)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def tickets(self) -> list[Path]:
        return list(self.queue.glob("[0-9]*"))


class Queue(SlotCase):
    def test_the_oldest_live_ticket_goes_first(self):
        with take_ticket(self.queue) as first, take_ticket(self.queue) as second, take_ticket(self.queue) as third:
            self.assertEqual([tickets_ahead(t) for t in (third, first, second)], [2, 0, 1])

    def test_a_killed_waiters_ticket_is_skipped_and_removed(self):
        with subprocess.Popen(
            [sys.executable, "-c", QUEUE_AND_HANG, str(self.queue)], cwd=ROOT, stdout=subprocess.PIPE, text=True
        ) as waiter:
            assert waiter.stdout
            self.addCleanup(waiter.kill)
            self.assertEqual(waiter.stdout.readline(), "queued\n")
            with take_ticket(self.queue) as mine:
                self.assertEqual(tickets_ahead(mine), 1)
                waiter.send_signal(signal.SIGKILL)
                waiter.wait()
                self.assertEqual(tickets_ahead(mine), 0)
                self.assertEqual(self.tickets(), [mine.path])

    def test_a_dead_ticket_whose_pid_was_reused_does_not_block_the_line(self):
        self.queue.mkdir()
        (self.queue / f"{1:020d}-{os.getpid()}").touch()
        with take_ticket(self.queue) as mine:
            self.assertEqual(tickets_ahead(mine), 0)
            self.assertEqual(self.tickets(), [mine.path])

    def test_a_clock_that_steps_back_does_not_let_a_later_waiter_ahead(self):
        with (
            take_ticket(self.queue) as first,
            mock.patch.object(clips.time, "time_ns", return_value=0),
            take_ticket(self.queue) as later,
        ):
            self.assertEqual([tickets_ahead(first), tickets_ahead(later)], [0, 1])

    def test_a_waiter_cannot_join_while_an_earlier_one_is_still_joining(self):
        renaming, renamed = threading.Event(), threading.Event()
        ahead: dict[str, int] = {}
        real_rename = Path.rename

        def slow_rename(path: Path, target: Path) -> Path:
            renaming.set()
            renamed.wait(10)
            return real_rename(path, target)

        def join(name: str):
            with take_ticket(self.queue) as ticket:
                ahead[name] = tickets_ahead(ticket)
                until(lambda: len(ahead) == 2)

        with mock.patch.object(Path, "rename", slow_rename):
            earlier = threading.Thread(target=join, args=("earlier",), daemon=True)
            earlier.start()
            renaming.wait(10)
        later = threading.Thread(target=join, args=("later",), daemon=True)
        later.start()
        time.sleep(0.2)
        self.assertEqual(ahead, {})
        renamed.set()
        for thread in (earlier, later):
            thread.join(10)
        self.assertEqual(ahead, {"earlier": 0, "later": 1})

    def test_a_blocked_join_says_so(self):
        with (
            (self.state / "sam-queue.join").open("w") as joining,
            mock.patch.object(clips, "WAIT_REPORT", 0),
            mock.patch.object(clips.time, "sleep", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            clips.fcntl.flock(joining, clips.fcntl.LOCK_EX)
            with take_ticket(self.queue):
                self.fail("joined while another job held the join lock")
        self.assertIn("waiting to join the SAM queue", self.out.getvalue())
        self.assertEqual(self.tickets(), [])

    def test_a_ticket_leaves_the_queue_on_exit_and_on_an_exception(self):
        with take_ticket(self.queue):
            self.assertEqual(len(self.tickets()), 1)
        self.assertEqual(self.tickets(), [])
        with self.assertRaises(KeyboardInterrupt), take_ticket(self.queue):
            raise KeyboardInterrupt
        self.assertEqual(self.tickets(), [])


class Priority(SlotCase):
    def test_a_sparse_window_still_pays_for_each_frame_and_object(self):
        clip = clips.load_manifest(clips.SAMPLE_MANIFEST)[1]
        art = clips.Artifacts(self.state)
        art.ledger["clip.mp4"] = "recipe"
        with (
            mock.patch.object(clips, "normalized", return_value=(art, self.state, self.state)),
            mock.patch.object(clips, "venv_step"),
        ):
            for frames, objects, quick in [
                ([20, 51], [0, 0], True),
                ([20, 52], [0], False),
                ([20, 36], [0, 1], False),
            ]:
                clips.window(clip, frames, objects)
                self.assertEqual(json.loads(clips.SAM_HOLDER.read_text())["quick"], quick)


class Tracking(SlotCase):
    def test_a_paused_build_resumes_on_the_footage_it_started_on(self):
        art, video, seen = clips.Artifacts(self.state), self.state / "clip.mp4", []
        video.write_text("first cut")

        def worker(_clip, _script, src, _spec, out, *_args, **_kwargs) -> bool:
            out.touch()
            seen.append((src.read_text(), json.loads(clips.SAM_HOLDER.read_text())["command"]))
            replacement = self.state / "new.mp4"
            replacement.write_text("second cut")
            replacement.replace(video)
            return len(seen) == 2

        with (
            mock.patch.object(clips, "venv_step", side_effect=worker),
            mock.patch.multiple(clips, sam_python=mock.DEFAULT, comparison=mock.DEFAULT, probe=mock.DEFAULT) as fakes,
        ):
            fakes["comparison"].return_value = None
            fakes["probe"].return_value = {"streams": [{"codec_type": "video", "nb_frames": "9"}]}
            clips.track_masks(CLIP, art, video, [{"cache": str(self.state / "missing.npz")}], self.state / "masks.npz")
        self.assertEqual(seen, [("first cut", "build")] * 2)
        self.assertEqual(art.ledger["track"]["objects"], 1)


class ClipFolder(SlotCase):
    """Two commands on one clip at once. Each opens the clip's folder itself, as two processes would."""

    def setUp(self):
        super().setUp()
        patches = [
            mock.patch.multiple(clips, MEDIA=self.state, fetch=self.fetch, encode=self.encode, sam_python=mock.Mock()),
            mock.patch.object(clips, "probe", return_value={"streams": [{"codec_type": "video", "nb_frames": "9"}]}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.first, self.second = CLIP, clips.replace(CLIP, url="second cut")
        self.folder = self.state / "clips" / CLIP.id

    def fetch(self, clip: clips.Clip, out: Path) -> None:
        out.write_text(clip.url)

    def encode(self, src: Path, out: Path, *_args, **_kwargs) -> None:
        footage = src.read_text()
        time.sleep(0.1)
        out.write_text(footage)

    def ledger(self) -> dict:
        return json.loads((self.folder / "build.json").read_text())

    def track(self, worker) -> clips.Artifacts:
        """Track the first cut with worker standing in for track.py."""
        art, _, video = clips.normalized(self.first)
        objects = [{"kind": "player", "cache": str(self.folder / "missing.npz")}]
        with mock.patch.object(clips, "comparison", return_value=None), mock.patch.object(clips, "venv_step", worker):
            art.make("masks.npz", ["first"], lambda out: clips.track_masks(self.first, art, video, objects, out))
        return art

    def test_two_cuts_made_at_once_never_mix(self):
        for _ in range(3):
            threads, failed = [], []

            def make(clip: clips.Clip, failed: list = failed) -> None:
                try:
                    art, _, video = clips.normalized(clip)
                    self.assertEqual((video.read_text(), self.ledger()), (clip.url, art.ledger))
                    art.unlock()
                except (AssertionError, AttributeError, OSError) as error:
                    failed.append(error)

            for clip in (self.first, self.second):
                threads.append(threading.Thread(target=make, args=(clip,), daemon=True))
                threads[-1].start()
            for thread in threads:
                thread.join(10)
            self.assertEqual(failed, [])

    def test_a_build_stops_when_another_command_changed_the_cut_it_tracked(self):
        def worker(_clip, _script, _src, _spec, out, *_args, **_kwargs) -> bool:
            clips.normalized(self.second)[0].unlock()
            out.write_text("masks of the first cut")
            return True

        with self.assertRaisesRegex(SystemExit, r"another command changed source.mp4 and clip.mp4"):
            self.track(worker)
        self.assertNotIn("masks.npz", self.ledger())
        self.assertEqual(self.ledger()["source.mp4"], clips.recipe_key(["second cut", None, None]))

    def test_a_build_keeps_what_another_command_recorded_while_it_tracked(self):
        def worker(_clip, _script, _src, _spec, out, *_args, **_kwargs) -> bool:
            art = clips.normalized(self.first)[0]
            art.make("other.json", ["other"], lambda other: other.write_text("other"))
            art.unlock()
            out.write_text("masks")
            return True

        art = self.track(worker)
        self.assertIn("other.json", art.ledger)
        self.assertEqual((self.folder / "masks.npz").read_text(), "masks")

    def test_a_check_of_the_same_clip_runs_in_the_pause_it_asked_for(self):
        ran = []

        def check() -> None:
            clips.normalized(self.first)[0].unlock()
            with sam_slot(self.first, "preview", quick=True):
                ran.append("preview")

        thread = threading.Thread(target=check, daemon=True)

        def worker(_clip, _script, _src, _spec, out, *_args, **_kwargs) -> bool:
            ran.append("build")
            if len(ran) == 1:
                thread.start()
                until(clips.quick_waiting)
                return False
            out.write_text("masks")
            return True

        self.track(worker)
        thread.join(10)
        self.assertEqual(ran, ["build", "preview", "build"])

    def test_a_killed_command_leaves_its_clip_free(self):
        clips.normalized(self.first)[0].unlock()
        with subprocess.Popen(
            [sys.executable, "-c", LOCK_AND_HANG, str(self.folder)], cwd=ROOT, stdout=subprocess.PIPE
        ) as holder:
            assert holder.stdout
            self.addCleanup(holder.kill)
            holder.stdout.readline()
            waiter = threading.Thread(target=clips.normalized, args=(self.first,), daemon=True)
            waiter.start()
            until(lambda: "waiting for another command on sample" in self.out.getvalue())
            holder.kill()
            waiter.join(10)
            self.assertFalse(waiter.is_alive())


class Slot(SlotCase):
    def setUp(self):
        super().setUp()
        self.order: list[str] = []
        real_sleep = time.sleep
        patch = mock.patch.object(clips.time, "sleep", lambda seconds: real_sleep(min(seconds, 0.02)))
        patch.start()
        self.addCleanup(patch.stop)

    def waiter(self, name: str, *, quick: bool = False, resumed: bool = False) -> threading.Thread:
        """Start a thread that waits for the slot, notes its name once it holds it, and return once it is in line."""

        def wait():
            with sam_slot(CLIP, name, quick=quick, resumed=resumed):
                self.order.append(name)

        queued = len(self.tickets())
        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        until(lambda: len(self.tickets()) > queued)
        return thread

    def test_waiters_get_the_slot_in_the_order_they_came(self):
        names = [f"job {i}" for i in range(4)]
        with sam_slot(CLIP, "holder"):
            threads = [self.waiter(name) for name in names]
        for thread in threads:
            thread.join(10)
        self.assertEqual(self.order, names)
        self.assertEqual(self.tickets(), [])

    def test_a_backlog_alternates_between_quick_checks_and_build_steps(self):
        with sam_slot(CLIP, "holder"):
            threads = [self.waiter("build"), self.waiter("detail")]
            threads.extend(self.waiter(name, quick=True) for name in ("preview", "window", "edit"))
            self.assertEqual(self.order, [])
        for thread in threads:
            thread.join(10)
        self.assertEqual(self.order, ["preview", "build", "window", "detail", "edit"])
        self.assertEqual(self.tickets(), [])

    def test_a_build_follows_a_quick_holder_even_as_more_previews_arrive(self):
        with sam_slot(CLIP, "preview", quick=True):
            quick = self.waiter("window", quick=True)
            batch = self.waiter("build")
        quick.join(10)
        batch.join(10)
        self.assertEqual(self.order, ["build", "window"])

    def test_a_paused_build_lets_a_quick_check_in_and_resumes_before_an_older_build(self):
        with sam_slot(CLIP, "build"):
            self.assertFalse(clips.quick_waiting())
            threads = [self.waiter("other build"), self.waiter("preview", quick=True)]
            self.assertTrue(clips.quick_waiting())
            threads.append(self.waiter("resumed build", resumed=True))
        for thread in threads:
            thread.join(10)
        self.assertEqual(self.order, ["preview", "resumed build", "other build"])

    def test_a_legacy_waiter_keeps_the_queue_in_arrival_order(self):
        self.queue.mkdir()
        legacy = self.queue / "00000000000000000001-123"
        with legacy.open("w") as file:
            clips.fcntl.flock(file, clips.fcntl.LOCK_EX)
            with take_ticket(self.queue) as build, take_ticket(self.queue, quick=True) as preview:
                self.assertEqual([tickets_ahead(t) for t in (build, preview)], [1, 2])
                self.assertFalse(clips.quick_waiting())
        with take_ticket(self.queue) as build, take_ticket(self.queue, quick=True) as preview:
            self.assertEqual([tickets_ahead(t) for t in (build, preview)], [1, 0])
        self.assertEqual(self.tickets(), [])

    def test_a_suspended_join_does_not_block_an_already_queued_job(self):
        with (self.state / "sam-queue.join").open("w") as joining:
            with sam_slot(CLIP, "holder"):
                queued = self.waiter("build")
                clips.fcntl.flock(joining, clips.fcntl.LOCK_EX)
            queued.join(1)
            self.assertEqual(self.order, ["build"])

    def test_a_free_slot_is_left_to_an_older_waiter(self):
        with take_ticket(self.queue):
            newcomer = self.waiter("newcomer")
            until(lambda: "waiting for SAM, 1 ahead" in self.out.getvalue())
            time.sleep(0.1)
            self.assertEqual(self.order, [])
            self.assertNotIn("held by", self.out.getvalue())
        newcomer.join(10)
        self.assertEqual(self.order, ["newcomer"])

    def test_the_holder_is_out_of_line(self):
        with sam_slot(CLIP, "holder"):
            self.assertEqual(self.tickets(), [])

    def test_an_interrupted_wait_leaves_the_queue(self):
        with (
            sam_slot(CLIP, "holder"),
            mock.patch.object(clips.time, "sleep", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
            sam_slot(CLIP, "interrupted"),
        ):
            self.fail("got a slot that was held")
        self.assertEqual(self.tickets(), [])
        self.assertIn("waiting for SAM, 0 ahead, held by sample holder", self.out.getvalue())

    def test_a_killed_builds_worker_still_holds_the_slot(self):
        # The worker inherits the fd, as venv_step's does, and outlives the with block, as it outlives a killed build.
        with sam_slot(CLIP, "killed build") as fd:
            worker = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE, pass_fds=(fd,))
        self.addCleanup(worker.wait)
        self.addCleanup(worker.kill)
        waiter = self.waiter("next")
        until(lambda: "waiting for SAM, 0 ahead" in self.out.getvalue())
        time.sleep(0.1)
        self.assertEqual(self.order, [])
        worker.communicate(b"\n")
        waiter.join(10)
        self.assertEqual(self.order, ["next"])
