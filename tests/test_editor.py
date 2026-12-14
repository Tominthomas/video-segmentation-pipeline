import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import urlsplit

import clips
import editor


class Corrections(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "clips.json"
        self.player: dict = {
            "kind": "player",
            "mystery": True,
            "frame": 10,
            "box": [0, 0, 50, 60],
            "points": [[8, 8]],
            "refine": [{"frame": 12, "points": [[9, 9]], "avoid": [[1, 2]]}],
        }
        track = {"frame": 11, "objects": [{"kind": "ball", "points": [[1, 1]]}, self.player]}
        self.entries = [{"id": "other"}, {"id": "test", "track": track}]
        self.original = json.dumps(self.entries).encode()
        self.path.write_bytes(self.original)
        self.previews = []
        self.session = self.open_editor()

    def open_editor(self):
        def render(track, frame):
            self.previews.append((track, frame))
            return b"png"

        target = editor.Target.select(self.path, self.original, 1)
        return editor.Editor(target, range(10, 15), (100, 80), render)

    def test_rebuilding_the_same_id_cannot_swap_footage_or_baseline_under_an_open_editor(self):
        folder = self.path.parent
        cache = folder / "objects" / "mask.npz"
        cache.parent.mkdir()
        for file in (cache, folder / "clip.mp4", folder / "masks.npz"):
            file.write_bytes(b"original")
        ledger = folder / "build.json"
        ledger.write_text('{"clip.mp4":"version one"}')
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            objects = [{"cache": str(cache)}]
            inputs = clips.preview_inputs(clips.Artifacts(folder), objects, Path(tmp))
            ledger.write_text('{"clip.mp4":"version two"}')
            for path in (cache, folder / "clip.mp4", folder / "masks.npz"):
                replacement = folder / "replacement"
                replacement.write_bytes(b"new")
                replacement.replace(path)
                self.assertEqual((inputs.folder / path.relative_to(folder)).read_bytes(), b"original")
            self.assertEqual(clips.Artifacts(inputs.folder).ledger["clip.mp4"], "version one")

    def test_only_the_final_prompt_on_a_repeated_frame_receives_new_clicks(self):
        self.player["refine"].append({"frame": 10, "points": [[4, 8]]})
        self.original = json.dumps(self.entries).encode()
        self.path.write_bytes(self.original)
        session = self.open_editor()
        token, _ = session.preview({"frame": 10, "clicks": [["keep", 5, 8]]})
        session.save(token)
        self.player["refine"][-1]["points"].append([5, 8])
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)

    def test_save_commits_exactly_the_previewed_prompt(self):
        self.path.chmod(0o600)
        token, image = self.session.preview({"frame": 10, "clicks": [["avoid", 55, 60], ["keep", 8, 8]]})
        self.assertEqual(image, b"png")
        self.assertEqual(self.path.read_bytes(), self.original)
        self.player["avoid"] = [[55, 60]]
        self.assertEqual(self.previews, [(self.entries[1]["track"], 10)])
        self.session.save(token)
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(editor.Conflict):
            self.session.save(token)

    def test_two_saves_keep_existing_refines_and_add_one_at_the_end(self):
        for frame in (12, 11):
            token, _ = self.session.preview({"frame": frame, "clicks": [["keep", 99, 79], ["keep", 99, 79]]})
            self.session.save(token)
        self.player["refine"][0]["points"].append([99, 79])
        self.player["refine"].append({"frame": 11, "points": [[99, 79]]})
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)

    def test_a_different_or_failed_preview_retires_the_previous_draft(self):
        first, _ = self.session.preview({"frame": 11, "clicks": [["keep", 9, 10]]})
        second, _ = self.session.preview({"frame": 11, "clicks": [["keep", 10, 10]]})
        with self.assertRaises(editor.Conflict):
            self.session.save(first)
        with self.assertRaises(ValueError):
            self.session.preview({"frame": 11, "clicks": [["avoid", 9, 10]]})
        with self.assertRaises(editor.Conflict):
            self.session.save(second)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_changes_in_another_editor_win_over_a_stale_save(self):
        other = self.open_editor()
        first, _ = other.preview({"frame": 11, "clicks": [["keep", 9, 10]]})
        second, _ = self.session.preview({"frame": 12, "clicks": [["keep", 10, 10]]})
        other.save(first)
        with self.assertRaises(editor.Conflict):
            self.session.save(second)
        self.player["refine"].append({"frame": 11, "points": [[9, 10]]})
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)

    def test_invalid_edits_never_run_sam(self):
        for frame, point in [
            (9, ["keep", 8, 9]),
            (15, ["keep", 8, 9]),
            (10, ["keep", 8, 8]),
            (10, ["avoid", 8, 8]),
            (11, ["avoid", 7, 8]),
            (12, ["keep", 100, 79]),
            (12, ["keep", 99, 80]),
            (12, ["keep", -1, 8]),
            (12, ["keep", False, 0]),
            (12, ["move", 8, 9]),
        ]:
            with self.subTest(frame=frame, point=point), self.assertRaises(ValueError):
                self.session.preview({"frame": frame, "clicks": [point]})
        self.assertEqual(self.previews, [])
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_only_the_private_page_can_preview_and_accept(self):
        server, url = editor.server(self.session, b"page")
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        parts = urlsplit(url)
        conn = http.client.HTTPConnection(parts.netloc, timeout=2)
        self.addCleanup(conn.close)

        def request(path, data=None, **headers):
            fields = {"Content-Type": "application/json", "Origin": "http://" + parts.netloc, **headers}
            conn.request("POST" if data else "GET", path, json.dumps(data) if data else None, fields)
            response = conn.getresponse()
            return response.status, response.read(), response.getheader("X-Preview")

        self.assertEqual(request(parts.path)[:2], (200, b"page"))
        self.assertEqual(request(parts.path + "../clips.json")[0], 404)
        edit = {"frame": 12, "clicks": [["keep", 9, 10]]}
        preview, save = parts.path + "preview", parts.path + "save"
        self.assertEqual(request("/preview", edit)[0], 404)
        self.assertEqual(request(preview, edit, Origin="http://example.org")[0], 403)
        self.assertEqual(request(preview, edit, Host="example.org")[0], 403)
        self.assertEqual(request(preview, edit, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.previews, [])
        status, data, token = request(preview, edit)
        self.assertEqual((status, data), (200, b"png"))
        self.assertEqual(request(save, {"token": "unknown"})[0], 409)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(request(save, {"token": token})[0], 200)
        self.player["refine"][0]["points"].append([9, 10])
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)


class BallCorrections(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "clips.json"
        self.track: dict = {
            "objects": [{"kind": "player", "mystery": True}, {"kind": "ball"}],
            "frame": 11,
            "ball_keys": [[5, -200, -200], [11, 40, 50], [20, 20, 30]],
            "ball_hidden": [[9, 10], [14, 16]],
        }
        self.entries = [{"track": self.track}, {"id": "untouched"}]
        original = json.dumps(self.entries).encode()
        self.path.write_bytes(original)
        self.target = editor.Target.select(self.path, original, 0)
        self.movies = []

        def movie(track):
            self.movies.append(track)
            return b"movie"

        self.session = editor.Editor(self.target, range(10, 15), (100, 80), lambda *_: b"png", movie)

    def preview(self, **updates):
        body = {"kind": "ball", "action": "place", "frame": 11, "adaptive": True, "occlusion": True}
        return self.session.preview({**body, **updates})

    def test_offscreen_keys_appear_as_hides_without_rewriting_the_manifest(self):
        state = self.session.ball_state()
        assert state is not None
        self.assertEqual(state["keys"], [11, 20])
        self.assertEqual(state["hidden"], [[5, 5], [9, 10], [14, 16]])
        self.assertEqual(self.path.read_bytes(), self.target.original)

    def test_preview_before_save_and_split_the_hidden_range_on_placement(self):
        token, data = self.preview(action="hide", frame=11, last=13)
        self.assertEqual(data, b"movie")
        self.assertEqual(self.path.read_bytes(), self.target.original)
        self.assertEqual(self.movies[-1]["ball_hidden"], [[9, 16]])
        self.session.save(token)
        self.assertEqual(json.loads(self.path.read_bytes())[0]["track"], self.movies[-1])
        placed, _ = self.preview(x=0, y=79)
        self.session.save(placed)
        self.track.update(
            ball_keys=[[5, -200, -200], [11, 0, 79], [20, 20, 30]],
            ball_hidden=[[9, 10], [12, 16]],
            ball_adaptive=True,
            ball_occlusion=True,
        )
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)

    def test_reset_clears_placements_and_ranges_only_within_the_selected_span(self):
        token, _ = self.preview(action="reset", frame=10, last=14)
        self.session.save(token)
        self.assertEqual(self.movies[-1]["ball_keys"], [[5, -200, -200], [20, 20, 30]])
        self.assertEqual(self.movies[-1]["ball_hidden"], [[9, 9], [15, 16]])

    def test_the_latest_preview_alone_can_save_settings(self):
        first, _ = self.preview(action="hide", last=12)
        second, _ = self.preview(action="settings", occlusion=False)
        with self.assertRaises(editor.Conflict):
            self.session.save(first)
        self.session.save(second)
        self.track.update(ball_adaptive=True, ball_occlusion=False)
        self.assertEqual(json.loads(self.path.read_bytes()), self.entries)

    def test_a_saved_player_prompt_needs_a_rebuild_before_a_ball_movie(self):
        token, _ = self.session.preview({"frame": 11, "clicks": [["keep", 20, 30]]})
        self.session.save(token)
        with self.assertRaises(editor.Conflict):
            self.preview(action="settings")
        self.assertEqual(self.movies, [])

    def test_invalid_edits_cannot_render_or_save(self):
        for update in (
            {"action": "hide", "frame": 9, "last": 11},
            {"action": "reset", "last": 15},
            {"action": "hide", "last": 10},
            {"action": "missing"},
            {"x": 100, "y": 0},
            {"x": 0, "y": False},
            {"action": "settings", "adaptive": 1},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.preview(**update)
        self.assertEqual(self.movies, [])
        self.assertEqual(self.path.read_bytes(), self.target.original)
