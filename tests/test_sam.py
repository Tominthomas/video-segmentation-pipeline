import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from huggingface_hub import constants

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sam

WEIGHTS = b"tiny stand-in for the SAM weights"
ETAG = "0" * 40
FILE = "sam2.1_hiera_large.pt"


class LoadPredictor(unittest.TestCase):
    def setUp(self):
        """Point the hub library at an empty cache and a local server that logs its requests, and stub SAM."""
        self.requests = requests = []

        class Hub(BaseHTTPRequestHandler):
            def do_HEAD(self):
                requests.append((self.command, self.path))
                self.send_response(200)
                self.send_header("ETag", f'"{ETAG}"')
                self.send_header("X-Repo-Commit", sam.MODEL_COMMIT)
                self.send_header("Content-Length", str(len(WEIGHTS)))
                self.end_headers()

            def do_GET(self):
                self.do_HEAD()
                self.wfile.write(WEIGHTS)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        endpoint = f"http://127.0.0.1:{server.server_port}"
        hub = mock.patch.multiple(
            constants,
            ENDPOINT=endpoint,
            HUGGINGFACE_CO_URL_TEMPLATE=endpoint + "/{repo_id}/resolve/{revision}/{filename}",
            HF_HUB_CACHE=str(self.cache),
            HF_HUB_DISABLE_IMPLICIT_TOKEN=True,
        )
        self.enterContext(hub)
        self.sam2 = mock.Mock(HF_MODEL_ID_TO_FILENAMES={sam.MODEL: ("large.yaml", FILE)})
        self.enterContext(mock.patch.dict(sys.modules, {"sam2": mock.Mock(), "sam2.build_sam": self.sam2}))

    def load(self) -> bytes:
        """The weights load_predictor hands to SAM."""
        sam.load_predictor("cpu")
        config, weights = self.sam2.build_sam2_video_predictor.call_args.args
        self.assertEqual(config, "large.yaml")
        return Path(weights).read_bytes()

    def test_a_first_load_downloads_the_pinned_commit_and_the_next_sends_nothing(self):
        self.assertEqual(self.load(), WEIGHTS)
        self.assertIn(("GET", f"/{sam.MODEL}/resolve/{sam.MODEL_COMMIT}/{FILE}"), self.requests)
        self.requests.clear()
        self.assertEqual(self.load(), WEIGHTS)
        self.assertEqual(self.requests, [])

    def test_a_half_finished_download_is_not_used(self):
        blobs = self.cache / f"models--{sam.MODEL.replace('/', '--')}" / "blobs"
        blobs.mkdir(parents=True)
        (blobs / f"{ETAG}.0a1b2c3d.incomplete").write_bytes(WEIGHTS[:9])
        self.assertEqual(self.load(), WEIGHTS)
        self.assertIn("GET", [method for method, _ in self.requests])


if __name__ == "__main__":
    unittest.main()
