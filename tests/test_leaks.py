import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaks import matches, pattern, secret_terms  # noqa: E402


class Leaks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        content = Path(tmp.name)
        entry = {"id": "doe-2026-den-drive", "player": "Jane Doe", "title": "Drive", "url": "https://x.com/a/status/1"}
        junior = {**entry, "id": "jackson-2026-mem-block", "player": "Jaren Jackson Jr."}
        frame = {**entry, "id": "frame-2024-nyk-drive", "player": "Pat Frame"}
        accented = {**entry, "id": "nunez-2025-bos-dunk", "player": "José Núñez"}
        fixture = json.loads((ROOT / "fixtures" / "clips.json").read_text())
        (content / "clips-doe.json").write_text(json.dumps([entry, junior, frame, accented, *fixture]))
        (content / "judgments.json").write_text(json.dumps({"clips": {}}))
        (content / "approved").mkdir()
        (content / "approved" / "quill-2017-okc-drive.mp4").touch()
        self.found = pattern(secret_terms(content))

    def hits(self, text: str) -> list[str]:
        return matches(self.found, text)

    def test_names_ids_and_id_prefixes_are_found(self):
        self.assertEqual(self.hits("Jane Doe's drive"), ["Jane Doe"])
        self.assertEqual(self.hits("Doe's close clip"), ["Doe"])
        self.assertEqual(self.hits("`doe-2026-den-drive`"), ["doe-2026-den-drive"])
        self.assertEqual(self.hits("`doe-2025-gsw-iso`"), ["doe-"])
        self.assertEqual(self.hits("quill-2017-okc-drive.mp4"), ["quill-2017-okc-drive"])
        self.assertEqual(self.hits("Jackson's block"), ["Jackson"])

    def test_the_public_fixture_and_ordinary_words_are_not(self):
        self.assertEqual(self.hits("Ray Allen's corner three, ray-allen-2013-finals-g6-corner-three"), [])
        self.assertEqual(self.hits("Doesn't matter, a doe in the den-drive"), [])

    def test_a_last_name_the_spec_uses_as_a_word_counts_only_in_the_full_name(self):
        self.assertEqual(self.hits("Frame 12 is dropped"), [])
        self.assertEqual(self.hits("Pat Frame's drive"), ["Pat Frame"])
        self.assertEqual(self.hits("`frame-2024-nyk-drive`"), ["frame-2024-nyk-drive"])

    def test_a_name_is_found_with_or_without_its_accents(self):
        self.assertEqual(self.hits("Jose Nunez's dunk"), ["Jose Nunez"])
        self.assertEqual(self.hits("José Núñez's dunk"), ["Jose Nunez"])
        self.assertEqual(self.hits("Nun\u0303ez's dunk"), ["Nunez"])
        self.assertEqual(self.hits("Döe's dunk"), ["Doe"])
