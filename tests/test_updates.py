import json
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.updates import UpdateError, apply_candidate, build_latest_candidate, check_updates


LOCK = {
    "schema_version": 1,
    "upstream": {"repo": "https://example.com/upstream.git", "ref": "a" * 40, "tag": "v1.0.0"},
    "sources": {
        "one": {"repo": "https://example.com/one.git", "ref": "b" * 40},
        "two": {"repo": "https://example.com/two.git", "ref": "c" * 40},
    },
}


def remote_heads():
    return {
        "https://example.com/one.git": {"main": "d" * 40},
        "https://example.com/two.git": {"main": "c" * 40},
    }


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_check_updates_reports_changed_pins(self):
        result = check_updates(LOCK, remote_heads=remote_heads())
        self.assertTrue(result["sources"]["one"]["update_available"])
        self.assertFalse(result["sources"]["two"]["update_available"])
        self.assertEqual(result["sources"]["one"]["remote_ref"], "d" * 40)

    def test_candidate_updates_only_selected_sources(self):
        path = build_latest_candidate(
            LOCK,
            self.root / "candidate.json",
            source_ids=["one"],
            remote_heads=remote_heads(),
        )
        candidate = json.loads(path.read_text())
        self.assertEqual(candidate["sources"]["one"]["ref"], "d" * 40)
        self.assertEqual(candidate["sources"]["two"]["ref"], "c" * 40)
        self.assertEqual(candidate["update_basis"], "remote-main")

    def test_apply_candidate_requires_matching_ids_and_repos(self):
        candidate = json.loads(json.dumps(LOCK))
        candidate["sources"]["one"]["ref"] = "d" * 40
        candidate["sources"]["one"]["repo"] = "https://evil.example/one.git"
        path = self.root / "candidate.json"
        path.write_text(json.dumps(candidate), encoding="utf-8")
        with self.assertRaisesRegex(UpdateError, "repo mismatch"):
            apply_candidate(path, LOCK)

    def test_apply_candidate_is_atomic_and_complete(self):
        candidate = json.loads(json.dumps(LOCK))
        candidate["sources"]["one"]["ref"] = "d" * 40
        path = self.root / "candidate.json"
        path.write_text(json.dumps(candidate), encoding="utf-8")
        updated = apply_candidate(path, LOCK)
        self.assertEqual(updated["sources"]["one"]["ref"], "d" * 40)
        self.assertEqual(updated["schema_version"], 1)

    def test_apply_candidate_path_mode_writes_the_lock(self):
        """The audit (H1) proved the CLI passed the lock as a DICT, which validated but
        never wrote — 'applied' printed while source-lock.json stayed stale. Path mode
        must change the file on disk, and cmd_apply_candidate must use it."""
        import argparse
        from unittest import mock

        from tfspark_suite import cli

        candidate = json.loads(json.dumps(LOCK))
        candidate["sources"]["one"]["ref"] = "e" * 40
        (self.root / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
        lock_file = self.root / "source-lock.json"
        lock_file.write_text(json.dumps(LOCK), encoding="utf-8")

        apply_candidate(self.root / "candidate.json", lock_file)
        self.assertEqual(json.loads(lock_file.read_text())["sources"]["one"]["ref"], "e" * 40)

        lock_file.write_text(json.dumps(LOCK), encoding="utf-8")
        args = argparse.Namespace(candidate=str(self.root / "candidate.json"), json=True)
        with mock.patch.object(cli, "LOCK_PATH", lock_file):
            self.assertEqual(cli.cmd_apply_candidate(args), 0)
        self.assertEqual(json.loads(lock_file.read_text())["sources"]["one"]["ref"], "e" * 40)


if __name__ == "__main__":
    unittest.main()
