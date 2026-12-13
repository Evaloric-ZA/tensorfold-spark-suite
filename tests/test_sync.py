import json
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.sync import SyncError, ensure_source


def recipe_source():
    return {"repo": "https://example.com/model.git", "ref": "b" * 40}


class SyncTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.sources = self.root / "sources"

    def test_missing_source_is_cloned(self):
        calls = []

        def runner(argv, **kwargs):
            calls.append(argv)
            if argv[1] == "clone":
                destination = Path(argv[-1])
                destination.mkdir(parents=True)
                (destination / "start.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            return 0

        path = ensure_source(
            self.sources,
            "model",
            recipe_source(),
            runner=runner,
            ref_reader=lambda path: recipe_source()["ref"],
        )
        self.assertEqual(path, (self.sources / "model").resolve())
        self.assertEqual(calls[0][:2], ["git", "clone"])
        self.assertTrue((path / "start.sh").is_file())

    def test_current_source_is_reused_without_git_call(self):
        path = self.sources / "model"
        path.mkdir(parents=True)
        calls = []

        def runner(argv, **kwargs):
            calls.append(argv)
            return 0

        result = ensure_source(
            self.sources,
            "model",
            recipe_source(),
            runner=runner,
            ref_reader=lambda path: recipe_source()["ref"],
        )
        self.assertEqual(result, path.resolve())
        self.assertEqual(calls, [])

    def test_changed_pin_refuses_to_silently_replace(self):
        path = self.sources / "model"
        path.mkdir(parents=True)
        with self.assertRaisesRegex(SyncError, "pinned ref changed"):
            ensure_source(
                self.sources,
                "model",
                recipe_source(),
                runner=lambda argv, **kwargs: 0,
                ref_reader=lambda path: "c" * 40,
            )

    def test_refresh_replaces_changed_source(self):
        path = self.sources / "model"
        path.mkdir(parents=True)
        (path / "old-marker").write_text("stale", encoding="utf-8")
        calls = []

        def runner(argv, **kwargs):
            calls.append(argv)
            if argv[:2] == ["git", "clone"]:
                Path(argv[-1]).mkdir(parents=True)
                (Path(argv[-1]) / "start.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            return 0

        result = ensure_source(
            self.sources,
            "model",
            recipe_source(),
            runner=runner,
            ref_reader=lambda path: recipe_source()["ref"],
            refresh=True,
        )
        self.assertFalse((result / "old-marker").exists())
        self.assertTrue(calls)

    def test_empty_or_path_traversing_source_id_is_rejected(self):
        for source_id in ("", ".", "..", "a/b"):
            with self.assertRaisesRegex(SyncError, "source id"):
                ensure_source(
                    self.sources,
                    source_id,
                    recipe_source(),
                    runner=lambda argv, **kwargs: 0,
                    ref_reader=lambda path: recipe_source()["ref"],
                )


if __name__ == "__main__":
    unittest.main()
