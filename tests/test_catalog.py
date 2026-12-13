import json
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.catalog import CatalogError, load_catalog


def valid_catalog() -> dict:
    return {
        "schema_version": 1,
        "recipes": {
            "model-single": {
                "title": "Model, one Spark",
                "source_id": "model-recipe",
                "ranks": 1,
                "topology": "single",
                "launch": {"start": "start.sh", "stop": "stop.sh"},
                "default_env": {"HOST": "127.0.0.1", "PORT": "8888"},
            },
            "model-tp2": {
                "title": "Model, two Sparks",
                "source_id": "model-recipe",
                "ranks": 2,
                "topology": "fabric-tp2",
                "launch": {"start": "start-tp2.sh", "stop": "stop-tp2.sh"},
                "required_env": ["WORKER"],
                "default_env": {"HOST": "127.0.0.1", "PORT": "8888"},
            },
        },
    }


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def write_catalog(self, data):
        path = self.tmp_path / "recipes.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def make_source_tree(self):
        source = self.tmp_path / "sources" / "model-recipe"
        source.mkdir(parents=True)
        for name in ("start.sh", "start-tp2.sh", "stop.sh", "stop-tp2.sh"):
            (source / name).write_text("#!/bin/sh\n", encoding="utf-8")
        return source

    def test_load_catalog_accepts_valid_profiles(self):
        self.make_source_tree()
        catalog = load_catalog(self.write_catalog(valid_catalog()), root=self.tmp_path)
        self.assertEqual(set(catalog.recipes), {"model-single", "model-tp2"})

    def test_load_catalog_rejects_duplicate_profile_ids(self):
        self.make_source_tree()
        raw = json.dumps(valid_catalog())
        raw = raw.replace(
            '"model-single": {',
            '"model-single": {"duplicate": true}, "model-single-copy": {"unused": true}, "model-single": {',
            1,
        )
        path = self.tmp_path / "recipes.json"
        path.write_text(raw, encoding="utf-8")
        with self.assertRaisesRegex(CatalogError, "duplicate"):
            load_catalog(path, root=self.tmp_path)

    def test_load_catalog_rejects_invalid_rank_count(self):
        self.make_source_tree()
        for ranks in (0, 3, "two"):
            data = valid_catalog()
            data["recipes"]["model-single"]["ranks"] = ranks
            with self.assertRaisesRegex(CatalogError, "ranks"):
                load_catalog(self.write_catalog(data), root=self.tmp_path)

    def test_load_catalog_rejects_path_like_source_id(self):
        self.make_source_tree()
        data = valid_catalog()
        data["recipes"]["model-single"]["source_id"] = "../outside"
        with self.assertRaisesRegex(CatalogError, "source_id"):
            load_catalog(self.write_catalog(data), root=self.tmp_path)

    def test_load_catalog_rejects_missing_start_script(self):
        self.make_source_tree()
        data = valid_catalog()
        data["recipes"]["model-single"]["launch"]["start"] = "missing.sh"
        with self.assertRaisesRegex(CatalogError, "start"):
            load_catalog(self.write_catalog(data), root=self.tmp_path)


if __name__ == "__main__":
    unittest.main()
