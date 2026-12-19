import json
import os
import tempfile
import unittest
from pathlib import Path

from prepare_hand_dataset import (
    CACHE_VERSION,
    _cached_crops,
    _source_fingerprint,
)


class CachedHandCropTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_root = self.root / "source"
        self.output_root = self.root / "crops"
        self.manifest_path = self.output_root / "manifest.json"
        self.source_root.mkdir()
        self.output_root.mkdir()
        self.source_images = {}
        for label in ("A", "B"):
            source_class = self.source_root / label
            crop_class = self.output_root / label
            source_class.mkdir()
            crop_class.mkdir()
            source = source_class / f"{label}1.jpg"
            source.write_bytes(b"source")
            crop = crop_class / f"{label}1.jpg"
            crop.write_bytes(b"crop")
            self.source_images[label] = [source]
        self.fingerprints = {
            name: _source_fingerprint(paths)
            for name, paths in self.source_images.items()
        }
        self._write_manifest()

    def tearDown(self):
        self.temporary.cleanup()

    def _write_manifest(self, version=CACHE_VERSION):
        self.manifest_path.write_text(
            json.dumps({
                "version": version,
                "source_fingerprints": self.fingerprints,
                "detected_counts": {"A": 1, "B": 1},
            }),
            encoding="utf-8",
        )

    def test_changed_class_invalidates_only_that_class(self):
        added = self.source_root / "A" / "A2.jpg"
        added.write_bytes(b"new source")
        changed_sources = dict(self.source_images)
        changed_sources["A"] = [*changed_sources["A"], added]
        changed_fingerprints = {
            name: _source_fingerprint(paths)
            for name, paths in changed_sources.items()
        }

        cached = _cached_crops(
            changed_sources,
            self.output_root,
            self.manifest_path,
            changed_fingerprints,
        )

        self.assertEqual(set(cached), {"B"})

    def test_old_cache_version_requires_full_rebuild(self):
        self._write_manifest(version=CACHE_VERSION - 1)

        cached = _cached_crops(
            self.source_images,
            self.output_root,
            self.manifest_path,
            self.fingerprints,
        )

        self.assertIsNone(cached)

    def test_change_to_older_file_invalidates_class_fingerprint(self):
        older = self.source_root / "A" / "A0.jpg"
        newer = self.source_root / "A" / "A2.jpg"
        older.write_bytes(b"first")
        newer.write_bytes(b"second")
        os.utime(older, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        os.utime(newer, ns=(1_710_000_000_000_000_000, 1_710_000_000_000_000_000))
        before = _source_fingerprint([older, newer])

        # Preserve size and keep the file older than the newest image. The old
        # aggregate count/size/latest-time fingerprint missed this edit.
        older.write_bytes(b"other")
        os.utime(older, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))
        after = _source_fingerprint([older, newer])

        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
