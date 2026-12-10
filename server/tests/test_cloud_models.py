import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_models import CacheBusy, ModelCache, parse_registry


class ModelCacheTests(unittest.TestCase):
    def test_leases_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {}
            for name, char in [("a.pt", "IRONCLAD"), ("b.pt", "SILENT"), ("c.pt", "DEFECT")]:
                (root / name).write_bytes(name.encode())
                rows[name] = {"sha256": hashlib.sha256(name.encode()).hexdigest(), "character": char}
            registry = parse_registry(root, rows)
            loads = []
            def load(path):
                loads.append(path.name)
                return SimpleNamespace(effective_character=registry[path.name].character, is_dread=False)
            cache = ModelCache(registry, load, 2)
            a = cache.acquire("a.pt")
            self.assertIs(cache.acquire("a.pt"), a)
            self.assertEqual(loads, ["a.pt"])
            cache.acquire("b.pt")
            with self.assertRaises(CacheBusy):
                cache.acquire("c.pt")
            cache.release("a.pt")
            with self.assertRaises(CacheBusy):
                cache.acquire("c.pt")
            cache.release("a.pt")
            cache.acquire("c.pt")
            self.assertNotIn("a.pt", cache.entries)
            cache.release("b.pt")
            (root / "a.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "integrity"):
                cache.acquire("a.pt")

    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                parse_registry(tmp, {"../bad.pt": {}})


if __name__ == "__main__":
    unittest.main()
