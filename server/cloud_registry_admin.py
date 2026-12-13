"""Operator-controlled model registry mutations, never exposed to game clients."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading

from cloud_models import parse_registry


class RegistryAdmin:
    def __init__(self, root, manifest, cache, inference_lock, default):
        self.root = Path(root).resolve()
        self.manifest = Path(manifest)
        self.cache = cache
        self.inference = inference_lock
        self.default = default
        self.changes = threading.Lock()

    def _persist(self):
        rows = {name: {"sha256": spec.sha256, "character": spec.character,
                       "is_dread": spec.is_dread}
                for name, spec in self.cache.registry.items()}
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self.manifest.parent, delete=False) as f:
                temp = Path(f.name)
                json.dump(rows, f, indent=2)
                f.flush()
            temp.replace(self.manifest)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def add(self, name, row, staged):
        # The staged file lives on the same volume, so promotion is atomic.
        with self.changes:
            target = self.root / name
            if Path(name).name != name or target.is_symlink() or target.exists():
                raise ValueError("model filename unavailable")
            if not self.inference.acquire(timeout=1):
                raise RuntimeError("inference busy")
            try:
                staged.replace(target)
                try:
                    spec = parse_registry(self.root, {name: row})[name]
                    self.cache.registry[name] = spec
                    self.cache.acquire(name)  # actual safe load, vocabulary, encoder and metadata validation
                    self.cache.release(name)
                    self._persist()
                except BaseException:
                    self.cache.entries.pop(name, None)
                    self.cache.registry.pop(name, None)
                    target.unlink(missing_ok=True)
                    raise
            finally:
                self.inference.release()

    def delete(self, name):
        with self.changes:
            if not self.inference.acquire(timeout=1):
                raise RuntimeError("inference busy")
            try:
                if name == self.default:
                    raise ValueError("default model cannot be removed")
                if name not in self.cache.registry:
                    raise KeyError(name)
                if name in self.cache.entries and self.cache.entries[name][1]:
                    raise RuntimeError("model still leased")
                spec = self.cache.registry.pop(name)
                self.cache.entries.pop(name, None)
                try:
                    self._persist()
                except BaseException:
                    self.cache.registry[name] = spec
                    raise
                spec.path.unlink(missing_ok=True)
            finally:
                self.inference.release()
