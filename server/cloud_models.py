"""Trusted model registry and bounded, lease-aware shared model cache."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import hashlib
import hmac
from pathlib import Path
import re


@dataclass(frozen=True)
class ModelSpec:
    path: Path
    sha256: str
    character: str
    is_dread: bool = False


def parse_registry(root, rows):
    root = Path(root).resolve()
    registry = {}
    characters = {"IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"}
    for name, item in rows.items():
        if not isinstance(name, str) or Path(name).name != name or not re.fullmatch(r"[A-Za-z0-9_.-]+\.pt", name):
            raise ValueError("invalid model filename")
        candidate = root / name
        if candidate.is_symlink():
            raise ValueError("symlink checkpoints are not allowed")
        path = candidate.resolve(strict=True)
        digest = item["sha256"]
        character = item["character"]
        dread = item.get("is_dread", False)
        if (path.parent != root or not path.is_file() or not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest)
                or character not in characters or type(dread) is not bool):
            raise ValueError("invalid model manifest entry")
        registry[name] = ModelSpec(path, digest, character, dread)
    if not registry:
        raise ValueError("empty model registry")
    return registry


class CacheBusy(RuntimeError):
    pass


class ModelCache:
    """Caller serializes all accesses and inference with the same lock."""
    def __init__(self, registry, loader, capacity):
        if not 1 <= capacity <= 12:
            raise ValueError("invalid cache capacity")
        self.registry = registry
        self.loader = loader
        self.capacity = capacity
        self.entries = OrderedDict()

    def acquire(self, name):
        spec = self.registry[name]
        if name in self.entries:
            model, leases = self.entries.pop(name)
            self.entries[name] = (model, leases + 1)
            return model
        while len(self.entries) >= self.capacity:
            victim = next((k for k, (_, n) in self.entries.items() if n == 0), None)
            if victim is None:
                raise CacheBusy("all model slots leased")
            del self.entries[victim]
        digest = hashlib.sha256()
        with spec.path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if not hmac.compare_digest(digest.hexdigest(), spec.sha256):
            raise ValueError("checkpoint integrity check failed")
        model = self.loader(spec.path)
        if model.effective_character != spec.character or bool(model.is_dread) != spec.is_dread:
            raise ValueError("checkpoint character or mode mismatch")
        self.entries[name] = (model, 1)
        return model

    def release(self, name):
        model, leases = self.entries[name]
        if leases < 1:
            raise RuntimeError("unbalanced model lease")
        self.entries[name] = (model, leases - 1)

    def unload(self, name):
        """Evict an unleased model before allocating a replacement."""
        if self.entries[name][1]:
            raise CacheBusy("model is still in use")
        del self.entries[name]
        gc.collect()

    def maps(self):
        standard, dread = {}, {}
        for name, spec in self.registry.items():
            (dread if spec.is_dread else standard)[spec.character] = spec.path
        return ({**dread, **standard}, {**standard, **dread})


def engine_factory(cache, default):
    from infer import AdvisorEngine, parse_frame
    from ux_guard import UXGuard
    from infer import schema_mod

    class CloudEngine(AdvisorEngine):
        def _target_for_frame(self, frame_bytes, game_mode):
            # Do not retain LoadedModel references across reload_model().
            frame = parse_frame(frame_bytes)
            if not frame.is_obs or frame.elided or frame.n_actions <= 0:
                raise ValueError("invalid observation")
            if frame.vocab_hash not in self.model.accepted_vocab_hashes:
                raise ValueError("unknown observation vocabulary")
            role = self._extract_frame_character(frame, self.model.vocab)
            dread = self._extract_frame_is_dread(frame, self.model.vocab, header_game_mode=game_mode)
            if role is None:
                return role, None
            candidates = [(name, spec) for name, spec in cache.registry.items()
                          if spec.character == role and (dread is None or spec.is_dread == dread)]
            name = next((n for n, spec in candidates if not spec.is_dread), None)
            return role, name or (candidates[0][0] if candidates else None)

        def infer(self, **kwargs):
            if self.model is None:
                try:
                    self.model = cache.acquire(default)
                    self._lease = default
                    self.ux_guard = UXGuard(self.model.vocab, schema_mod)
                except Exception:
                    return {"ok": False, "id": kwargs["req_id"], "error": "model_unavailable"}
            if self.selection_mode == "auto":
                role, target = self._target_for_frame(kwargs["frame_bytes"], kwargs.get("game_mode"))
                if role is not None and target is None:
                    return {"ok": False, "id": kwargs["req_id"], "error": "model_not_available"}
                if target is not None and target != self._lease:
                    try:
                        self.reload_model(target)
                    except CacheBusy:
                        return {"ok": False, "id": kwargs["req_id"], "error": "model_busy"}
                    except Exception:
                        return {"ok": False, "id": kwargs["req_id"], "error": "model_unavailable"}
            return super().infer(**kwargs)

        def refresh_character_ckpts(self, **kwargs):
            self.char_ckpts, self.dread_char_ckpts = cache.maps()
            return False

        def _discover_available_model_entries(self, *, refresh=False):
            return [(spec.path, {
                "id": name, "file": name, "stem": spec.path.stem,
                "character": spec.character, "is_dread": spec.is_dread,
                "active": name == self._lease, "failed": False,
            }) for name, spec in cache.registry.items()]

        def reload_model(self, ckpt, *, weights="ema", rules_mode=None):
            target, name = self._resolve_allowed_ckpt(ckpt, allow_stem=False, refresh=False)
            if name not in cache.registry or target != cache.registry[name].path or weights != "ema":
                raise ValueError("model not allowed")
            old = self._lease
            if old != name:
                if cache.capacity == 1:
                    if cache.entries[old][1] != 1:
                        raise CacheBusy("other sessions are using the loaded model")
                    self.games.clear()
                    self.model = None
                    self.ux_guard = None
                    self._lease = None
                    cache.release(old)
                    cache.unload(old)
                    failed = False
                    try:
                        new_model = cache.acquire(name)
                        guard = UXGuard(new_model.vocab, schema_mod)
                    except Exception:
                        failed = True
                    if failed:
                        # Leave the exception scope before allocating again so
                        # its traceback cannot retain failed model tensors.
                        if name in cache.entries:
                            cache.release(name)
                            del new_model
                            cache.unload(name)
                        self.model = cache.acquire(old)
                        self._lease = old
                        self.ux_guard = UXGuard(self.model.vocab, schema_mod)
                        raise ValueError("model switch failed")
                else:
                    new_model = cache.acquire(name)
                    try:
                        guard = UXGuard(new_model.vocab, schema_mod)
                    except BaseException:
                        cache.release(name)
                        raise
                if cache.capacity != 1:
                    cache.release(old)
                self.model = new_model
                self.ux_guard = guard
                self.games.clear()
                self._lease = name
            if self.selection_mode == "manual":
                self.selected_model = name
            return self.hello()

        def close(self):
            if self._lease is not None:
                cache.release(self._lease)
                self._lease = None
                self.model = None
                self.games.clear()

    def create():
        # Reuse the resident model when possible (personal one-slot mode).
        initial = next(iter(cache.entries), default) if cache.capacity == 1 else default
        model = cache.acquire(initial)
        try:
            standard, dread = cache.maps()
            engine = CloudEngine.from_loaded_model(model, char_ckpts=standard,
                dread_char_ckpts=dread, allow_auto_switch=True)
            engine._lease = initial
            return engine
        except BaseException:
            cache.release(initial)
            raise
    return create
