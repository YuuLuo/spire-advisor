"""Opt-in real official checkpoint test; no game save or game process required."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import unittest
import weakref

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_models import ModelCache, parse_registry, engine_factory
from cloud_server import Accounts, CloudServer
from infer import AdvisorEngine, load_model
from protocol import encode_request, read_message, write_message
from test_server import _pack_obs_frame

ROOT = Path(__file__).resolve().parents[2]
IRON = "IRONCLAD-S49-v41954-ema.pt"
SILENT = "SILENT-S35v3-v133333-ema.pt"
MANIFEST = {
    IRON: {"character": "IRONCLAD", "sha256": "7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686"},
    SILENT: {"character": "SILENT", "sha256": "b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc"},
}


@unittest.skipUnless(os.environ.get("SPIRE_REAL_MODEL_TEST") == "1" or all(
    (ROOT / "models" / name).is_file() for name in MANIFEST), "official model assets required")
@unittest.skipUnless(shutil.which("openssl"), "openssl required")
class RealCloudTest(unittest.TestCase):
    def test_single_slot_unloads_before_auto_loading(self):
        torch.set_num_threads(1)
        registry = parse_registry(ROOT / "models", MANIFEST)
        previous = []
        def loader(path):
            if previous:
                self.assertIsNone(previous[-1](), "old LoadedModel retained during loading")
            model = load_model(path, device=torch.device("cpu"))
            previous.append(weakref.ref(model))
            return model
        cache = ModelCache(registry, loader, 1)
        engine = engine_factory(cache, SILENT)()
        try:
            self.assertEqual(engine.selection_mode, "auto")
            vocab, catalog = engine.model.vocab, engine.model.catalog
            for i, role in enumerate(("IRONCLAD", "SILENT", "IRONCLAD", "SILENT")):
                public = role == "IRONCLAD"
                frame = _pack_obs_frame(vocab_hash=vocab.hash, catalog_hash=catalog.hash,
                    seats=[(0, vocab.id("character", role), 0)], map_nodes=1, step_id=0,
                    include_forecast=True, include_calc=True, include_struct_ref=public,
                    include_public_v2=public)
                result = engine.infer(req_id=i+1, game=str(i), frame_bytes=frame)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["model_character"], role)
                self.assertEqual(len(cache.entries), 1)
            self.assertEqual(len(previous), 5)
        finally:
            engine.close()

    def test_tls_two_roles_and_local_parity(self):
        import tempfile
        torch.set_num_threads(1)
        registry = parse_registry(ROOT / "models", MANIFEST)
        cache = ModelCache(registry, lambda p: load_model(p, device=torch.device("cpu")), 2)
        factory = engine_factory(cache, SILENT)
        first = cache.acquire(SILENT)
        cache.release(SILENT)
        vocab, catalog = first.vocab, first.catalog

        def frame(char, step, public=False):
            return _pack_obs_frame(vocab_hash=vocab.hash, catalog_hash=catalog.hash,
                seats=[(0, vocab.id("character", char), 0)], map_nodes=1, step_id=step,
                include_forecast=True, include_calc=True, include_struct_ref=public,
                include_public_v2=public)

        def compare(remote, local):
            self.assertTrue(remote["ok"], remote)
            self.assertTrue(local["ok"], local)
            self.assertEqual(remote["model_file"], local["model_file"])
            self.assertEqual(remote["reset_flags"], local["reset_flags"])
            self.assertEqual(remote["actions"][0]["row"], local["actions"][0]["row"])
            for key in ("pwin", "value", "floors_pred", "hp_pred"):
                np.testing.assert_allclose(remote[key], local[key], rtol=1e-5, atol=1e-6)
            for a, b in zip(remote["actions"], local["actions"], strict=True):
                self.assertEqual(a["row"], b["row"])
                np.testing.assert_allclose(a["prob"], b["prob"], rtol=1e-5, atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            cert, key = Path(tmp)/"cert.pem", Path(tmp)/"key.pem"
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-days", "1", "-subj", "/CN=localhost", "-keyout", str(key), "-out", str(cert)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            client_context = ssl.create_default_context(cafile=str(cert))
            tokens = {"a": "a"*48, "b": "b"*48}
            accounts = Accounts({k: hashlib.sha256(v.encode()).hexdigest() for k,v in tokens.items()})
            with CloudServer(("127.0.0.1", 0), context, accounts, factory, registry) as server:
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                def connect():
                    return client_context.wrap_socket(socket.create_connection(server.server_address, timeout=30),
                                                      server_hostname="localhost")
                def call(sock, header, data=b""):
                    write_message(sock, encode_request(header, data))
                    return json.loads(read_message(sock))
                def infer(sock, ident, data):
                    return call(sock, {"op":"infer", "game":"same-game", "id":ident}, data)
                try:
                    with connect() as a, connect() as b:
                        self.assertTrue(call(a, {"op":"hello","token":tokens["a"]})["ok"])
                        self.assertTrue(call(b, {"op":"hello","token":tokens["b"]})["ok"])
                        # The first Ironclad observation negotiates the newer encoder.
                        mismatch = infer(a, 1, frame("IRONCLAD", 0))
                        self.assertEqual(mismatch["error"], "reset_flags_mismatch")
                        self.assertEqual(mismatch["reset_flags"], 16775963)
                        started = time.perf_counter()
                        ra = infer(a, 2, frame("IRONCLAD", 0, True))
                        ta = (time.perf_counter()-started)*1000
                        started = time.perf_counter()
                        rb = infer(b, 1, frame("SILENT", 0))
                        tb = (time.perf_counter()-started)*1000
                        self.assertEqual(ra["model_character"], "IRONCLAD")
                        self.assertEqual(rb["model_character"], "SILENT")
                        self.assertEqual(call(a, {"op":"hello"})["model_file"], IRON)
                        self.assertEqual(call(b, {"op":"hello"})["model_file"], SILENT)
                        # Independently constructed local engines use the same algorithm and weights.
                        with server.inference:
                            ma = cache.acquire(IRON)
                            mb = cache.acquire(SILENT)
                            try:
                                ea, eb = AdvisorEngine.from_loaded_model(ma), AdvisorEngine.from_loaded_model(mb)
                                la = ea.infer(req_id=2, game="local", frame_bytes=frame("IRONCLAD",0,True))
                                lb = eb.infer(req_id=1, game="local", frame_bytes=frame("SILENT",0))
                                compare(ra, la)
                                compare(rb, lb)
                            finally:
                                cache.release(IRON)
                                cache.release(SILENT)
                        self.assertTrue(call(a, {"op":"reset","game":"same-game"})["ok"])
                        self.assertTrue(infer(b, 2, frame("SILENT",0))["ok"])
                        print(f"real loopback TLS latency ms: ironclad={ta:.1f} silent={tb:.1f}")
                finally:
                    server.shutdown()
                    worker.join(timeout=5)
