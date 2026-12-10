"""Transport policy tests (no model or torch dependency)."""
import hashlib
import json
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_server import Accounts, CloudServer, DeadlineReader
from protocol import encode_request, read_message, write_message


class AccountsTests(unittest.TestCase):
    def setUp(self):
        self.token = "a" * 48
        self.accounts = Accounts({"alice": hashlib.sha256(self.token.encode()).hexdigest()},
                                 connections=1, rate=0, burst=2)

    def test_authentication_and_connection_limit(self):
        self.assertEqual(self.accounts.authenticate(self.token), "alice")
        self.assertIsNone(self.accounts.authenticate("b" * 48))
        self.assertIsNone(self.accounts.authenticate(None))
        self.assertTrue(self.accounts.enter("alice"))
        self.assertFalse(self.accounts.enter("alice"))
        self.accounts.leave("alice")
        self.assertTrue(self.accounts.enter("alice"))

    def test_account_rate_limit(self):
        self.assertTrue(self.accounts.consume("alice"))
        self.assertTrue(self.accounts.consume("alice"))
        self.assertFalse(self.accounts.consume("alice"))

    def test_duplicate_credentials(self):
        digest = hashlib.sha256(self.token.encode()).hexdigest()
        with self.assertRaises(ValueError):
            Accounts({"alice": digest, "bob": digest})

    def test_expired_deadline(self):
        with self.assertRaises(TimeoutError):
            DeadlineReader(None, -1).recv_into(bytearray(4))


class FakeEngine:
    def __init__(self):
        self.games = {}

    def close(self):
        self.games.clear()

    def handle_request(self, header, frame):
        op = header["op"]
        if op == "infer":
            game = header["game"]
            self.games[game] = self.games.get(game, 0) + 1
            return {"ok": True, "count": self.games[game]}
        if op == "reset":
            self.games.pop(header["game"], None)
        return {"ok": True}


@unittest.skipUnless(shutil.which("openssl"), "openssl required for TLS integration test")
class TransportTests(unittest.TestCase):
    def test_tls_auth_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = Path(tmp)/"cert.pem", Path(tmp)/"key.pem"
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                            "-days", "1", "-subj", "/CN=localhost",
                            "-keyout", str(key), "-out", str(cert)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_context.load_cert_chain(cert, key)
            client_context = ssl.create_default_context(cafile=str(cert))
            tokens = {"alice": "a"*48, "bob": "b"*48}
            hashes = {name: hashlib.sha256(token.encode()).hexdigest()
                      for name, token in tokens.items()}
            with CloudServer(("127.0.0.1", 0), server_context, Accounts(hashes),
                             FakeEngine, "model.pt", max_games=1) as server:
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()

                def connect():
                    return client_context.wrap_socket(
                        socket.create_connection(server.server_address, timeout=3),
                        server_hostname="localhost")

                def call(sock, **header):
                    write_message(sock, encode_request(header))
                    return json.loads(read_message(sock))

                try:
                    with connect() as denied:
                        self.assertEqual(call(denied, op="hello", token="bad")["error"],
                                         "authentication_failed")
                    with connect() as alice, connect() as bob:
                        self.assertTrue(call(alice, op="hello", token=tokens["alice"])["ok"])
                        self.assertTrue(call(bob, op="hello", token=tokens["bob"])["ok"])
                        self.assertEqual(call(alice, op="infer", game="same", id=1)["count"], 1)
                        self.assertEqual(call(alice, op="infer", game="same", id=2)["count"], 2)
                        self.assertEqual(call(bob, op="infer", game="same", id=1)["count"], 1)
                        self.assertEqual(call(alice, op="reload", ckpt="/etc/passwd")["error"],
                                         "operation_not_allowed")
                        self.assertEqual(call(alice, op="select_model", model="../bad.pt")["error"],
                                         "model_not_available")
                        self.assertEqual(call(alice, op="infer", game="other", id=3)["count"], 1)
                        self.assertEqual(call(alice, op="infer", game="same", id=4)["count"], 1)
                        self.assertTrue(call(alice, op="reset", game="same")["ok"])
                        self.assertEqual(call(bob, op="infer", game="same", id=2)["count"], 2)
                finally:
                    server.shutdown()
                    worker.join(timeout=3)

    def test_resume_store_binding_and_expiration(self):
        from cloud_resume import ResumeStore
        store = ResumeStore(capacity=1, ttl=1)
        engine = FakeEngine()
        engine.games["test"] = 1
        ident = store.new_id()
        store.put(ident, "alice", "a"*64, engine)
        self.assertIsNone(store.take(ident, "bob", "a"*64))
        self.assertIsNone(store.take(ident, "alice", "b"*64))
        self.assertIs(store.take(ident, "alice", "a"*64), engine)
        store.put(ident, "alice", "a"*64, engine)
        store.expire(lambda account, digest: False)
        self.assertEqual(engine.games, {})
        self.assertEqual(len(store.entries), 0)

    def test_legacy_connection_isolation(self):
        accounts = Accounts({"private-legacy":"0"*64},connections=2)
        with CloudServer(("127.0.0.1",0),None,accounts,FakeEngine,"model.pt",
                         legacy=True,resume_capacity=0) as server:
            worker=threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            def call(sock, **header):
                write_message(sock,encode_request(header))
                return json.loads(read_message(sock))
            try:
                with socket.create_connection(server.server_address,timeout=3) as a, socket.create_connection(server.server_address,timeout=3) as b:
                    self.assertTrue(call(a,op="hello")["ok"])
                    self.assertTrue(call(b,op="hello")["ok"])
                    self.assertEqual(call(a,op="infer",game="same",id=1)["count"],1)
                    self.assertEqual(call(a,op="infer",game="same",id=2)["count"],2)
                    self.assertEqual(call(b,op="infer",game="same",id=1)["count"],1)
                    self.assertEqual(call(b,op="reload",ckpt="/etc/passwd")["error"],"operation_not_allowed")
                for _ in range(30):
                    if not server.runtime.list_sessions(): break
                    time.sleep(.01)
                self.assertEqual(server.runtime.list_sessions(),[])
            finally:
                server.shutdown()
                worker.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
