import hashlib
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from cloud_admin import make_app
from cloud_models import ModelCache, parse_registry
from cloud_registry_admin import RegistryAdmin
from cloud_runtime import AccountDB, Runtime
from cloud_server import Accounts


class AdminTests(unittest.TestCase):
    def test_account_auth_persistence_and_api(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            original = "a" * 48
            hashes = {"alice": hashlib.sha256(original.encode()).hexdigest()}
            db = AccountDB(root/"db.sqlite3", hashes)
            server = SimpleNamespace(accounts=Accounts(hashes), runtime=Runtime(),
                                     inference=threading.Lock(), idle_seconds=120, max_games=4,
                                     max_connections=8)
            cache = SimpleNamespace(capacity=2, entries={}, registry={})
            admin_token = "b"*48
            digest = hashlib.sha256(admin_token.encode()).hexdigest()
            auth = {"Authorization": "Bearer "+admin_token}
            app = make_app(server, db, cache, digest)
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/users").status_code, 401)
                self.assertEqual(client.get("/api/dashboard", headers={"Authorization":"Bearer "+original}).status_code, 401)
                self.assertEqual(client.get("/api/dashboard", headers=auth).status_code, 200)
                new = client.post("/api/users", headers=auth, json={"name":"bob"})
                self.assertEqual(new.status_code, 201)
                first = new.json()["token"]
                self.assertEqual(server.accounts.authenticate(first), "bob")
                self.assertNotIn(first, client.get("/api/users", headers=auth).text)
                self.assertNotIn("digest", client.get("/api/users", headers=auth).text)
                self.assertEqual(client.post("/api/users", headers=auth,json={"name":"bob"}).status_code,409)
                second = client.post("/api/users/bob/rotate",headers=auth).json()["token"]
                self.assertIsNone(server.accounts.authenticate(first))
                self.assertEqual(server.accounts.authenticate(second),"bob")
                self.assertEqual(client.put("/api/users/bob",headers=auth,json={"enabled":False}).status_code,200)
                self.assertIsNone(server.accounts.authenticate(second))
                self.assertEqual(len(client.get("/api/models/official",headers=auth).json()),6)
            restored = AccountDB(root/"db.sqlite3",hashes)
            self.assertEqual(restored.rows()["bob"]["enabled"],0)

    def test_registry_changes_and_active_protection(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            first=root/"first.pt"
            first.write_bytes(b"first")
            def row(content, character):
                return {"sha256":hashlib.sha256(content).hexdigest(),"character":character}
            registry=parse_registry(root,{"first.pt":row(b"first","SILENT")})
            cache=ModelCache(registry,lambda p:SimpleNamespace(
                effective_character="SILENT" if p.name=="first.pt" else "IRONCLAD",is_dread=False),2)
            manager=RegistryAdmin(root,root/"models.json",cache,threading.Lock(),"first.pt")
            staged=root/"staged"
            staged.write_bytes(b"second")
            manager.add("second.pt",row(b"second","IRONCLAD"),staged)
            self.assertIn("second.pt",registry)
            cache.acquire("second.pt")
            with self.assertRaises(RuntimeError):
                manager.delete("second.pt")
            cache.release("second.pt")
            manager.delete("second.pt")
            self.assertFalse((root/"second.pt").exists())
            with self.assertRaises(ValueError):
                manager.delete("first.pt")
