"""Small SQLite account database and bounded runtime telemetry."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import hashlib
import secrets
import socket
import sqlite3
import threading
import time


class Runtime:
    def __init__(self):
        self.lock = threading.RLock()
        self.sessions = {}
        self.samples = deque(maxlen=2048)
        self.events = deque(maxlen=512)
        self.total = self.success = 0
        self.started = time.time()

    def open(self, account, sock):
        ident = secrets.token_hex(12)
        with self.lock:
            self.sessions[ident] = {"account": account, "connected_at": time.time(),
                                    "model": None, "character": None, "socket": sock}
        return ident

    def update(self, ident, result):
        with self.lock:
            row = self.sessions.get(ident)
            if row:
                row["model"] = result.get("model_file", row["model"])
                row["character"] = result.get("model_character", row["character"])

    def close(self, ident):
        with self.lock:
            self.sessions.pop(ident, None)

    def disconnect(self, ident):
        with self.lock:
            row = self.sessions.get(ident)
            if not row:
                return False
            try:
                row["socket"].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return True

    def disconnect_account(self, account):
        with self.lock:
            for ident, row in list(self.sessions.items()):
                if row["account"] == account:
                    self.disconnect(ident)

    def list_sessions(self):
        with self.lock:
            return [{"id": ident, **{k:v for k,v in row.items() if k != "socket"}}
                    for ident, row in self.sessions.items()]

    def record(self, duration, ok):
        with self.lock:
            self.total += 1
            self.success += int(ok)
            self.samples.append(duration)

    def event(self, action, target):
        with self.lock:
            self.events.append({"time": time.time(), "action": action, "target": target})

    def snapshot(self):
        with self.lock:
            samples = sorted(self.samples)
            return {"online_connections": len(self.sessions),
                    "online_users": len({r["account"] for r in self.sessions.values()}),
                    "requests": self.total, "success": self.success,
                    "success_rate": self.success / self.total if self.total else None,
                    "mean_ms": sum(samples)/len(samples) if samples else None,
                    "p95_ms": samples[max(0, (len(samples)*95+99)//100-1)] if samples else None,
                    "uptime_seconds": int(time.time()-self.started)}


class AccountDB:
    """Store only high-entropy token hashes, never plaintext tokens."""
    def __init__(self, path, bootstrap):
        self.path = str(path)
        self.lock = threading.RLock()
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS accounts
                (name TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE,
                 enabled INTEGER NOT NULL, connections INTEGER NOT NULL,
                 rate INTEGER NOT NULL, burst INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS audit
                (id INTEGER PRIMARY KEY, at REAL NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL)""")
            for name, digest in bootstrap.items():
                db.execute("INSERT OR IGNORE INTO accounts VALUES (?, ?, 1, 2, 15, 30)", (name, digest))

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self):
        with self.lock, self._connect() as db:
            return {r["name"]: dict(r) for r in db.execute("SELECT * FROM accounts")}

    def list(self):
        return [{k:v for k,v in row.items() if k != "digest"} for row in self.rows().values()]

    def _audit(self, db, action, name):
        db.execute("INSERT INTO audit(at,action,target) VALUES(?,?,?)", (time.time(), action, name))
        db.execute("DELETE FROM audit WHERE id <= (SELECT COALESCE(MAX(id),0)-10000 FROM audit)")

    def create(self, name, connections, rate, burst):
        token = secrets.token_urlsafe(36)
        digest = hashlib.sha256(token.encode()).hexdigest()
        with self.lock, self._connect() as db:
            db.execute("INSERT INTO accounts VALUES (?, ?, 1, ?, ?, ?)",
                       (name, digest, connections, rate, burst))
            self._audit(db, "account_create", name)
        return token

    def update(self, name, enabled, connections, rate, burst):
        with self.lock, self._connect() as db:
            count = db.execute("UPDATE accounts SET enabled=?,connections=?,rate=?,burst=? WHERE name=?",
                               (int(enabled), connections, rate, burst, name)).rowcount
            if count:
                self._audit(db, "account_update", name)
            return bool(count)

    def rotate(self, name):
        token = secrets.token_urlsafe(36)
        digest = hashlib.sha256(token.encode()).hexdigest()
        with self.lock, self._connect() as db:
            if not db.execute("UPDATE accounts SET digest=? WHERE name=?", (digest,name)).rowcount:
                return None
            self._audit(db, "account_rotate", name)
        return token

    def audit(self):
        with self.lock, self._connect() as db:
            return [dict(r) for r in db.execute("SELECT at,action,target FROM audit ORDER BY id DESC LIMIT 200")]
