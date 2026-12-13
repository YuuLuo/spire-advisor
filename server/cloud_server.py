"""Authenticated TLS transport for the original SpireAdvisor engine.

Trusted, manifest-selected checkpoints shared by isolated connection-local
engines. No client-controlled checkpoint loading.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from contextlib import nullcontext
import logging
import os
import socket
import socketserver
import ssl
import threading
import time
from pathlib import Path

from protocol import decode_request, encode_response, read_message, write_message, WireError
from cloud_runtime import Runtime
from cloud_resume import ResumeStore

LOG = logging.getLogger("spire.cloud")
OPS = frozenset(("hello", "infer", "reset", "list_models", "select_model"))
MAX_REQUEST = 512 * 1024


class DeadlineReader:
    def __init__(self, sock, seconds):
        self.sock = sock
        self.deadline = time.monotonic() + seconds

    def recv_into(self, buf):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("message deadline")
        self.sock.settimeout(remaining)
        return self.sock.recv_into(buf)


class Accounts:
    """Fixed account configuration; hashes only, no raw tokens retained."""
    def __init__(self, hashes, connections=2, rate=15, burst=30):
        if not hashes or not all(isinstance(k, str) and k and
                                 isinstance(v, str) and len(v) == 64 and
                                 all(c in "0123456789abcdef" for c in v)
                                 for k, v in hashes.items()):
            raise ValueError("invalid account SHA-256 configuration")
        if len(set(hashes.values())) != len(hashes):
            raise ValueError("duplicate account credential")
        self.hashes = dict(hashes)
        self.limit = connections
        self.rate = rate
        self.burst = burst
        self.lock = threading.Lock()
        self.active = {}
        self.buckets = {}
        self.rules = {name: (True, connections, rate, burst) for name in hashes}

    def reload(self, rows):
        with self.lock:
            self.hashes = {name: row["digest"] for name,row in rows.items()}
            self.rules = {name: (bool(row["enabled"]), row["connections"], row["rate"], row["burst"])
                          for name,row in rows.items()}
            self.buckets.clear()

    def enabled(self, account):
        with self.lock:
            return self.rules.get(account, (False,0,0,0))[0]

    def valid_session(self, account, digest):
        with self.lock:
            expected = self.hashes.get(account)
            return bool(expected and self.rules[account][0] and hmac.compare_digest(expected, digest))

    def authenticate(self, token):
        if not isinstance(token, str) or not 32 <= len(token) <= 512:
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        match = None
        with self.lock:
            for name, expected in self.hashes.items():
                if hmac.compare_digest(digest, expected) and self.rules[name][0]:
                    match = name
        return match

    def enter(self, account):
        with self.lock:
            count = self.active.get(account, 0)
            enabled, limit, _, _ = self.rules.get(account, (False,0,0,0))
            if not enabled or count >= limit:
                return False
            self.active[account] = count + 1
            return True

    def leave(self, account):
        with self.lock:
            self.active[account] -= 1

    def consume(self, account):
        with self.lock:
            now = time.monotonic()
            enabled, _, rate, burst = self.rules.get(account, (False,0,0,0))
            if not enabled:
                return False
            credits, last = self.buckets.get(account, (burst, now))
            credits = min(burst, credits + (now - last) * rate)
            allowed = credits >= 1
            self.buckets[account] = (credits - int(allowed), now)
            return allowed


class CloudServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, context, accounts, engine_factory,
                 model_id, max_connections=8, idle_seconds=120, max_games=4, legacy=False,
                 resume_capacity=2, resume_ttl=30):
        self.context = context
        self.accounts = accounts
        self.engine_factory = engine_factory
        self.model_ids = {model_id} if isinstance(model_id, str) else model_id
        self.idle_seconds = idle_seconds
        self.max_games = max_games
        self.max_connections = max_connections
        self.legacy = legacy
        self.resumes = ResumeStore(resume_capacity, resume_ttl)
        self.runtime = Runtime()
        self.slots = threading.BoundedSemaphore(max_connections)
        # Serialize all accesses to the shared LoadedModel, including lazy caches.
        self.inference = threading.Lock()
        super().__init__(address, Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        LOG.warning("connection failed")

    def service_actions(self):
        if self.inference.acquire(blocking=False):
            try:
                self.resumes.expire(self.accounts.valid_session)
            finally:
                self.inference.release()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        account = None
        engine = None
        session = None
        resume_id = None
        digest = ""
        handshake_ok = False
        try:
            self.request.settimeout(8)
            with (nullcontext(self.request) if server.legacy else
                  server.context.wrap_socket(self.request, server_side=True)) as sock:
                def receive(seconds):
                    raw = read_message(DeadlineReader(sock, seconds), max_bytes=MAX_REQUEST)
                    return None if raw is None else decode_request(raw)

                def send(result):
                    sock.settimeout(10)
                    write_message(sock, encode_response(result))

                first = receive(8)
                if first is None:
                    return
                header, frame = first
                credential = header.pop("token", None)
                candidate = "private-legacy" if server.legacy else server.accounts.authenticate(credential)
                digest = hashlib.sha256(credential.encode()).hexdigest() if isinstance(credential, str) else ""
                del credential
                if header.get("op") != "hello" or frame or candidate is None:
                    send({"ok": False, "error": "authentication_failed"})
                    return
                if not server.accounts.enter(candidate):
                    send({"ok": False, "error": "connection_limit"})
                    return
                account = candidate
                session = server.runtime.open(account, sock)
                if not server.inference.acquire(timeout=5):
                    send({"ok": False, "error": "server_busy"})
                    return
                try:
                    server.resumes.expire(server.accounts.valid_session)
                    if not server.legacy and header.get("resume") is True:
                        engine = server.resumes.take(header.get("session_id"), account, digest)
                        resume_id = server.resumes.new_id()
                    resumed = engine is not None
                    if engine is None:
                        engine = server.engine_factory()
                    hello = engine.handle_request(header, frame)
                    if resume_id is not None:
                        hello.update(session_id=resume_id, session_resumed=resumed)
                except Exception:
                    hello = {"ok": False, "error": "model_unavailable"}
                finally:
                    server.inference.release()
                send(hello)
                if not hello.get("ok"):
                    return
                handshake_ok = True
                server.runtime.update(session, hello)
                while True:
                    item = receive(server.idle_seconds)
                    if item is None:
                        return
                    header, frame = item
                    op = header.get("op")
                    req_id = header.get("id")
                    if not (server.accounts.enabled(account) if server.legacy else
                            server.accounts.valid_session(account, digest)):
                        return

                    def error(code):
                        result = {"ok": False, "error": code}
                        if type(req_id) is int:
                            result["id"] = req_id
                        send(result)

                    if not server.accounts.consume(account):
                        error("rate_limit")
                        continue
                    if not isinstance(op, str) or op not in OPS:
                        error("operation_not_allowed")
                        continue
                    if op == "select_model":
                        selector = header.get("model")
                        if not isinstance(selector, str) or (selector != "auto" and selector not in server.model_ids):
                            error("model_not_available")
                            continue
                    if op in ("infer", "reset"):
                        game = header.get("game")
                        if not isinstance(game, str) or not 1 <= len(game) <= 128:
                            error("invalid_game")
                            continue
                        if (op == "infer" and server.max_games != 1 and
                                game not in engine.games and len(engine.games) >= server.max_games):
                            error("game_limit")
                            continue
                    if not server.inference.acquire(timeout=5):
                        error("server_busy")
                        continue
                    started = time.monotonic()
                    try:
                        if op == "infer" and server.max_games == 1 and game not in engine.games:
                            engine.games.clear()
                        result = engine.handle_request(header, frame)
                    except Exception:
                        result = {"ok": False, "error": "request_failed"}
                        if type(req_id) is int:
                            result["id"] = req_id
                    finally:
                        server.inference.release()
                    if op == "infer":
                        elapsed = (time.monotonic()-started)*1000
                        server.runtime.record(elapsed, bool(result.get("ok")))
                        LOG.info("infer duration_ms=%.1f ok=%s", elapsed,
                                 bool(result.get("ok")))
                        if not result.get("ok"):
                            server.runtime.event("inference_error", str(result.get("error", "request_failed"))[:64]
                                if result.get("error") in ("reset_flags_mismatch", "request_failed") else "inference_failed")
                    server.runtime.update(session, result)
                    send(result)
        except (OSError, WireError, ValueError, RecursionError):
            LOG.info("connection closed")
        finally:
            if session is not None:
                server.runtime.close(session)
            if engine is not None and hasattr(engine, "close"):
                with server.inference:
                    if handshake_ok and resume_id is not None and server.accounts.valid_session(account, digest):
                        server.resumes.put(resume_id, account, digest, engine)
                    else:
                        engine.close()
            if account is not None:
                server.accounts.leave(account)


def main():
    import torch
    from infer import load_model
    from cloud_models import ModelCache, parse_registry, engine_factory

    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(os.environ.get("SPIRE_MODELS_DIR", "/models")).resolve()
    name = os.environ["SPIRE_MODEL"]
    manifest = json.loads(Path(os.environ["SPIRE_MODEL_MANIFEST"]).read_text())
    registry = parse_registry(root, manifest)
    if name not in registry:
        raise ValueError("default model not in manifest")
    bootstrap = json.loads(Path(os.environ["SPIRE_ACCOUNTS_FILE"]).read_text())
    accounts = Accounts(bootstrap)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(os.environ["SPIRE_TLS_CERT"], os.environ["SPIRE_TLS_KEY"])
    cache = ModelCache(registry, lambda path: load_model(path, device=torch.device("cpu"), weights="ema"),
                       int(os.environ.get("SPIRE_CACHE_MODELS", "2")))
    cache.acquire(name)
    cache.release(name)
    factory = engine_factory(cache, name)

    with CloudServer(("0.0.0.0", int(os.environ.get("SPIRE_PORT", "7091"))),
                     context, accounts, factory, registry,
                     max_connections=int(os.environ.get("SPIRE_MAX_CONNECTIONS", "8")),
                     idle_seconds=int(os.environ.get("SPIRE_IDLE_SECONDS", "120")),
                     max_games=int(os.environ.get("SPIRE_MAX_GAMES", "4")),
                     resume_capacity=0 if cache.capacity == 1 else 2) as server:
        if os.environ.get("SPIRE_ADMIN_HASH_FILE"):
            from cloud_runtime import AccountDB
            from cloud_admin import start_admin
            db = AccountDB(os.environ.get("SPIRE_DB", "/data/cloud.sqlite3"), bootstrap)
            accounts.reload(db.rows())
            from cloud_registry_admin import RegistryAdmin
            manager = RegistryAdmin(root, os.environ["SPIRE_MODEL_MANIFEST"], cache, server.inference, name)
            start_admin(server, db, cache, manager)
        legacy = None
        if os.environ.get("SPIRE_LEGACY_ENABLED") == "1":
            import ipaddress
            addr = ipaddress.ip_address(os.environ["SPIRE_LEGACY_BIND_IP"])
            approved = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
                        "100.64.0.0/10", "127.0.0.0/8", "fc00::/7", "::1/128")
            if not any(addr in ipaddress.ip_network(network) for network in approved):
                raise ValueError("legacy requires an explicitly private/VPN bind IP")
            legacy = CloudServer(("0.0.0.0", 47800), None,
                Accounts({"private-legacy": "0"*64}, connections=2), factory, registry,
                max_connections=2, legacy=True, resume_capacity=0)
            legacy.inference = server.inference
            legacy.runtime = server.runtime
            threading.Thread(target=legacy.serve_forever, daemon=True).start()
        LOG.info("TLS inference ready")
        try:
            server.serve_forever()
        finally:
            if legacy is not None:
                legacy.shutdown()
                legacy.server_close()
            with server.inference:
                server.resumes.clear()


if __name__ == "__main__":
    main()
