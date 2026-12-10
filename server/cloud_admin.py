"""Optional TLS administration API, served in the same process as inference.

The API is not exposed on a separate public port. An SNI gateway routes the
admin hostname to this listener. An independent administrator token is required.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import sys

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class Limits(BaseModel):
    enabled: bool = True
    connections: int = Field(default=2, ge=1, le=8)
    rate: int = Field(default=15, ge=1, le=60)
    burst: int = Field(default=30, ge=1, le=120)


class NewAccount(Limits):
    name: str = Field(min_length=1, max_length=48, pattern=r"^[a-zA-Z0-9_.-]+$")


def resource_snapshot(data_path):
    result = {"cpu_load_1m": None, "rss_bytes": None, "memory_limit_bytes": None,
              "disk_free_bytes": shutil.disk_usage(data_path).free}
    try:
        result["cpu_load_1m"] = os.getloadavg()[0]
    except OSError:
        pass
    try:
        result["rss_bytes"] = int(next(line.split()[1] for line in
            Path("/proc/self/status").read_text().splitlines() if line.startswith("VmRSS:"))) * 1024
    except (OSError, ValueError, StopIteration):
        pass
    try:
        result["memory_limit_bytes"] = int(Path("/sys/fs/cgroup/memory.max").read_text())
    except (OSError, ValueError):
        pass
    return result


def make_app(server, db, cache, digest, ui_dir=None, manager=None):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid administrator token digest")
    app = FastAPI(title="SpireAdvisor Cloud", docs_url=None, redoc_url=None, openapi_url=None)
    changes = threading.Lock()

    def admin(authorization: str | None = Header(default=None)):
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "administrator authentication required")
        token = authorization[7:]
        if not 32 <= len(token) <= 512 or not hmac.compare_digest(
                hashlib.sha256(token.encode()).hexdigest(), digest):
            raise HTTPException(401, "invalid administrator token")

    auth = [Depends(admin)]

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        return response

    @app.get("/healthz")
    def health():
        return {"ok": True}

    @app.get("/api/dashboard", dependencies=auth)
    def dashboard():
        info = server.runtime.snapshot()
        info.update(resource_snapshot(Path(db.path).parent))
        info["cache_capacity"] = cache.capacity
        # Never block administrative requests behind a lengthy model load.
        if server.inference.acquire(blocking=False):
            try:
                info["cache_loaded"] = len(cache.entries)
            finally:
                server.inference.release()
        else:
            info["cache_loaded"] = None
        return info

    @app.get("/api/models", dependencies=auth)
    def models():
        if not server.inference.acquire(timeout=0.2):
            raise HTTPException(503, "model cache busy")
        try:
            return [{"name": name, "character": spec.character, "is_dread": spec.is_dread,
                     "sha256": spec.sha256, "loaded": name in cache.entries,
                     "leases": cache.entries[name][1] if name in cache.entries else 0}
                    for name, spec in cache.registry.items()]
        finally:
            server.inference.release()

    @app.get("/api/models/official", dependencies=auth)
    def official():
        from cloud_fetch_models import ASSETS
        return [{"character": char, "name": name, "sha256": sha, "bytes": size,
                 "version": "v2.1"} for char, (name, sha, size) in ASSETS.items()]

    @app.post("/api/models/official/{character}", dependencies=auth)
    def download(character: str):
        if manager is None:
            raise HTTPException(503, "model manager unavailable")
        from cloud_fetch_models import ASSETS, fetch
        if character not in ASSETS:
            raise HTTPException(404, "official model not found")
        if ASSETS[character][0] in cache.registry:
            raise HTTPException(409, "model already registered")
        try:
            with tempfile.TemporaryDirectory(dir=manager.root) as td:
                name, row = fetch(Path(td), character)
                manager.add(name, row, Path(td) / name)
        except Exception:
            raise HTTPException(409, "download or model validation failed")
        server.runtime.event("model_download", name)
        return {"ok": True, "name": name}

    @app.put("/api/models/upload/{name}", dependencies=auth)
    async def upload(name: str, request: Request, sha256: str, character: str, is_dread: bool = False):
        if manager is None:
            raise HTTPException(503, "model manager unavailable")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.pt", name) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise HTTPException(400, "invalid name or digest")
        if character not in {"IRONCLAD","SILENT","DEFECT","REGENT","NECROBINDER","FOOL"}:
            raise HTTPException(400, "invalid character")
        maximum = 200 * 1024 * 1024
        if shutil.disk_usage(manager.root).free < maximum + 256 * 1024 * 1024:
            raise HTTPException(507, "insufficient disk")
        count = 0
        digest_actual = hashlib.sha256()
        with tempfile.TemporaryDirectory(dir=manager.root) as td:
            staged = Path(td) / name
            with staged.open("wb") as out:
                async for chunk in request.stream():
                    count += len(chunk)
                    if count > maximum:
                        raise HTTPException(413, "model exceeds upload limit")
                    digest_actual.update(chunk)
                    out.write(chunk)
            if count == 0 or not hmac.compare_digest(digest_actual.hexdigest(), sha256):
                raise HTTPException(400, "model digest mismatch")
            from starlette.concurrency import run_in_threadpool
            try:
                await run_in_threadpool(manager.add, name, {
                    "sha256": sha256, "character": character, "is_dread": is_dread}, staged)
            except Exception:
                raise HTTPException(409, "model validation failed or cache busy")
        server.runtime.event("model_upload", name)
        return {"ok": True}

    @app.delete("/api/models/{name}", dependencies=auth)
    def delete_model(name: str):
        if manager is None:
            raise HTTPException(503, "model manager unavailable")
        try:
            manager.delete(name)
        except KeyError:
            raise HTTPException(404, "model not found")
        except (ValueError, RuntimeError):
            raise HTTPException(409, "default or active model cannot be removed")
        server.runtime.event("model_delete", name)
        return {"ok": True}

    @app.get("/api/users", dependencies=auth)
    def users():
        return db.list()

    @app.post("/api/users", dependencies=auth, status_code=201)
    def create(body: NewAccount):
        with changes:
            try:
                token = db.create(body.name, body.connections, body.rate, body.burst)
            except sqlite3.IntegrityError:
                raise HTTPException(409, "account already exists")
            if not body.enabled:
                db.update(body.name, False, body.connections, body.rate, body.burst)
            server.accounts.reload(db.rows())
        return {"name": body.name, "token": token}

    @app.put("/api/users/{name}", dependencies=auth)
    def update(name: str, body: Limits):
        with changes:
            if not db.update(name, body.enabled, body.connections, body.rate, body.burst):
                raise HTTPException(404, "account not found")
            server.accounts.reload(db.rows())
            if not body.enabled:
                server.runtime.disconnect_account(name)
        return {"ok": True}

    @app.post("/api/users/{name}/rotate", dependencies=auth)
    def rotate(name: str):
        with changes:
            token = db.rotate(name)
            if token is None:
                raise HTTPException(404, "account not found")
            server.accounts.reload(db.rows())
            server.runtime.disconnect_account(name)
        return {"name": name, "token": token}

    @app.get("/api/sessions", dependencies=auth)
    def sessions():
        return server.runtime.list_sessions()

    @app.delete("/api/sessions/{ident}", dependencies=auth)
    def disconnect(ident: str):
        if not server.runtime.disconnect(ident):
            raise HTTPException(404, "session not found")
        server.runtime.event("session_disconnect", ident)
        return {"ok": True}

    @app.get("/api/logs", dependencies=auth)
    def logs():
        with server.runtime.lock:
            events = list(server.runtime.events)
        return {"audit": db.audit(), "runtime": events}

    @app.get("/api/settings", dependencies=auth)
    def settings():
        return {"idle_seconds": server.idle_seconds, "max_games": server.max_games,
                "cache_capacity": cache.capacity, "configuration": "restart_required"}

    if ui_dir and (Path(ui_dir) / "index.html").is_file():
        root = Path(ui_dir)
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(root / "index.html")
    return app


def start_admin(server, db, cache, manager=None):
    import uvicorn

    digest = Path(os.environ["SPIRE_ADMIN_HASH_FILE"]).read_text().strip()
    app = make_app(server, db, cache, digest, os.environ.get("SPIRE_ADMIN_UI", "/app/admin"), manager)
    config = uvicorn.Config(app, host="0.0.0.0", port=7092, access_log=False,
                           ssl_certfile=os.environ["SPIRE_TLS_CERT"],
                           ssl_keyfile=os.environ["SPIRE_TLS_KEY"],
                           limit_concurrency=12, timeout_keep_alive=5)
    listener = uvicorn.Server(config)
    thread = threading.Thread(target=listener.run, daemon=True, name="cloud-admin")
    thread.start()
    return listener
