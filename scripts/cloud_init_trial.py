"""Provision an isolated loopback-only trial, without printing credentials.

Run on the ECS with permission to create files owned by container UID 10001.
The trial certificate is deliberately NOT suitable for public deployment.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import secrets

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from cloud_fetch_models import fetch


def main():
    root = Path(__file__).resolve().parents[1] / "cloud-data"
    if root.exists():
        raise SystemExit("Trial directory already exists; refusing to overwrite")
    if os.geteuid() != 0:
        raise SystemExit("Provisioning needs permission to assign container UID 10001")
    root.mkdir(mode=0o700)
    (root / ".gitignore").write_text("*\n")
    for name in ("models", "data", "secrets"):
        directory = root / name
        directory.mkdir(mode=0o700)
        os.chown(directory, 10001, 10001)
    def write(path, content, mounted=True):
        with path.open("xb") as f:
            f.write(content)
        path.chmod(0o400 if mounted else 0o600)
        if mounted:
            os.chown(path, 10001, 10001)
    model, spec = fetch(root / "models", "SILENT")
    os.chown(root / "models" / model, 10001, 10001)
    write(root / "data/models.json", json.dumps({model: spec}).encode())
    player = secrets.token_urlsafe(36)
    admin = secrets.token_urlsafe(36)
    digest = lambda token: hashlib.sha256(token.encode()).hexdigest()
    write(root / "secrets/accounts.json", json.dumps({"trial-player": digest(player)}).encode())
    write(root / "secrets/admin.sha256", digest(admin).encode())
    write(root / "access-tokens.json", json.dumps({"player": player, "admin": admin}).encode(), False)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now-timedelta(minutes=1)).not_valid_after(now+timedelta(days=7))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                x509.DNSName("admin-spire.localhost"),x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),critical=False)
            .sign(key,hashes.SHA256()))
    write(root / "secrets/fullchain.pem", cert.public_bytes(serialization.Encoding.PEM))
    write(root / "secrets/privkey.pem",key.private_bytes(serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
    (root / "cloud.env").write_text(
        "SPIRE_BIND_IP=127.0.0.1\n"
        "SPIRE_ADMIN_HOST=admin-spire.localhost\n"
        "SPIRE_MEMORY_LIMIT=640m\n"
        "SPIRE_CPU_LIMIT=0.75\n"
        "SPIRE_DATA_DIR=./cloud-data\n"
        "SPIRE_ENV_FILE=./cloud-data/cloud.env\n"
        "SPIRE_PORT=7091\n"
        f"SPIRE_MODEL={model}\n"
        "SPIRE_MODEL_MANIFEST=/data/models.json\n"
        "SPIRE_CACHE_MODELS=1\n"
        "SPIRE_MODELS_DIR=/models\n"
        "SPIRE_ACCOUNTS_FILE=/secrets/accounts.json\n"
        "SPIRE_TLS_CERT=/secrets/fullchain.pem\n"
        "SPIRE_TLS_KEY=/secrets/privkey.pem\n"
        "SPIRE_ADMIN_HASH_FILE=/secrets/admin.sha256\n"
        "SPIRE_DB=/data/cloud.sqlite3\n"
        "SPIRE_MAX_CONNECTIONS=2\n"
        "SPIRE_IDLE_SECONDS=120\n"
        "SPIRE_MAX_GAMES=1\n")
    (root / "cloud.env").chmod(0o600)
    print("Loopback trial initialized; credentials stored locally (not displayed)")


if __name__ == "__main__":
    main()
