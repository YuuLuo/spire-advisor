# SpireAdvisor Cloud / 云端推理服务

Development baseline: upstream v1.8.0. The original local server and
binary protocol remain unchanged. The cloud entry point uses manifest-listed,
SHA-256-verified EMA checkpoints and CPU inference.
Each authenticated connection owns its Engine, game history and UXGuard;
model calls are serialized to protect shared model internals. A bounded,
lease-aware cache shares loaded models without mixing game state.
Short reconnects can resume a token-bound session for up to 30 seconds
when more than one cache slot is configured. Single-slot mode releases
disconnected sessions immediately and unloads the previous model before
loading another; simultaneous clients using different roles may need to wait.

## Build on the Huawei Cloud host / 在华为云原生构建

Use a dedicated checkout, not an existing service's project directory.
Check available memory, disk, port 7091, firewall and certificate first.
The Compose configuration binds loopback by default; do not publish an
unauthenticated legacy endpoint. Build on the ECS itself, only after
the read-only resource gate passes:

```sh
python3 scripts/cloud_preflight.py
docker compose --env-file /opt/spire-advisor-data/cloud.env -f compose.cloud.yml config
docker compose --env-file /opt/spire-advisor-data/cloud.env -f compose.cloud.yml build
docker compose --env-file /opt/spire-advisor-data/cloud.env -f compose.cloud.yml up -d
docker compose --env-file /opt/spire-advisor-data/cloud.env -f compose.cloud.yml ps
```

The environment file defaults to /opt/spire-advisor-data/cloud.env.
Copy .env.cloud.example there. Set a real administrator hostname and
the bind address, memory limit, and default model. Download the selected
official checkpoints and write the manifest:

```sh
python3 scripts/cloud_fetch_models.py --directory /opt/spire-advisor-data/models --manifest /opt/spire-advisor-data/data/models.json SILENT IRONCLAD
```

Put the TLS certificate, key, accounts.json and admin.sha256 under
/opt/spire-advisor-data/secrets. The certificate must cover both
the inference hostname and the administrator hostname. HAProxy routes
TLS SNI on 7091; both backend listeners validate encrypted connections.
The administrator token is independent from every player token.
No backend port is published by default. Only set a public bind IP
after verifying firewall/security group, certificates, native build
and runtime health. Official downloads need outbound HTTPS.
The container runs as UID 10001; grant only this service access to
the required files. Keep secrets and weights outside the Git checkout.
Accounts JSON maps account IDs to SHA-256 digests of high-entropy
random tokens. admin.sha256 contains one SHA-256 digest. Generate tokens
locally using a cryptographically secure random generator; never commit
or log the original tokens. SQLite and the model manifest persist in
the data directory. Back up the data, model files and credentials before
upgrades; keep the previous known-good commit for rollback.

## Mod configuration / 客户端配置

Use F11 → Inference connection to configure and test the cloud endpoint,
then save to reconnect immediately without restarting the game. Switching
endpoints discards old inference results and disables auto-play. Alternatively
edit SpireAdvisor.config.json:

```json
{
  "connection_mode": "cloud",
  "server_host": "your-certificate-hostname.example",
  "server_port": 7091,
  "access_token": "YOUR_RANDOM_TOKEN",
  "auto_manage_server": false
}
```

Merge these fields into the existing configuration rather than
overwriting other settings. Treat the config as sensitive. TLS validates
the server certificate and hostname by default. An optional administrator-
provided public key pin supports direct IP connections without installing
a system-wide certificate; see [IP configuration](cloud-ip.md).
Set connection_mode to local to use the original non-TLS protocol.
Cloud mode never starts the managed Python process.

## Private legacy clients / 私网旧版客户端

The optional compose.legacy.yml override exposes plaintext legacy TCP
only at an explicitly configured private/VPN IP, never the public 7091.
Set SPIRE_LEGACY_BIND_IP only after checking the actual VPN interface
and firewall; use both Compose files. The service rejects public and
wildcard legacy bind addresses. All legacy clients share one bounded
private access bucket but own independent inference state.

## Administration / 管理后台

Open https://<administrator-hostname>:7091/ with the independent
administrator token. Manage users, rotate tokens, disable accounts,
change per-user concurrency and rate limits, disconnect sessions,
inspect metrics/cache state and audit events, download verified official
models or upload operator-approved .pt files with an expected SHA-256.
The default and active/leased models cannot be deleted. The frontend
is intentionally a static dependency-free application in this branch.
Global configuration is managed by the environment file and restart.

## Current limitations / 当前限制

This remains an experimental deployment option. See
[validation notes](cloud-validation.md) for the specific tests performed.
The health check verifies listener readiness, not game inference.
The default model is used until an observation selects a matching role.
Official standard-mode weights are supported; install matching dread-mode
weights before using automatic inference in dread mode.
Validate certificates, firewalls, resource budgets, and real game clients
before public exposure. v0.113.1 is not yet verified.
