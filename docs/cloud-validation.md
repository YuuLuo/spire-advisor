# Cloud development validation / 开发验收记录

## Verified on Mac mini and MacBook

- Python strict regression: 54 passed, one dependency deprecation warning. Unhandled thread exceptions are treated as failures.
- Six official v2.1 EMA character checkpoints downloaded, SHA-256 checked and loaded on Apple ARM64 CPU: Ironclad, Silent, Defect, Regent, Necrobinder, Fool.
- Two independent TLS connections, distinct roles and identical game IDs: real model outputs match local inference on synthetic observations. Auto switching and reset-flags handling verified. Loopback sample: Ironclad 8.8 ms, Silent 7.1 ms; peak test-process RSS 481.3 MiB; CPU time 1.02 s, wall time 1.22 s. Not a cloud or load-test benchmark.
- Account authentication/rate limits, legacy private TCP isolation, resume-store ownership/expiration, administrator API and model registry exercised by tests. Static JavaScript syntax check passed.
- C# Release build against actual v0.114.0 game references on MacBook: zero warnings, zero errors. No game save or installed game modified.

## Linux cloud trial

- Built the AMD64 Docker image natively on a 2 GB Linux cloud VM and deployed it with a 640 MiB inference container limit and one model cache slot.
- Inference requests succeeded on the deployed service; the personal development build was also tested in-game by the contributor.
- After deployment the inference container used approximately 391 MiB, was healthy and had no recorded OOM or restart. This is a point-in-time measurement, not a concurrency or peak-memory benchmark.
- All six official standard-mode weights were downloaded and hash-verified on the server. Real-model tests verified repeated Ironclad/Silent automatic switches and release of the previous model before loading the next.

## Not yet accepted

Six-role end-to-end stress testing, multi-client mixed-role memory pressure, public network reliability, live connection switching in-game, administrator browser interaction and v0.113.1 compatibility are not fully verified. No claim of a production deployment is made.
