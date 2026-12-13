"""Exercise the release archive step without building the game mod."""
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path


class ReleaseZipTest(unittest.TestCase):
    def test_archive_paths_and_contents(self):
        script = Path(__file__).resolve().parents[2] / "scripts/package_release_zip.ps1"
        source = script.read_text(encoding="utf-8-sig")
        step = source.split("# 6. Create clean ZIP archive", 1)[1].split("# Clean staging folder", 1)[0]
        shells = [exe for exe in ("powershell", "pwsh") if shutil.which(exe)]
        if not shells:
            self.skipTest("PowerShell required")
        for shell in shells:
            with self.subTest(shell=shell), tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp) / "stage"
                archive = Path(tmp) / "release.zip"
                files = {
                    "SpireAdvisor/mod/SpireAdvisor/mod.dll": bytes(range(256)),
                    "SpireAdvisor/server/start_server.sh": b"#!/bin/sh\n",
                    "SpireAdvisor/models/说明 [1].txt": b"",
                }
                for name, data in files.items():
                    path = stage / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                (stage / "SpireAdvisor/empty").mkdir()
                command = "$ErrorActionPreference='Stop'; $stageRoot=$env:STAGE; $zipPath=$env:ARCHIVE\n"
                subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command + step],
                               env=dict(os.environ, STAGE=str(stage), ARCHIVE=str(archive)), check=True)
                with zipfile.ZipFile(archive) as z:
                    self.assertCountEqual([i.orig_filename for i in z.infolist()], [*files, "SpireAdvisor/empty/"])
                    for name, data in files.items():
                        self.assertEqual(z.read(name), data)
                    z.extractall(Path(tmp) / "out")
                    for name, data in files.items():
                        self.assertEqual((Path(tmp) / "out" / name).read_bytes(), data)
