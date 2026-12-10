"""Create a clean importable Mod ZIP from an already successful .NET build."""
from pathlib import Path
import hashlib
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    dll = root / "mod/bin/Release/net9.0/SpireAdvisor.dll"
    if not dll.is_file():
        raise SystemExit("Build mod/SpireAdvisor.csproj in Release first")
    dist = root / "dist"
    dist.mkdir(exist_ok=True)
    output = dist / "SpireAdvisor-Cloud-v1.8.0-r3.zip"
    files = {"SpireAdvisor.dll": dll,
             "SpireAdvisor.json": root / "mod/SpireAdvisor.json",
             "LICENSE": root / "LICENSE",
             "CLOUD-README.md": root / "docs/cloud-mvp.md"}
    for name in ("advisor_server.py", "infer.py", "mirror_probe.py", "protocol.py",
                 "ux_guard.py", "requirements.txt", "start_server.ps1", "start_server.sh"):
        files["server/" + name] = root / "server" / name
    for directory, pattern in (("server/spire", "*.py"), ("vocab", "*.json")):
        for file in (root / directory).rglob(pattern):
            files[file.relative_to(root).as_posix()] = file
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for relative, file in sorted(files.items()):
            z.write(file, "SpireAdvisor/" + relative)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:
            raise SystemExit("ZIP integrity check failed")
        print(f"{len(z.namelist())} entries, no weights or credentials")
    print(output)
    print(f"sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
