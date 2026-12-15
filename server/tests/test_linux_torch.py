"""Exercise start_server.sh without network access or model weights."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SERVER = Path(__file__).resolve().parents[1]
SCRIPT = (SERVER / "start_server.sh").read_text(encoding="utf-8")


class LinuxTorchTest(unittest.TestCase):
    def test_split_requirements(self):
        code = SCRIPT.split("# Build non-torch requirements", 1)[1].split("-c '", 1)[1].split("\n' ", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            other, torch = Path(tmp) / "other", Path(tmp) / "torch"
            subprocess.run([sys.executable, "-c", code, SERVER / "requirements.txt", other, torch], check=True)
            self.assertEqual(torch.read_text().strip(), "torch>=2.2")
            self.assertEqual(other.read_text().strip(), "numpy>=1.26")

    @unittest.skipUnless(os.name == "posix", "requires /bin/sh")
    def test_device_and_fallback(self):
        parser = SCRIPT.split('\nif [ -n "$CKPT"', 1)[0]
        functions = SCRIPT[SCRIPT.index("pip_install_with_index()"):SCRIPT.index("\ncreate_venv_with_python()")]
        harness = r'''
uname() { echo "$OS_NAME"; }
curl() {
    [ "$CASE" = "curl" ] || return 1
    while [ "$1" != "-o" ]; do shift; done
    touch "$2"
}
venv_has_deps() { return 0; }
probe_mirrors_to_file() {
    echo "probe $1 $3" >> "$LOG"
    echo "mirror|https://$1/|-|0|url|torch-curl.whl|sha" > "$2"
    case "$1:$CASE" in
        pytorch-cpu:mirror|pytorch-cpu:curl|pytorch-cpu:exhausted|pytorch-cpu:ambiguous)
            echo "next|https://next/|-|0|-|-|-" >> "$2" ;;
    esac
}
if [ "$CASE" = retry ]; then
    FATAL_ENV_ERR=0
    check_venv_deps_verbose() { return 0; }
    install_reqs
else
    run_pip_install_with_mirrors "$RETRY" "$VENV_DIR"
fi
'''
        fake = r'''#!/bin/sh
case "$*" in
    *"mirror_probe.py verify "*) exit 0 ;;
    *"import torch") exit "$IMPORT_STATUS" ;;
    *"-m pip "*)
        echo "$*" >> "$LOG"
        for last do :; done
        cat "$last" >> "$LOG"
        case "$*" in
            *"pip download"*)
                [ "$FAIL_DOWNLOAD" = 0 ] || exit 1
                name=torch-test.whl
                case "$*" in *https://next/*) name=torch-next.whl ;; esac
                if [ "$CASE" = retry ] && [ -f "$SPIREADVISOR_VENV/failed" ]; then
                    name=torch-updated.whl
                fi
                while [ "$1" != "--dest" ]; do shift; done
                touch "$2/$name"
                if [ "$CASE" = ambiguous ] && [ "$name" = torch-test.whl ]; then
                    touch "$2/torch-extra.whl"
                fi ;;
            *"pip install"*)
                case "$CASE:$*" in
                    exhausted:*|mirror:*torch-test.whl*|curl:*torch-curl.whl*) exit 1 ;;
                    retry:*torch-test.whl*) touch "$SPIREADVISOR_VENV/failed"; exit 1 ;;
                esac ;;
        esac ;;
    *) exec "$REAL_PYTHON" "$@" ;;
esac
'''
        for device, arg, system, reuse, fail, case in [
            ("auto", "cpu", "Linux", False, False, ""),
            ("cpu", None, "Linux", False, True, ""),
            ("cpu", None, "Linux", True, False, ""),
            ("cpu", "cuda", "Linux", False, False, ""),
            ("auto", None, "Linux", False, False, ""),
            ("mps", None, "Darwin", False, False, ""),
            ("cpu", None, "Linux", False, False, "stale"),
            ("cpu", None, "Linux", False, False, "ambiguous"),
            ("cpu", None, "Linux", False, False, "retry"),
            ("cpu", None, "Linux", False, False, "mirror"),
            ("cpu", None, "Linux", False, False, "curl"),
            ("cpu", None, "Linux", False, False, "exhausted"),
        ]:
            with self.subTest(device=device, arg=arg, reuse=reuse, case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                if case == "stale":
                    (root / "torch-0.whl").touch()
                    (root / "torch-1.whl").touch()
                python = root / "bin/python"
                python.parent.mkdir()
                python.write_text(fake)
                python.chmod(0o755)
                (python.parent / "nvidia-smi").symlink_to(python)
                env_path = str(python.parent) + os.pathsep + os.environ["PATH"]
                log = root / "log"
                env = dict(os.environ, PATH=env_path, CASE=case, SPIREADVISOR_DEVICE=device, SPIREADVISOR_VENV=tmp,
                           REAL_PYTHON=sys.executable, LOG=str(log), OS_NAME=system,
                           IMPORT_STATUS=str(int(not reuse)), FAIL_DOWNLOAD=str(int(fail)),
                           RETRY="--force-reinstall --no-cache-dir" if reuse else "")
                args = ["--device", arg] if arg else []
                result = subprocess.run(["/bin/sh", "-c", parser + functions + harness,
                                         SERVER / "start_server.sh", *args], env=env, capture_output=True)
                self.assertTrue(log.exists(), result.stderr)
                calls = log.read_text()
                self.assertEqual(result.returncode, int(fail or case == "exhausted"), result.stderr)
                if (arg or device) != "cpu":
                    self.assertNotIn("pytorch-cpu", calls)
                    self.assertIn("torch>=2.2", calls)
                    continue
                self.assertIn("probe pypi --no-wheel", calls)
                self.assertNotIn("--extra-index-url", calls)
                if case:
                    installs = [line for line in calls.splitlines() if "pip install" in line]
                    expected = {
                        "stale": ["test"],
                        "ambiguous": ["next"],
                        "retry": ["test", "updated"],
                        "mirror": ["test", "next"],
                        "curl": ["curl", "next"],
                        "exhausted": ["test", "next"],
                    }[case]
                    self.assertEqual(len(installs), len(expected), calls)
                    for command, name in zip(installs, expected):
                        self.assertIn(f"/torch-{name}.whl", command)
                    if case == "retry":
                        self.assertIn("--force-reinstall", installs[-1])
                    self.assertNotIn("requirements.txt", calls)
                    continue
                if reuse:
                    self.assertNotIn("pip download", calls)
                    self.assertNotIn("torch>=", calls)
                else:
                    self.assertIn("--index-url https://pytorch-cpu/", calls)
                if fail:
                    self.assertNotIn("pip install", calls)
                else:
                    install = calls.split("pip install", 1)[1]
                    self.assertIn("numpy>=1.26", install)
                    self.assertNotIn("torch>=", install)
                    self.assertEqual("torch-test.whl" in install, not reuse)
