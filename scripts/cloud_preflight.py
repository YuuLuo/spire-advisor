"""Read-only deployment gate for the Huawei Cloud host."""
import argparse
import pathlib
import shutil
import socket
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="/opt")
    parser.add_argument("--port", type=int, default=7091)
    parser.add_argument("--min-available-mib", type=int, default=1300)
    parser.add_argument("--min-disk-gib", type=int, default=8)
    args = parser.parse_args()
    mem = {line.split(":")[0]: int(line.split()[1]) for line in
           pathlib.Path("/proc/meminfo").read_text().splitlines()
           if len(line.split()) >= 2}
    available = mem["MemAvailable"] / 1024
    disk = shutil.disk_usage(args.directory).free / (1024 ** 3)
    print(f"MemAvailable: {available:.0f} MiB; disk free: {disk:.2f} GiB")
    failures = []
    if available < args.min_available_mib:
        failures.append("insufficient available RAM; do not affect existing services")
    if disk < args.min_disk_gib:
        failures.append("insufficient disk for native image build and model assets")
    for family, bind in ((socket.AF_INET, ("0.0.0.0", args.port)),
                         (socket.AF_INET6, ("::", args.port))):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.bind(bind)
        except OSError as e:
            if family == socket.AF_INET6 and e.errno in (97, 99):
                continue
            failures.append(f"port {args.port} bind check failed: {e}")
    for failure in failures:
        print("BLOCKED:", failure)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
