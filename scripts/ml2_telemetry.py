"""Read ML2 board counters for one training or replay process, until it exits."""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
from pathlib import Path
import socket
import subprocess
import time

FIELDS = (
    "utc",
    "elapsed_s",
    "gpu",
    "active",
    "shared",
    "gpu_pct",
    "memory_pct",
    "used_mib",
    "power_w",
    "temp_c",
    "sm_mhz",
    "energy_mj",
)
QUERY = "index,uuid,name,utilization.gpu,utilization.memory,memory.used,power.draw.average,temperature.gpu,clocks.sm"


def process(pid):
    """Start tick guards against PID recycling."""
    try:
        info = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if info[0] in ("Z", "X") else info[19]


def family(pid):
    members = {pid}
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return members
    for child in children:
        members.update(family(int(child)))
    return members


def query(field):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-" + field, "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def counter(lib, uuid):
    device = ctypes.c_void_p()
    energy = ctypes.c_ulonglong()
    if lib.nvmlDeviceGetHandleByUUID(
        uuid.encode(), ctypes.byref(device)
    ) or lib.nvmlDeviceGetTotalEnergyConsumption(device, ctypes.byref(energy)):
        raise RuntimeError("Energy counter unavailable")
    return energy.value


def snapshot(pid, lib, start, base):
    cards = query("gpu=" + QUERY)
    owners = query("compute-apps=gpu_uuid,pid")
    if (
        len(cards) != 4
        or {r[0] for r in cards} != set("0123")
        or not all("RTX PRO 6000 Blackwell" in r[2] for r in cards)
    ):
        raise RuntimeError("Unexpected accelerator")
    group = family(pid)
    elapsed = round(time.monotonic() - start, 3)
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    for i, uid, _, *readings in cards:
        processes = {int(p) for u, p in owners if u == uid}
        energy = counter(lib, uid)
        yield (
            now,
            elapsed,
            int(i),
            int(bool(processes & group)),
            int(bool(processes - group)),
            *readings,
            energy - base.setdefault(uid, energy),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--replay", action="store_true", help="Sample short replays every two seconds"
    )
    args = parser.parse_args()
    period = 2 if args.replay else 10
    identity = process(args.pid)
    if socket.gethostname().split(".")[0] != "fowler-lpw-ml-2" or not identity:
        raise RuntimeError("Expected active ML2 job")
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    if lib.nvmlInit_v2():
        raise RuntimeError("NVML init failed")
    try:
        with args.output.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            base = {}
            start = time.monotonic()
            while process(args.pid) == identity:
                tick = time.monotonic()
                try:
                    rows = list(snapshot(args.pid, lib, start, base))
                    writer.writerows(rows)
                    stream.flush()
                except subprocess.SubprocessError as error:
                    print(error, flush=True)
                time.sleep(max(0.1, period - (time.monotonic() - tick)))
    finally:
        lib.nvmlShutdown()
    print("sampling complete", flush=True)


if __name__ == "__main__":
    main()
