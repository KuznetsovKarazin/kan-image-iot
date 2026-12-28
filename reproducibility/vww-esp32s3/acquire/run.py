"""Receive paired latency logs from the WakeS3 firmware. Never flashes a board."""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

from analyze import analyze
from common import MODES, RGB_BYTES, ROOT, WORK, actions, build_id, check, crc, frame


def recv(port, timeout):
    until = time.monotonic() + timeout
    pending = b""
    while time.monotonic() < until:
        block = port.readline()
        pending += block
        check(len(pending) < 4096, "Unexpected serial stream")
        if pending.endswith(b"\n"):
            line = pending.decode("ascii", errors="replace").strip()
            check(not line.startswith("ERR"), line)
            return line
    raise TimeoutError(
        "No complete reply. Check port, CDC, power, and firmware. Do not retry until the board is idle."
    )


def send(port, text):
    port.write((text + "\n").encode("ascii"))


def identify(port):
    for _ in range(10):
        send(port, "HELLO")
        try:
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                line = recv(port, end - time.monotonic())
                if line.startswith("WAKE3 "):
                    parts = line.split()
                    check(
                        len(parts) == 14 and parts[1] == build_id(),
                        "Unexpected version. Prepare and flash the matching WakeS3 sketch.",
                    )
                    check(parts[2].startswith("ESP32-S3"), "Unexpected MCU " + parts[2])
                    return line
        except TimeoutError:
            continue
    raise RuntimeError(
        "WakeS3 not detected. Close Serial Monitor and verify COM/USB CDC."
    )


def load(port, buf):
    key = crc(buf)
    send(port, "LOAD " + key)
    # Discard delayed HELLO replies left over from a USB reconnect.
    line = recv(port, 12)
    while line.startswith("WAKE3 "):
        line = recv(port, 12)
    check(line == f"READY {RGB_BYTES} 1024", "Unexpected block size: " + line)
    for start in range(0, len(buf), 1024):
        check(port.write(buf[start : start + 1024]) == 1024, "Short serial write")
        reply = recv(port, 12)
        check(reply == f"ACK {start + 1024}", "Unexpected ACK: " + reply)
    check(recv(port, 12) == "FRAME " + key, "Bad frame CRC")
    return key


def record(f, obj):
    f.write(json.dumps(obj, sort_keys=True) + "\n")
    f.flush()


def acquire(port, out, mode, policy, case, count):
    from analyze import decode

    info = identify(port)
    print(info, flush=True)
    job = dict(mode=mode, policy=policy, case=case, count=count)
    print("Журнал", out.name, flush=True)
    last = None
    started = time.monotonic()
    with out.open("x", encoding="ascii") as f:
        record(
            f,
            dict(
                type="start",
                format=1,
                info=info,
                job=job,
                build=json.loads((WORK / "build.json").read_text(encoding="utf-8")),
                utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            ),
        )
        for i, (phase, r, rep, policy_name, n) in enumerate(actions(**job)):
            if last != r["id"]:
                key = load(port, frame(r))
                last = r["id"]
                total = 128 if mode == "study" else 4
                if phase == "measure":
                    print(
                        f"  Кадр {1 + int(r['index']):3}/{total}   |   {last}   |   прошло {(time.monotonic() - started) / 60:.1f} мин",
                        flush=True,
                    )
                else:
                    print("  Прогрев сети…", flush=True)
            if mode == "burst":
                print(f"{phase} {policy_name} x {n} on {last}", flush=True)
            send(port, f"RUN {policy_name[0].upper()} {n} {key}")
            response = recv(port, max(90, 20 * n))
            record(
                f,
                dict(
                    type=phase,
                    seq=i,
                    id=last,
                    rep=rep,
                    policy=policy_name,
                    n=n,
                    crc=key,
                    reply=response,
                ),
            )
            check(
                int(response.split()[-1]) == int(info.split()[3]),
                "CPU frequency changed",
            )
            row = decode(response, r, policy_name, n, key)
            if mode != "study":
                print(
                    f"  {policy_name} {row['us_per_request'] / 1000:.3f} мс на запрос, второй проход {row['extra']}/{n}",
                    flush=True,
                )
        record(
            f,
            dict(
                type="end", rows=i + 1, utc=dt.datetime.now(dt.timezone.utc).isoformat()
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="COM port such as COM7. Omit for a menu.")
    parser.add_argument("--mode", choices=("smoke", "study", "burst"), default="smoke")
    parser.add_argument("--policy", choices=MODES, default="margin")
    parser.add_argument("--case", choices=("one", "two"), default="one")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    import serial
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    if not args.port or args.list:
        for p in ports:
            print(p.device, p.description)
        if args.list:
            return
        args.port = input("WakeS3 COM port (example COM7): ").strip()
        check(args.port, "No COM port specified")
    if args.mode == "burst":
        check(10 <= args.count <= 1000, "Provide 10 to 1000 repeats")
    build_id()
    for _, r, _, _, _ in actions(args.mode, args.policy, args.case, args.count):
        frame(r)
    path = args.out or ROOT / "logs" / (
        args.mode + "_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with serial.Serial(args.port, 921600, timeout=0.25, write_timeout=10) as port:
        time.sleep(2)
        port.reset_input_buffer()
        acquire(port, path, args.mode, args.policy, args.case, args.count)
    analyze(path)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("STOP:", str(e), file=sys.stderr)
        sys.exit(1)
