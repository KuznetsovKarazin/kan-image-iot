"""Optional FNB58 USB HID VBUS/IBUS acquisition, independent of the ESP COM port.

Only the measurement initialization and keepalive reports are implemented.
Fields and timing rationale are documented in FNB58_RU.md. No Bluetooth, voltage
selection, firmware, factory, or protocol negotiation operations are supported.
Do not connect a second meter, including a C2 with a shared USB identity.
"""

import csv
import struct
import threading
import time
from pathlib import Path

VID = 0x2E3C
PID = 0x5558
COLUMNS = (
    "sample",
    "packet",
    "slot",
    "recv_ns",
    "t_ns",
    "voltage_V",
    "current_A",
    "power_W",
    "report_hex",
)
# Windows hidapi prefixes a zero report ID to each 64-byte unnumbered output.
# Fixed allowlist only. There is deliberately no general-purpose command API.
_INIT = (b"\x00\xaa\x81" + bytes(61) + b"\x8e", b"\x00\xaa\x82" + bytes(61) + b"\x96")
_KEEPALIVE = b"\x00\xaa\x83" + bytes(61) + b"\x9e"
discovery_error = None


def _interfaces():
    import hid

    return [
        d
        for d in hid.enumerate(VID, PID)
        if (d.get("vendor_id"), d.get("product_id")) == (VID, PID)
    ]


def discover():
    """Count matching HID endpoints. Multiple endpoints are never auto-selected."""
    global discovery_error
    discovery_error = None
    try:
        return len(_interfaces())
    except Exception as exc:
        discovery_error = f"HID discovery: {type(exc).__name__}: {exc}"
        return 0


def _target(records):
    if len(records) != 1:
        raise ValueError(f"Expected one FNB58 HID, found {len(records)}")
    item = records[0]
    vendor = (item.get("manufacturer_string") or "").strip().upper()
    product = (item.get("product_string") or "").strip().upper()
    if vendor and not vendor.startswith("FNIRSI"):
        raise ValueError("Unexpected USB vendor string")
    if product not in ("FNB-58", "FNB58", "FNIRSI FNB-58", "FNIRSI FNB58"):
        raise ValueError("FNB58 USB product string missing or different")
    if item.get("interface_number") not in (3, -1, None):
        raise ValueError("Unexpected FNB58 HID interface")
    if not item.get("path"):
        raise ValueError("No HID device path")
    return item["path"]


def _crc8(payload):
    value = 0x42
    for byte in payload:
        value ^= byte
        for _ in range(8):
            value = ((value << 1) ^ (0x39 if value & 128 else 0)) & 255
    return value


def decode(raw):
    """Return original 64-byte report and four (volts, amps) pairs, or None for status."""
    if len(raw) == 65 and raw[0] == 0:
        raw = raw[1:]
    if len(raw) != 64 or raw[0] != 0xAA:
        raise ValueError("FNB58 invalid HID report framing")
    if raw[1] != 0x04:
        return None
    if _crc8(raw[1:63]) != raw[63]:
        raise ValueError("FNB58 bad measurement checksum")
    points = []
    for pos in (2, 17, 32, 47):
        v, a = struct.unpack_from("<II", raw, pos)
        if v > 3_000_000 or a > 750_000:
            raise ValueError("FNB58 measurement outside decoding range")
        points.append((v / 100_000, a / 100_000))
    return raw, points


class Meter:
    """One-use logger. Start returns a boolean. Any failure sets error and ends logging."""

    def __init__(self, csv_path):
        self.path = Path(csv_path)
        self.error = None
        self.packets = 0
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None or self._stop.is_set():
            raise RuntimeError("Create a new Meter for a new file")
        self._thread = threading.Thread(target=self._worker, name="FNB58", daemon=True)
        self._thread.start()
        if not self._ready.wait(3.0):
            self.error = "No valid FNB58 measurement stream in 3 s"
        if self.error is not None:
            self.stop()
            return False
        return True

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            if self._thread.is_alive() and self.error is None:
                self.error = "FNB58 worker still busy. Do not use partial acquisition."

    def _worker(self):
        try:
            import hid

            path = _target(_interfaces())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="ascii", newline="") as stream:
                device = hid.device()
                device.open_path(path)
                try:
                    self._capture(device, stream)
                finally:
                    device.close()
        except Exception as exc:
            if self.error is None:
                self.error = f"FNB58: {type(exc).__name__}: {exc}"
        finally:
            self._ready.set()

    def _capture(self, device, stream):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        stream.flush()
        for i, payload in enumerate((_INIT[0], _INIT[1], _INIT[1])):
            if (i and self._stop.wait(0.05)) or self._stop.is_set():
                return
            if device.write(payload) != len(payload):
                raise OSError("HID initialization write incomplete")
        start = last_data = last_keepalive = time.perf_counter_ns()
        good = 0
        total = 0
        while not self._stop.is_set():
            block = device.read(65, 120)
            now = time.perf_counter_ns()
            if self._stop.is_set():
                return
            if now - last_data > 1_000_000_000:
                raise TimeoutError("No measurement packet for 1 s")
            if now - last_keepalive >= 900_000_000:
                if device.write(_KEEPALIVE) != len(_KEEPALIVE):
                    raise OSError("HID keepalive write incomplete")
                last_keepalive = now
            if not block:
                continue
            result = decode(bytes(block))
            if result is None:
                continue
            last_data = now
            report, points = result
            for slot, (volts, amps) in enumerate(points):
                # Host arrival time is observed. Intra-report offsets are estimated.
                stamp = now - (3 - slot) * 10_000_000
                writer.writerow(
                    (
                        self.packets * 4 + slot,
                        self.packets,
                        slot,
                        now,
                        stamp,
                        f"{volts:.5f}",
                        f"{amps:.5f}",
                        f"{volts * amps:.10f}",
                        report.hex() if not slot else "",
                    )
                )
                if not self._ready.is_set():
                    total += 1
                    good += int(4.4 <= volts <= 5.5 and 0.001 <= amps <= 1.0)
            self.packets += 1
            stream.flush()
            if not self._ready.is_set() and now - start >= 2_000_000_000:
                rate = self.packets * 1_000_000_000 / (now - start)
                if not 20 <= rate <= 30:
                    raise ValueError("Expected about 25 reports per second")
                if good < 0.90 * total:
                    raise ValueError(
                        "No stable loaded 5 V channel. Check FNB58 main IN/OUT."
                    )
                self._ready.set()
