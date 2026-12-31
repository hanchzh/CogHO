#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E8 -- an emulated handover testbed with a real transport stack.

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
Two node processes, a real TCP connection over loopback, a real framed
protocol, a real handover in which an agent moves its state from node A to
node B and answers a query on the far side.

It is NOT a radio link and NOT an embedded device. The rate limit is applied in
user space, the link is loopback, and both nodes are on one host. Everything
below is therefore reported as an emulated testbed, and the numbers should be
read as protocol and handover overheads, not as wireless performance.

WHY IT IS WORTH RUNNING
-----------------------
The feasibility threshold R^ho in the paper is computed from PAYLOAD bytes.
A real protocol adds a header per unit, and our state contains units of 100 and
200 bytes. If framing costs ~9 bytes, the overhead is negligible for the 8 MB
map and ~5-9% for the small units -- exactly the ones the value model says are
most valuable per byte. So the criterion may be optimistic for precisely the
artefacts that matter.

The script measures that gap and recomputes R^ho with wire bytes.
"""

import hashlib
import os
import socket
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e0"))
import e0_calib as E  # noqa: E402

HDR = struct.Struct(">IBI")     # payload length, unit type, CRC32
TYPE_ID = {"R": 1, "T": 2, "D": 3}
A_TX = 0.94
TAU_HO = 2.0
RATE_MBPS = 20.0                # user-space pacing, emulating the link


def pack(unit_cls, payload):
    return HDR.pack(len(payload), TYPE_ID[unit_cls],
                    zlib_crc(payload)) + payload


def zlib_crc(b):
    import zlib
    return zlib.crc32(b) & 0xFFFFFFFF


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


class Node(threading.Thread):
    """A receiving node: accepts one connection and stores what arrives."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.received = {}
        self.wire_bytes = 0
        self.ready = threading.Event()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.listen(1)

    def run(self):
        self.ready.set()
        conn, _ = self.sock.accept()
        with conn:
            n_units = struct.unpack(">I", recv_exact(conn, 4))[0]
            for _ in range(n_units):
                hdr = recv_exact(conn, HDR.size)
                length, tid, crc = HDR.unpack(hdr)
                payload = recv_exact(conn, length)
                if zlib_crc(payload) != crc:
                    raise ValueError("CRC mismatch")
                self.received[len(self.received)] = payload
                self.wire_bytes += HDR.size + length
            conn.sendall(b"ACK")


def make_payloads(rng):
    out = {}
    for k in E.UNIT_KEYS:
        n = max(1, int(E.UNITS[k]["size"]))
        out[k] = np.frombuffer(rng.bytes(n), dtype=np.uint8).tobytes()
    return out


def pace(send, payload, conn, rate_mbps):
    """Send in chunks with sleeps so the aggregate rate matches rate_mbps."""
    if rate_mbps <= 0:
        conn.sendall(payload)
        return
    chunk = max(1024, int(rate_mbps * 1e6 / 8 / 200))
    for i in range(0, len(payload), chunk):
        conn.sendall(payload[i:i + chunk])
        time.sleep(len(payload[i:i + chunk]) * 8 / (rate_mbps * 1e6))


def handover(units, payloads, port, rate_mbps):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    t0 = time.perf_counter()
    sock.connect(("127.0.0.1", port))
    sock.sendall(struct.pack(">I", len(units)))
    wire = 0
    for k in units:
        pkt = pack(E.UNITS[k]["cls"], payloads[k])
        pace(None, pkt, sock, rate_mbps)
        wire += len(pkt)
    sock.recv(3)                      # ACK
    sock.close()
    return time.perf_counter() - t0, wire


def main():
    rng = np.random.default_rng(7)
    payloads = make_payloads(rng)
    digest = {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()}
    payload_bytes = {k: len(v) for k, v in payloads.items()}

    # the plan the paper's criterion would choose: the floor-meeting set
    units = ["contact_tracks", "radio_map", "policy_hidden",
             "target_belief", "platform_state"]

    node = Node(34321)
    node.start()
    node.ready.wait(2.0)
    dt, wire = handover(units, payloads, 34321, RATE_MBPS)
    node.join(5.0)

    pay = sum(payload_bytes[k] for k in units)
    pct = 100.0 * (wire - pay) / pay
    print("=" * 66)
    print("EMULATED HANDOVER TESTBED (loopback TCP, user-space rate limit)")
    print("=" * 66)
    print(f"units carried      : {len(units)}")
    print(f"payload bytes      : {pay:,}")
    print(f"wire bytes         : {wire:,}   (+{wire-pay} header bytes)")
    print(f"framing overhead   : {pct:.2f}%")
    eff_mbps = pay * 8.0 / dt / 1e6
    print(f"handover wall time : {dt*1000:.1f} ms at {RATE_MBPS} Mbps nominal")
    print(f"realised rate      : {eff_mbps:.2f} Mbps "
          f"(factor {eff_mbps/RATE_MBPS:.3f} of nominal)")

    # integrity: every unit that arrived must hash to what was sent
    ok = True
    for i, k in enumerate(units):
        got = node.received.get(i)
        if got is None or hashlib.sha256(got).hexdigest() != digest[k]:
            ok = False
    print(f"integrity check    : {'all units verified' if ok else 'FAILED'}")

    # ---- the part that matters for the paper ---------------------------
    r_ho_pay = A_TX * pay * 8.0 / (TAU_HO * 1e6)
    r_ho_wire = A_TX * wire * 8.0 / (TAU_HO * 1e6)
    print("\nfeasibility threshold, recomputed with real wire bytes")
    print(f"  R_ho from payload : {r_ho_pay:6.3f} Mbps")
    print(f"  R_ho from wire    : {r_ho_wire:6.3f} Mbps")
    print(f"  the criterion is optimistic by {100*(r_ho_wire/r_ho_pay-1):.2f}%")

    print("\nwhere the overhead concentrates:")
    for k in units:
        h = HDR.size
        p = payload_bytes[k]
        print(f"  {k:<16} {p:>9,} B  header {100*h/p:5.2f}% of payload")

    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    import csv
    with open(os.path.join(out, "testbed.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["payload_bytes", pay])
        w.writerow(["wire_bytes", wire])
        w.writerow(["framing_overhead_pct", f"{pct:.3f}"])
        w.writerow(["handover_ms", f"{dt*1000:.1f}"])
        w.writerow(["R_ho_payload_mbps", f"{r_ho_pay:.4f}"])
        w.writerow(["R_ho_wire_mbps", f"{r_ho_wire:.4f}"])
        w.writerow(["integrity", "ok" if ok else "failed"])
    print(f"\nwrote {out}\\testbed.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
