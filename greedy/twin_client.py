"""
Persistent-socket client for the vendor twin.

hydrostatic_api opens and binds a fresh UDP socket on every call. When a call is slow the client gives up, the socket
goes away, and the vendor exe's later reply bounces back as ICMP port-unreachable, which it reports as
"Recv错误：10054" - and after that it stops answering. One socket, bound once, used for every request, removes that
failure mode: there is always somebody listening on the reply port.

Usage (as a module):
    c = TwinClient(); c.query(oil, ballast); c.close()
"""
from __future__ import annotations

import json
import time

import numpy as np
from pathlib import Path

DEFAULT_OIL = [
    "NO.1C.O.T.(P)", "NO.1C.O.T.(S)", "NO.2C.O.T.(P)", "NO.2C.O.T.(S)", "NO.3C.O.T.(P)",
    "NO.3C.O.T.(S)", "NO.4C.O.T.(P)", "NO.4C.O.T.(S)", "NO.5C.O.T.(P)", "NO.5C.O.T.(S)",
]
DEFAULT_BALLAST = [
    "NO.1W.B.T.(P)", "NO.1W.B.T.(S)", "NO.2W.B.T.(P)", "NO.2W.B.T.(S)", "NO.3W.B.T.(P)",
    "NO.3W.B.T.(S)", "NO.4W.B.T.(P)", "NO.4W.B.T.(S)", "NO.5W.B.T.(P)", "NO.5W.B.T.(S)",
    "A.P.T(P)", "A.P.T(S)", "F.P.T",
]
METRICS = ["gm", "maxsfp", "maxbmp", "trim", "heel"]


def build_payload(oil_fill, ballast_fill) -> dict:
    """The exact request body the vendor's solver accepts. Its own default name is kept verbatim on purpose: the
    solver keys a lot of its behaviour off `Name`, so it must not be invented."""
    return {
        "Name": "L01: Light ship condition",
        "Object": {"GroupLoad": [
            {"GroupLoadType": "cargo", "Tank": [{"AbName": n, "Fill": float(f)}
                                                for n, f in zip(DEFAULT_OIL, oil_fill)]},
            {"GroupLoadType": "ballast", "Tank": [{"AbName": n, "Fill": float(f)}
                                                  for n, f in zip(DEFAULT_BALLAST, ballast_fill)]},
        ]},
    }


class DegenerateReply(RuntimeError):
    """The vendor's solver returned a placeholder instead of a hydrostatic state: it has no answer for this payload."""

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE
while not (_ROOT / "config_ver1.yaml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent

# 旧接口：当前交付方案的每一个数字都是它给的。新接口（MAINDIALOG）换了算法，数值不同。
EXE_OLD = str(_ROOT / "MAINDIALOG_old" / "MAINDIALOG" / "Release" / "MAINDIALOG.exe")
EXE_NEW = str(_ROOT / "MAINDIALOG" / "MAINDIALOG" / "Release" / "MAINDIALOG.exe")
START_SCRIPT = str(_HERE / "start_twin.py")


def restart_exe(exe: str = EXE_OLD, quiet: bool = True) -> bool:
    """Kill the vendor exe and start it again.

    Its per-call latency grows with mainLog.txt (about +11 ms per call), and truncating that file while the exe holds
    it open wedges the process - after which it reports "Recv错误：10054" and stops answering. A clean restart resets
    both the log and the latency without touching the file underneath the running process.
    """
    import subprocess
    import sys
    subprocess.run(["taskkill", "/F", "/IM", "MAINDIALOG.exe"], capture_output=True)
    time.sleep(2.0)
    p = subprocess.run([sys.executable, "-X", "utf8", START_SCRIPT, "--exe", exe],
                       capture_output=True, text=True)
    ok = "UDP 0.0.0.0:8080" in (p.stdout or "")
    if not quiet:
        print(p.stdout)
    time.sleep(1.0)
    return ok


class TwinClient:
    def __init__(self, server=("127.0.0.1", 8080), client_port=8081, timeout=120.0, restart_every=0, dump=None):
        import socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # On Windows SO_REUSEADDR lets a SECOND client bind the same reply port, and the vendor's exe then sends
        # every reply to just one of them. The other client silently reads a stranger's answer - which looks like
        # nonsense physics (identical values for +0.10 and -0.10, sudden 20-unit jumps), not like an error.
        # Refuse to share the port instead, so an overlapping run fails loudly at startup.
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.bind(("", client_port))
        except OSError as exc:
            raise RuntimeError(
                f"reply port {client_port} is already in use - another twin client is running. "
                f"Two clients on one reply port corrupt each other's readings, so this run is refused. "
                f"Wait for the other run to finish. ({exc})") from exc
        self.sock.settimeout(timeout)
        self.server = server
        self.calls = 0
        self.lat = []
        self.restart_every = restart_every
        self.restarts = 0
        self.dump = Path(dump).open("a", encoding="utf-8") if dump else None

    def _maybe_restart(self):
        if self.restart_every and self.calls and self.calls % self.restart_every == 0:
            if restart_exe():
                self.restarts += 1

    def query(self, oil_fill, ballast_fill, _retried=False):
        payload = build_payload(oil_fill, ballast_fill)
        # Written BEFORE the send, and flushed, so that if the solver wedges inside this request the dump ends with
        # exactly the body it never answered. That is the only way to name the offending input afterwards.
        if self.dump is not None:
            self.dump.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.dump.flush()
        t0 = time.perf_counter()
        self.sock.sendto(json.dumps(payload).encode("utf-8"), self.server)
        data, _ = self.sock.recvfrom(8192)
        self.lat.append(time.perf_counter() - t0)
        self.calls += 1
        self._maybe_restart()
        loading = json.loads(data.decode("utf-8")).get("Loading", {})
        vals = {m: float(loading.get(
            {"gm": "GM", "maxsfp": "MaxSFP", "maxbmp": "MaxBMP", "trim": "Trim", "heel": "Heel"}[m], 0.0))
            for m in METRICS}
        # A reply with an untouched MaxBMP and a negative GM is not a physical reading: the vendor's own calculation
        # never ran. It is deterministic per payload, so this is not a lost packet - the solver has no answer for this
        # particular loading condition. Ask once more, then report it as "no answer" rather than as a violation.
        if vals["maxbmp"] == 0.0 and vals["gm"] < 0.0:
            if not _retried:
                return self.query(oil_fill, ballast_fill, _retried=True)
            raise DegenerateReply(f"gm={vals['gm']:.2f} maxbmp=0 maxsfp={vals['maxsfp']:.1f}")
        return vals

    def predict(self, X):
        """Same surface as the fitted surrogate: (n, 23) fills -> (n, 5) metrics."""
        X = np.asarray(X, dtype=np.float32)
        out = np.zeros((len(X), 5), dtype=np.float32)
        for i, row in enumerate(X):
            v = self.query(row[:10].tolist(), row[10:].tolist())
            for j, m in enumerate(METRICS):
                out[i, j] = v[m]
        return out

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
