"""start_twin.py - launch the vendor's MAINDIALOG.exe and press the 启动 button that opens its UDP listener.

The dialog only binds the socket inside OnBnClickedBtnStart, so a headless start needs the button pressed.
BM_CLICK is posted to the button child window found by its control id.

Usage: python start_twin.py [--exe PATH] [--no-click]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import subprocess
import sys
import time
from pathlib import Path

BM_CLICK = 0x00F5
WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0201, 0x0202
IDC_BTN_START = 1001

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetDlgItem.restype = wt.HWND
user32.GetDlgItem.argtypes = [wt.HWND, ctypes.c_int]
user32.PostMessageW.restype = wt.BOOL
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.FindWindowW.restype = wt.HWND
user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]


def main() -> int:
    ap = argparse.ArgumentParser()
    # The OLD interface is the default on purpose: every number in the delivered plan came from it.
    # MAINDIALOG (without _old) is the new interface; its physics differ, so it cannot verify this plan.
    ap.add_argument("--exe", default=r"C:\Users\18435\Desktop\HERL-SS-TANKER-DELIVERY\MAINDIALOG_old\MAINDIALOG\Release\MAINDIALOG.exe")
    ap.add_argument("--no-click", action="store_true")
    args = ap.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print(f"exe not found: {exe}")
        return 2

    # The working directory matters: the DLL resolves its .cas project and log against it.
    proc = subprocess.Popen([str(exe)], cwd=str(exe.parent))
    print(f"started pid={proc.pid}  cwd={exe.parent}")

    hwnd = None
    for _ in range(100):
        time.sleep(0.1)
        hwnd = user32.FindWindowW(None, "MAINDIALOG")
        if not hwnd:
            hwnd = user32.FindWindowW("#32770", None)  # fallback: any dialog
        if hwnd:
            break
        if proc.poll() is not None:
            print("process exited early")
            return 3

    if not hwnd:
        print("main window not found")
        return 4
    print(f"main window hwnd=0x{hwnd:X}")

    if args.no_click:
        print("--no-click: leaving the app running without pressing 启动")
        return 0

    # The button sits inside a nested panel, so GetDlgItem on the top window returns nothing (err=1421) and posting a
    # click to it silently does nothing - the socket binds but the receive loop never starts, and every later request
    # just times out, which looks exactly like the solver wedging. Enumerate the descendants and match on the caption.
    btn = None
    kids = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def _collect(h, _):
        name = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(h, name, 256)
        kids.append((h, user32.GetDlgCtrlID(h), name.value))
        return True

    user32.EnumChildWindows.argtypes = [wt.HWND, ctypes.c_void_p, wt.LPARAM]
    user32.EnumChildWindows(hwnd, _collect, 0)
    for h, cid, name in kids:
        if "启动" in name:
            btn = h
            print(f"start button hwnd=0x{h:X} id={cid} caption={name!r}")
            break
    if btn is None:
        print("no control captioned 启动 in the window")
        return 5

    # Foreground the dialog and use BM_CLICK on the control. A posted WM_LBUTTONDOWN can be discarded while the window
    # is not active, which leaves the interface bound to its port but never entering its receive loop - the exact
    # failure that looks like a solver wedge from the client side.
    user32.ShowWindow(hwnd, 9)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.4)
    user32.SendMessageW(btn, BM_CLICK, 0, 0)
    print("start pressed")
    time.sleep(2.0)

    # A bound port proves nothing - the click is what starts the receive loop. Send one real request and require an
    # answer, otherwise the caller must not believe the interface is up.
    probe = json.dumps({
        "Name": "L01: Light ship condition",
        "Object": {"GroupLoad": [
            {"GroupLoadType": "cargo", "Tank": [{"AbName": n, "Fill": 0.0} for n in
                                                ["NO.1C.O.T.(P)", "NO.1C.O.T.(S)", "NO.2C.O.T.(P)",
                                                 "NO.2C.O.T.(S)", "NO.3C.O.T.(P)", "NO.3C.O.T.(S)",
                                                 "NO.4C.O.T.(P)", "NO.4C.O.T.(S)", "NO.5C.O.T.(P)",
                                                 "NO.5C.O.T.(S)"]]},
            {"GroupLoadType": "ballast", "Tank": [{"AbName": n, "Fill": 0.0} for n in
                                                  ["NO.1W.B.T.(P)", "NO.1W.B.T.(S)", "NO.2W.B.T.(P)",
                                                   "NO.2W.B.T.(S)", "NO.3W.B.T.(P)", "NO.3W.B.T.(S)",
                                                   "NO.4W.B.T.(P)", "NO.4W.B.T.(S)", "NO.5W.B.T.(P)",
                                                   "NO.5W.B.T.(S)", "A.P.T(P)", "A.P.T(S)", "F.P.T"]]},
        ]},
    }).encode("utf-8")
    alive = False
    import socket as _socket
    # The listen socket appears a moment after the click and can take a couple of seconds, so probe repeatedly: one
    # early attempt reports a false failure and the caller then pays for a restart it did not need.
    for _attempt in range(6):
        try:
            s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            s.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            s.bind(("", 8081))
            s.settimeout(6.0)
            s.sendto(probe, ("127.0.0.1", 8080))
            s.recvfrom(8192)
            alive = True
            print("probe answered: interface is live")
            s.close()
            break
        except Exception as exc:  # noqa: BLE001 - any failure means "not usable yet"
            print(f"probe attempt {_attempt + 1} failed: {type(exc).__name__}")
            try:
                s.close()
            except Exception:  # noqa: BLE001 - the socket may not exist yet
                pass
            time.sleep(2.0)

    # Report the listening socket so the caller knows the click worked.
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-NetUDPEndpoint -LocalPort 8080,8081 -ErrorAction SilentlyContinue | "
         "ForEach-Object { \"UDP {0}:{1} PID {2}\" -f $_.LocalAddress, $_.LocalPort, $_.OwningProcess }"],
        capture_output=True, text=True)
    print("listeners:")
    print(out.stdout.strip() or "  (none)")
    return 0 if alive else 6


if __name__ == "__main__":
    sys.exit(main())
