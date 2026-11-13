"""sleep_guard.py — 在长任务运行期间阻止系统进入睡眠/休眠。

为什么需要：一次完整迭代是"SAC 训练（数小时）+ GA（约 1 小时）+ 真机终检"
的组合。若中途系统睡眠，进程会被挂起或杀掉，几小时的计算全部作废，而且
真机终检可能残留半写的方案文件。

做法：用 Windows 的 SetThreadExecutionState 申请一个 system-required 电源请求。
这是**非管理员**即可用的标准做法（powercfg /requests 需要管理员，但本方式不需要）。

用法（可作上下文管理器，也可手动开关）：

    from sleep_guard import SleepGuard
    with SleepGuard():
        run_the_long_thing()

    # 或
    g = SleepGuard(); g.enable()
    try: ...
    finally: g.disable()

在非 Windows 平台或 API 不可用时静默降级（不报错、不影响主流程）。
"""
import sys

# SetThreadExecutionState 的常量
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_AWAYMODE_REQUIRED = 0x00000040
_ES_DISPLAY_REQUIRED = 0x00000002


class SleepGuard:
    def __init__(self, keep_display=False, verbose=True):
        # 默认只保系统不休眠，不强制点亮屏幕（屏幕可以正常熄灭，省电且不打扰）
        self.keep_display = bool(keep_display)
        self.verbose = bool(verbose)
        self._enabled = False
        self._api = None
        if sys.platform == "win32":
            try:
                import ctypes
                self._api = ctypes.windll.kernel32.SetThreadExecutionState
                self._api.restype = ctypes.c_ulong
            except Exception:
                self._api = None

    @property
    def supported(self):
        return self._api is not None

    def enable(self):
        if self._enabled or self._api is None:
            return self._enabled
        flags = _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED
        if self.keep_display:
            flags |= _ES_DISPLAY_REQUIRED
        try:
            prev = self._api(flags)
            # 返回 0 表示失败（可能被策略禁止）
            if prev == 0:
                if self.verbose:
                    print("[sleep-guard] [warn] SetThreadExecutionState 返回 0，"
                          "系统睡眠未被阻止（可能受组策略限制）")
                return False
            self._enabled = True
            if self.verbose:
                print("[sleep-guard] 已申请电源请求：任务运行期间系统不会休眠")
            return True
        except Exception as e:
            if self.verbose:
                print(f"[sleep-guard] [warn] 启用失败: {e}")
            return False

    def disable(self):
        if not self._enabled or self._api is None:
            return
        try:
            self._api(_ES_CONTINUOUS)
        except Exception:
            pass
        finally:
            self._enabled = False
            if self.verbose:
                print("[sleep-guard] 已释放电源请求")

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, *exc):
        self.disable()
        return False


if __name__ == "__main__":
    import time
    g = SleepGuard()
    print(f"supported={g.supported}")
    if g.supported:
        g.enable()
        print("holding for 3s ...")
        time.sleep(3)
        g.disable()
    else:
        print("not on Windows or API unavailable")
