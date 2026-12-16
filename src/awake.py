"""Keep Windows from idle-sleeping while the app has work running (2026-11-28).

SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) is tied to the CALLING THREAD and ends with it, so one
long-lived daemon thread of the app process owns it: acquire() / release() (or `with AWAKE.hold():`) from any thread
count holders, and that thread sets the flag while the count is > 0 and clears it at 0. The display may still turn
off (no ES_DISPLAY_REQUIRED). If the app exits or crashes, Windows drops the flag with the process.
Check: `powercfg /requests` (admin) lists the app's python under SYSTEM while a job runs.
"""
import sys
import threading
from contextlib import contextmanager

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class KeepAwake:
    def __init__(self):
        self.n = 0
        self.held = False                   # what the owner thread last told Windows
        self.cv = threading.Condition()
        self.thread = None
        self.prev = None                    # (tests) the thread's previous state returned by the last call

    def _set(self, on):
        if sys.platform != "win32":
            return True
        import ctypes
        f = ctypes.windll.kernel32.SetThreadExecutionState
        f.restype = ctypes.c_uint32
        f.argtypes = [ctypes.c_uint32]
        self.prev = f(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
        return self.prev != 0

    def _loop(self):
        with self.cv:
            while True:
                self.cv.wait_for(lambda: (self.n > 0) != self.held)
                want = self.n > 0
                try:
                    self._set(want)
                except Exception:  # noqa: BLE001  (never stops a job)
                    pass
                self.held = want
                self.cv.notify_all()

    def _ensure(self):
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._loop, name="keep-awake", daemon=True)
            self.thread.start()

    def acquire(self):
        with self.cv:
            self._ensure()
            self.n += 1
            self.cv.notify_all()

    def release(self):
        with self.cv:
            self.n = max(0, self.n - 1)
            self.cv.notify_all()

    def wait_state(self, on, timeout=5.0):
        """(tests) wait until the owner thread has applied the wanted state."""
        with self.cv:
            return self.cv.wait_for(lambda: self.held == on, timeout)

    @contextmanager
    def hold(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()


AWAKE = KeepAwake()
