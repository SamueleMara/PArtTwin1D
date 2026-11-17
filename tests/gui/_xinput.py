"""Real X11 pointer injection via libXtst (XTest) + window lookup via xwininfo. Test helper only."""
import ctypes, subprocess, time
X = ctypes.cdll.LoadLibrary("libX11.so.6"); XT = ctypes.cdll.LoadLibrary("libXtst.so.6")
X.XOpenDisplay.restype = ctypes.c_void_p; X.XOpenDisplay.argtypes = [ctypes.c_char_p]
X.XFlush.argtypes = [ctypes.c_void_p]
XT.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
XT.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
D = X.XOpenDisplay(b":1")
def move(x, y): XT.XTestFakeMotionEvent(D, -1, int(x), int(y), 0); X.XFlush(D)
def button(b, down): XT.XTestFakeButtonEvent(D, b, 1 if down else 0, 0); X.XFlush(D)
def drag(b, x0, y0, x1, y1, steps=25, dt=0.02):
    move(x0, y0); time.sleep(0.15); button(b, True); time.sleep(0.05)
    for i in range(1, steps + 1):
        move(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps); time.sleep(dt)
    button(b, False); time.sleep(0.2)
def click(x, y): move(x, y); time.sleep(0.15); button(1, True); time.sleep(0.08); button(1, False); time.sleep(0.2)
def wheel(n, up=True):
    for _ in range(n): button(4 if up else 5, True); button(4 if up else 5, False); time.sleep(0.03)
def window_pid(wid):
    out = subprocess.run(["xprop", "-id", wid, "_NET_WM_PID"], capture_output=True, text=True).stdout
    try:
        return int(out.strip().split("=")[-1])
    except ValueError:
        return None


def sapien_windows(pid=None):
    """SAPIEN viewer windows; with pid, only those owned by that process."""
    return [w for w in _all_sapien_windows() if pid is None or window_pid(w[0]) == pid]


def _all_sapien_windows():
    tree = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
    out = []
    for l in tree.splitlines():
        if '"SAPIEN": ("SAPIEN"' in l:
            wid = l.split()[0]
            info = subprocess.run(["xwininfo", "-id", wid], capture_output=True, text=True).stdout
            g = {k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in info.splitlines() if ":" in ln)}
            out.append((wid, int(g["Absolute upper-left X"]), int(g["Absolute upper-left Y"]), int(g["Width"]), int(g["Height"]), g.get("Map State")))
    return out
