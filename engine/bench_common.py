"""Shared bits of the two benchmarks (Tracktion server vs Acapella Studio's current engine).

Both benchmarks play the same five part tracks of the same song for up to 60 s and,
every few seconds, make one mixer change to all five tracks at once:

    fader_down  gain -> -40 dB      fader_up  gain -> 0 dB
    mute_on                         mute_off
    fx_on       heavy EQ cut on     fx_off    EQ off

"Heard" is measured at the output: each audio block's peak is recorded with a
timestamp on the same clock as the command, and the change counts as heard at the
first block of a run of consecutive blocks (1 s for a drop, 100 ms for a rise) that cross a threshold relative to the median of
the 0.5 s before the command (down: 20 dB below it, fx: 6 dB below; up/off: 20 or
6 dB above it). This is the time until the speaker is fed different audio, minus
the driver/DAC output latency, which is reported separately.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

# (name, direction, threshold dB)
CYCLE = [
    ("fader_down", "down", 20.0),
    ("fader_up", "up", 20.0),
    ("mute_on", "down", 20.0),
    ("mute_off", "up", 20.0),
    ("fx_on", "down", 6.0),
    ("fx_off", "up", 6.0),
]

PART_NAMES = ("Lead", "Soprano", "Alto", "Tenor", "Bass")


@dataclass
class Event:
    name: str
    t_cmd: float            # ms, when the client issued it
    t_applied: float        # ms, when the engine had taken the change (server t_done / render done)
    heard_ms: float | None  # ms from t_cmd to the first changed output block (None = not detected)
    rtt_ms: float | None = None


def detect(blocks: list[tuple[float, float]], t_cmd: float, direction: str, thresh: float,
           window_ms: float = 500.0, run_ms: float | None = None) -> float | None:
    """blocks: (t_ms, peak_db) ascending. Returns ms after t_cmd of the first block of a
    run of >= run_ms of blocks past the threshold, or None."""
    before = [p for t, p in blocks if t_cmd - window_ms <= t < t_cmd]
    after = [(t, p) for t, p in blocks if t >= t_cmd]
    if len(before) < 4 or not after:
        return None
    if run_ms is None:
        # A drop must hold for 1 s (each state is held >= 1.5 s), so a rest in the
        # music is not mistaken for it; a rise out of the lowered state only 100 ms.
        run_ms = 1000.0 if direction == "down" else 100.0
    period = window_ms / len(before)
    run = max(3, int(round(run_ms / period)))
    ref = statistics.median(before)
    hit = 0
    for i, (t, p) in enumerate(after):
        ok = p < ref - thresh if direction == "down" else p > ref + thresh
        hit = hit + 1 if ok else 0
        if hit == run:
            return after[i - run + 1][0] - t_cmd
    return None


def trace(blocks: list[tuple[float, float]], t0: float, bin_ms: float = 50.0) -> list[list[float]]:
    """Max peak per bin, times relative to t0, for eyeballing a run."""
    bins: dict[int, float] = {}
    for t, p in blocks:
        if t < t0:
            continue
        i = int((t - t0) // bin_ms)
        bins[i] = max(bins.get(i, -200.0), p)
    return [[i * bin_ms, round(p, 1)] for i, p in sorted(bins.items())]


def summarise(events: list[Event]) -> dict[str, dict[str, float | int | None]]:
    out = {}
    for name, _, _ in CYCLE:
        evs = [e for e in events if e.name == name]
        heard = [e.heard_ms for e in evs if e.heard_ms is not None]
        applied = [e.t_applied - e.t_cmd for e in evs]
        rtt = [e.rtt_ms for e in evs if e.rtt_ms is not None]
        out[name] = {
            "n": len(evs),
            "detected": len(heard),
            "heard_median_ms": round(statistics.median(heard), 1) if heard else None,
            "heard_max_ms": round(max(heard), 1) if heard else None,
            "applied_median_ms": round(statistics.median(applied), 1) if applied else None,
            "rtt_median_ms": round(statistics.median(rtt), 2) if rtt else None,
        }
    return out


def process_cpu(procs) -> float:
    """Sum of user+system CPU seconds of a list of psutil-less pids (Windows only)."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.windll.kernel32
    total = 0.0
    for pid in procs:
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            continue
        c, e, kt, ut = (wintypes.FILETIME() for _ in range(4))
        if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
            for ft in (kt, ut):
                total += ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
        k32.CloseHandle(h)
    return total


def child_pids(pid: int) -> list[int]:
    """Direct and indirect children of pid (Toolhelp snapshot)."""
    import ctypes
    from ctypes import wintypes

    class PE(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_char * 260)]

    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    pe = PE()
    pe.dwSize = ctypes.sizeof(PE)
    parents = {}
    ok = k32.Process32First(snap, ctypes.byref(pe))
    while ok:
        parents[pe.th32ProcessID] = pe.th32ParentProcessID
        ok = k32.Process32Next(snap, ctypes.byref(pe))
    k32.CloseHandle(snap)
    out, frontier = [], {pid}
    while frontier:
        nxt = {c for c, p in parents.items() if p in frontier and c not in out and c != pid}
        out.extend(nxt)
        frontier = nxt
    return out
