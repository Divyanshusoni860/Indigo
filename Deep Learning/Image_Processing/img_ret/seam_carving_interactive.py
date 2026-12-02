#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
seam_carving_interactive.py
===========================
Content-aware image resizing (Avidan & Shamir 2007; forward energy: Rubinstein et al. 2008)
with an interactive, real-time seam viewer and a full call-tree log.

WHY THE SLIDER IS INSTANT
-------------------------
Seams are computed ONCE, up front.  For every original pixel we store the iteration in which
it was removed (the "order map").  After that:
    remove k seams -> keep pixels with order < 0 or order >= k      (one boolean mask)
    add    k seams -> duplicate pixels with 0 <= order < k          (one np.repeat)
    show   k seams -> paint  pixels with 0 <= order < k             (one boolean mask)
so every slider move costs O(H*W) NumPy work (a few ms) no matter how many seams are involved.

BACKENDS (precompute only)
--------------------------
cpp   : embedded C++ kernel, compiled on first run with g++/clang++ (-O3 -march=native) and
        loaded via ctypes.  Fastest.  Needs a C++ compiler on PATH.
numpy : pure NumPy fallback.  Always works, same results (bit-identical order map), slower.
auto  : cpp if it compiles, else numpy.

USAGE
-----
    pip install numpy opencv-python          # opencv-python, NOT -headless (needs GUI windows)
    python seam_carving_interactive.py photo.jpg
    python seam_carving_interactive.py photo.jpg --energy forward --axis height
    python seam_carving_interactive.py                      # built-in synthetic demo image
    python seam_carving_interactive.py photo.jpg --headless --delta -120   # no windows, writes PNGs

KEYS (focus any window)
-----------------------
    a / d    remove / add 1 seam          z / c    remove / add 10 seams
    v        overlay style: red -> rainbow(by seam order) -> off      (latest seam = yellow)
    m        toggle energy: backward (classic) <-> forward (fewer artifacts), recomputes seams
    p        play / pause sweep           r        reset to original
    s        save overlay + result PNGs   q / Esc  quit
    Trackbar in window 2: centre = original, left = remove seams, right = add seams.

LOGGING (every run)
-------------------
logs/seam_carving_<timestamp>.log contains
  1. a chronological event log (when each function is called, caller, args, duration, importance)
  2. the FUNCTION CALL TREE (blueprint) with call counts and inclusive times
  3. a FUNCTION REGISTRY table (importance, description, calls, total/avg time)
Importance: CRITICAL > HIGH > MEDIUM > LOW (see IMPORTANCE_LEGEND).
Use --log-detail N to change how many calls per function are logged line-by-line (rest are counted).
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import datetime
import functools
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict, defaultdict

import cv2
import numpy as np

# =============================================================================================
#  LOGGING / CALL-TREE TRACER
# =============================================================================================
IMPORTANCE_LEGEND = OrderedDict([
    ("CRITICAL", "algorithm core: a bug or slowdown here breaks / dominates the whole program"),
    ("HIGH", "major pipeline stage the core depends on"),
    ("MEDIUM", "supporting step (setup, I/O, compilation)"),
    ("LOW", "UI glue / tiny helper / bookkeeping"),
])
_RANK = {name: i for i, name in enumerate(IMPORTANCE_LEGEND)}


class _Fn(object):
    __slots__ = ("name", "importance", "desc", "calls", "total", "seq")

    def __init__(self, name, importance, desc, seq):
        self.name, self.importance, self.desc, self.seq = name, importance, desc, seq
        self.calls = 0
        self.total = 0.0


def _summ(args, kwargs):
    """Short, safe description of call arguments for the log."""
    def one(v):
        if isinstance(v, np.ndarray):
            return "ndarray%s:%s" % (tuple(v.shape), v.dtype)
        if isinstance(v, (bool, int, float, str, type(None))):
            r = repr(v)
            return r if len(r) <= 40 else r[:37] + "..."
        return "<%s>" % type(v).__name__
    parts = [one(a) for a in args] + ["%s=%s" % (k, one(v)) for k, v in kwargs.items()]
    return ", ".join(parts)


class Tracer(object):
    """Records every call of every @traced function: event log + aggregated call tree."""

    def __init__(self, max_detail=25):
        self.max_detail = max_detail
        self.registry = OrderedDict()
        self.edges = OrderedDict()          # (caller, callee) -> [calls, inclusive seconds]
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._fh = None
        self._pending = []
        self.path = None
        self._t0 = time.perf_counter()
        self._finished = False

    # ---- file handling ------------------------------------------------------------------
    def open(self, log_dir="logs", prefix="seam_carving"):
        if self._fh is not None:
            return self.path
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, "%s_%s.log" % (prefix, stamp))
        self._fh = open(self.path, "w", encoding="utf-8", buffering=1)
        head = [
            "=" * 100,
            " SEAM CARVING - CALL LOG",
            " started : %s" % datetime.datetime.now().isoformat(timespec="seconds"),
            " runtime : python %s | numpy %s | opencv %s | %s" % (
                platform.python_version(), np.__version__, cv2.__version__, platform.platform()),
            " legend  :",
        ] + ["            %-8s %s" % (k, v) for k, v in IMPORTANCE_LEGEND.items()] + [
            " format  : +seconds  <indent = call depth>  ▶ enter / ◀ exit(duration)",
            "=" * 100,
        ]
        with self._lock:
            self._fh.write("\n".join(head) + "\n")
            for line in self._pending:
                self._fh.write(line + "\n")
            self._pending = []
        return self.path

    def _ts(self):
        return "+%9.4fs" % (time.perf_counter() - self._t0)

    def _emit(self, line):
        with self._lock:
            if self._fh is None:
                self._pending.append(line)
            else:
                self._fh.write(line + "\n")

    def note(self, text):
        self._emit("%s  # %s" % (self._ts(), text))

    # ---- registration / calls -----------------------------------------------------------
    def register(self, fn, importance, desc):
        name = fn.__qualname__
        doc = ((fn.__doc__ or "").strip().splitlines() or [""])[0]
        info = _Fn(name, importance, desc or doc, len(self.registry))
        self.registry[name] = info
        return info

    def call(self, info, fn, args, kwargs):
        stack = getattr(self._tls, "stack", None)
        if stack is None:
            stack = self._tls.stack = []
        caller = stack[-1] if stack else "<root>"
        pad = "│  " * len(stack)
        with self._lock:
            info.calls += 1
            n = info.calls
        verbose = n <= self.max_detail
        if verbose:
            self._emit("%s %s▶ %s [%s] call#%d caller=%s args=(%s)" % (
                self._ts(), pad, info.name, info.importance, n, caller, _summ(args, kwargs)))
        elif n == self.max_detail + 1:
            self._emit("%s %s… %s: further calls are counted but not logged line-by-line" % (
                self._ts(), pad, info.name))
        stack.append(info.name)
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        except BaseException as exc:
            self._emit("%s %s✖ %s raised %s: %s" % (self._ts(), pad, info.name, type(exc).__name__, exc))
            raise
        finally:
            dt = time.perf_counter() - t0
            stack.pop()
            with self._lock:
                info.total += dt
                e = self.edges.setdefault((caller, info.name), [0, 0.0])
                e[0] += 1
                e[1] += dt
            if verbose:
                self._emit("%s %s◀ %s %.3f ms" % (self._ts(), pad, info.name, dt * 1e3))

    # ---- end-of-run report --------------------------------------------------------------
    def finish(self):
        if self._finished:
            return
        self._finished = True
        if self._fh is None and not any(i.calls for i in self.registry.values()):
            return
        if self._fh is None:
            self.open()
        children = defaultdict(list)
        for (caller, callee), (calls, secs) in self.edges.items():
            children[caller].append((callee, calls, secs))
        out = ["", "=" * 100, " FUNCTION CALL TREE (blueprint)   [importance] xcalls  inclusive-time", "=" * 100, "<root>"]

        def walk(node, prefix, path):
            kids = children.get(node, [])
            for i, (callee, calls, secs) in enumerate(kids):
                last = i == len(kids) - 1
                info = self.registry[callee]
                label = "%s [%s] x%d  %.2f ms" % (callee, info.importance, calls, secs * 1e3)
                if callee in path:
                    out.append(prefix + ("└── " if last else "├── ") + label + "  (recursive)")
                    continue
                out.append(prefix + ("└── " if last else "├── ") + label)
                walk(callee, prefix + ("    " if last else "│   "), path | {callee})

        walk("<root>", "", frozenset())

        out += ["", "=" * 100, " FUNCTION REGISTRY (static blueprint, sorted by importance)", "=" * 100,
                "%-38s %-9s %7s %12s %10s  %s" % ("function", "import.", "calls", "total ms", "avg ms", "purpose")]
        for info in sorted(self.registry.values(), key=lambda i: (_RANK[i.importance], i.seq)):
            avg = (info.total / info.calls * 1e3) if info.calls else 0.0
            out.append("%-38s %-9s %7d %12.3f %10.4f  %s" % (
                info.name, info.importance, info.calls, info.total * 1e3, avg, info.desc))
        out.append("")
        with self._lock:
            self._fh.write("\n".join(out) + "\n")
            self._fh.close()
        try:
            print("[log] call log + function blueprint written to: %s" % self.path)
        except Exception:
            pass


TRACER = Tracer()
atexit.register(TRACER.finish)


def traced(importance="MEDIUM", desc=""):
    """Decorator: log every call (caller, args, duration) and feed the call tree."""
    if importance not in IMPORTANCE_LEGEND:
        raise ValueError("importance must be one of %s" % list(IMPORTANCE_LEGEND))

    def deco(fn):
        info = TRACER.register(fn, importance, desc)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return TRACER.call(info, fn, args, kwargs)
        return wrapper
    return deco


# =============================================================================================
#  C++ KERNEL  (whole seam-order precompute: energy -> DP -> backtrack -> remove, N times)
# =============================================================================================
_CPP_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <vector>
#ifdef _WIN32
#define SC_API __declspec(dllexport)
#else
#define SC_API
#endif

// gray : H*W float32, row-major.   mode 0 = backward energy, 1 = forward energy.
// order: H*W int32 out, order[p] = index of the seam that removed pixel p (-1 = never removed).
// costs: nseams float32 out, total energy of every seam.   returns 0 on success.
extern "C" SC_API int carve_order(const float* gray, int H, int W, int nseams, int mode,
                                  int32_t* order, float* costs)
{
    if (H < 2 || W < 3 || nseams < 0 || nseams >= W - 1) return 1;
    const size_t N = (size_t)H * W;
    const float INF = std::numeric_limits<float>::infinity();
    std::vector<float> img(gray, gray + N), M(N), E(N);
    std::vector<int32_t> col(N);
    std::vector<int8_t> bt(N);
    std::vector<int> seam(H);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j) { col[(size_t)i * W + j] = j; order[(size_t)i * W + j] = -1; }

    int cw = W;                                   // current width; row stride stays W
    for (int s = 0; s < nseams; ++s) {
        if (mode == 0) {                          // ---- backward energy: |dx| + |dy|
            for (int i = 0; i < H; ++i) {
                const float* r  = &img[(size_t)i * W];
                const float* up = &img[(size_t)(i > 0 ? i - 1 : 0) * W];
                const float* dn = &img[(size_t)(i < H - 1 ? i + 1 : H - 1) * W];
                float* e = &E[(size_t)i * W];
                for (int j = 0; j < cw; ++j) {
                    float l = r[j > 0 ? j - 1 : 0], rr = r[j < cw - 1 ? j + 1 : cw - 1];
                    e[j] = std::fabs(rr - l) + std::fabs(dn[j] - up[j]);
                }
            }
            std::memcpy(&M[0], &E[0], (size_t)cw * sizeof(float));
            for (int i = 1; i < H; ++i) {
                const float* pm = &M[(size_t)(i - 1) * W];
                const float* e = &E[(size_t)i * W];
                float* m = &M[(size_t)i * W];
                int8_t* b = &bt[(size_t)i * W];
                for (int j = 0; j < cw; ++j) {
                    float best = (j > 0) ? pm[j - 1] : INF; int8_t d = -1;
                    if (pm[j] < best) { best = pm[j]; d = 0; }
                    if (j < cw - 1 && pm[j + 1] < best) { best = pm[j + 1]; d = 1; }
                    m[j] = e[j] + best; b[j] = d;
                }
            }
        } else {                                  // ---- forward energy (Rubinstein 2008)
            for (int j = 0; j < cw; ++j) M[j] = 0.0f;
            for (int i = 1; i < H; ++i) {
                const float* c = &img[(size_t)i * W];
                const float* u = &img[(size_t)(i - 1) * W];
                const float* pm = &M[(size_t)(i - 1) * W];
                float* m = &M[(size_t)i * W];
                int8_t* b = &bt[(size_t)i * W];
                for (int j = 0; j < cw; ++j) {
                    float l = c[j > 0 ? j - 1 : 0], r = c[j < cw - 1 ? j + 1 : cw - 1];
                    float cU = std::fabs(r - l);
                    float cL = cU + std::fabs(u[j] - l);
                    float cR = cU + std::fabs(u[j] - r);
                    float vl = (j > 0) ? pm[j - 1] + cL : INF;
                    float vm = pm[j] + cU;
                    float vr = (j < cw - 1) ? pm[j + 1] + cR : INF;
                    float best = vl; int8_t d = -1;
                    if (vm < best) { best = vm; d = 0; }
                    if (vr < best) { best = vr; d = 1; }
                    m[j] = best; b[j] = d;
                }
            }
        }
        // ---- backtrack from cheapest bottom pixel
        const float* last = &M[(size_t)(H - 1) * W];
        int j = 0;
        for (int x = 1; x < cw; ++x) if (last[x] < last[j]) j = x;
        costs[s] = last[j];
        seam[H - 1] = j;
        for (int i = H - 1; i > 0; --i) { j += bt[(size_t)i * W + j]; seam[i - 1] = j; }
        // ---- record order + remove seam (shift row tails left)
        for (int i = 0; i < H; ++i) {
            const size_t base = (size_t)i * W;
            const int sj = seam[i];
            order[base + col[base + sj]] = s;
            const int tail = cw - 1 - sj;
            if (tail > 0) {
                std::memmove(&img[base + sj], &img[base + sj + 1], (size_t)tail * sizeof(float));
                std::memmove(&col[base + sj], &col[base + sj + 1], (size_t)tail * sizeof(int32_t));
            }
        }
        --cw;
    }
    return 0;
}
"""


@traced("MEDIUM", "Compile the embedded C++ kernel with g++/clang++ (cached by source hash).")
def compile_cpp_kernel(cache_dir):
    cxx = None
    for cand in ("g++", "clang++", "c++"):
        cxx = shutil.which(cand)
        if cxx:
            break
    if cxx is None:
        TRACER.note("no C++ compiler found on PATH -> numpy backend will be used")
        return None
    tag = hashlib.sha1(_CPP_SRC.encode("utf-8")).hexdigest()[:12]
    ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    os.makedirs(cache_dir, exist_ok=True)
    src = os.path.join(cache_dir, "seam_core_%s.cpp" % tag)
    lib = os.path.join(cache_dir, "seam_core_%s%s" % (tag, ext))
    if os.path.exists(lib):
        TRACER.note("using cached kernel %s" % lib)
        return lib
    with open(src, "w") as fh:
        fh.write(_CPP_SRC)
    for flags in (["-O3", "-march=native"], ["-O3"]):
        cmd = [cxx] + flags + ["-std=c++11", "-shared", "-fPIC", src, "-o", lib]
        res = subprocess.run(cmd, capture_output=True, text=True)
        TRACER.note("compile %s -> rc=%d" % (" ".join(cmd), res.returncode))
        if res.returncode == 0:
            return lib
        TRACER.note("compiler stderr: %s" % res.stderr.strip()[:300])
    return None


@traced("HIGH", "Load the compiled kernel through ctypes and declare its signature.")
def load_cpp_backend(cache_dir):
    path = compile_cpp_kernel(cache_dir)
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(os.path.abspath(path))
    except OSError as exc:
        TRACER.note("could not load kernel: %s" % exc)
        return None
    fn = lib.carve_order
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_void_p, ctypes.c_void_p]
    return fn


@traced("CRITICAL", "C++ backend: compute removal order of every pixel for nseams seams.")
def cpp_order(fn, gray, nseams, mode):
    gray = np.ascontiguousarray(gray, dtype=np.float32)
    H, W = gray.shape
    order = np.empty((H, W), np.int32)
    costs = np.zeros(max(nseams, 1), np.float32)
    rc = fn(gray.ctypes.data, H, W, nseams, mode, order.ctypes.data, costs.ctypes.data)
    if rc != 0:
        raise ValueError("C++ kernel rejected arguments (H=%d W=%d nseams=%d)" % (H, W, nseams))
    return order, costs[:nseams]


# =============================================================================================
#  NUMPY FALLBACK BACKEND
# =============================================================================================
@traced("HIGH", "Backward energy |dI/dx|+|dI/dy| with replicated borders.")
def energy_backward(img):
    l = np.empty_like(img); r = np.empty_like(img)
    u = np.empty_like(img); d = np.empty_like(img)
    l[:, 0] = img[:, 0]; l[:, 1:] = img[:, :-1]
    r[:, -1] = img[:, -1]; r[:, :-1] = img[:, 1:]
    u[0] = img[0]; u[1:] = img[:-1]
    d[-1] = img[-1]; d[:-1] = img[1:]
    return np.abs(r - l) + np.abs(d - u)


@traced("CRITICAL", "NumPy dynamic programming: cheapest top-to-bottom vertical seam on the current image.")
def find_seam_numpy(img, mode):
    H, cw = img.shape
    inf = np.float32(np.inf)
    ar = np.arange(cw)
    bt = np.zeros((H, cw), np.int8)
    if mode == 0:
        M = energy_backward(img)
        cL = cU = cR = None
    else:
        l = np.empty_like(img); r = np.empty_like(img); u = np.empty_like(img)
        l[:, 0] = img[:, 0]; l[:, 1:] = img[:, :-1]
        r[:, -1] = img[:, -1]; r[:, :-1] = img[:, 1:]
        u[0] = img[0]; u[1:] = img[:-1]
        cU = np.abs(r - l)
        cL = cU + np.abs(u - l)
        cR = cU + np.abs(u - r)
        M = np.zeros((H, cw), np.float32)
    left = np.empty(cw, np.float32)
    right = np.empty(cw, np.float32)
    for i in range(1, H):
        prev = M[i - 1]
        left[0] = inf; left[1:] = prev[:-1]
        right[-1] = inf; right[:-1] = prev[1:]
        if mode == 0:
            stack = np.stack((left, prev, right))
        else:
            stack = np.stack((left + cL[i], prev + cU[i], right + cR[i]))
        idx = stack.argmin(axis=0)
        best = stack[idx, ar]
        if mode == 0:
            M[i] += best
        else:
            M[i] = best
        bt[i] = idx - 1
    j = int(M[-1].argmin())
    cost = float(M[-1, j])
    seam = np.empty(H, np.int64)
    seam[-1] = j
    for i in range(H - 1, 0, -1):
        j += int(bt[i, j])
        seam[i - 1] = j
    return seam, cost


@traced("CRITICAL", "NumPy backend: find + remove seams one by one, recording removal order per pixel.")
def numpy_order(gray, nseams, mode):
    H, W = gray.shape
    img = np.ascontiguousarray(gray, np.float32)
    col = np.tile(np.arange(W, dtype=np.int32), (H, 1))
    order = np.full((H, W), -1, np.int32)
    costs = np.zeros(nseams, np.float32)
    rows = np.arange(H)
    for s in range(nseams):
        seam, cost = find_seam_numpy(img, mode)
        costs[s] = cost
        order[rows, col[rows, seam]] = s
        keep = np.ones(img.shape, bool)
        keep[rows, seam] = False
        cw = img.shape[1] - 1
        img = img[keep].reshape(H, cw)
        col = col[keep].reshape(H, cw)
    return order, costs


# =============================================================================================
#  SEAM CARVER  (order map + O(HW) renderers)
# =============================================================================================
class SeamCarver(object):
    """Holds the image and the seam order map; renders any 'add/remove k seams' state instantly."""

    @traced("MEDIUM", "Store image + settings, pick backend (cpp/numpy), build rainbow LUT.")
    def __init__(self, bgr, vertical=True, mode=0, max_seams=None, backend="auto", cache_dir=".seam_cache"):
        self.img = np.ascontiguousarray(bgr)
        self.vertical = vertical            # True: seams are vertical (width changes)
        self.mode = mode                    # 0 backward, 1 forward energy
        H, W = self.img.shape[:2]
        span = W if vertical else H
        if span < 5:
            raise ValueError("image too small for seam carving")
        self.max_seams = int(min(max_seams if max_seams else span // 2, span - 2))
        self.fn = None if backend == "numpy" else load_cpp_backend(cache_dir)
        if backend == "cpp" and self.fn is None:
            raise RuntimeError("--backend cpp requested but the C++ kernel could not be built/loaded")
        self.backend_name = "cpp" if self.fn is not None else "numpy"
        n = max(self.max_seams, 2)
        self.lut = cv2.applyColorMap(np.linspace(0, 255, n).astype(np.uint8).reshape(-1, 1),
                                     cv2.COLORMAP_TURBO).reshape(-1, 3)
        self.order = None
        self.costs = None
        self.compute_ms = 0.0

    @traced("LOW", "Swap the first two axes when seams are horizontal (self-inverse).")
    def _w(self, a):
        return a if self.vertical else np.swapaxes(a, 0, 1)

    @traced("CRITICAL", "Compute ALL seams once -> order map (display orientation) + per-seam costs.")
    def compute_seams(self):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = np.ascontiguousarray(self._w(gray))
        if self.fn is not None:
            order, costs = cpp_order(self.fn, g, self.max_seams, self.mode)
        else:
            order, costs = numpy_order(g, self.max_seams, self.mode)
        self.order = np.ascontiguousarray(self._w(order))
        self.costs = costs
        self.compute_ms = (time.perf_counter() - t0) * 1e3
        TRACER.note("seam order computed: %d seams, backend=%s, energy=%s, %.1f ms" % (
            self.max_seams, self.backend_name, "forward" if self.mode else "backward", self.compute_ms))

    @traced("HIGH", "Switch energy model (backward/forward) and recompute every seam.")
    def set_mode(self, mode):
        self.mode = int(mode)
        self.compute_seams()

    @traced("HIGH", "Image with the first k seams removed: one boolean mask on the order map.")
    def remove_seams(self, k):
        img = self._w(self.img)
        o = self._w(self.order)
        Hw, Ww = o.shape
        keep = (o < 0) | (o >= k)
        out = img[keep].reshape(Hw, Ww - k, 3)
        return np.ascontiguousarray(self._w(out))

    @traced("HIGH", "Image enlarged by k seams: duplicate the k cheapest seams (averaged with right neighbour).")
    def add_seams(self, k):
        img = self._w(self.img)
        o = self._w(self.order)
        Hw, Ww = o.shape
        rem = (o >= 0) & (o < k)
        counts = rem.ravel().astype(np.int64) + 1
        flat = img.reshape(-1, 3)
        out = flat[np.repeat(np.arange(flat.shape[0]), counts)]
        right = np.concatenate((img[:, 1:], img[:, -1:]), axis=1)
        dup = ((img.astype(np.uint16) + right) >> 1).astype(np.uint8).reshape(-1, 3)
        ends = np.cumsum(counts)
        sel = np.flatnonzero(rem.ravel())
        out[ends[sel] - 1] = dup[sel]
        return np.ascontiguousarray(self._w(out.reshape(Hw, Ww + k, 3)))

    @traced("HIGH", "Result image for a signed delta: <0 remove |delta| seams, >0 add delta seams.")
    def render_result(self, delta):
        n = min(abs(int(delta)), self.max_seams)
        if n == 0:
            return self.img.copy()
        return self.remove_seams(n) if delta < 0 else self.add_seams(n)

    @traced("MEDIUM", "Original image with the first |delta| seams painted (latest seam = yellow).")
    def draw_overlay(self, delta, style=1):
        out = self.img.copy()
        n = min(abs(int(delta)), self.max_seams)
        if n == 0 or style == 0:
            return out
        o = self.order
        m = (o >= 0) & (o < n)
        if style == 1:
            out[m] = (0, 0, 255)
        else:
            out[m] = self.lut[o[m]]
        out[o == n - 1] = (0, 255, 255)
        return out

    @traced("LOW", "Colour-mapped gradient-magnitude image for the energy window.")
    def energy_image(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        e = energy_backward(gray)
        e = (255.0 * e / max(float(e.max()), 1e-6)).astype(np.uint8)
        return cv2.applyColorMap(e, cv2.COLORMAP_INFERNO)


# =============================================================================================
#  I/O HELPERS
# =============================================================================================
@traced("LOW", "Draw outlined text (readable on any background).")
def _put(img, text, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


@traced("MEDIUM", "Synthetic test picture (sky, sun, mountains, two pillars) so the tool runs without a photo.")
def make_demo_image(h=340, w=520):
    ramp = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 200 - 120 * ramp
    img[..., 1] = 160 - 60 * ramp
    img[..., 2] = 90 + 40 * ramp
    img = img.astype(np.uint8)
    cv2.circle(img, (int(w * .78), int(h * .22)), 34, (60, 200, 255), -1, cv2.LINE_AA)
    pts = np.array([[0, h], [0, int(h * .7)], [int(w * .25), int(h * .45)], [int(w * .45), int(h * .72)],
                    [int(w * .65), int(h * .5)], [w, int(h * .75)], [w, h]], np.int32)
    cv2.fillPoly(img, [pts], (50, 90, 50))
    cv2.rectangle(img, (int(w * .12), int(h * .62)), (int(w * .2), int(h * .9)), (30, 30, 200), -1)
    cv2.rectangle(img, (int(w * .52), int(h * .58)), (int(w * .6), int(h * .9)), (200, 60, 30), -1)
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


@traced("MEDIUM", "Read an image (unicode-safe) and downscale so the longest side <= max_dim.")
def load_image(path, max_dim):
    if path is None:
        return make_demo_image()
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise SystemExit("cannot read image: %s" % path)
    h, w = img.shape[:2]
    if max_dim and max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        TRACER.note("image downscaled %dx%d -> %dx%d (use --max-dim 0 to disable)" % (w, h, img.shape[1], img.shape[0]))
    return img


@traced("MEDIUM", "Write overlay / result / energy PNGs for a given delta.")
def export_images(carver, delta, style, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tag = "%+d" % delta
    paths = [os.path.join(out_dir, "overlay_%s.png" % tag),
             os.path.join(out_dir, "result_%s.png" % tag),
             os.path.join(out_dir, "energy.png")]
    ok = [cv2.imwrite(paths[0], carver.draw_overlay(delta, style)),
          cv2.imwrite(paths[1], carver.render_result(delta)),
          cv2.imwrite(paths[2], carver.energy_image())]
    if not all(ok):
        TRACER.note("WARNING: some PNGs could not be written")
    return paths


# =============================================================================================
#  INTERACTIVE VIEWER
# =============================================================================================
HELP = """
  a / d  remove / add 1 seam     z / c  remove / add 10     v  overlay style    m  energy backward<->forward
  p  play/pause sweep            r  reset                   s  save PNGs        q / Esc  quit
  window 2 trackbar: centre = original, left = remove seams, right = add seams
"""


class Viewer(object):
    WIN_ORIG = "1 - original + seams"
    WIN_RES = "2 - result (live)"
    WIN_ENG = "3 - energy + seam cost"
    TRACK = "remove <- centre -> add"

    @traced("MEDIUM", "Viewer state: signed delta, overlay style, fixed canvas size, energy image.")
    def __init__(self, carver, start_delta=0, style=1, out_dir="seam_out"):
        self.c = carver
        self.N = carver.max_seams
        self.delta = int(np.clip(start_delta, -self.N, self.N))
        self.style = style
        self.out_dir = out_dir
        self.playing = False
        self.play_dir = -1
        self.dirty = True
        H, W = carver.img.shape[:2]
        self.canvas_hw = (H, W + self.N) if carver.vertical else (H + self.N, W)
        self.energy_img = carver.energy_image()

    @traced("LOW", "Trackbar callback: only records the new delta; drawing happens in the main loop.")
    def on_trackbar(self, pos):
        self.delta = int(pos) - self.N
        self.dirty = True

    @traced("LOW", "Clamp + apply a new delta and sync the trackbar.")
    def set_delta(self, d):
        d = int(np.clip(d, -self.N, self.N))
        if d != self.delta:
            self.delta = d
            cv2.setTrackbarPos(self.TRACK, self.WIN_RES, self.N + d)
            self.dirty = True

    @traced("LOW", "Seam-cost curve under the energy map; vertical marker = current seam count.")
    def render_energy(self, n):
        base = self.energy_img.copy()
        ph = 110
        plot = np.full((ph, base.shape[1], 3), 24, np.uint8)
        costs = self.c.costs
        if costs is not None and len(costs) > 1:
            xs = np.linspace(0, plot.shape[1] - 1, len(costs)).astype(np.int32)
            lo, hi = float(costs.min()), float(costs.max())
            ys = (ph - 8 - (costs - lo) / max(hi - lo, 1e-6) * (ph - 24)).astype(np.int32)
            cv2.polylines(plot, [np.stack((xs, ys), 1).reshape(-1, 1, 2)], False, (80, 200, 255), 1, cv2.LINE_AA)
            if n > 0:
                x = int(xs[min(n, len(xs)) - 1])
                cv2.line(plot, (x, 0), (x, ph - 1), (0, 255, 255), 1)
        _put(plot, "seam cost vs seam index (low = cheap / invisible)", (6, 14), 0.4)
        return np.vstack((base, plot))

    @traced("LOW", "Heads-up text on the result canvas.")
    def draw_hud(self, canvas, delta, shape, ms):
        h, w = shape[:2]
        H, W = self.c.img.shape[:2]
        n = abs(delta)
        kind = "ORIGINAL" if delta == 0 else ("REMOVE" if delta < 0 else "ADD")
        _put(canvas, "%s %d seam(s)   size %dx%d  (orig %dx%d)" % (kind, n, w, h, W, H), (8, 18), 0.5)
        _put(canvas, "redraw %.1f ms | energy=%s | backend=%s" % (
            ms, "forward" if self.c.mode else "backward", self.c.backend_name), (8, 38), 0.45)
        if 0 < n <= len(self.c.costs):
            _put(canvas, "seam #%d cost %.0f" % (n, self.c.costs[n - 1]), (8, 58), 0.45)
        _put(canvas, "a/d +-1  z/c +-10  v overlay  m energy  p play  s save  r reset  q quit",
             (8, canvas.shape[0] - 8), 0.4, (200, 200, 200))

    @traced("HIGH", "Recompute and show all three windows for the current delta.")
    def render(self):
        t0 = time.perf_counter()
        d, n = self.delta, abs(self.delta)
        res = self.c.render_result(d)
        ov = self.c.draw_overlay(d, self.style)
        eng = self.render_energy(n)
        ms = (time.perf_counter() - t0) * 1e3
        ch, cw = self.canvas_hw
        canvas = np.full((ch, cw, 3), 28, np.uint8)
        canvas[:res.shape[0], :res.shape[1]] = res
        self.draw_hud(canvas, d, res.shape, ms)
        _put(ov, "%d seam(s) painted [%s]" % (n, ("off", "red", "rainbow")[self.style]), (8, 18), 0.5)
        cv2.imshow(self.WIN_ORIG, ov)
        cv2.imshow(self.WIN_RES, canvas)
        cv2.imshow(self.WIN_ENG, eng)

    @traced("LOW", "Advance the autoplay sweep between -N and +N.")
    def step_play(self):
        step = max(1, self.N // 120)
        nd = self.delta + self.play_dir * step
        if nd >= self.N or nd <= -self.N:
            self.play_dir = -self.play_dir
            nd = int(np.clip(nd, -self.N, self.N))
        self.set_delta(nd)

    @traced("LOW", "Map a key press to an action; returns False when the user quits.")
    def handle_key(self, ch):
        if ch in (ord("q"), 27):
            return False
        if ch == ord("a"):
            self.set_delta(self.delta - 1)
        elif ch == ord("d"):
            self.set_delta(self.delta + 1)
        elif ch == ord("z"):
            self.set_delta(self.delta - 10)
        elif ch == ord("c"):
            self.set_delta(self.delta + 10)
        elif ch == ord("v"):
            self.style = (self.style + 1) % 3
            self.dirty = True
        elif ch == ord("m"):
            self.c.set_mode(1 - self.c.mode)
            self.dirty = True
        elif ch == ord("p"):
            self.playing = not self.playing
        elif ch == ord("r"):
            self.playing = False
            self.set_delta(0)
        elif ch == ord("s"):
            print("saved:", ", ".join(export_images(self.c, self.delta, self.style, self.out_dir)))
        return True

    @traced("HIGH", "Main loop: create windows + trackbar, redraw only when state changed, poll keys.")
    def run(self):
        H, W = self.c.img.shape[:2]
        for name in (self.WIN_ORIG, self.WIN_RES, self.WIN_ENG):
            cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar(self.TRACK, self.WIN_RES, self.N + self.delta, 2 * self.N, self.on_trackbar)
        cv2.moveWindow(self.WIN_ORIG, 10, 10)
        cv2.moveWindow(self.WIN_RES, 10 + W + 30, 10)
        cv2.moveWindow(self.WIN_ENG, 10, 10 + H + 70)
        print(HELP)
        try:
            while True:
                if self.dirty:
                    self.render()
                    self.dirty = False
                key = cv2.waitKey(1 if self.playing else 20)
                if key != -1 and not self.handle_key(key & 0xFF):
                    break
                if self.playing:
                    self.step_play()
                try:
                    if cv2.getWindowProperty(self.WIN_RES, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        finally:
            cv2.destroyAllWindows()


# =============================================================================================
#  CLI
# =============================================================================================
@traced("LOW", "Command-line options.")
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Interactive seam carving with live add/remove-seam viewer.")
    p.add_argument("image", nargs="?", help="input image (omit for a built-in synthetic demo)")
    p.add_argument("--axis", choices=["width", "height"], default="width",
                   help="which dimension to carve (width = vertical seams)")
    p.add_argument("--energy", choices=["backward", "forward"], default="backward",
                   help="backward = classic gradient energy, forward = Rubinstein 2008 (fewer artifacts)")
    p.add_argument("--max-seams", type=int, default=0, help="seams to precompute (default 50%% of the carved dimension)")
    p.add_argument("--max-dim", type=int, default=900, help="downscale so longest side <= this (0 = off)")
    p.add_argument("--backend", choices=["auto", "cpp", "numpy"], default="auto")
    p.add_argument("--headless", action="store_true", help="no windows: just write PNGs for --delta and exit")
    p.add_argument("--delta", type=int, default=0, help="start / headless seam delta (negative = remove, positive = add)")
    p.add_argument("--out-dir", default="seam_out")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--log-detail", type=int, default=25,
                   help="log this many calls per function line-by-line (all calls are still counted)")
    return p.parse_args(argv)


@traced("CRITICAL", "Entry point: load image -> compute all seams once -> viewer or headless export.")
def main(argv=None):
    args = parse_args(argv)
    TRACER.max_detail = args.log_detail
    TRACER.open(args.log_dir)
    TRACER.note("args: %s" % vars(args))
    img = load_image(args.image, args.max_dim)
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".seam_cache")
    carver = SeamCarver(img, vertical=(args.axis == "width"), mode=int(args.energy == "forward"),
                        max_seams=args.max_seams or None, backend=args.backend, cache_dir=cache)
    carver.compute_seams()
    print("image %dx%d | %d seams precomputed in %.1f ms | backend=%s | energy=%s" % (
        img.shape[1], img.shape[0], carver.max_seams, carver.compute_ms, carver.backend_name, args.energy))
    if args.headless:
        delta = int(np.clip(args.delta, -carver.max_seams, carver.max_seams))
        for path in export_images(carver, delta, 2, args.out_dir):
            print("wrote", path)
    else:
        Viewer(carver, args.delta, 1, args.out_dir).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
