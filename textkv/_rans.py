"""Python side of the C entropy coder: model codes, size estimate, threaded segments."""
import ctypes, math, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

_L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lib", {"win32": "tkrans.dll", "darwin": "libtkrans.dylib"}.get(sys.platform, "libtkrans.so")))
_P, _S = ctypes.c_void_p, ctypes.c_size_t
_L.tk_bound.argtypes, _L.tk_bound.restype = [_S, _S], _S
_L.tk_encode.argtypes, _L.tk_encode.restype = [_P, _S, _S, _P, _P, _S], _S
_L.tk_decode.argtypes, _L.tk_decode.restype = [_P, _S, _S, _S, _P, _P, ctypes.c_int], ctypes.c_int
SEG = 128                                                # columns per independently coded segment
R2 = math.sqrt(2)


def model_codes(q):
    """q: [n, c] float tensor of integers. Returns (codes uint16 as int64 tensor [c], estimated bits [c])."""
    if q.dtype != torch.float64 and float(q.abs().max()) > 65536: q = q.double()
    sd, m = torch.std_mean(q, 0, unbiased=False); v = torch.round(4 * torch.log2(sd.clamp_min(0.0526))).clamp(-17, 110); s = 2 ** (v / 4)
    mi = torch.round(m / s * 8).clamp(-127, 127); d = (q - mi * s / 8).abs(); u, w = (d - 0.5) / s, (d + 0.5) / s
    pg = 0.5 * (torch.erfc(u / R2) - torch.erfc(w / R2)); ew = torch.exp(-w * R2)
    pl = torch.where(u >= 0, 0.5 * (torch.exp(-u.clamp_min(0) * R2) - ew), 1 - 0.5 * (torch.exp(u.clamp_max(0) * R2) + ew))
    w = 2 ** (torch.floor(v / 4) - 3).clamp_min(0)       # width of a table cell; the bits below it are sent raw

    def bits(p, reach): esc = d > reach * s + w; return torch.where(esc, 46.0, -torch.log2(p.clamp_min(0) * (1 - 2 * (reach * s / w + 2) / 2 ** 14) + 2 ** -14 / w)).sum(0)      # as tkrans.c codes it
    bg, bl = bits(pg, 5.0), bits(pl, 7.5)
    return ((bl < bg).long() << 15) | ((v.long() + 17) << 8) | (mi.long() + 127), torch.minimum(bg, bl)


def encode(q, codes, threads=None):
    """q: int32 array [c, n] (one row per coordinate), codes: uint16 [c]. Returns a list of segments (bytes)."""
    q, codes = np.ascontiguousarray(q, np.int32), np.ascontiguousarray(codes, np.uint16); c, n = q.shape

    def one(a):
        k = min(SEG, c - a); cap = _L.tk_bound(n, k); buf = np.empty(cap, np.uint8); r = _L.tk_encode(q[a:].ctypes.data, n, k, codes[a:].ctypes.data, buf.ctypes.data, cap)
        if not r: raise MemoryError("textkv: encoder ran out of memory")
        return buf[:r].tobytes()
    with ThreadPoolExecutor(threads or min(8, os.cpu_count() or 1)) as ex: return list(ex.map(one, range(0, c, SEG)))


class Decoded:
    """Integers of a file, decoded by threads while the caller does something else. get() returns a list of [columns, n] CPU tensors in
    column order, each in the smallest integer type that surely holds it (guessed from the model codes, corrected if wrong)."""
    KIND = {1: torch.int8, 2: torch.int16, 4: torch.int32}

    def __init__(self, segs, codes, n, threads=None, pin=False):
        self.codes = codes = np.ascontiguousarray(codes, np.uint16); self.segs, self.n, c = segs, n, len(codes)
        if len(segs) != (c + SEG - 1) // SEG: raise ValueError("textkv: damaged file (segment count)")
        sd = 2.0 ** (((codes >> 8 & 127).astype(np.float64) - 17) / 4); top = (np.abs((codes & 255).astype(np.float64) - 127) / 8 + 12) * sd; self.at, end = [], 0
        for a in range(0, c, SEG): t = float(top[a:a + SEG].max()); w = 1 if t < 120 else 2 if t < 32000 else 4; k = min(SEG, c - a); self.at.append((end, w, k)); end += (k * n * w + 63) // 64 * 64
        self.buf = torch.empty(end, dtype=torch.uint8, pin_memory=pin); self.wide = {}; self.ex = ThreadPoolExecutor(threads or min(8, os.cpu_count() or 1)); self.jobs = [self.ex.submit(self._one, i) for i in range(len(segs))]; self.ex.shutdown(wait=False)

    def _run(self, i, ptr, w):
        b = np.frombuffer(self.segs[i], np.uint8); return _L.tk_decode(b.ctypes.data, len(b), self.n, self.at[i][2], self.codes[i * SEG:].ctypes.data, ptr, w)

    def _one(self, i):
        o, w, k = self.at[i]; r = self._run(i, self.buf.data_ptr() + o, w)
        if r == -7: q = torch.empty(k, self.n, dtype=torch.int32); r = self._run(i, q.data_ptr(), 4); self.wide[i] = q
        if r: raise ValueError(f"textkv: damaged file (segment {i}, code {r})")

    def get(self, dev=None):
        for j in self.jobs: j.result()
        b = self.buf if dev is None else self.buf.to(dev, non_blocking=True); return [(self.wide[i] if dev is None else self.wide[i].to(dev)) if i in self.wide else b[o:o + k * self.n * w].view(self.KIND[w]).view(k, self.n) for i, (o, w, k) in enumerate(self.at)]


def decode(segs, codes, n, threads=None): return torch.cat([x.int() for x in Decoded(segs, codes, n, threads).get()]).numpy()
