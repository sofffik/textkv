"""Compressed storage of a KV cache whose text is known (the text itself is stored too).

decompress: 1. read the token ids; 2. run the first m layers of the model on them (their K, V are exact); 3. predict K, V of all
other layers from the input of layer m with a fixed low-rank linear map; 4. add the stored residual, coded in one joint
orthonormal basis over all layers, keys and values. The first tokens (attention sinks) are recomputed exactly."""
import hashlib, io, json, lzma, math, struct, zlib
import numpy as np
import torch
from transformers import DynamicCache
from . import _rans
from .model import Net

MAGIC, SINK, DROP = b"TEXTKV1\0", 4, 0.3
CHUNK = 2048                                             # tokens per matrix product; writer and reader must cut the text alike (rounding)


def phi(h, a, z):                                        # rows a..z: input of layer m at this token, at the previous token, 1
    x = h[a:z].float(); p = h[max(a - 1, 0):z - 1].float(); p = torch.cat([x[:1], p]) if a == 0 else p; return torch.cat([x, p, x.new_ones(z - a, 1)], 1)


class Profile:
    """Fixed per-model data: m, mean, weights, basis U, spreads, predictor A1 @ A2. Made once by calibrate()."""
    KEYS = ("mu0", "s", "U", "sig", "A1", "A2")

    def __init__(self, meta, **t): self.meta, self.t = meta, t; self.m = meta["m"]; self.e = int(self.m); self._dev = {}

    @property
    def id(self):
        if "id" not in self.meta:
            h = hashlib.sha256(json.dumps({k: v for k, v in self.meta.items() if k != "id"}, sort_keys=True).encode())
            for k in self.KEYS: x = self.t[k].contiguous(); h.update((x.view(torch.int16) if x.dtype == torch.bfloat16 else x).numpy().tobytes())
            self.meta["id"] = h.hexdigest()[:16]
        return self.meta["id"]

    def save(self, path): self.id; torch.save({"meta": self.meta, **self.t}, path)

    @classmethod
    def load(cls, path): d = torch.load(path, map_location="cpu", weights_only=True); return cls(d.pop("meta"), **d)

    def on(self, dev, half):
        """On the device: A1, s, sig and one matrix M with the rows A2 | mu0 | basis / s, so that one product rebuilds K and V."""
        if (dev, half) not in self._dev:
            t = self.t; r, U = len(t["A2"]), t["U"]; g = {k: t[k].to(dev) for k in ("A1", "s", "sig")}; g["A1"] = g["A1"].to(half); g["r"] = r; M = g["M"] = torch.empty(r + 1 + U.shape[1], U.shape[0], device=dev, dtype=half); M[:r] = t["A2"].to(dev); M[r] = t["mu0"].to(dev)
            for a in range(0, U.shape[1], 1024): M[r + 1 + a:r + 1 + a + 1024] = U[:, a:a + 1024].to(dev).float().T / g["s"]
            if not bool(M.abs().amax() < 6e4) or not bool(g["A1"].abs().amax() < 6e4): raise ValueError("textkv: this profile does not fit half precision")
            self._dev[dev, half] = g
        return self._dev[dev, half]


def _pack_ids(ids, vocab):
    b = max(1, (vocab - 1).bit_length()); a = np.asarray(ids, np.uint32); raw = np.packbits(((a[:, None] >> np.arange(b, dtype=np.uint32)) & 1).astype(np.uint8).ravel(), bitorder="little").tobytes()
    f = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}]; planes = np.stack([a & 255, a >> 8 & 255, a >> 16 & 255]).astype(np.uint8).tobytes(); z = lzma.compress(planes, lzma.FORMAT_RAW, filters=f)
    return (1, z) if len(z) < len(raw) else (0, raw)


def _unpack_ids(kind, data, n, vocab):
    try: ids = _unpack(kind, data, n, vocab)
    except (lzma.LZMAError, ValueError) as e: raise ValueError(f"textkv: damaged token list ({e})")
    if len(ids) != n or int(ids.max()) >= vocab: raise ValueError("textkv: damaged token list")
    return ids


def _unpack(kind, data, n, vocab):
    if kind == 1:
        f = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}]; p = np.frombuffer(lzma.decompress(data, lzma.FORMAT_RAW, filters=f), np.uint8).reshape(3, n).astype(np.int64); return p[0] | p[1] << 8 | p[2] << 16
    b = max(1, (vocab - 1).bit_length()); return (np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[:n * b].reshape(n, b).astype(np.int64) << np.arange(b)).sum(1)


class TextKV:
    """codec = TextKV(model, profile); blob = codec.compress(input_ids, ratio=64); cache = codec.decompress(blob)"""

    def __init__(self, model, profile, half=None):
        self.net = Net(model); self.p = profile if isinstance(profile, Profile) else Profile.load(profile)
        if self.p.meta["model"] != self.net.signature(): raise ValueError(f"textkv: this profile was made for another model (shapes or weights differ): {self.p.meta['model']} and {self.net.signature()}")
        self.g = self.p.on(self.net.dev, half or (torch.float32 if self.net.dev.type == "cpu" else torch.float16)); self.rest = list(range(self.p.e + 1, self.net.L)); self.info, self._sinks = {}, {}

    def raw_bytes(self, n): return n * 2 * self.net.P * 2     # the uncompressed cache in 16-bit floats

    def _pred(self, h, a, z): M, r = self.g["M"], self.g["r"]; return ((phi(h, a, z).to(M.dtype) @ self.g["A1"]) @ M[:r]).float() + M[r].float()

    def _basis(self, a, z):                              # columns a..z of the orthonormal basis
        M, o = self.g["M"], self.g["r"] + 1; U = torch.empty(M.shape[1], z - a, device=M.device, dtype=M.dtype)
        for j in range(a, z, 512): e = min(j + 512, z); U[:, j - a:e - a] = (M[o + j:o + e].float() * self.g["s"]).T
        return U

    def _sink(self, ids):                                # K, V of the first tokens, exact; texts often start alike
        key = tuple(ids[:SINK].tolist())
        kv = self._sinks.get(key)
        if kv is None:
            c, _ = self.net.prefill(ids[:SINK])
            if len(self._sinks) > 63: self._sinks.clear()
            kv = self._sinks[key] = [self.net.kv(c, i) for i in range(self.net.L)]
        return kv

    @torch.no_grad()
    def compress(self, input_ids, ratio=64.0, cache=None):
        """Bytes of a compressed cache for input_ids. `cache`: the model's own cache for exactly these tokens, if you have it."""
        ids = torch.as_tensor(input_ids).cpu(); net, g = self.net, self.g
        if ids.dim() == 2 and ids.shape[0] == 1: ids = ids[0]
        if ids.dim() != 1: raise ValueError(f"textkv: one text per file, got token ids of shape {tuple(ids.shape)}")
        n = len(ids)
        if n <= SINK + 1: raise ValueError(f"textkv: need more than {SINK + 1} tokens")
        if cache is None: cache, h = net.prefill(ids, want=self.p.m)
        else: _, h = net.prefill(ids, want=self.p.m, stop=True)
        bad = [i for i in range(net.L) if len(cache.layers) != net.L or net.kv(cache, i)[0].shape[1] != n]
        if bad: raise ValueError(f"textkv: the cache does not hold all {n} tokens in layer {bad[0]} (sliding-window cache?); leave out cache= to compute it here")
        kind, tok = _pack_ids(ids.numpy(), net.vocab); budget = self.raw_bytes(n) / ratio; sig = g["sig"]; Y = None

        def coef(k):                                     # first k coefficients, extended on demand
            nonlocal Y
            have = 0 if Y is None else Y.shape[1]
            if k > have:
                e = min(len(sig), int(1.25 * k) + 16); new = torch.empty(n - SINK, e, device=net.dev, dtype=g["M"].dtype); U = self._basis(have, e)
                if have: new[:, :have] = Y; Y = None
                for a in range(SINK, n, CHUNK): z = min(a + CHUNK, n); new[a - SINK:z - SINK, have:] = ((net.matrix(cache, self.rest, a, z) - self._pred(h, a, z)) * g["s"]).to(U.dtype) @ U
                if not bool(torch.isfinite(new[:, have:]).all()): raise ValueError("textkv: a value outside half precision came up in this text; this model or profile is not supported in 16 bits")
                Y = new
            return Y

        def trial(step):                                 # estimated bytes of the residual at this step
            k = max(1, int((sig >= DROP * step).sum())); y = coef(k); bits = 0.0; codes = []
            for j in range(0, k, 1024): c, b = _rans.model_codes(torch.round(y[:, j:min(j + 1024, k)].float() / step)); bits += float(b.double().sum()); codes.append(c)
            return bits / 8 + k * 2 + 28 * (k // _rans.SEG + 1), k, codes
        fixed = len(tok) + 400; sl, lo, hi, last = -1.0, None, None, None; tgt = budget - fixed
        if tgt < 64: raise ValueError(f"textkv: ratio {ratio} is too high for {n} tokens")
        sc = sig.double().cpu(); u, w = -40.0, 40.0      # first guess from the calibrated spreads alone: a step that is far too fine would need many columns in memory
        for _ in range(50):
            x = (u + w) / 2; e = sc[sc >= DROP * 2.0 ** x] / 2.0 ** x
            if float(0.5 * torch.log2(1 + 17.08 * e * e).sum()) * (n - SINK) / 8 + 2 * len(e) > tgt: u = x
            else: w = x
        for _ in range(40):                              # secant search in log-log for the smallest step that fits
            b, k, codes = trial(2.0 ** x); y = math.log2(b)
            if 0.994 * tgt <= b <= 0.9995 * tgt: break
            if b > 0.9995 * tgt: lo = x
            else: hi = x
            if last and abs(x - last[0]) > 1e-6: sl = min(-0.2, max(-6.0, (y - last[1]) / (x - last[0])))
            last = (x, y); nx = x + max(-3.0, min(3.0, (math.log2(0.997 * tgt) - y) / sl))
            if lo is not None and hi is not None:
                if hi - lo < 1e-3:
                    x = hi; b, k, codes = trial(2.0 ** x); break
                nx = nx if lo < nx < hi else (lo + hi) / 2
            if nx > 40: raise ValueError(f"textkv: ratio {ratio} cannot be reached for {n} tokens")
            x = nx
        for _ in range(12):                              # the estimate is within about 0.3 %; take a slightly larger step if the real bytes do not fit
            step = 2.0 ** x
            y = coef(k); q = np.empty((k, n - SINK), np.int32)       # integers leave the device in slices
            for j in range(0, k, 512):
                v = torch.round(y[:, j:min(j + 512, k)].float() / step)
                if float(v.abs().max()) > 2 ** 31 - 1: raise ValueError(f"textkv: ratio {ratio} is too low for this codec")
                q[j:j + 512] = v.to(torch.int32).T.contiguous().cpu().numpy()
            cd = torch.cat(codes).cpu().numpy().astype("<u2"); segs = _rans.encode(q, cd)
            if sum(map(len, segs)) + 2 * k <= tgt: break
            x += 0.01; _, k, codes = trial(2.0 ** x)
        else: raise ValueError(f"textkv: ratio {ratio} cannot be reached with this profile (too low for its {len(sig)} directions, or extreme values in the cache)")
        codes = cd
        head = json.dumps({"v": 1, "profile": self.p.id, "n": n, "ids": [kind, len(tok)], "step": step.hex(), "k": k, "seg": [len(s) for s in segs]}, separators=(",", ":")).encode()
        body = struct.pack("<I", len(head)) + head + tok + codes.tobytes() + b"".join(segs)
        if len(body) + 12 > budget: raise RuntimeError(f"textkv: file of {len(body) + 12} bytes misses the budget of {int(budget)}")
        return MAGIC + struct.pack("<I", zlib.crc32(body)) + body

    @staticmethod
    def read(blob):                                      # header and parts of a file, checked
        if blob[:8] != MAGIC: raise ValueError("textkv: not a textkv file")
        if len(blob) < 16 or zlib.crc32(blob[12:]) != struct.unpack("<I", blob[8:12])[0]: raise ValueError("textkv: damaged file (checksum)")
        try: return TextKV._parts(blob)
        except ValueError as e: raise e if str(e).startswith("textkv") else ValueError(f"textkv: malformed header ({e})")
        except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as e: raise ValueError(f"textkv: malformed header ({type(e).__name__})")

    @staticmethod
    def _parts(blob):
        z = 16 + struct.unpack("<I", blob[12:16])[0]; h = json.loads(blob[16:z])
        if h["v"] != 1: raise ValueError(f"textkv: file version {h['v']}, this program reads version 1")
        st = float.fromhex(h["step"])
        if not (math.isfinite(st) and st > 0 and h["n"] > SINK + 1 and h["k"] > 0 and min(h["seg"]) > 0 and h["ids"][1] > 0 and isinstance(h["profile"], str)): raise ValueError("textkv: malformed header (values)")
        t = blob[z:z + h["ids"][1]]; z += h["ids"][1]; c = np.frombuffer(blob[z:z + 2 * h["k"]], "<u2"); z += 2 * h["k"]; S = []
        for s in h["seg"]: S.append(blob[z:z + s]); z += s
        if z != len(blob): raise ValueError("textkv: damaged file (length)")
        return h, t, c, S

    def tokens(self, blob): h, t, _, _ = self.read(blob); return torch.from_numpy(_unpack_ids(h["ids"][0], t, h["n"], self.net.vocab))

    @torch.no_grad()
    def decompress(self, blob):
        """A transformers DynamicCache holding all n tokens, ready for model(next_ids, past_key_values=cache)."""
        import time
        sync = (lambda: torch.cuda.synchronize()) if self.net.dev.type == "cuda" else (lambda: None); T = [time.perf_counter()]; net, g = self.net, self.g; hd, t, codes, segs = self.read(blob)
        if hd["k"] > len(g["sig"]): raise ValueError("textkv: malformed header (values)")
        if hd["profile"] != self.p.id: raise ValueError(f"textkv: the file was written with profile {hd['profile']}, this is {self.p.id}")
        n, k, step = hd["n"], hd["k"], float.fromhex(hd["step"]); cuda = net.dev.type == "cuda"; job = _rans.Decoded(segs, codes, n - SINK, pin=cuda); ids = torch.from_numpy(_unpack_ids(hd["ids"][0], t, n, net.vocab))      # threads decode while the device runs the first layers
        early, h = net.prefill(ids, want=self.p.m, stop=True); sink = self._sink(ids); sync(); T.append(time.perf_counter()); q = job.get(net.dev if cuda else None); T.append(time.perf_counter())
        M, r, half = g["M"], g["r"], g["M"].dtype; W = M[:r + 1 + k]; Lr = len(self.rest); K = [torch.empty(1, net.H, n, net.D, device=net.dev, dtype=net.dt) for _ in range(2 * Lr)]; c, s = net.rot(n); ok = torch.ones((), dtype=torch.bool, device=net.dev)      # keys of all layers, then values
        for a in range(SINK, n, CHUNK):                  # [predictor | 1 | residual] @ [A2 | mu0 | basis / s]
            z = min(a + CHUNK, n); C = torch.empty(z - a, r + 1 + k, device=net.dev, dtype=half); C[:, :r] = phi(h, a, z).to(half) @ g["A1"]; C[:, r] = 1; o = r + 1
            for x in q: C[:, o:o + len(x)] = x[:, a - SINK:z - SINK].T.float().mul_(step); o += len(x)
            y = C @ W; ok = ok & torch.isfinite(y).all()      # looked at once at the end, so that no chunk has to wait
            y = y.view(z - a, 2, Lr, net.H, net.D).permute(1, 2, 3, 0, 4); kk = net.rope(y[0].float(), (c[a:z], s[a:z]))
            for j in range(Lr): K[j][0, :, a:z] = kk[j]; K[Lr + j][0, :, a:z] = y[1, j]
            del C, x, y, kk                              # not alive during the next product
        if not bool(ok): raise ValueError("textkv: values outside half precision while rebuilding; this file cannot be read in 16 bits")
        out = DynamicCache()
        for i in range(net.L):
            if i <= self.p.e: kv = [x[None] for x in net.kv(early, i)]
            else: j = i - self.p.e - 1; kv = [K[j], K[Lr + j]]; K[j] = K[Lr + j] = None; kv[0][0, :, :SINK], kv[1][0, :, :SINK] = sink[i]
            out.update(kv[0], kv[1], i)
        sync(); T.append(time.perf_counter()); self.info = {"first_layers_s": T[1] - T[0], "entropy_wait_s": T[2] - T[1], "rebuild_s": T[3] - T[2], "total_s": T[3] - T[0], "k": k}; return out

    def save(self, path, input_ids, ratio=64.0, cache=None):
        b = self.compress(input_ids, ratio, cache)
        with open(path, "wb") as f: f.write(b)
        return len(b)

    def load(self, path):
        with open(path, "rb") as f: return self.decompress(f.read())
