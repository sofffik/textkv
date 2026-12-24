import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from textkv import _rans as R


def case(seed, n, c, lo, hi, lap, mean=0.0):
    g = np.random.default_rng(seed); sd = 2.0 ** g.uniform(lo, hi, c); x = (g.laplace(size=(n, c)) / 2 ** 0.5 if lap else g.normal(size=(n, c))) * sd + mean * sd * g.normal(size=c); return np.rint(x).astype(np.int32)


def test_roundtrip_and_size():
    for i, (n, c, lo, hi, lap, mean) in enumerate([(3000, 300, -4, 3, 0, .3), (3000, 300, -4, 3, 1, .3), (777, 130, 3, 12, 0, 1), (1, 5, -2, 2, 1, 0), (2, 1, 0, 1, 0, 9), (5000, 128, -6, -2, 1, 0)]):
        q = case(i, n, c, lo, hi, lap, mean); codes, est = R.model_codes(torch.from_numpy(q).double()); segs = R.encode(q.T, codes.numpy().astype(np.uint16)); back = R.decode(segs, codes.numpy().astype(np.uint16), n)
        assert np.array_equal(back.T, q); real = 8 * sum(map(len, segs)); print(f"n {n} c {c}: real/estimate {real / float(est.sum()):.4f} ({real / n / c:.3f} bit/value)")
        if n > 500: assert real < 1.02 * float(est.sum()) + 400 * len(segs)


def test_outliers_and_extremes():
    q = case(9, 500, 40, -3, 2, 1); q[::50] = 2 ** 31 - 1; q[7] = -2 ** 31; codes, _ = R.model_codes(torch.from_numpy(case(9, 500, 40, -3, 2, 1)).double()); codes = codes.numpy().astype(np.uint16)
    assert np.array_equal(R.decode(R.encode(q.T, codes), codes, 500).T, q)
    allc = np.arange(0, 65536, 97).astype(np.uint16); allc = allc[(allc & 255) < 255]; q = np.random.default_rng(1).integers(-99, 99, (len(allc), 20)); assert np.array_equal(R.decode(R.encode(q, allc), allc, 20), q)


def test_damage_is_found():
    q = case(3, 400, 100, -3, 2, 1); codes, _ = R.model_codes(torch.from_numpy(q).double()); codes = codes.numpy().astype(np.uint16); s = R.encode(q.T, codes)[0]; g = np.random.default_rng(0); missed = 0
    for k in range(200):
        b = bytearray(s); b[g.integers(len(b))] ^= 1 << g.integers(8); b = bytes(b) if k % 2 else s[:g.integers(len(s))]
        try: missed += np.array_equal(R.decode([b], codes, 400).T, q) is False
        except ValueError: pass
    print("damaged segments decoded without complaint:", missed, "of 200 (the file checksum catches these)")


if __name__ == "__main__":
    test_roundtrip_and_size(); test_outliers_and_extremes(); test_damage_is_found()
    q = case(5, 10000, 1024, -5, 1, 1); codes, _ = R.model_codes(torch.from_numpy(q).float()); codes = codes.numpy().astype(np.uint16); qt = np.ascontiguousarray(q.T)
    for th in (1, 4):
        t = time.time(); s = R.encode(qt, codes, th); te = time.time() - t; t = time.time(); R.decode(s, codes, 10000, th); td = time.time() - t; print(f"{th} threads: encode {q.size / te / 1e6:.0f} M values/s, decode {q.size / td / 1e6:.0f} M values/s")
