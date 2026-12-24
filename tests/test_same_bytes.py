"""The coder must write the same bytes on every machine: one fixed input over all model codes, one known hash."""
import hashlib, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from textkv import _rans as R
KNOWN = "a46a0e1e50289e6a07cb5a795c22d0240d979a2e41beada07351b27e465e3b7d"


def digest():
    codes = np.arange(0, 65536, 5, dtype=np.uint16); codes = codes[(codes & 255) < 255]; sd = 2.0 ** (((codes >> 8) & 127) / 4.0 - 4.25)
    u = (np.arange(16, dtype=np.int64)[None] * 2654435761 + np.arange(len(codes), dtype=np.int64)[:, None] * 40503) % 2001 - 1000      # -1000..1000, whole numbers
    w = np.minimum(np.maximum(sd, 1), 2.0 ** 20).astype(np.int64); q = (u * w[:, None] // 400).astype(np.int32); s = R.encode(q, codes); assert np.array_equal(R.decode(s, codes, 16), q); return hashlib.sha256(b"".join(s)).hexdigest()


def test_same_bytes(): assert digest() == KNOWN


if __name__ == "__main__": print(digest(), "same as recorded:", digest() == KNOWN)
