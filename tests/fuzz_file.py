"""Changed .tkv files whose checksum was made to fit again: python tests/fuzz_file.py [files] [seed]. Not part of the normal tests.
Allowed: a ValueError of textkv, or a cache of the right shape. Everything else is counted by its type; a crash ends the program."""
import collections, os, struct, sys, zlib
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import transformers as tf
from textkv import TextKV, calibrate

N, seed = (int(x) for x in (sys.argv[1:] + ["2000", "0"][len(sys.argv) - 1:])); torch.manual_seed(0); g = torch.Generator().manual_seed(1); r = np.random.default_rng(seed)
net = tf.Qwen2ForCausalLM(tf.Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2)).eval(); ids = lambda n: torch.randint(0, 500, (n,), generator=g)
c = TextKV(net, calibrate(net, [ids(160) for _ in range(6)], sens_texts=1, answer=4, verbose=lambda *a: None)); blobs = [c.compress(ids(120), 8), c.compress(torch.full((120,), 7), 8)]; count = collections.Counter()      # the second text is stored with LZMA
for i in range(N):
    b = bytearray(blobs[i % 2]); z = 16 + struct.unpack("<I", b[12:16])[0]; lo, hi = [(12, 16), (16, z), (z, len(b)), (z, len(b))][r.integers(4)]
    for _ in range(r.integers(1, 6)): b[r.integers(lo, hi)] = r.integers(256) if lo != 16 or r.integers(2) else ord(r.choice(list('0123456789,":[]{}-e')))
    if r.integers(8) == 0: b = b[:r.integers(13, len(b))]
    b[8:12] = struct.pack("<I", zlib.crc32(b[12:]))
    try: y = c.decompress(bytes(b)); count["a cache"] += 1; assert len(y.layers) == 5 and y.layers[0].keys.shape == y.layers[4].keys.shape
    except ValueError as e: count["refused by textkv" if str(e).startswith("textkv") else f"ValueError: {str(e)[:70]}"] += 1
    except Exception as e: count[f"{type(e).__name__}: {str(e)[:70]}"] += 1
print(N, "files:", dict(count))
