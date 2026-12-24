import os, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import transformers as tf
from textkv import Profile, TextKV, calibrate

KW = dict(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
MODELS = {"qwen2": lambda: tf.Qwen2ForCausalLM(tf.Qwen2Config(**KW)), "llama": lambda: tf.LlamaForCausalLM(tf.LlamaConfig(**KW, rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 512})),
          "qwen3": lambda: tf.Qwen3ForCausalLM(tf.Qwen3Config(**KW, head_dim=24)), "mistral": lambda: tf.MistralForCausalLM(tf.MistralConfig(**KW, sliding_window=None))}


def check(name):
    torch.manual_seed(0); net = MODELS[name]().eval(); g = torch.Generator().manual_seed(1); ids = lambda n: torch.randint(0, 500, (n,), generator=g)
    p = calibrate(net, [ids(160) for _ in range(6)], sens_texts=1, answer=4, verbose=lambda *a: None); path = os.path.join(tempfile.mkdtemp(), "p.pt"); p.save(path); q = Profile.load(path); assert q.id == p.id
    c = TextKV(net, path); x, nxt = ids(300), ids(7); full = net(torch.cat([x, nxt])[None]).logits[0, -7:].detach(); err = []
    ref = net.model(x[None], use_cache=True).past_key_values
    for ratio in (3, 8, 20):
        b = c.compress(x, ratio); bud = c.raw_bytes(len(x)) / ratio; assert 0.985 * bud - 400 < len(b) <= bud, (ratio, bud, len(b)); assert torch.equal(c.tokens(b), x); cache = c.decompress(b); assert cache.get_seq_length() == 300
        for i in range(3): assert torch.allclose(cache.layers[i].keys, ref.layers[i].keys, atol=1e-5)          # recomputed layers
        assert torch.allclose(cache.layers[4].values[:, :, :4], ref.layers[4].values[:, :, :4], atol=1e-5)     # sinks
        err.append(sum(float(((getattr(cache.layers[i], a) - getattr(ref.layers[i], a)) ** 2).mean() / (getattr(ref.layers[i], a) ** 2).mean()) for i in (3, 4) for a in ("keys", "values")) / 4); out = net(nxt[None], past_key_values=cache).logits[0].detach()
    print(f"{name}: relative squared error at 3x/8x/20x {err[0]:.1e} {err[1]:.1e} {err[2]:.1e}; logits differ by {float((out - full).abs().max()):.4f} at 20x"); assert err[0] < 1e-3 and err[0] < err[1] < err[2]
    b2 = c.compress(x, 8, cache=net.model(x[None], use_cache=True).past_key_values); assert abs(len(b2) - len(c.compress(x, 8))) < 40
    for bad in (b[:-1], b[:40] + bytes([b[40] ^ 1]) + b[41:], b"x" + b[1:]):
        try: c.decompress(bad); raise SystemExit("damage not found")
        except ValueError: pass


def test_long_text():                                    # several chunks
    from textkv import _rans, codec
    torch.manual_seed(0); net = MODELS["qwen2"]().eval(); g = torch.Generator().manual_seed(1); ids = lambda n: torch.randint(0, 500, (n,), generator=g); p = calibrate(net, [ids(200) for _ in range(6)], sens_texts=1, answer=4, verbose=lambda *a: None); c = TextKV(net, p); old = codec.CHUNK
    try:
        codec.CHUNK = 256; x = ids(900); a, b = [], c.compress(x, 6); y = c.decompress(b); ref = net.model(x[None], use_cache=True).past_key_values; e = sum(float(((y.layers[i].keys - ref.layers[i].keys) ** 2).mean() / (ref.layers[i].keys ** 2).mean()) for i in range(5)); assert e < 1e-3, e
    finally: codec.CHUNK = old
    h, _, cd, sg = c.read(b); d = _rans.Decoded(sg, cd, 896); print("long text ok, error", f"{e:.1e}", "integer types", sorted({str(v.dtype) for v in d.get()}))


def test_integer_types():                                # 1, 2 and 4 bytes, and a value that does not fit the guessed type
    import numpy as np; from textkv import _rans
    g = np.random.default_rng(0); q = np.concatenate([np.rint(g.normal(size=(128, 900)) * sd) for sd in (2, 900, 30000)]).astype(np.int32); q[5, 7] = 70000; cd = torch.cat([_rans.model_codes(torch.from_numpy(np.delete(q[a:a + 128], 7, 1).T.astype(np.float64)))[0] for a in (0, 128, 256)]).numpy().astype(np.uint16)
    d = _rans.Decoded(_rans.encode(q, cd), cd, 900); v = d.get(); assert list(d.wide) == [0] and [x.dtype for x in v] == [torch.int32, torch.int16, torch.int32] and np.array_equal(torch.cat([x.int() for x in v]).numpy(), q)
    q[5, 7] = 1; d = _rans.Decoded(_rans.encode(q, cd), cd, 900); v = d.get(); assert not d.wide and v[0].dtype == torch.int8 and np.array_equal(torch.cat([x.int() for x in v]).numpy(), q)


def test_first_layers_and_half_precision():              # every m, and the 16-bit arithmetic of the GPU
    torch.manual_seed(0); net = MODELS["llama"]().eval(); g = torch.Generator().manual_seed(1); ids = lambda n: torch.randint(0, 500, (n,), generator=g); X = [ids(200) for _ in range(6)]; x = ids(400); ref = net.model(x[None], use_cache=True).past_key_values; E = {}
    for m in (0, 0.5, 1, 1.5, 2):
        p = calibrate(net, X, m=m, sens_texts=1, answer=4, verbose=lambda *a: None)
        for half in (torch.float32, torch.float16):
            c = TextKV(net, p, half); own = c.compress(x, 10); assert len(own) <= c.raw_bytes(400) / 10; blob = own if half == torch.float32 else blob; y = c.decompress(blob); E[m, half] = sum(float(((getattr(y.layers[i], a) - getattr(ref.layers[i], a)) ** 2).mean() / (getattr(ref.layers[i], a) ** 2).mean()) for i in range(5) for a in ("keys", "values")) / 10
            for i in range(int(m) + 1): assert torch.allclose(y.layers[i].keys, ref.layers[i].keys, atol=1e-5)
        assert abs(E[m, torch.float16] / E[m, torch.float32] - 1) < 0.1, E                 # the same file read in both: two files may keep one direction more or less
    assert refused(calibrate, net, X, m=0.7) and refused(calibrate, net, X, m=4) and refused(calibrate, net, X, m=-1)
    big = MODELS["llama"]().eval(); big.model.layers[1].input_layernorm.weight.data *= 3e4; p = calibrate(big, X, m=1, sens_texts=1, answer=4, verbose=lambda *a: None)      # written in 32 bits, not readable in 16: an error, no broken cache
    b = TextKV(big, p, torch.float32).compress(x, 10); TextKV(big, p, torch.float32).decompress(b)
    try: assert refused(TextKV(big, p, torch.float16).decompress, b)
    except ValueError as e: assert "half precision" in str(e)
    assert len(net.model.layers[0].input_layernorm._forward_hooks) == 0; print("error at 10x for m = 0, 0.5, 1, 1.5, 2:", *[f"{E[m, torch.float16]:.1e}" for m in (0, .5, 1, 1.5, 2)])


def refused(f, *a, **k):
    try: f(*a, **k)
    except ValueError as e: return str(e).startswith("textkv")
    return False


def test_misuse_and_threads():
    import json, struct, threading, zlib
    torch.manual_seed(0); net = MODELS["qwen2"]().eval(); g = torch.Generator().manual_seed(1); ids = lambda n: torch.randint(0, 500, (n,), generator=g); quiet = lambda *a: None
    p = calibrate(net, [ids(200) for _ in range(6)], sens_texts=1, answer=4, verbose=quiet); c = TextKV(net, p); x = ids(200); b = c.compress(x, 8)
    torch.manual_seed(5); other = MODELS["qwen2"]().eval(); assert refused(TextKV, other, p)                              # same shapes, other weights
    half = MODELS["qwen2"](); half.load_state_dict(net.state_dict()); TextKV(half.to(torch.bfloat16).eval(), p) if all((w.to(torch.bfloat16).float() == w).all() for w in net.parameters()) else None
    assert refused(c.compress, ids(100).reshape(2, 50), 8); c.compress(x[None], 8); assert refused(calibrate, net, [ids(5)] * 4) and refused(calibrate, net, [ids(100)])
    for r in (2, 2.5, 4, 12, 40):                         # either a file within the budget or a clear refusal
        try: assert len(c.compress(x, r)) <= c.raw_bytes(200) / r
        except ValueError as e: assert str(e).startswith("textkv"); print("ratio", r, "refused:", e)
    z = 16 + struct.unpack("<I", b[12:16])[0]; h = json.loads(b[16:z])
    for ch in ({"v": 2}, {"step": "nan"}, {"step": 3}, {"seg": []}, {"k": -1}, {"k": 10 ** 9}, {"n": 0}, {"profile": 3}, {"ids": [0]}, {"ids": [1, h["ids"][1]]}):
        hd = json.dumps({**h, **ch}).encode(); body = struct.pack("<I", len(hd)) + hd + b[z:]; assert refused(c.decompress, b[:8] + struct.pack("<I", zlib.crc32(body)) + body), ch
    ref = c.decompress(b); bad = []

    def work(kind):
        for _ in range(12):
            if kind: ok = len(net.model(x[None], use_cache=True).past_key_values.layers) == 5
            else: q = c.decompress(b); ok = all(torch.equal(q.layers[i].keys, ref.layers[i].keys) for i in range(5))
            bad.append(0 if ok else 1)
    T = [threading.Thread(target=work, args=(k,)) for k in (0, 0, 1)]; [t.start() for t in T]; [t.join() for t in T]; assert len(bad) == 36 and not sum(bad), (len(bad), sum(bad)); assert net.config.num_hidden_layers == 5
    print("misuse and threads: ok")


def test_qwen2(): check("qwen2")
def test_llama_scaled_rope(): check("llama")
def test_qwen3_key_norm(): check("qwen3")
def test_mistral(): check("mistral")


if __name__ == "__main__": [check(m) for m in (sys.argv[1:] or MODELS) if m != "misuse"]; test_long_text(); test_integer_types(); test_first_layers_and_half_precision(); test_misuse_and_threads() if len(sys.argv) < 2 or "misuse" in sys.argv else None
