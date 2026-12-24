"""Command line: textkv calibrate | check | info. Saving and loading caches inside a program is done from Python (see README)."""
import argparse, glob, json, os, sys, time
import torch


def _load(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu"); print(f"loading {name} on {dev}", flush=True)
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if dev == "cpu" else "auto").to(dev).eval()     # 16-bit floats are up to 80 times slower on many CPUs


def _texts(folder, tok, length):
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if os.path.isfile(f)); out = []
    for f in files:
        with open(f, encoding="utf-8", errors="ignore") as h: ids = tok(h.read(), return_tensors="pt").input_ids[0]
        bos = ids[:1] if tok.bos_token_id is not None and len(ids) and int(ids[0]) == tok.bos_token_id else ids[:0]; ids = ids[len(bos):]; step = length - len(bos)      # every piece starts as a real text does
        out += [torch.cat([bos, ids[a:a + step]]) for a in range(0, len(ids), step) if len(ids[a:a + step]) >= min(1000, step)]
    if len(out) < 2: raise ValueError(f"textkv: no usable texts in {folder} (need files of at least 1000 tokens)")
    return out


def _m(x):
    v = float(x)
    if not (0 <= v < 1000 and 2 * v == int(2 * v)): raise argparse.ArgumentTypeError("must be 0, 0.5, 1, 1.5, ...")
    return v


def calibrate_(a):
    from .calibrate import calibrate
    tmp = a.out + ".tmp"; os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); open(tmp, "wb").close()      # a folder that cannot be written shows now, not after the work
    try:
        tok, model = _load(a.model, a.device); T = _texts(a.texts, tok, a.length); step = max(1, len(T) // a.count); T = T[::step][:a.count]
        print(f"{len(T)} texts, {sum(map(len, T))} tokens", flush=True); t = time.time(); calibrate(model, T, m=a.m, name=a.model).save(tmp); os.replace(tmp, a.out)
    finally:
        if os.path.exists(tmp): os.remove(tmp)
    print(f"wrote {a.out}, {os.path.getsize(a.out) / 1e6:.0f} MB, {time.time() - t:.0f} s")


@torch.no_grad()
def check_(a):
    from .codec import TextKV
    tok, model = _load(a.model, a.device); c = TextKV(model, a.profile); sync = torch.cuda.synchronize if c.net.dev.type == "cuda" else (lambda: None)
    with open(a.text, encoding="utf-8", errors="ignore") as h: ids = tok(h.read(), return_tensors="pt").input_ids[0][:a.tokens]
    if len(ids) < 600: raise ValueError("textkv: the text needs at least 600 tokens")
    ctx, seq = ids[:-256], ids[-256:]; 
    try: c.decompress(c.compress(ctx[:300], min(a.ratio)))      # warm-up only
    except ValueError: pass
    sync(); t = time.perf_counter(); cache, _ = c.net.prefill(ctx); sync(); full = time.perf_counter() - t

    def last(k): return torch.log_softmax(model(seq[None].to(c.net.dev), **{c.net.kw: k}, use_cache=True).logits[0].float(), -1)
    ref = last(cache); del cache; print(f"{len(ctx)} tokens, cache {c.raw_bytes(len(ctx)) / 1e6:.0f} MB, reading the text takes {full:.2f} s")
    for r in a.ratio:
        b = c.compress(ctx, r); k = c.decompress(b); s = c.info["total_s"]; lp = last(k); del k
        print(f"{r:g}x: file {len(b) / 1e6:.2f} MB, rebuilt in {s:.2f} s ({full / s:.1f}x faster than reading), same next word {float((ref.argmax(-1) == lp.argmax(-1)).float().mean()):.1%}, KL {float((ref.exp() * (ref - lp)).sum(-1).mean()):.4f}", flush=True)


def info_(a):
    from .codec import TextKV
    with open(a.file, "rb") as f: b = f.read()
    h, t, _, S = TextKV.read(b); print(json.dumps({"bytes": len(b), "tokens": h["n"], "token_bytes": len(t), "residual_bytes": sum(map(len, S)), "directions": h["k"], "profile": h["profile"], "version": h["v"]}, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="textkv", description="KV cache compression for self-hosted LLMs"); s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("calibrate", help="measure a model once and write its profile"); q.set_defaults(f=calibrate_); q.add_argument("model"); q.add_argument("--texts", required=True, help="folder with plain text files like the ones you will use"); q.add_argument("--out", required=True)
    q.add_argument("--count", type=int, default=40, help="number of texts"); q.add_argument("--length", type=int, default=7000, help="tokens per text"); q.add_argument("--m", type=_m, default=2, help="how much of the model runs again on loading: 2 best quality at a given size, 0 fastest loading"); q.add_argument("--device")
    q = s.add_parser("check", help="size, speed and quality on one text of yours"); q.set_defaults(f=check_); q.add_argument("model"); q.add_argument("profile"); q.add_argument("text"); q.add_argument("--ratio", type=float, nargs="+", default=[32, 64, 128]); q.add_argument("--tokens", type=int, default=16000); q.add_argument("--device")
    q = s.add_parser("info", help="what is in a .tkv file"); q.set_defaults(f=info_); q.add_argument("file")
    a = p.parse_args(argv)
    try: a.f(a)
    except (ValueError, OSError, TypeError, RuntimeError) as e: print(f"{type(e).__name__}: {e}", file=sys.stderr); return 1
    return 0


if __name__ == "__main__": sys.exit(main())
