"""One-time measurement of a Profile for a model. A few dozen texts of a few thousand tokens are enough."""
import gc, math, warnings
import torch
from transformers import DynamicCache
from .codec import Profile, SINK, phi
from .model import Net


class HostGram:
    """x.T @ x (and f.T @ x) kept in main memory, for models whose matrix does not fit on the device: upper block rows, float32."""
    STEP = 4096

    def __init__(self, N, d, dev):
        self.N, self.dev = N, dev; self.rows = [torch.zeros(min(self.STEP, N - a), N - a) for a in range(0, N, self.STEP)]; self.fx = torch.zeros(d, N)
        self.buf = torch.empty(max(self.STEP, d) * N, pin_memory=dev.type == "cuda")

    def _down(self, dst, x): b = self.buf[:x.numel()].view(x.shape); b.copy_(x); dst += b

    def add(self, x, f):
        for a, r in zip(range(0, self.N, self.STEP), self.rows): self._down(r, x[:, a:a + self.STEP].T @ x[:, a:])
        self._down(self.fx, f.T @ x)

    def trace(self): return sum(float(r.diagonal().double().sum()) for r in self.rows)

    def mul(self, Q):                                    # S @ Q
        Y = torch.zeros_like(Q)
        for a, r in zip(range(0, self.N, self.STEP), self.rows):
            z = a + r.shape[0]; g = r.to(self.dev); Y[a:z] += g @ Q[a:]
            if z < self.N: Y[z:] += g[:, r.shape[0]:].T @ Q[a:z]
        return Y


def top_directions(mul, N, k, dev, tol=1e-5, most=30, verbose=print):
    """Largest k eigenpairs of a symmetric matrix known only through mul(Q): subspace iteration with a tenth more vectors."""
    p = min(N, k + max(64, k // 10)); Q = torch.linalg.qr(torch.randn(N, p, device=dev, generator=torch.Generator(device=dev).manual_seed(2))).Q; last = 0.0
    for i in range(most):
        Y = mul(Q); T = Q.T @ Y; ev, O = torch.linalg.eigh((0.5 * (T + T.T)).double()); got = float(ev[-k:].sum())
        if p == N or got - last <= tol * got: break
        last = got; Q = torch.linalg.qr(Y).Q
    else: warnings.warn("textkv: the directions have not fully converged")
    verbose(f"textkv: {k} directions after {i + 1} passes"); return ev.flip(0)[:k].float(), Q @ O[:, -k:].flip(1).float()


def net_layers(model): return model.config.num_hidden_layers


@torch.no_grad()
def calibrate(model, texts, m=2, max_rank=8192, sens_texts=8, answer=32, tail=256, noise=0.01, tol=0.01, name="", stream=None, verbose=print):
    """m: how much of the model is run again when a cache is loaded: 2 = two layers (best quality at a given size), 1.5, 1, 0.5, 0 = none (fastest).
    texts: list of token-id tensors, prompts as the model will see them. `sens_texts` of them measure how much an error in
    each layer's K or V changes the next `answer` tokens (idea and formula: EmbedKV, arXiv 2612.30841).
    stream: keep the large matrix in main memory instead of on the device; None decides by its size."""
    if not 0 <= m <= net_layers(model) - 2 or 2 * m != int(2 * m): raise ValueError(f"textkv: m must be 0, 0.5, 1, ... up to the number of layers minus 2, got {m}")
    net = Net(model); dev, PL, L = net.dev, net.PL, net.L; rest = list(range(int(m) + 1, L)); R = len(rest) * PL; f32 = dict(device=dev, dtype=torch.float32); f64 = dict(device=dev, dtype=torch.float64); half = torch.float32 if dev.type == "cpu" else torch.float16
    def free(): gc.collect(); torch.cuda.empty_cache() if dev.type == "cuda" else None
    def run(kv, seq, k):
        c = DynamicCache()
        for i, (a, b) in enumerate(kv): c.update(a, b, i)
        x = net.core(seq[None].to(dev), **{net.kw: c}, use_cache=True).last_hidden_state[0, -k:].float(); return torch.cat([x @ w.float().T for w in model.lm_head.weight.split(32768)], 1), c
    ls = torch.zeros(2, L); g = torch.Generator(device=dev).manual_seed(1); cnt = 0; texts = [torch.as_tensor(t).reshape(-1).cpu() for t in texts]
    if len(texts) < 2 or min(map(len, texts)) < 32: raise ValueError("textkv: calibration needs at least 2 texts of at least 32 tokens")
    held = texts[len(texts) // 2]; texts = [t for i, t in enumerate(texts) if i != len(texts) // 2]                     # one text only checks the result
    for ids in texts[:sens_texts]:
        t = min(tail, len(ids) // 4); ctx, seq = ids[:-t], ids[-t:]; c, _ = net.prefill(ctx); kv = [tuple(x[None] for x in net.kv(c, i)) for i in range(L)]; lo, c = run(kv, seq, 1); out = [int(lo[0].argmax())]
        while len(out) < answer: o = model(torch.tensor([[out[-1]]], device=dev), **{net.kw: c}, use_cache=True); out.append(int(o.logits[0, -1].argmax()))
        seq = torch.cat([seq, torch.tensor(out[:-1])]); ref = torch.log_softmax(run(kv, seq, answer)[0], -1); cnt += 1
        for w in (0, 1):
            for i in range(L):                           # noise on K may be added after RoPE: a rotation keeps white noise white
                x = kv[i][w].float(); e = noise * (x[:, :, SINK:] ** 2).mean(); x = x.clone(); x[:, :, SINK:] += torch.randn(x[:, :, SINK:].shape, device=dev, generator=g) * e.sqrt(); k2 = list(kv); k2[i] = (x.to(net.dt), kv[i][1]) if w == 0 else (kv[i][0], x.to(net.dt))
                lp = torch.log_softmax(run(k2, seq, answer)[0], -1); ls[w, i] += math.log(max(1e-9, float((ref.exp() * (ref - lp)).sum(-1).mean())) / float(e))
        del c, kv, k2, ref, lp, x, lo; o = None; free()
    ls /= cnt; w = torch.exp(0.5 * (ls - ls.max())); w = w / w.mean(); s = w[:, rest].reshape(-1).to(dev).repeat_interleave(PL).sqrt()     # weight = sensitivity^(1/2), basis on sqrt(weight) * x
    d = 2 * net.cfg.hidden_size + 1
    if stream is None: stream = dev.type == "cuda" and 3.2 * (2 * R) ** 2 * 4 > torch.cuda.get_device_properties(dev).total_memory      # matrix, eigenvectors and work space
    if stream: HG = HostGram(2 * R, d, dev); S = FX = None
    else: S = torch.zeros(2 * R, 2 * R, **f32); FX = torch.zeros(d, 2 * R, **f32)
    FF = torch.zeros(d, d, **f64); mu = None; n = 0
    for ids in texts:
        c, h = net.prefill(ids, want=m)
        for a in range(SINK, len(ids), 2048):
            x = net.matrix(c, rest, a, min(a + 2048, len(ids))); mu = x.mean(0) if mu is None else mu; x = (x - mu) * s; f = phi(h, a, a + len(x)); FF += (f.T @ f).double(); n += len(x)
            if stream: HG.add(x, f)
            else: S.addmm_(x.T, x); FX.addmm_(f.T, x)
        del c, h, x, f; free()
    if n < 2 * R: warnings.warn(f"textkv: {n} calibration tokens for {2 * R} channels; use at least {2 * R}, better several times that")
    verbose(f"textkv: {n} calibration tokens"); model.to("cpu") if dev.type == "cuda" else None; free()
    try:
        if stream: FX = HG.fx.to(dev); HG.fx = HG.buf = None
        E = torch.eye(d, **f64); A = torch.linalg.solve(FF + 1e-3 * FF.diagonal().mean() * E, FX.double()); Q = (torch.linalg.cholesky(FF / n + 1e-5 * FF.diagonal().mean() / n * E).T @ A).float(); ev, O = torch.linalg.eigh((Q @ Q.T).double()); ev, O = ev.flip(0).clamp_min(0), O.flip(1)
        tot = (HG.trace() if stream else float(S.diagonal().sum())) / n; base = tot - float(ev.sum()); r = next((r for r in (64, 128, 256, 512, 1024, 2048, 4096) if r < d and base + float(ev[r:].sum()) <= (1 + tol) * base), d); Vr = torch.linalg.qr(Q.T @ O[:, :min(r, 2 * R)].float()).Q      # QR, not division by sqrt(ev): tiny eigenvalues are only noise
        fz = 64 / math.sqrt(max(float(ev[0]), 1e-30)); A1, A2 = A.float() @ Vr, Vr.T; del Q, O, A; TT = A1.T @ (2 * FX - (FF.float() @ A1) @ A2); del FX, FF; free(); k = min(max_rank, 2 * R)      # covariance of the residual: S - A2.T @ TT
        if stream:
            left = (tot - float((A2 * TT).sum()) / n) / tot
            ev, U = top_directions(lambda Q: HG.mul(Q) - 0.5 * (A2.T @ (TT @ Q) + TT.T @ (A2 @ Q)), 2 * R, k, dev, verbose=verbose); ev = ev / n; HG = None
        else:
            S.sub_(A2.T @ TT).div_(n)
            for a in range(0, 2 * R, 4096):
                for b in range(a, 2 * R, 4096): v = 0.5 * (S[a:a + 4096, b:b + 4096] + S[b:b + 4096, a:a + 4096].T); S[a:a + 4096, b:b + 4096] = v; S[b:b + 4096, a:a + 4096] = v.T
            left = float(S.diagonal().sum()) / tot; ev, U = torch.linalg.eigh(S); ev, U = ev.flip(0)[:k], U[:, -k:].flip(1)
        sig = ev.clamp_min(1e-12).sqrt(); fac = 64 / float(sig[0]); U = U.to(half); TT = None; free()
        t = {"mu0": mu, "s": s * fac, "U": U, "sig": sig * fac, "A1": A1 * fz, "A2": (A2 / s / fz).to(torch.float16)}; t = {k: v.contiguous().cpu() for k, v in t.items()}
    finally: S = U = A1 = A2 = Vr = FF = FX = E = O = Q = A = TT = ev = sig = None; free(); model.to(dev) if dev.type == "cuda" else None
    verbose(f"textkv: predictor rank {r}, variance left {left:.3f}")
    c, h = net.prefill(held, want=m); e = tot = 0.0; T = {k: t[k].to(dev).float() for k in ("mu0", "s", "A1", "A2")}
    for a in range(SINK, len(held), 2048): z = min(a + 2048, len(held)); x = net.matrix(c, rest, a, z) - T["mu0"]; tot += float(((x * T["s"]) ** 2).sum()); e += float((((x - phi(h, a, z) @ T["A1"] @ T["A2"]) * T["s"]) ** 2).sum())
    new = e / tot; del c, h, T, x; free(); verbose(f"textkv: on a text not used for calibration {new:.3f}")
    if new > 2 * left + 0.05: warnings.warn(f"textkv: the predictor leaves {new:.2f} of the variance on a new text but {left:.2f} on the calibration texts: use more or more varied texts")
    if not left <= 1.05: raise RuntimeError(f"textkv: calibration failed, the predictor leaves {left:.3g} of the variance")
    return Profile({"m": m, "model": net.signature(), "name": name, "predictor_rank": r, "variance_left": round(left, 4), "variance_left_new_text": round(new, 4), "tokens": n, "sensitivity": [[round(float(v), 4) for v in x] for x in w]}, **t)
