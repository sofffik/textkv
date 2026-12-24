"""What the codec needs from a transformers model: caches as [tokens, channels] matrices with keys before RoPE, the input of
layer m, and a partial run of the first layers. Works for decoder models laid out as model.model.layers[i].input_layernorm /
self_attn with rotary embeddings (Llama, Qwen2, Qwen3, Mistral)."""
import hashlib, inspect, threading
import torch
from transformers import DynamicCache


class _Stop(Exception): pass


class _First(DynamicCache):
    """A cache that ends the run as soon as layer `stop` has delivered its keys and values: its attention and MLP are not needed."""
    stop = None

    def update(self, k, v, i, *a, **kw):
        r = super().update(k, v, i, *a, **kw)
        if i == self.stop: raise _Stop
        return r


class _Sliced:
    """While active, the MLPs of the model work on at most STEP tokens at a time. An MLP treats every token alone, so the result is the
    same; on a long text its work space (three times tokens x intermediate size, 3.3 GiB for 31,000 tokens in a 7B) no longer decides
    whether the text fits. Counted, because several threads may use the same model."""
    STEP = 4096; lock = threading.Lock(); users = {}

    def __init__(self, core): self.mlps = [m for m in (getattr(l, "mlp", None) for l in core.layers) if all(hasattr(m, a) for a in ("gate_proj", "up_proj", "down_proj"))]; self.key = id(core)

    def __enter__(self):
        with self.lock:
            n = self.users.get(self.key, 0); self.users[self.key] = n + 1
            if n: return
            for m in self.mlps:
                def f(x, whole=m.forward): return whole(x) if x.dim() != 3 or x.shape[1] <= self.STEP else torch.cat([whole(a) for a in x.split(self.STEP, 1)], 1)
                m.__dict__["_textkv_own"] = m.__dict__.get("forward"); m.forward = f

    def __exit__(self, *_):
        with self.lock:
            n = self.users[self.key] = self.users[self.key] - 1
            if n: return
            del self.users[self.key]
            for m in self.mlps:                          # back to what it was: usually no attribute of its own
                own = m.__dict__.pop("_textkv_own"); del m.forward
                if own is not None: m.forward = own


class Net:
    def __init__(self, model):
        self.model, self.core, c = model, model.model, model.config; self.cfg = c; p = model.lm_head.weight
        self.dev, self.dt = p.device, p.dtype; self.L, self.H = c.num_hidden_layers, getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        self.D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads; self.PL = self.H * self.D; self.P = self.L * self.PL; self.vocab = c.vocab_size
        if not hasattr(self.core, "rotary_emb") or not hasattr(self.core.layers[0], "input_layernorm"): raise TypeError(f"textkv: unsupported model {type(model).__name__}")

        self.kw = "cache" if "cache" in inspect.signature(self.core.forward).parameters else "past_key_values"      # renamed in transformers 5.x

    def signature(self):                                 # shapes, and a hash of weight samples: same-shaped models must not be mixed up
        h = hashlib.sha256()
        for l in self.core.layers:
            for w in (l.self_attn.k_proj.weight, l.self_attn.v_proj.weight):
                w = w.detach().reshape(-1)[::max(1, w.numel() // 499)][:499].cpu()
                if w.is_floating_point(): w = w.float(); w = torch.where(w.abs() < 1e-3, 0.0, w).to(torch.bfloat16).view(torch.int16)      # equal for a model loaded in 32 or 16 bits
                h.update(w.contiguous().numpy().tobytes())
        return {"weights": h.hexdigest()[:16], "arch": type(self.model).__name__, "layers": self.L, "kv_heads": self.H, "head_dim": self.D, "vocab": self.vocab, "hidden": self.cfg.hidden_size}

    @torch.no_grad()
    def rot(self, n):                                    # cos, sin [n, D] from the model's own rotary module (scaling included)
        x = torch.zeros(1, 1, 1, device=self.dev, dtype=torch.float32); c, s = self.core.rotary_emb(x, torch.arange(n, device=self.dev)[None]); return c[0].float(), s[0].float()

    @staticmethod
    def rope(x, cs, inverse=False):                      # x [H, n, D]
        c, s = cs; h = x.shape[-1] // 2; a, b = x[..., :h], x[..., h:]; r = torch.cat([-b, a], -1); q = c * c + s * s; return (x * c - r * s) / q if inverse else x * c + r * s

    @torch.no_grad()
    def prefill(self, ids, want=None, stop=False):
        """Run the model on ids; returns the cache and, if want=m, the predictor's input: m whole: the input of layer m;
        m = e + 0.5: the state of layer e after its attention, before its MLP. With stop=True nothing beyond that is computed; the
        cache then holds layers 0 to int(m)."""
        got = []; me = threading.get_ident(); c = _First() if stop else DynamicCache(); hk = None
        if want is not None:
            e = int(want); mid = want != e; l = self.core.layers[e]; c.stop = None if mid else e

            def keep(m, i, o):
                if threading.get_ident() != me: return   # other threads may run the same model
                got.append(o.detach()[0])
                if stop and mid: raise _Stop
            hk = (l.post_attention_layernorm if mid else l.input_layernorm).register_forward_hook(keep)
        try:
            with _Sliced(self.core): self.core(ids[None].to(self.dev), **{self.kw: c}, use_cache=True, output_hidden_states=False, output_attentions=False)      # False: transformers 4.57 patches the model for them and would not undo it after _Stop
        except _Stop: pass
        finally:
            if hk: hk.remove()
        return c, (got[0] if got else None)

    def kv(self, cache, i):                              # (keys, values) of layer i as [H, n, D]
        l = cache.layers[i]; return l.keys[0], l.values[0]

    def matrix(self, cache, layers, a=0, z=None):        # [n, 2 * len(layers) * PL] float32: keys of all layers, then values
        n = self.kv(cache, layers[0])[0].shape[1]; z = n if z is None else z; c, s = self.rot(n); cs = (c[a:z], s[a:z]); f = lambda x: x.transpose(0, 1).reshape(z - a, self.PL); K, V = [], []
        for i in layers: k, v = self.kv(cache, i); K.append(f(self.rope(k[:, a:z].float(), cs, True))); V.append(f(v[:, a:z].float()))
        return torch.cat(K + V, 1)
