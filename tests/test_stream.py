"""The calibration with the large matrix in main memory must give the same profile as the direct one."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import transformers as tf
from textkv import TextKV, calibrate


def test_stream():
    cal = sys.modules["textkv.calibrate"]; torch.manual_seed(0); net = tf.Qwen2ForCausalLM(tf.Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=9, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096)).eval()
    g = torch.Generator().manual_seed(1); X = [torch.randint(0, 500, (400,), generator=g) for _ in range(8)]; x = torch.randint(0, 500, (300,), generator=g); step = cal.HostGram.STEP; quiet = lambda *a: None
    for rank in (8192, 100):                             # all 768 directions, and a small part of them
        try:
            a = calibrate(net, X, sens_texts=1, answer=4, max_rank=rank, stream=False, verbose=quiet); cal.HostGram.STEP = 100; b = calibrate(net, X, sens_texts=1, answer=4, max_rank=rank, stream=True, verbose=print)
        finally: cal.HostGram.STEP = step
        k = min(rank, 768) // 2; assert a.meta["predictor_rank"] == b.meta["predictor_rank"] and abs(a.meta["variance_left"] - b.meta["variance_left"]) < 2e-3, (a.meta, b.meta)
        d = (a.t["sig"].double() ** 2 - b.t["sig"].double() ** 2).abs()[:k] / float(a.t["sig"][0]) ** 2; assert float(d.max()) < 1e-5, float(d.max()); ra, rb = [float((p.t["sig"] ** 2).sum()) for p in (a, b)]; assert abs(ra / rb - 1) < 2e-3, (ra, rb)
        U = b.t["U"].float(); assert float((U.T @ U - torch.eye(U.shape[1])).abs().max()) < 1e-3; e = []
        for p in (a, b): c = TextKV(net, p); f = c.decompress(c.compress(x, 20)); r = net.model(x[None], use_cache=True).past_key_values; e.append(sum(float(((getattr(f.layers[i], w) - getattr(r.layers[i], w)) ** 2).mean()) for i in range(3, 9) for w in ("keys", "values")))
        print(f"rank {rank}: energy ratio {ra / rb:.5f}, error direct {e[0]:.5f} stream {e[1]:.5f}"); assert abs(e[0] / e[1] - 1) < 0.02


if __name__ == "__main__": test_stream(); print("stream: ok")
