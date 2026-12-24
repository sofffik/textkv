"""Texts longer than the MLP slice: same numbers as in one piece, less work space, the model is left as it was, threads."""
import os, sys, threading
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import transformers as tf
from textkv.model import Net, _Sliced


def test_long():
    torch.manual_seed(0); m = tf.Qwen2ForCausalLM(tf.Qwen2Config(vocab_size=100, hidden_size=32, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)).eval()
    net, ids, seen = Net(m), torch.randint(0, 100, (300,)), []; mlp = m.model.layers[0].mlp; own = mlp.up_proj.register_forward_hook(lambda _, i, o: seen.append(o.shape[1]))
    a, h = net.prefill(ids, want=1); assert seen == [300]; old = _Sliced.STEP; _Sliced.STEP = 64
    try:
        seen.clear(); b, g = net.prefill(ids, want=1); assert seen == [64, 64, 64, 64, 44], seen; assert "forward" not in mlp.__dict__ and "_textkv_own" not in mlp.__dict__ and not _Sliced.users
        assert torch.allclose(h, g, atol=1e-5) and all(torch.allclose(x, y, atol=1e-5) for i in range(3) for x, y in zip(net.kv(a, i), net.kv(b, i)))
        net.prefill(ids, want=1.5, stop=True); assert "forward" not in mlp.__dict__          # a run that is stopped early also cleans up
        mine = mlp.forward; f = lambda x: mine(x); mlp.forward = f; net.prefill(ids); assert mlp.__dict__["forward"] is f; del mlp.forward      # somebody else's replacement stays
        bad = []

        def work():
            for _ in range(6):
                c, _ = net.prefill(ids)
                if not torch.allclose(net.kv(c, 2)[0], net.kv(a, 2)[0], atol=1e-5): bad.append(1)
        T = [threading.Thread(target=work) for _ in range(4)]; [t.start() for t in T]; [t.join() for t in T]; assert not bad and "forward" not in mlp.__dict__ and not _Sliced.users
    finally: _Sliced.STEP = old; own.remove()


if __name__ == "__main__": test_long(); print("long: ok")
