"""The whole cycle on a tiny random model: profile, file, cache back. Downloads nothing, needs no GPU, takes some seconds.

python examples/minimal.py

The model has random weights, so its answers mean nothing and its cache hardly compresses. It only shows the calls and checks them.
Real sizes and scores: docs/benchmarks.md."""
import os, tempfile
import torch, transformers
from textkv import TextKV, calibrate

torch.manual_seed(0)
model = transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=5,
                                                               num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)).eval()
text = lambda n: torch.randint(0, 500, (n,))              # token ids; with a real model they come from the tokenizer

with tempfile.TemporaryDirectory() as folder:
    calibrate(model, [text(200) for _ in range(6)], sens_texts=1, answer=4, verbose=lambda *a: None).save(os.path.join(folder, "tiny.profile"))
    codec, book, question = TextKV(model, os.path.join(folder, "tiny.profile")), text(600), text(5)
    full = model(torch.cat([book, question])[None]).logits[0, -1].softmax(-1)      # the answer without textkv
    for ratio in (4, 8, 16):
        size = codec.save(os.path.join(folder, "book.tkv"), book, ratio=ratio)
        cache = codec.load(os.path.join(folder, "book.tkv"))
        with torch.no_grad(): out = model(question[None], past_key_values=cache, use_cache=True).logits[0, -1].softmax(-1)
        assert size <= codec.raw_bytes(len(book)) / ratio
        print(f"asked for {ratio:2d}x: {codec.raw_bytes(len(book))} -> {size} bytes, largest change of a next-word probability {float((out - full).abs().max()):.5f}")
print("done")
