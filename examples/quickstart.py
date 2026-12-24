"""Store the KV cache of a text file, load it again and ask a question about the text.

python examples/quickstart.py Qwen/Qwen2.5-0.5B-Instruct my_texts/ long_text.txt "Who wrote the letter?"

my_texts/ : a folder with plain text files of at least 1000 tokens, like the ones you will use (only needed for the first run)."""
import os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from textkv import TextKV, cli

name, texts, text, question = sys.argv[1:5]
profile = os.path.basename(name.rstrip("/\\")) + ".profile"
if not os.path.exists(profile) and cli.main(["calibrate", name, "--texts", texts, "--out", profile]): sys.exit(1)

tok = AutoTokenizer.from_pretrained(name)
gpu = torch.cuda.is_available()
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto" if gpu else torch.float32).to("cuda" if gpu else "cpu").eval()     # 16-bit floats are very slow on many CPUs
codec = TextKV(model, profile)

with open(text, encoding="utf-8") as f: ids = tok(f.read(), return_tensors="pt").input_ids[0]
size = codec.save("text.tkv", ids, ratio=32)
print(f"{len(ids)} tokens: cache {codec.raw_bytes(len(ids)) / 1e6:.1f} MB, file {size / 1e6:.2f} MB")

cache = codec.load("text.tkv")                                # later, or in another process
print(f"loaded in {codec.info['total_s']:.2f} s")
new, answer = tok("\n\nQuestion: " + question + "\nAnswer:", return_tensors="pt", add_special_tokens=False).input_ids.to(model.device), []
with torch.no_grad():
    for _ in range(60):
        out = model(new, past_key_values=cache, use_cache=True); cache = out.past_key_values
        new = out.logits[:, -1:].argmax(-1)
        if int(new) == tok.eos_token_id: break
        answer.append(int(new))
print(tok.decode(answer))
