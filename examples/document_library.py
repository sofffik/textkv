"""Ask one question about every document of a folder. Each document is read by the model once; later runs load its .tkv file.

python examples/document_library.py Qwen/Qwen2.5-7B-Instruct qwen7b.profile documents/ "What is the notice period?"

documents/ : plain text files, each longer than a few thousand tokens. The .tkv files are written next to them.
The profile comes from `textkv calibrate` (see docs/guide.md) and belongs to exactly this model."""
import glob, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from textkv import TextKV


def answer(model, tok, cache, question, words=60):
    """`cache` is used up: the model writes its own new tokens into it"""
    new, out = tok("\n\nQuestion: " + question + "\nAnswer:", return_tensors="pt", add_special_tokens=False).input_ids.to(model.device), []
    with torch.no_grad():
        for _ in range(words):
            r = model(new, past_key_values=cache, use_cache=True); cache = r.past_key_values
            new = r.logits[:, -1:].argmax(-1)
            if int(new) == tok.eos_token_id: break
            out.append(int(new))
    return tok.decode(out)


def main(name, profile, folder, question, ratio=64.0):
    gpu = torch.cuda.is_available(); tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype="auto" if gpu else torch.float32).to("cuda" if gpu else "cpu").eval()
    codec = TextKV(model, profile)
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        stored, start = path[:-4] + ".tkv", time.perf_counter()
        if not os.path.exists(stored) or os.path.getmtime(stored) < os.path.getmtime(path):      # new or changed document
            with open(path, encoding="utf-8") as f: codec.save(stored, tok(f.read(), return_tensors="pt").input_ids[0], ratio=ratio)
            what = "read and stored"
        else: what = "loaded"
        cache = codec.load(stored)
        print(f"{os.path.basename(path)}: {what} in {time.perf_counter() - start:.2f} s, {os.path.getsize(stored)} bytes\n   {answer(model, tok, cache, question)!r}")


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6): sys.exit(__doc__)
    main(*sys.argv[1:5], *map(float, sys.argv[5:]))
