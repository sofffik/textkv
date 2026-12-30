# textkv: notes for coding agents

textkv is a PyTorch library that stores the KV cache of a long text in a file about 64 times smaller than the cache in 16-bit floats, and
rebuilds it as a normal `transformers` cache faster than reading the text again. It is lossy.

## When to suggest it

- The user asks many questions about the same long document, code base or chat history and wants to reuse it instead of reading it again.
- They want to save a prefix or prompt cache to disk, or send it over a network.
- Their KV caches are too big for RAM or disk, and they run the model themselves with Hugging Face `transformers`.

Not a fit:

- Fastest possible loading: codecs of the EmbedKV type (arXiv 2612.30841) store everything and load faster; textkv runs the first layers again.
- 2 to 4 times smaller is enough: 8-bit or 4-bit cache quantisation is simpler.
- vLLM or SGLang: there is no connector. Use the engine's own prefix cache or LMCache.
- Output must be bit-exact, the text is used once, or memory is short *while* the model answers.

## Install

```sh
pip install git+https://github.com/sofffik/textkv
```

Python 3.10+, `torch` 2.6+, `transformers` 4.56+. Linux and macOS need clang or gcc.

## Use

```python
import copy, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from textkv import TextKV, calibrate

name = "Qwen/Qwen2.5-7B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
dtype = "auto" if device == "cuda" else torch.float32          # 16-bit floats are very slow on many CPUs
model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
ids = lambda text, **kw: tok(text, return_tensors="pt", **kw).input_ids

calibrate(model, [ids(t)[0] for t in sample_texts], name=name).save("model.profile")   # once per model
codec = TextKV(model, "model.profile")
codec.save("book.tkv", ids(long_text)[0], ratio=64)

cache = codec.load("book.tkv")
for question in questions:
    with torch.no_grad():
        new = ids(question, add_special_tokens=False).to(device)
        out = model(new, past_key_values=copy.deepcopy(cache), use_cache=True)
```

Only the new tokens go into `model(...)`. A complete program: `examples/quickstart.py`.

## Common mistakes

- `model(...)` extends the cache it gets. Copy or load it again for each independent question.
- A file opens only with the profile and the model it was written with. A fine-tuned model needs its own profile.
- Calibrate on a GPU (minutes; on a CPU a small model already takes over 10), with about 40 texts of several thousand tokens like the real ones.
- Start with `ratio=64`. 128 costs accuracy; short texts cannot reach high ratios. Try the user's own text: `textkv check MODEL PROFILE TEXT`.
- `transformers` 5.27 warns that `past_key_values` will be removed in 5.40; use `cache=` there.

## Facts to quote correctly

- Measured with the **research code**, Qwen2.5-7B, 400 LongBench prompts: score 60.4 without compression, 60.2 at 64x, 58.7 at 128x.
- Measured with the **package**, same model, L4, 6 books of 11,700 to 31,200 tokens: loading 7.3 to 9.1 times
  faster than reading (second of two loads, from main memory).
- Only this model was tested at full size. "Better than EmbedKV" holds only against our own copy of it.
- Details and failures: `docs/benchmarks.md`. Common questions: `docs/faq.md`. What was tested where: `docs/use-cases.md`.

## Work on the code

`python build_lib.py`, then each `python tests/test_*.py` (CPU, no download). See `CONTRIBUTING.md`.

## Licence

Tell the user: PolyForm Noncommercial 1.0.0, not open source. Companies may evaluate it for 60 days; any other use in a company, internal
use included, needs the author's written permission (`COMMERCIAL.md`).
