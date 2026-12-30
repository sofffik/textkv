# textkv: KV cache compression for self-hosted LLMs

[![Licence: PolyForm Noncommercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-blue.svg)](LICENSE.md)
[![tests](https://github.com/sofffik/textkv/actions/workflows/tests.yml/badge.svg)](https://github.com/sofffik/textkv/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![transformers: Qwen, Llama, Mistral](https://img.shields.io/badge/transformers-Qwen%20%7C%20Llama%20%7C%20Mistral-ee4c2c)

A language model that has read a long text keeps notes about every word, the **KV cache**. textkv stores these notes in a file **64 times smaller**,
so the model can return to the text about 8 times faster than by reading it again (texts of 12,000 to 31,000 tokens).

It does **not** make the context window longer, and it does not save GPU memory while the model answers.

For Hugging Face `transformers` models (Llama, Qwen2/2.5, Qwen3, Mistral) that you run yourself.

> **Pre-alpha.** Measured at full size on one model, Qwen2.5-7B-Instruct. A second model family (Llama 3.1 8B) is planned.

- **Small:** a 31,000-token text on Qwen2.5-7B takes 1.79 GB as a cache in memory and 27.9 MB as a textkv file, text included.
  A 1 TB disk would hold about 35,800 such texts instead of 558 (calculated).
- **Close to the original:** at 64x the LongBench score was 60.2 instead of 60.4 (400 prompts, measured with our research code). It is **lossy**, not bit-exact.
- **Simple to use:** what comes back is a normal `transformers` `DynamicCache`. No CUDA toolkit is needed.

[Guide](docs/guide.md) · [Examples](examples/README.md) · [Use cases](docs/use-cases.md) · [Questions](docs/faq.md) · [How it works](docs/how-it-works.md) · [Mathematics](docs/mathematics.md) · [Measurements](docs/benchmarks.md) · [Changes](CHANGELOG.md)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-it-works-dark.svg">
  <img src="docs/images/how-it-works-light.svg" width="880" alt="Saving: the model reads the text once, the notes of the later layers are also predicted from the first layers, and only the difference between the two is stored next to the text. Loading: the first layers run again, the prediction is repeated and the stored difference is added.">
</picture>

## In plain words

When a model reads a long text, it keeps notes about every word: the KV cache. For a 7B model these notes take about 57 KB per
token, so a 30,000-token text needs about 1.7 GB. If you want to ask about the same text tomorrow, you either keep the 1.7 GB
or let the model read everything again.

textkv keeps the **text itself** (tiny) and a **small correction file**. To get the notes back it

1. runs only the first layers of the model over the text, which is much cheaper than running all of them;
2. guesses the notes of all other layers from what these first layers produced;
3. adds the stored correction, which contains only what the guess missed.

The better the guess, the smaller the correction. That is where the gain comes from.

## When it helps

| Your situation | textkv? |
|---|---|
| The same long documents, code base or chat history are used again and again | yes |
| Many caches must be kept at once and memory or disk is the limit | yes |
| Caches travel over a network, or live on a disk | yes |
| The text is used once | no, there is nothing to reuse |
| You need exactly the same output as without compression | no, it is lossy |
| 2x to 4x is enough | no, 8-bit or 4-bit cache quantisation is simpler |
| Less GPU memory *while* the model is answering | no, the cache is rebuilt in full before use |
| Loading must take a few hundredths of a second | no, see the next paragraph |

**The price is loading time.** textkv runs a part of the model again, so loading is about 8 times faster than reading a long text, not
dozens of times. Codecs that store everything load faster: EmbedKV reports 0.03 s of decoding, without the transfer,
where reading takes 0.96 s (arXiv 2612.30841, 31.5K tokens, one B200).

## Install

```bash
pip install git+https://github.com/sofffik/textkv
```

Check it with a tiny random model, without a download and without a GPU:

```bash
git clone https://github.com/sofffik/textkv
python textkv/examples/minimal.py
```

Python 3.10+, `torch` 2.6+, `transformers` 4.56+; the tests were run with Python 3.12, `torch` 2.15, `transformers` 5.25 on Windows and with Python 3.13,
`torch` 2.16, `transformers` 5.27.1 on Linux. Linux and macOS need a
C compiler (clang or gcc). On Windows `ziglang` is downloaded for the build, which can take several minutes. Also on Windows, install a
CUDA build of `torch` first ([pytorch.org](https://pytorch.org)): the default Windows build has no GPU support.

## Use

`my_texts` is a list of strings and `long_text` one string; both are yours. A complete program, which also runs with a small model such as
Qwen2.5-0.5B, is in [examples/quickstart.py](examples/quickstart.py).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from textkv import TextKV, calibrate

name = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto").to("cuda").eval()

# once per model: about 40 texts of a few thousand tokens, like the ones you will use
profile = calibrate(model, [tok(t, return_tensors="pt").input_ids[0] for t in my_texts], name=name)
profile.save("qwen7b.profile")

codec = TextKV(model, "qwen7b.profile")
ids = tok(long_text, return_tensors="pt").input_ids[0]
codec.save("book.tkv", ids, ratio=64)          # 64 times smaller than the cache in 16-bit floats, text included

cache = codec.load("book.tkv")                 # later: a normal transformers DynamicCache
question = tok(" Who wrote the letter?", return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
with torch.no_grad(): out = model(question, past_key_values=cache, use_cache=True)
```

From a terminal:

```bash
textkv calibrate Qwen/Qwen2.5-7B-Instruct --texts my_texts/ --out qwen7b.profile
textkv check Qwen/Qwen2.5-7B-Instruct qwen7b.profile some_long_text.txt --ratio 32 64 128    # size, speed, quality on your text
textkv info book.tkv
```

Calibration needs a GPU in practice: about 5 minutes for Qwen2.5-7B on an L4 in our test (somewhat more with the default settings, see the [guide](docs/guide.md)), less than a minute for Qwen2.5-0.5B. Without a GPU even the 0.5B takes more than 10 minutes.

The [guide](docs/guide.md) covers calibration, choosing the ratio, faster loading with `m`, and error messages.

## Measured

Qwen2.5-7B-Instruct, 460 prompts of 1,000 to 31,000 tokens. The question is never part of the stored cache, and every stored byte counts.
The table was measured with the **research code** this package is made from. The package itself was then run on 6 of the plain texts, all books
from NarrativeQA, 12 files: its KL was 0.90 to 1.14 times that of the research code, 0.96 in the median.
More, with the failures, in [docs/benchmarks.md](docs/benchmarks.md); raw rows and the script behind the table in [benchmarks/](benchmarks/).

| | uncompressed | 64x | 128x |
|---|---|---|---|
| LongBench score, 400 prompts | 60.4 | 60.2 | 58.7 |
| Change of the next-word probabilities (median KL), LongBench | 0 | 0.013 | 0.029 |
| The same on 60 plain texts | 0 | 0.020 | 0.044 |

**KL** (Kullback-Leibler divergence) says how much the model's probabilities for the next word differ from those with the uncompressed cache. 0 means no
difference; lower is better.

- **128x costs accuracy**, mostly on HotpotQA and 2WikiMQA, whose questions combine several facts. We noticed this on the first 120 prompts and looked again on the
  280 new ones: 4.2 points lower on these two tasks (95 % interval 0.1 to 9.1, 70 prompts), no loss on the other six. Start with 64x and run `textkv check` on your own text.
- **The median hides a tail:** on LongBench one prompt in ten has a KL above 0.090 at 64x and above 0.164 at 128x.
- **Loading** was 7.3 to 9.1 times faster than reading the text again on an L4, on texts of 11,700 to 31,200 tokens: 31,200 tokens in 1.4 to 1.6 s instead of 12.6 s.
  Each time is the second of two loads in a row, from main memory. Shorter texts gain less.
- **Against EmbedKV** (arXiv 2612.30841) we can only compare with our own re-implementation without its recency bands, because we found no public code. On
  400 LongBench prompts at 64x our copy lost 2.8 points (the paper reports 2.5 for this variant), textkv 0.2. The difference is 2.6 points (95 % interval
  1.1 to 4.3); on the 280 prompts of the second run alone it is 1.6 (-0.3 to 3.6), which could still be chance. textkv also changed the probabilities less on 313 of the 400 prompts, and on 339 at 128x. EmbedKV loads faster, see above.

## Limits

- A file contains the whole text, unencrypted. See [SECURITY.md](SECURITY.md) before opening files from strangers.
- One text per file. A file opens only with the same profile and model it was written with. The model is checked by its shapes and by samples of
  its key and value weights, so a change elsewhere in the model is not noticed.
- Works with `transformers` only. There is no connector for vLLM, SGLang or LMCache yet, and models split over several GPUs are not tested.
- Needs rotary positions and the Llama layout. No sliding-window caches.
- The profile of a 7B model takes about 0.75 GB with the default settings (calculated), once per model. The one in our test kept more directions and took 0.96 GB.
- The longest text tested at full size has 31,244 tokens. With Qwen2.5-7B it ran in a process limited to 22 GiB of GPU memory (19.6 GiB
  allocated at the peak, the model included). Longer texts are not tested.

## Related work

The basis over all layers and the sensitivity weights follow **EmbedKV** (arXiv 2612.30841); transform coding of KV caches
follows **KVTC** (NVIDIA, arXiv 2511.01815). Linear prediction between layers with a quantised residual: **AQUA-KV** (arXiv 2501.19392) and
**CORAL-KV** (for video models, arXiv 2610.12514). Rebuilding keys and values from stored hidden states: **HCache** (arXiv 2410.05004). What
textkv does differently: the prediction starts from the *text*, by recomputing the first layers, so the predictor's input costs
almost no bytes.

## Credit

If you use textkv in your work, please name it and link here:

> textkv by Sofia Budman, https://github.com/sofffik/textkv

For papers there is a [CITATION.cff](CITATION.cff); GitHub shows it as "Cite this repository".

Author: Sofia Budman ([github.com/sofffik](https://github.com/sofffik)). Related: [mlcodec](https://github.com/sofffik/mlcodec) for model weights and checkpoints,
[mlcodec-versions](https://github.com/sofffik/mlcodec-versions) for several fine-tunes on one card. Built with AI coding agents under my direction. Design, research questions
and validation are mine.

## Licence

textkv is source-available, not open source.

- **Free** for personal use, study, noncommercial research and noncommercial organisations, under [PolyForm Noncommercial 1.0.0](LICENSE.md).
- **Companies** can evaluate it free for 60 days, without production use. Any other use in a company, internal use included, needs the author's
  written permission: see [COMMERCIAL.md](COMMERCIAL.md) or open an [issue](https://github.com/sofffik/textkv/issues).
- Everyone who passes a copy on keeps the notice with the author's name.
