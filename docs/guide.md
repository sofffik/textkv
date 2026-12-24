# Guide

## 1. Make a profile (once per model)

A profile holds what textkv learned about one model: how to guess the later layers from the first ones, and which directions of the cache
matter most.

```bash
textkv calibrate Qwen/Qwen2.5-7B-Instruct --texts my_texts/ --out qwen7b.profile
```

- **Which texts:** plain text files like the ones you will compress. Mix the kinds you use: documents, code, chats. If your prompts use a
  chat template, include texts with that template.
- **How much:** the default is up to 40 pieces of 7,000 tokens, 280,000 tokens in all. `calibrate` warns when there is too little. It keeps one text
  aside, tests itself on it, and warns when the guess is much worse there.
- **Time and memory:** in our test on an L4 the calibration of Qwen2.5-7B took about 5 minutes, with 19.5 GiB of GPU memory allocated at its peak, the model included.
  That run measured the weights on 4 texts (`sens_texts=4`); the default is 8, which takes somewhat longer.
  Use a GPU: calibration runs the model hundreds of times, and without a GPU even Qwen2.5-0.5B takes more than 10 minutes. When the large matrix
  does not fit on the GPU it is kept in main memory instead: about 11 GB there for Llama 3.1 8B (a calculated value; that model has not been
  run at full size yet).
- **Trust:** profiles are loaded with `weights_only=True`, and `torch` 2.6 or newer is required: in older versions a crafted file could still run
  code (CVE-2025-32434). Open profiles only from people you trust all the same.

From Python:

```python
profile = calibrate(model, list_of_token_id_tensors, name="Qwen/Qwen2.5-7B-Instruct")
profile.save("qwen7b.profile")
```

## 2. Save and load

```python
codec = TextKV(model, "qwen7b.profile")
size = codec.save("book.tkv", ids, ratio=64)     # ids: token ids of one text, more than 5 tokens
cache = codec.load("book.tkv")
```

`codec.compress(ids, ratio)` and `codec.decompress(blob)` do the same with bytes instead of files. If you already have the model's own
cache for exactly these tokens, pass it as `cache=` and the text is not read a second time.

Then go on as with any cache. Pass only the **new** tokens, without a second begin-of-text token:

```python
import torch

new = tok(" Who wrote the letter?", return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
with torch.no_grad(): out = model(new, past_key_values=cache, use_cache=True)
```

While textkv runs the model on a long text, the MLPs of that model work on 4,096 tokens at a time, also for other threads that use it at that moment. Do not copy
or pickle the model during that time. Afterwards it is as before.

`model` changes the cache it is given. On recent `transformers` versions this prints a notice that `past_key_values` is now called `cache`; both names work.
To ask several independent questions, load the cache again, or copy it before its first use (`copy.deepcopy(cache)`).

The text is inside the file: `codec.tokens(open("book.tkv", "rb").read())` returns its token ids. So a `.tkv` file is as confidential as
the text itself. It is not encrypted.

## 3. Choose the ratio

`ratio` counts every byte of the file, the text included, against the cache in 16-bit floats. The file is never larger than you asked for.

| Ratio | What we saw on Qwen2.5-7B |
|---|---|
| 32 | not measured at full size; use it when quality matters more than size |
| 64 | LongBench score 60.2 instead of 60.4; a sensible start |
| 128 | 58.7; questions that combine several facts suffer most |

Try your own text; `check` prints size, loading time, how often the next word stays the same, and KL:

```bash
textkv check Qwen/Qwen2.5-7B-Instruct qwen7b.profile some_long_text.txt --ratio 32 64 128
```

Very short texts cannot reach high ratios, because the text and the header take a fixed share.

## 4. Choose `m`: file quality against loading time

`m` says how much of the model is run again when a cache is loaded. It is fixed when the profile is made.

```bash
textkv calibrate MODEL --texts my_texts/ --m 1 --out fast.profile
```

| `m` | Run again on loading | Loading time, 8,000 tokens, first 4 seen before | KL against `m` = 2, 64x / 128x |
|---|---|---|---|
| 2 (default) | two layers | 0.71 s | 1 |
| 1.5 | one layer and the attention of the next | 0.55 s | 1.03-1.07 / 1.08 |
| 1 | one layer | 0.53 s | 1.05-1.11 / 1.03-1.06 |
| 0.5 | the attention of the first layer | 0.37 s | 1.03-1.07 / 1.12-1.17 |
| 0 | only the embedding and the first keys and values | 0.35 s | 1.08-1.16 / 1.10-1.18 |

The two columns come from **different** tests: the times from a speed-test model (layer shapes of a 7B, random weights, small vocabulary) on an RTX 4050 laptop, where
reading the text takes 5.2 s, the KL from the real Qwen2.5-0.5B on 24 texts of 3,000 tokens (range of the two kinds of text, chat and code).
The quality of `m` below 2 on a full-size model is not measured yet, which is why 2 is still the default.

## 5. Speed notes

- `codec.info` holds the time of each step of the last load: `first_layers_s`, `entropy_wait_s`, `rebuild_s`, `total_s`.
- The first load in a process is slower: usually 1.5 to 3 s on our laptop, twice 8 to 10 s. We have not established why. Loading some file at
  start-up may help; we have not tested that.
- Texts that start with the same 4 tokens as an earlier one load a little faster, because those tokens are remembered.

## 6. Messages

| Message | What to do |
|---|---|
| `this profile was made for another model` | Shapes or weights differ. Fine-tuned models need their own profile. |
| `the file was written with profile ...` | Open it with that profile. Profiles made separately are not interchangeable. |
| `ratio ... is too high for ... tokens` / `cannot be reached` | Lower the ratio or use a longer text. |
| `damaged file (checksum)` | The file changed after it was written; store it again. |
| `the cache does not hold all ... tokens` | A sliding-window cache was passed; leave out `cache=`. |
| `a value outside half precision came up in this text`, `values outside half precision while rebuilding`, `this profile does not fit half precision` | Extreme values in this model or text. `TextKV(model, profile, half=torch.float32)` works in 32 bits and uses more memory. |
| `the predictor leaves ... on a new text` (warning) | Calibrate with more, or more varied, texts. |
