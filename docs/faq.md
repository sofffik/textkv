# Questions and answers

### How can I save the KV cache of a long prompt to disk?
Make a profile of your model once, then call `codec.save("book.tkv", ids, ratio=64)` and later `cache = codec.load("book.tkv")`. The result is a normal `transformers` `DynamicCache`
that you pass to `model(new_tokens, past_key_values=cache)`. Step by step: [guide](guide.md).

### How big is the KV cache of a 7B model, and how small does it get?
Qwen2.5-7B needs about 57 KB per token in 16-bit floats: 1.79 GB for a text of 31,000 tokens. At a ratio of 64 the file has 27.9 MB, the text included.

### Does it make the context window longer?
No. The model accepts as many tokens as before. What gets smaller is the file that keeps the model's notes about a text it has already read. The number of tokens stays the same, and before
an answer the cache is rebuilt in full, so GPU memory during the answer stays the same too.

### Is it lossless?
No. What comes back is close to the original cache, not equal to it. At 64x the LongBench score of Qwen2.5-7B was 60.2 instead of 60.4 (400 prompts, research code). At 128x it was 58.7,
and one prompt in ten changes much more than the median. If the answer must be identical, keep the full cache.

### Is loading faster than reading the text again?
Yes, on long texts: 7.3 to 9.1 times faster for 11,700 to 31,200 tokens with Qwen2.5-7B on an NVIDIA L4. Shorter texts gain less. The time goes into running the first layers of the model again.

### How does it compare with EmbedKV, KVTC and CacheGen?
We measured only against our own copy of EmbedKV, because we found no public code: at 64x on 400 LongBench prompts the copy lost 2.8 points and textkv 0.2.
EmbedKV loads faster, because it runs no part of the model. KVTC and CacheGen were not measured. Details and intervals: [measurements](benchmarks.md).

### How does it differ from 4-bit KV cache quantisation?
Quantisation makes the cache 2 to 4 times smaller, needs no profile and also saves GPU memory *while* the model answers. textkv makes the stored file about 64 times smaller and does
nothing for the memory of a running answer. If 4 times is enough, use quantisation.

### Does it work with vLLM, SGLang, LMCache or llama.cpp?
No. There is a connector for Hugging Face `transformers` only. In vLLM and SGLang use the engine's own prefix cache or LMCache.

### Which models work?
Models of the Llama layout with rotary positions: Llama, Qwen2/2.5, Qwen3 and Mistral without a sliding window. Only Qwen2.5 was tested with its real weights; the others pass the tests
with tiny random models. A fine-tuned model needs its own profile.

### Why do I need a profile, and what does it cost?
The profile holds what textkv learned about your model: how to guess the later layers from the first ones. For Qwen2.5-7B it took about 5 minutes on an L4 and 0.75 to 0.96 GB of disk, once per model.

### Can I ask several questions about one stored text?
Yes. The model writes into the cache that it gets, so load it again or copy it (`copy.deepcopy(cache)`) for every independent question.
[document_library.py](../examples/document_library.py) shows the loop.

### Is my text safe in the file?
It is as visible as in a text file: the token ids are stored without encryption. Encrypt the file if the text is confidential. See [SECURITY.md](../SECURITY.md).

### Do I need a GPU or the CUDA toolkit?
No CUDA toolkit. A GPU is needed in practice, above all for the profile; the tests and small models run on the CPU.

### Is it free?
For personal use, study and noncommercial research, yes ([PolyForm Noncommercial 1.0.0](../LICENSE.md)). A company may evaluate it for 60 days without production use; after that it needs the
author's written permission, see [COMMERCIAL.md](../COMMERCIAL.md).
