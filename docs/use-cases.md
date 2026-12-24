# Use cases

**Verified**: we ran it on data of that kind; the evidence is linked. **Plausible**: there is a technical reason to expect it to work, but it was not tested.
**Not suitable**: do not use it here.

| Domain | Who needs it | Problem | How to use this | Status | Evidence |
|---|---|---|---|---|---|
| Questions about long documents and books | People who run an open model themselves | The same 10,000 to 30,000 tokens are read again for every session | `save` once per document, `load` before the questions | Verified with Qwen2.5-7B: quality with the research code, loading and size with the package | [Quality and loading time](benchmarks.md) |
| Government reports and papers (GovReport, Qasper) | Analysts, researchers | The same | The same | Verified at 64x: 34.4 instead of 33.7 and 42.8 instead of 42.5 points, 50 prompts each, so noisy | [Table by task](benchmarks.md#quality-qwen25-7b-instruct-2026-12-23-and-24) |
| Questions that combine several facts (HotpotQA, 2WikiMQA) | The same | Small errors add up | Use 64x or less, never 128x | Verified, with a loss: 51.5 instead of 55.0 and 50.8 instead of 52.0 points at 64x | the same table |
| Code bases as context | Self-hosted coding assistants | A large prefix is reused all day | `save` per repository state | Verified on short pieces (LongBench LCC: 64.0 instead of 64.4 at 64x), not on whole repositories | the same table |
| Many caches in RAM or on a disk | Services with many long chats | 1.8 GB per 31,000 tokens fills the memory | One `.tkv` file per chat; make a new one when the chat has grown | Plausible: the size is measured, a service was not built | [Sizes](../README.md) |
| Sending a cache to another machine | Reading on one GPU, answering on another | Gigabytes over the network | Send the `.tkv` file; both sides need the same model and profile | Plausible: not tested between two machines | |
| A model that fits only with a smaller cache while it answers | Small GPUs | Out of memory during the answer | | Not suitable: the cache is rebuilt in full. Use 8-bit or 4-bit cache quantisation | |
| Short prompts, a text used once | | | | Not suitable: there is nothing to reuse, and short texts gain little | |
| Exactly repeatable output | Tests, audits | | | Not suitable: it is lossy. Keep the full cache or read the text again | |
| vLLM or SGLang servers | | | | Not suitable today: no connector. Use their prefix cache or LMCache | |
