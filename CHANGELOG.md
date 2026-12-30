# Changes

## 0.0.2 - 2026-12-30

- Published on PyPI: `pip install textkv`, with ready packages for Linux, macOS and 64-bit Windows.
- Fixed: a library built with Zig, as always on Windows, used every instruction of the processor that built it and could stop with an illegal instruction on
  another computer.

## 0.0.1 - 2026-12-24

First public version.

- Compress and rebuild KV caches of Llama, Qwen2/2.5, Qwen3 and Mistral models.
- Terminal commands `textkv calibrate`, `check` and `info`.
- Option `m` (`--m`): run fewer first layers again when loading.
- Faster loading: decoding runs next to the first layers, one matrix product per 2,048 tokens, 8/16-bit transfers.
- Less memory on long texts: while textkv runs the model, its MLPs work on 4,096 tokens at a time.
- Loading stops with an error, instead of returning a damaged cache, when values leave the range of half precision.
