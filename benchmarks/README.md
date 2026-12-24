# Raw results

| File | What it holds |
|---|---|
| `quality_7b.csv` | Qwen2.5-7B-Instruct, one row per prompt (400 LongBench, 60 plain texts): tokens, score with the uncompressed cache, and real ratio, KL and score of each arm at 64x and 128x. Research code, NVIDIA L4. LongBench `index` 0 to 14 and the plain texts: first run, 2026-12-23; `index` 15 to 49: second run, 2026-12-24, without the arm `copy_pred`. |
| `package_7b.csv` | The package itself, on an L4: size, KL, the research code's KL on the same text, times in seconds. `version` `current`: 6 plain texts, 12 files, 2026-12-24, memory limited to 22 GiB; `load_s` is the second of two loads, from main memory. `older`: 7 plain texts, 14 files, 2026-12-23. |
| `m_sweep_05b.csv` | Qwen2.5-0.5B-Instruct, 24 texts of 3,000 tokens (12 chat, 12 code): KL over the last 256 tokens for each `m`. `predictor`: `default` = tolerance 0.01 (rank 1024), `reduced rank` = 0.04 (rank 512). Calibrated with 4 texts and 16 answer tokens for the weights instead of the defaults 8 and 32. |
| `speed_rtx4050.csv` | Loading times on a laptop GPU, stand-in model with random weights, one process per row. |

Arms: `textkv`; `copy` = our re-implementation of EmbedKV; `copy_pred` = that copy's coder on top of our prediction. An `index` is the position
of the prompt in our selection of that task. Plain texts have no score, so those fields are empty, like the fields of an arm that was not run.

```bash
python benchmarks/summary.py     # needs numpy; prints the 7B quality tables of docs/benchmarks.md
```

The research code that produced `quality_7b.csv` is not part of this repository. With the package you can measure your own text:
`textkv check MODEL PROFILE TEXT --ratio 64 128`.
