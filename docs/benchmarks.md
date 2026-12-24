# Measurements

What was measured, how, and what did not work. Everything below is our own measurement unless a paper is named.

## Setting

- The cache of the text is stored; its last 256 tokens and the question are run normally afterwards.
- All stored bytes count, the text included, against the cache in 16-bit floats.
- KL: how much the model's next-word probabilities change against the uncompressed cache; lower is better.
- "Our copy of EmbedKV" is a re-implementation from the paper (arXiv 2612.30841). We found no public code.
- Raw rows and the script that computes the quality tables: [benchmarks/](../benchmarks/).

## Quality, Qwen2.5-7B-Instruct (2026-12-23 and 24)

400 LongBench prompts (8 tasks, 50 each, as many as the EmbedKV paper uses) and 60 plain texts, 1,000 to 31,000 tokens. They were run in two parts: 120 LongBench
prompts and the plain texts first, 280 further prompts a day later with the same program and the same calibration texts.

| | uncompressed | textkv 64x | our copy 64x | textkv 128x | our copy 128x |
|---|---|---|---|---|---|
| LongBench score, all 400 | 60.4 | 60.2 | 57.6 | 58.7 | 55.9 |
| only the 280 of the second run | 59.6 | 59.8 | 58.2 | 58.7 | 55.4 |
| Median KL, LongBench | 0 | 0.013 | 0.034 | 0.029 | 0.104 |
| Median KL, plain text | 0 | 0.020 | 0.057 | 0.044 | 0.140 |
| Prompts where textkv has the lower KL | | 313 of 400, 60 of 60 | | 339 of 400, 60 of 60 | |

- textkv against uncompressed: -0.2 points at 64x (95 % interval -1.2 to +1.0), -1.7 at 128x (-3.5 to 0.0).
- textkv against our copy: +2.6 points at 64x (+1.1 to +4.3), +2.8 at 128x (+0.6 to +5.0). On the 280 new prompts alone +1.6 (-0.3 to +3.6) and
  +3.3 (+0.9 to +6.0).
- **Is our copy a fair stand-in for EmbedKV?** The rule, written down before the second run: its loss at 64x must be compatible with the 2.5 points the paper
  reports for the same variant, without recency bands. It is: 2.8 points (1.1 to 4.6). After the first 120 prompts it had been 6.1, and by the rule of that
  run the comparison did not count; more prompts changed that. It is still our re-implementation, not the authors' program.
- **128x and several facts.** In the first run most of the loss at 128x was in HotpotQA and 2WikiMQA, whose questions combine several facts. The second run shows the same, less
  strongly: -4.2 points on these two (-9.1 to -0.1, 70 prompts, 6 worse and 3 better) and +0.1 on the other six. Over all 400: -6.3 (-11.0 to -2.2) and -0.1. At 64x: -2.3 (-5.1 to 0.0)
  and +0.6 (-0.5 to +1.9).
- **Where the gain comes from.** In the first run we also put our copy's coder on top of our prediction: 60.6 points at 64x and 58.9 at 128x, where textkv had 61.2 and
  58.8 and our copy 56.2 and 57.2; median KL 0.018 and 0.043 on LongBench. So most of the gain comes from the prediction. Our own coder adds less: lower KL on 75 and 76
  of 120 prompts, and no clear difference in score.
- **The median hides a tail.** On LongBench the 90th percentile of KL is 0.090 at 64x and 0.164 at 128x.
- The numbers of this section come from the research code. The package itself was run on 6 of the plain texts, all books from NarrativeQA (12 files, 11,700 to 31,200
  tokens, L4): its KL was 0.90 to 1.14 times that of the research code on the same text, 0.96 in the median, and every file was at least as small as asked.

By task, 50 prompts each, so single tasks are still noisy:

| LongBench score | uncompressed | textkv 64x | textkv 128x | our copy 64x | our copy 128x |
|---|---|---|---|---|---|
| Qasper | 42.5 | 42.8 | 39.1 | 37.3 | 37.2 |
| HotpotQA | 55.0 | 51.5 | 48.4 | 45.2 | 48.2 |
| 2WikiMQA | 52.0 | 50.8 | 46.0 | 47.4 | 38.4 |
| MultiFieldQA-en | 50.1 | 50.8 | 54.4 | 51.5 | 48.1 |
| GovReport | 33.7 | 34.4 | 33.7 | 32.3 | 31.4 |
| TriviaQA | 85.7 | 87.7 | 84.2 | 87.3 | 81.9 |
| PassageRetrieval-en | 100.0 | 100.0 | 96.0 | 98.0 | 98.0 |
| LCC (code) | 64.4 | 64.0 | 68.1 | 61.9 | 64.3 |

## Quality, Qwen2.5-0.5B-Instruct (2026-12-22)

16 question prompts and 16 plain texts of about 1,000 tokens: lower KL than our copy on all 32, at 64x and at 128x. On plain text the copy
needs 2.6 to 3.3 times more bytes for the same KL (interpolated).

## Loading time

**Qwen2.5-7B on an L4 (2026-12-24), 12 files:** 7.3 to 9.1 times faster than reading the text again.

| Tokens | texts | reading | loading, 64x | loading, 128x |
|---|---|---|---|---|
| 11,703 | 1 | 3.95 s | 0.54 s | 0.49 s |
| 18,781 | 1 | 6.77 s | 0.82 s | 0.84 s |
| 31,244 | 4 | 12.6 to 12.7 s | 1.50 to 1.59 s | 1.39 to 1.48 s |

Each loading time is the second of two loads in a row, so the first 4 tokens had been seen before, and the file was already in main memory. Saving a text, reading included, took 4.5 to 15.5 s.

**Profile in the same test:** made in 308 s from 285,000 tokens, 0.96 GB. It kept up to 12,288 directions and measured the weights on 4 texts; the defaults are 8,192 and 8.
The files used 2,338 to 4,719 directions.

**Memory in the same test:** the process was limited to 22 GiB and had 19.6 GiB allocated at the peak, the model included. Before 2026-12-24 the texts of 31,244 tokens ran out of memory
there: the model's own MLPs needed three blocks of 1.1 GiB at once. While textkv runs the model, the MLPs now work on 4,096 tokens at a time.

**An older version of the code**, 14 files of 3,400 to 25,300 tokens on an L4: 3.2 to 4.7 times faster than reading.

**RTX 4050 laptop GPU, before the change to the MLPs.** A stand-in with the layer shapes of a 7B, because a 7B does not fit on this card: random weights, 3 different layers used in turn for all 28,
a vocabulary of 8,000. This measures speed only.

| 4,000 tokens, runs in turn | seconds |
|---|---|
| older version | 0.556, 0.575, 0.573 |
| newer code | 0.425, 0.479, 0.425 |
| newer code, first 4 tokens seen before | 0.390, 0.342 |

| 8,000 tokens; reading takes 5.2 s | `m` = 2 | 1.5 | 1 | 0.5 | 0 |
|---|---|---|---|---|---|
| predictor rank 4096 | 0.71 s | 0.55 s | 0.53 s | 0.37 s | 0.35 s |
| predictor rank 1024 | 0.62 s | 0.48 s | 0.45 s | 0.29 s | 0.27 s |

One process per cell; each number is a middle value of several loads. First 4 tokens seen before. The rank is chosen by `calibrate`; the package has no terminal option for it. We expected the rewrite to be
twice as fast as the older version; it is about 1.3 times faster.

EmbedKV reports decoding about 30 times faster than reading (0.03 s against 0.96 s, transfer not included, 31,500 tokens, one B200). The cards differ, so the factors
cannot be compared directly, but it is clearly faster at loading.

## Fewer first layers, Qwen2.5-0.5B-Instruct

24 texts of 3,000 tokens. Median over the texts of KL divided by the KL of `m` = 2, with 95 % intervals.

| `m` | chat 64x | code 64x | chat 128x | code 128x |
|---|---|---|---|---|
| 1.5 | 1.03 (0.95-1.11) | 1.07 (1.00-1.16) | 1.08 (0.95-1.17) | 1.08 (0.99-1.22) |
| 1 | 1.05 (0.90-1.24) | 1.11 (1.05-1.19) | 1.06 (0.93-1.16) | 1.03 (0.96-1.14) |
| 0.5 | 1.03 (0.96-1.24) | 1.07 (0.97-1.21) | 1.12 (1.09-1.22) | 1.17 (1.04-1.27) |
| 0 | 1.08 (1.05-1.24) | 1.16 (0.99-1.20) | 1.18 (1.02-1.35) | 1.10 (1.00-1.36) |

## Not measured yet

- A second model family at full size. Llama, Qwen3 and Mistral pass the package tests with tiny random models only.
- `m` below 2 on a full-size model.
- LongBench scores with the package itself; the scores above come from the research code.
- A profile made with exactly the default settings on a full-size model.
- Texts above 31,244 tokens, and loading times below 11,000 tokens with the current code on a full-size model.
- Models above 7B, several GPUs, serving engines such as vLLM or SGLang.
