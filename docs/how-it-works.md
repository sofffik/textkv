# How it works

The formulas behind every step are in [the mathematics](mathematics.md).

## The idea

The KV cache is a function of the text and the model, and whoever loads the cache has the model. So a file only needs the text and
whatever cannot be recomputed cheaply. textkv recomputes a small part (the first layers), predicts the rest from it, and stores the error
of that prediction.

## Writing

1. Run the model on the text. Take keys (with the rotary position removed) and values of all layers.
2. **Predict** the keys and values of the layers after the first ones with one fixed low-rank linear map. Its input is the hidden state at this token
   and at the previous token.
3. **Weight** the error: channels to which the answer is more sensitive count more. The weights are measured during calibration by adding
   noise to one layer at a time (idea and formula: EmbedKV).
4. **Transform** the weighted error with one orthonormal basis over all these layers, keys and values together, so that a few directions hold
   most of it.
5. **Quantise** with a single step. Directions whose spread is far below the step are dropped.
6. **Entropy-code** the integers with rANS, one probability model per direction.
7. Search for the smallest step whose file fits the size you asked for.

## Reading

1. Unpack the token ids.
2. Run the first part of the model on them. Its keys and values are exact. CPU threads decode the integers at the same time.
3. Prediction, mean and residual are rebuilt with one matrix product per 2,048 tokens.
4. Rotate the keys back to their positions. The first 4 tokens of all layers are recomputed exactly, because attention leans on them heavily.

## The profile

Made once per model by `calibrate`: `m`, mean, weights, basis, spreads, and the predictor. Its rank is the smallest of 64, 128, ... 4096
that leaves at most 1 % more error than the full predictor. A hash of the profile is written into every file.

## File format, version 1

| Part | Content |
|---|---|
| 8 bytes | `TEXTKV1\0` |
| 4 bytes | CRC-32 of everything after it |
| 4 bytes | length of the header |
| header | JSON: version, profile id, token count, step (hexadecimal float), number of directions, segment lengths |
| tokens | token ids, packed bits or LZMA, whichever is smaller |
| 2 bytes per direction | probability model |
| segments | rANS streams, decoded in parallel |

Integers are little-endian. The checksum finds damage, not tampering.

## Code

| File | Content |
|---|---|
| `textkv/codec.py` | file format, compress, decompress, profile |
| `textkv/calibrate.py` | making a profile |
| `textkv/model.py` | what is needed from a transformers model |
| `textkv/_rans.py`, `src_c/tkrans.c` | entropy coder |
| `textkv/cli.py` | terminal commands |
