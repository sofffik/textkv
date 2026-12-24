# Contributing

## Report a bug

Open [an issue](https://github.com/sofffik/textkv/issues) with the versions of textkv, PyTorch and `transformers`, the model, the smallest
example that shows the problem and the whole error message. For bad answers add the output of `textkv check`.

## Change the code

Talk about larger changes in an issue first. Contributions can only be accepted from people who agree in writing that the author may
distribute them under this licence and under commercial licences, see [LICENSE.md](LICENSE.md) and [COMMERCIAL.md](COMMERCIAL.md).

```bash
python -m pip install numpy torch transformers
python -m pip install ziglang           # only on Windows, or without clang and gcc
python build_lib.py                     # again after every change in src_c
python tests/test_rans.py               # and the other files tests/test_*.py, one by one
```

The tests run on the CPU with tiny random models and download nothing. After a change in `src_c` also run the two programs named at the
top of `tests/fuzz_tkrans.c` and `tests/fuzz_file.py`.

A change is ready when:

1. All tests pass.
2. Old files still open: `tests/test_same_bytes.py` holds a recorded checksum. A change of the format needs a new version number.
3. A new number in the documents has its raw rows in `benchmarks/`.

[How it works](docs/how-it-works.md) explains the method, the file format and where the code is.
