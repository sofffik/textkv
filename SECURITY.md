# Security

## Supported versions

Fixes go into the latest version.

## Report a problem

Please do not describe a vulnerability in public. Open [an issue](https://github.com/sofffik/textkv/issues) that only says that you found a
security problem and in which part. You will get a private way to send the details.

## What a file contains

- A `.tkv` file contains the **whole text, unencrypted**. Protect it like the text itself.
- A profile contains statistics of the model's internal values on your calibration texts, not the texts.
- The CRC-32 finds damage. It does **not** find forgery: whoever changes a file can also write a fitting checksum. If files travel through
  other hands, sign them or keep hashes yourself.

## Files from strangers

- **Loading a `.tkv` file runs no code from it.** The header is JSON, the rest are packed numbers.
- **A forged file can give a wrong cache**, and so wrong answers, without an error. It can also ask for a lot of memory: neither the token
  count in the header nor the unpacked size of the token list has an upper limit.
- **Profiles** are loaded with `torch.load(..., weights_only=True)`, and `torch` 2.6 or newer is required, because older versions could run code
  from a crafted file in spite of that setting (CVE-2025-32434). Open profiles only from people you trust all the same.

## What was tested

On 2026-12-24, with random changes only:

- The C decoder with 6 million inputs (`tests/fuzz_tkrans.c`, Linux, built with the address and undefined-behaviour sanitizers of gcc): intact,
  damaged, cut off, random, or with the wrong probability model. No access outside its buffers.
- Whole files, 10,000 changed ones with a fitting checksum (`tests/fuzz_file.py`, Windows, tiny model, CPU): 9,560 were refused with a clear message
  and 440 gave a cache; we did not check how far those are from the original. No crash. A run on Linux, before a small fix to the header check,
  gave 707 caches and no crash either.

Not tested: crafted profiles, 32-bit systems, and searches guided by code coverage. Nobody outside the project has reviewed the code.
