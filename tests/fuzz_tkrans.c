/* Damaged and random input for the C decoder, with buffers of exactly the right size, so that the sanitizers see any step outside them:
 *   gcc -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off tests/fuzz_tkrans.c -o fuzz && ./fuzz 3000000 1
 * clang works the same way. Arguments: number of inputs, seed. Not part of the normal tests. */
#include <stdio.h>
#include "../src_c/tkrans.c"
static uint64_t S;
static uint32_t rnd(uint32_t n) { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return (uint32_t)((S >> 20) % n); }
int main(int argc, char **argv)
{
    long N = argc > 1 ? atol(argv[1]) : 100000, ok = 0, same = 0, bad = 0; S = 0x9E3779B97F4A7C15ull ^ (argc > 2 ? strtoull(argv[2], 0, 10) * 1000003ull : 1);
    for (long it = 0; it < N; it++) {
        size_t n = 1 + rnd(60), c = 1 + rnd(6), M = n * c; int width = 1 << rnd(3), kind = (int)rnd(5);
        int32_t *q = (int32_t *)malloc(M * 4); uint16_t *code = (uint16_t *)malloc(c * 2);
        for (size_t j = 0; j < c; j++) code[j] = (uint16_t)rnd(65536);
        for (size_t i = 0; i < M; i++) q[i] = rnd(40) ? (int32_t)rnd(9) - 4 : (int32_t)(rnd(65536) << 16 | rnd(65536));
        size_t cap = tk_bound(n, c); uint8_t *e = (uint8_t *)malloc(cap); size_t len = tk_encode(q, n, c, code, e, cap); if (!len) { puts("encoder failed"); return 1; }
        if (kind == 1) for (int k = 1 + (int)rnd(8); k > 0; k--) e[rnd((uint32_t)len)] ^= (uint8_t)(1 + rnd(255));      /* damaged bytes */
        if (kind == 2) len = rnd((uint32_t)len + 1);                                                                      /* cut off */
        if (kind == 3) { len = rnd((uint32_t)(len > 400 ? 400 : len) + 1); for (size_t i = 0; i < len; i++) e[i] = (uint8_t)rnd(256); if (len >= 24) { uint32_t w = rnd((uint32_t)(len - 24) / 2 + 1); w32(e, w); w32(e + 4, (uint32_t)(len - 24 - 2 * w)); } }      /* random, sizes agree */
        if (kind == 4) code[rnd((uint32_t)c)] = (uint16_t)rnd(65536);                                                     /* wrong probability model */
        uint8_t *in = (uint8_t *)malloc(len ? len : 1); memcpy(in, e, len); void *out = malloc(M * (size_t)width);
        int r = tk_decode(in, len, n, c, code, out, width);
        if (kind == 0) { if (r && r != -7) { puts("intact segment refused"); return 1; } if (!r && width == 4) { if (memcmp(out, q, M * 4)) { puts("wrong values"); return 1; } same++; } }
        else if (r) bad++; else ok++;
        free(q); free(code); free(e); free(in); free(out);
    }
    printf("%ld inputs: no access outside the buffers; %ld intact ones checked, %ld changed ones refused, %ld decoded to some values\n", N, same, bad, ok); return 0;
}
