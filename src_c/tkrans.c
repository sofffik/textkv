/* textkv entropy coder: static rANS, one probability table per coordinate.
 *
 * Input: ncol columns of n quantised coefficients (int32). Every column has a 16-bit model code
 *     bit 15      family: 0 Gaussian, 1 Laplace
 *     bits 8..14  spread: sd = 2^((v - 17) / 4)
 *     bits 0..7   mean:   (v - 127) / 8 * sd
 * Encoder and decoder build the same 14-bit frequency table from that code. The tables use only + - * / on doubles in a
 * fixed order, own exp and normal-cdf code and no fused multiply-add (-ffp-contract=off), so every machine builds the
 * same table. Wide columns (sd >= 16) send their low bits raw. Values outside a table are escaped as 32 raw bits.
 * Four interleaved 32-bit states, 16-bit words. Copyright (c) 2026 Sofia Budman.
 * PolyForm Noncommercial License 1.0.0, see LICENSE.md. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define TB 14
#define T (1u << TB)
#define LOW (1u << 16)
#define MAXS 600
#define ESC_RAW 32

static const double P2Q[4] = {1.0, 1.189207115002721, 1.4142135623730951, 1.681792830507429};     /* 2^(i/4) */
static double pow2i(int e) { double r = 1.0; while (e > 0) { r *= 2.0; e--; } while (e < 0) { r *= 0.5; e++; } return r; }
static double dexp(double x)                                         /* x <= 0 */
{
    if (x < -700.0) return 0.0;
    int k = (int)(x / 0.6931471805599453 - 0.5); double r = x - (double)k * 0.6931471805599453, t = 1.0, s = 1.0;
    for (int i = 1; i < 18; i++) { t = t * r / (double)i; s = s + t; }
    return s * pow2i(k);
}
static double ncdf(double z)                                         /* normal cdf, absolute accuracy about 1e-15 */
{
    if (z < -8.0) return 0.0;
    if (z > 8.0) return 1.0;
    double a = z < 0 ? -z : z, t = a, s = a, r;
    for (int i = 1; i < 200; i++) { t = t * a * a / (double)(2 * i + 1); s = s + t; if (t < 1e-18) break; }
    r = 0.3989422804014327 * dexp(-0.5 * a * a) * s;
    return z < 0 ? 0.5 - r : 0.5 + r;
}
static double lcdf(double z)                                         /* Laplace cdf, unit variance */
{
    return z < 0 ? 0.5 * dexp(z * 1.4142135623730951) : 1.0 - 0.5 * dexp(-z * 1.4142135623730951);
}
typedef struct { int32_t first; int ns, low; uint16_t f[MAXS + 1], c[MAXS + 2]; } Tab;         /* symbol ns = escape */
static void tab_make(uint16_t code, Tab *t)
{
    int v = (code >> 8) & 127, e = v - 17, lap = code >> 15; int q4 = ((e % 4) + 4) % 4, fl = (e - q4) / 4;
    double sd = P2Q[q4] * pow2i(fl), m = (double)((int)(code & 255) - 127) * 0.125 * sd; t->low = fl > 3 ? fl - 3 : 0;
    double w = pow2i(t->low), s2 = sd / w, mc = m / w; int W = (int)((lap ? 7.5 : 5.0) * s2) + 1; if (W > (MAXS - 1) / 2) W = (MAXS - 1) / 2;
    int64_t mid = (int64_t)(mc < 0 ? mc - 0.5 : mc + 0.5); t->first = (int32_t)(mid - W); t->ns = 2 * W + 1;
    double prev = 0.0; uint32_t sum = 0, best = 0; int bi = 0;
    for (int i = 0; i <= t->ns; i++) {                               /* cell of symbol h: [h*w - 0.5, (h+1)*w - 0.5) */
        double z = (((double)(t->first + i)) * w - 0.5 - m) / sd, c = lap ? lcdf(z) : ncdf(z);
        if (i) { double p = c - prev; uint32_t f = p > 0 ? (uint32_t)(p * (double)(T - (uint32_t)t->ns - 1)) : 0; f += 1; t->f[i - 1] = (uint16_t)f; sum += f; if (f > best) { best = f; bi = i - 1; } }
        prev = c;
    }
    t->f[t->ns] = 1; sum += 1; t->f[bi] = (uint16_t)(t->f[bi] + (T - sum));                    /* the rest goes to the likeliest symbol */
    uint32_t c = 0; for (int i = 0; i <= t->ns; i++) { t->c[i] = (uint16_t)c; c += t->f[i]; } t->c[t->ns + 1] = (uint16_t)c;
}
typedef struct { uint8_t *p; size_t cap, len; uint64_t acc; int nb; } BW;
static int bw(BW *b, uint32_t v, int n) { b->acc |= (uint64_t)v << b->nb; b->nb += n; while (b->nb >= 8) { if (b->len >= b->cap) return 0; b->p[b->len++] = (uint8_t)b->acc; b->acc >>= 8; b->nb -= 8; } return 1; }
typedef struct { const uint8_t *p; size_t len, pos; uint64_t acc; int nb; } BR;
static int br(BR *b, int n, uint32_t *v) { while (b->nb < n) { if (b->pos >= b->len) return 0; b->acc |= (uint64_t)b->p[b->pos++] << b->nb; b->nb += 8; } *v = (uint32_t)(b->acc & ((1ull << n) - 1)); b->acc >>= n; b->nb -= n; return 1; }
static void w32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static uint32_t r32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

API size_t tk_bound(size_t n, size_t ncol) { return 64 + n * ncol * 8; }
/* one segment: words u32 | raw bytes u32 | 4 states | words | raw bytes. Returns the size, 0 on error. */
API size_t tk_encode(const int32_t *q, size_t n, size_t ncol, const uint16_t *code, uint8_t *out, size_t cap)
{
    size_t N = n * ncol, wn = 0; if (cap < 64) return 0;
    uint16_t *w = (uint16_t *)malloc((N * 2 + 8) * 2); Tab *t = (Tab *)malloc(sizeof(Tab)); uint8_t *raw = (uint8_t *)malloc(N * 8 + 16); BW b = {raw, N * 8 + 16, 0, 0, 0};
    if (!w || !t || !raw) { free(w); free(t); free(raw); return 0; }
    uint32_t x[4] = {LOW, LOW, LOW, LOW}; size_t cur = (size_t)-1;
    for (size_t j = 0; j < ncol; j++) {                              /* raw bits forward */
        tab_make(code[j], t); const int32_t *s = q + j * n;
        for (size_t i = 0; i < n; i++) { int32_t h = s[i] >> t->low; int64_t k = (int64_t)h - t->first; if (k < 0 || k >= t->ns) bw(&b, (uint32_t)s[i], ESC_RAW); else if (t->low) bw(&b, (uint32_t)s[i] & ((1u << t->low) - 1), t->low); }
    }
    if (b.nb) bw(&b, 0, 8 - b.nb);
    for (size_t a = N; a-- > 0;) {                                   /* symbols backward */
        size_t j = a / n; if (j != cur) { tab_make(code[j], t); cur = j; }
        int64_t k = (int64_t)(q[a] >> t->low) - t->first; if (k < 0 || k >= t->ns) k = t->ns;
        uint32_t f = t->f[k], *s = &x[a & 3]; if ((uint64_t)*s >= ((uint64_t)f << (32 - TB))) { w[wn++] = (uint16_t)*s; *s >>= 16; }
        *s = ((*s / f) << TB) + (*s % f) + t->c[k];
    }
    size_t tot = 24 + wn * 2 + b.len; if (tot > cap) { free(w); free(t); free(raw); return 0; }
    w32(out, (uint32_t)wn); w32(out + 4, (uint32_t)b.len); for (int i = 0; i < 4; i++) w32(out + 8 + 4 * i, x[i]);
    for (size_t i = 0; i < wn; i++) { uint16_t v = w[wn - 1 - i]; out[24 + 2 * i] = (uint8_t)v; out[25 + 2 * i] = (uint8_t)(v >> 8); }
    memcpy(out + 24 + wn * 2, raw, b.len); free(w); free(t); free(raw); return tot;
}
/* width: bytes per output integer (1, 2 or 4). Returns 0 when the segment is intact (sizes and final states agree), -7 when a value
 * does not fit the width, another negative number when the segment is damaged. */
API int tk_decode(const uint8_t *in, size_t len, size_t n, size_t ncol, const uint16_t *code, void *out, int width)
{
    if (len < 24) return -1;
    size_t wn = r32(in), rn = r32(in + 4), wp = 0; if (24 + (uint64_t)wn * 2 + rn != len) return -2;
    uint32_t x[4]; for (int i = 0; i < 4; i++) x[i] = r32(in + 8 + 4 * i);
    const uint8_t *w = in + 24; BR b = {in + 24 + wn * 2, rn, 0, 0, 0}; Tab *t = (Tab *)malloc(sizeof(Tab)); uint16_t *lut = (uint16_t *)malloc(T * 2); int32_t *col = (int32_t *)malloc(n * 4 + 4); if (!t || !lut || !col) { free(t); free(lut); free(col); return -3; }
    int rc = 0, wide = 0; size_t a = 0;
    for (size_t j = 0; j < ncol && !rc; j++) {
        if (!j || code[j] != code[j - 1]) { tab_make(code[j], t); for (int k = 0; k <= t->ns; k++) for (uint32_t c = t->c[k], e = c + t->f[k]; c < e; c++) lut[c] = (uint16_t)k; }
        int32_t *d = width == 4 ? (int32_t *)out + j * n : col;
        for (size_t i = 0; i < n; i++, a++) {
            uint32_t *s = &x[a & 3], v = *s & (T - 1), k = lut[v]; *s = t->f[k] * (*s >> TB) + v - t->c[k];
            if (*s < LOW) { if (wp >= wn) { rc = -4; break; } *s = (*s << 16) | (uint32_t)w[2 * wp] | (uint32_t)w[2 * wp + 1] << 8; wp++; }
            if (k == (uint32_t)t->ns) { uint32_t r; if (!br(&b, ESC_RAW, &r)) { rc = -5; break; } d[i] = (int32_t)r; }
            else { int32_t h = t->first + (int32_t)k; if (t->low) { uint32_t r; if (!br(&b, t->low, &r)) { rc = -5; break; } h = (int32_t)(((uint32_t)h << t->low) | r); } d[i] = h; }
        }
        if (width == 1) { int8_t *o = (int8_t *)out + j * n; int bad = 0; for (size_t i = 0; i < n; i++) { o[i] = (int8_t)d[i]; bad |= o[i] ^ d[i]; } wide |= bad; }
        if (width == 2) { int16_t *o = (int16_t *)out + j * n; int bad = 0; for (size_t i = 0; i < n; i++) { o[i] = (int16_t)d[i]; bad |= o[i] ^ d[i]; } wide |= bad; }
    }
    if (!rc && (wp != wn || b.pos != rn || x[0] != LOW || x[1] != LOW || x[2] != LOW || x[3] != LOW)) rc = -6;
    free(t); free(lut); free(col); return rc ? rc : wide ? -7 : 0;
}
