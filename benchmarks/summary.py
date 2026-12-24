"""Recompute the quality tables of docs/benchmarks.md from the raw rows next to this file: python benchmarks/summary.py

Needs only numpy. Scores are LongBench scores x 100. Intervals: 95 %, bootstrap over the prompts within each task, 10,000 draws, seed 0."""
import csv, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def read(name):
    with open(os.path.join(H, name), encoding="utf-8", newline="") as f: return list(csv.DictReader(f))
rows = read("quality_7b.csv"); lb = [r for r in rows if r["set"] == "longbench"]; txt = [r for r in rows if r["set"] == "text"]
ALL = lb; first = [r for r in lb if int(r["index"]) < 15]; new = [r for r in lb if int(r["index"]) >= 15]      # two runs: the first 120 prompts, then 280 more
tasks = list(dict.fromkeys(r["task"] for r in lb)); NAMES = {"textkv": "textkv", "copy": "our copy of EmbedKV", "copy_pred": "its coder + our prediction"}
col = lambda rs, c: np.array([float(r[c]) for r in rs])
score = lambda rs, c: 100 * np.mean([col([r for r in rs if r["task"] == t], c).mean() for t in tasks])
def interval(rs, a, b, only=tasks):
    rng = np.random.default_rng(0); draws, mean = [], []
    for t in only: q = [r for r in rs if r["task"] == t]; d = col(q, a) - col(q, b); mean.append(d.mean()); draws.append(d[rng.integers(0, len(d), (10000, len(d)))].mean(1))
    lo, hi = np.percentile(100 * np.mean(draws, 0), [2.5, 97.5]); return f"{100 * np.mean(mean):+.1f} ({lo:+.1f} to {hi:+.1f})"
print(f"{len(ALL)} LongBench prompts, {len(txt)} plain texts, {min(col(rows, 'tokens')):.0f} to {max(col(rows, 'tokens')):.0f} tokens")
for name, rs in (("all prompts", ALL), ("only the 280 of the second run", new), ("only the 120 of the first run", first)):
    print(f"\n{name}: {len(rs)}\nuncompressed: score {score(rs, 'exact_score'):.1f}"); arms = [a for a in NAMES if all(r[a + "_64_kl"] for r in rs)]      # copy_pred: first run only
    for a in arms:
        for r in (64, 128): k = f"{a}_{r}"; q = col(rs, k + "_kl"); print(f"{NAMES[a]:28s}{r:4d}x: score {score(rs, k + '_score'):.1f} | KL: median {np.median(q):.3f}, 90th percentile {np.percentile(q, 90):.3f}")
    for r in (64, 128):
        print(f"{r}x: textkv - uncompressed {interval(rs, f'textkv_{r}_score', 'exact_score')}; " + "; ".join([f"{NAMES['copy']} - uncompressed {interval(rs, f'copy_{r}_score', 'exact_score')}"] + [f"textkv - ({NAMES[a]}) {interval(rs, f'textkv_{r}_score', f'{a}_{r}_score')}" for a in arms[1:]]))
        two = ["hotpotqa", "2wikimqa"]; print(f"     textkv - uncompressed, HotpotQA and 2WikiMQA {interval(rs, f'textkv_{r}_score', 'exact_score', two)}; the other six {interval(rs, f'textkv_{r}_score', 'exact_score', [t for t in tasks if t not in two])}")
        for b in arms[1:]: print(f"     textkv has the lower KL than {NAMES[b]}: {int((col(rs, f'textkv_{r}_kl') < col(rs, f'{b}_{r}_kl')).sum())} of {len(rs)}")
print("\nplain texts, KL only")
for r in (64, 128): print(f"{r}x: median " + ", ".join(f"{NAMES[a]} {np.median(col(txt, f'{a}_{r}_kl')):.3f}" for a in NAMES) + "; textkv has the lower KL than " + ", ".join(f"{NAMES[b]} on {int((col(txt, f'textkv_{r}_kl') < col(txt, f'{b}_{r}_kl')).sum())}" for b in ("copy", "copy_pred")) + f" of {len(txt)}")
print("\nscore by task: uncompressed, textkv 64x, textkv 128x, our copy 64x, our copy 128x")
for t in tasks: rs = [r for r in lb if r["task"] == t]; print(f"  {t:22s}{len(rs):3d}  " + "  ".join(f"{100 * col(rs, c).mean():5.1f}" for c in ("exact_score", "textkv_64_score", "textkv_128_score", "copy_64_score", "copy_128_score")))
for v in ("current", "older"):
    P = [r for r in read("package_7b.csv") if r["version"] == v]; q = np.array([float(r["kl"]) / float(r["research_kl"]) for r in P]); s = col(P, "read_s") / col(P, "load_s")
    print(f"\npackage ({v} version), {len(P)} files: KL / KL of the research code: median {np.median(q):.2f}, {q.min():.2f} to {q.max():.2f}; loading {s.min():.1f} to {s.max():.1f} times faster than reading")
