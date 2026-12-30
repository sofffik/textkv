"""Compile src_c/tkrans.c into textkv/_lib. Compilers tried: clang, cc, gcc, then zig (pip install ziglang); on Windows only zig.
-ffp-contract=off and no fast-math: every machine must build the same probability tables."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); name = {"win32": "tkrans.dll", "darwin": "libtkrans.dylib"}.get(sys.platform, "libtkrans.so")
out = os.path.join(here, "textkv", "_lib", name); os.makedirs(os.path.dirname(out), exist_ok=True); zig = [sys.executable, "-m", "ziglang", "cc", "-mcpu=baseline"]
flags = ["-O3", "-std=c11", "-ffp-contract=off", "-shared", "-o", out, os.path.join(here, "src_c", "tkrans.c")]
if sys.platform != "win32": flags = ["-fPIC", "-fvisibility=hidden"] + flags
for cc in ([zig] if sys.platform == "win32" else [["clang"], ["cc"], ["gcc"], zig]):
    try: r = subprocess.run(cc + flags, capture_output=True, text=True)
    except OSError: continue
    if r.returncode == 0: print("built", out, "with", cc[-1]); break
    print(cc[-1], "failed:", r.stderr[-800:])
else: sys.exit("no working C compiler; pip install ziglang")
