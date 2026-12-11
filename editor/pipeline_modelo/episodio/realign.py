"""Realinha (stable-ts) o texto corrigido de cada segmento ao áudio e reescreve words.json do corte."""
import os, sys, glob, site, json, subprocess, re, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ET = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, os.path.join(ET, "_stablets"))
for sp in site.getsitepackages():
    for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")): os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
import stable_whisper
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
m = stable_whisper.load_faster_whisper("large-v3", device="cuda", compute_type="float16")
for c in sys.argv[1:]:
    cfg = json.load(open(c, encoding="utf-8")); W = json.load(open(cfg["words"], encoding="utf-8")); ok = bad = 0
    for a, b in cfg["segments"]:
        ws = [w for w in W if a <= (w["s"] + w["e"]) / 2 <= b]
        if not ws: continue
        a0 = max(0, a - .1)
        au = np.frombuffer(subprocess.run([FF, "-v", "error", "-ss", f"{a0:.3f}", "-t", f"{b - a + .2:.3f}", "-i", cfg["src"], "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout, np.int16).astype(np.float32) / 32768
        toks = [re.sub(r"\*", "o", w["w"]) for w in ws]
        r = m.align(au, " ".join(toks), language="pt", verbose=None, fast_mode=False)
        al = [x for s in (r.segments if r else []) for x in s.words]
        if len(al) != len(ws): bad += 1; print("  pulou seg", a, len(al), len(ws)); continue
        for w, x in zip(ws, al):
            s, e = round(x.start + a0, 3), round(x.end + a0, 3)
            if e - s < 0.02: continue
            w["s"], w["e"] = max(a, s), min(b, max(e, s + 0.08))
        ok += 1
    W.sort(key=lambda w: w["s"]); json.dump(W, open(cfg["words"], "w", encoding="utf-8"), ensure_ascii=False)
    print(os.path.basename(c), "ok", ok, "pulados", bad)
