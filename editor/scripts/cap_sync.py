"""Mede o atraso da LEGENDA em relação à fala: realinha o texto da legenda ao áudio e compara os tempos.
uso: python cap_sync.py <cfg.json>     -> erro por palavra (positivo = legenda ATRASADA)"""
import os, sys, glob, site, json, subprocess, re, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, "_stablets"))
for sp in site.getsitepackages():
    for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")): os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
import stable_whisper
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
m = stable_whisper.load_faster_whisper("large-v3", device="cuda", compute_type="float16")
for c in sys.argv[1:]:
    cfg = json.load(open(c, encoding="utf-8")); W = json.load(open(cfg["words"], encoding="utf-8")); err = []; pior = []
    for a, b in cfg["segments"]:
        ws = [w for w in W if a <= (w["s"] + w["e"]) / 2 <= b]
        if len(ws) < 3: continue
        au = np.frombuffer(subprocess.run([FF, "-v", "error", "-ss", f"{max(0, a - .1):.3f}", "-t", f"{b - a + .2:.3f}", "-i", cfg["src"], "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout, np.int16).astype(np.float32) / 32768
        toks = [re.sub(r"\*", "o", w["w"]) for w in ws]
        r = m.align(au, " ".join(toks), language="pt", verbose=None)
        al = [x for s in (r.segments if r else []) for x in s.words]
        if len(al) != len(" ".join(toks).split()) or len(al) != len(ws): continue
        for w, x in zip(ws, al):
            e = w["s"] - (x.start + max(0, a - .1)); err.append(e); pior.append((e, w["s"], w["w"]))
    E = np.array(err) * 1000
    print("%s: %d palavras | mediana %+.0f ms | 10%%..90%% %+.0f..%+.0f | fora de 250 ms: %.0f%%" % (os.path.basename(cfg["out"]), len(E), np.median(E), np.percentile(E, 10), np.percentile(E, 90), (np.abs(E) > 250).mean() * 100), flush=True)
    for e, s, w in sorted(pior, key=lambda q: -abs(q[0]))[:5]: print("      %+.2f s em %.1f (%s)" % (e, s, w))
