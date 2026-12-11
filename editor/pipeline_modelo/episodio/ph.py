# uso: ph(t, "frase inicio", "frase fim") -> [s,e] exatos das palavras (busca a partir de t-15)
import json, re, unicodedata
W = json.load(open(__file__.replace("ph.py", "words_fix.json"), encoding="utf-8"))
def nz(x): return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFD", x.lower()).encode("ascii", "ignore").decode())
T = [nz(w["w"]) for w in W]
def find(t, ph, after=None):
    p = [nz(x) for x in ph.split() if nz(x)]
    for i, w in enumerate(W):
        if w["s"] < (after if after is not None else t - 15): continue
        if w["s"] > t + 260: break
        if T[i:i + len(p)] == p: return i, i + len(p) - 1
    raise SystemExit(f"NAO ACHEI @{t}: {ph}")
def ph(t, a, b):
    i, _ = find(t, a); _, j = find(t, b, W[i]["s"])
    return [round(W[i]["s"], 2), round(W[j]["e"], 2)]
