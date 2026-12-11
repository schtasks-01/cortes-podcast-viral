"""uso: python make.py <pasta_sel>   (lê segs.py da pasta: CUTSEG em tempo do EPISÓDIO; words_al.json em tempo do episódio)"""
import json, os, sys, wave
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
EP = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(EP, sys.argv[1]); LAG = 0.0
MAP = json.load(open(os.path.join(B, "map.json")))
def tosel(t):
    for a, b, o in MAP:
        if a - 0.01 <= t - LAG <= b + 0.01: return round(t - LAG - a + o, 3)
    return None
W = []
for w in json.load(open(os.path.join(EP, "words_fix.json"), encoding="utf-8")):
    s, e = tosel(w["s"]), tosel(w["e"])
    if s is None: continue
    W.append({"w": w["w"], "s": s, "e": e if e is not None and e >= s else s + 0.15})
W.sort(key=lambda w: w["s"])
W0 = [dict(w) for w in W]
w_ = wave.open(os.path.join(B, "sel16.wav")); A = np.frombuffer(w_.readframes(w_.getnframes()), np.int16).astype(np.float32)
HOP = 320
DB = 20 * np.log10(np.sqrt((A[:len(A) // HOP * HOP].reshape(-1, HOP) ** 2).mean(1)) / 32768 + 1e-9)
CUTS = [float(x) for x in open(os.path.join(B, "cuts.txt"))]
for w in W: w["e"] = max(w["e"], w["s"] + 0.12)
FOC, FORCE, REACT, EXTRA, MIN_SIL = {}, {}, {}, {}, 0.55   # REACT: {"66": [[ini, fim, x]]} em tempo do sel (candidatos: react.py)
exec(open(os.path.join(B, "segs.py"), encoding="utf-8").read())

def snap(a, b):
    ws = [w for w in W0 if w["e"] > a - 0.3 and w["s"] < b + 0.3]
    s = min(ws, key=lambda w: abs(w["s"] - a)); e = min(ws, key=lambda w: abs(w["e"] - b))
    prev = max([w["e"] for w in W0 if w["e"] <= s["s"] + 0.01 and w is not s] or [0]); nxt = min([w["s"] for w in W0 if w["s"] >= e["e"] - 0.01 and w is not e] or [1e9])
    return s["s"] - min(0.08, max(0.0, (s["s"] - prev) / 2)), e["e"] + min(0.16, max(0.0, (nxt - e["e"]) / 2))

def desilence(a, b):
    i0, i1 = int(a / 0.02), int(b / 0.02); out = []; st = a; k = i0
    while k < i1:
        if DB[k] < -42:
            j = k
            while j < i1 and DB[j] < -42: j += 1
            if (j - k) * 0.02 >= MIN_SIL and k > i0 + 10 and j < i1 - 10:
                out.append([st, k * 0.02 + 0.12]); st = j * 0.02 - 0.1
            k = j
        else: k += 1
    out.append([st, b]); return out

OUT = os.environ.get("CORTES_DIR", os.path.join(EP, "..", "..", "CORTES")).replace("\\", "/").rstrip("/") + "/"
JOIN = [o for _, _, o in MAP]
ONLY = os.environ.get("ONLY")
for k, segs in CUTSEG.items():
    if ONLY and k[:2] not in ONLY.split(","): continue
    S = []
    for a, b in segs: S += desilence(*snap(tosel(a), tosel(b)))
    M = []
    for s in S:
        if M and 0 <= s[0] - M[-1][1] < 0.6 and any(0 < c - s[0] < 0.3 for c in CUTS): M[-1][1] = s[1]
        else: M.append(s)
    S = M
    for s in S:
        for c in CUTS:
            if 0.01 < c - s[0] < 0.13: s[0] = c + 0.01
            if 0.0 < s[1] - c < 0.16: s[1] = c - 0.02
    S = [[round(a, 3), round(b, 3)] for a, b in S if b - a > 0.3]
    warn = [(round(a, 2), round(c, 2)) for a, b in S for c in CUTS if 0.13 <= c - a < 0.3] + [(round(b, 2), round(c, 2)) for a, b in S for c in CUTS if 0.13 <= b - c < 0.3]
    d = os.path.join(B, k[:2]); os.makedirs(d, exist_ok=True)
    Wk = []
    for w in W:
        w = dict(w)
        for (a0, b0), (a1, b1) in zip(S, S[1:]):
            if b0 - 0.25 <= w["s"] < a1 and 0 < a1 - b0 < 2.5 and w["e"] > a1 - 0.3: w["s"] = round(a1 + 0.01, 3); w["e"] = round(max(w["e"], w["s"] + 0.2), 3)
        Wk.append(w)
    for w in Wk:
        m = (w["s"] + w["e"]) / 2
        if any(a <= m <= b for a, b in S): continue
        o, a, b = max((min(b, w["e"]) - max(a, w["s"]), a, b) for a, b in S)
        if o > 0.08: w["s"], w["e"] = round(max(a, w["s"]), 3), round(min(b, w["e"]), 3)
    Wk.sort(key=lambda w: w["s"])
    json.dump(Wk, open(os.path.join(d, "words.json"), "w", encoding="utf-8"), ensure_ascii=False)
    cfg = {"src": os.path.join(B, "sel1080.mov"), "src_hi": os.path.join(B, "sel1440.mp4"), "hi_size": [3840, 2160], "hi_offset": 0, "sr": False,
           "words": os.path.join(d, "words.json"), "preset": "estilo_poddelas", "cap_smart": True, "cap_words": 7, "tp": True, "check": True, "exact_cuts": CUTS, "cap_strong": True, "cap_fs": 58, "out_h": 1920, "cap_y": 1330, "center_face": True, "react": REACT.get(k[:2], []),
           "focus": FOC.get(k[:2], []), "force": FORCE.get(k[:2], []),
           "out": OUT + k + ".mp4", "work": os.path.join(d, "work"), "segments": S}
    cfg.update(EXTRA)
    json.dump(cfg, open(os.path.join(d, "cfg.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(k, len(S), round(sum(b - a for a, b in S), 1), "AVISO", warn)
    for a, b in S:
        ws = [w for w in W0 if a <= (w["s"] + w["e"]) / 2 <= b]
        print("   %.2f-%.2f  %s ... %s" % (a, b, " ".join(w["w"] for w in ws[:4]), " ".join(w["w"] for w in ws[-4:])))
