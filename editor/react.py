"""Acha reações de quem ESCUTA nos planos com 2+ rostos. uso: python react.py <cfg.json> [folha.jpg]
Imprime candidatos (tempo da fonte, lado, força): sorriso/riso (boca larga) ou movimento forte do rosto, medidos
contra o normal da própria pessoa no mesmo plano. Conferir a folha e pôr os bons em "react": [[ini, fim, x]] na cfg."""
import json, os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(sys.argv[1], encoding="utf-8")); A = json.load(open(os.path.join(cfg["work"], "asd.json"))); A = A if isinstance(A, list) else [A]
cap = cv2.VideoCapture(cfg["src"]); fps = cap.get(5)
det = cv2.FaceDetectorYN.create(os.path.join(HERE, "models", "yunet.onnx"), "", (320, 320), 0.6, 0.3, 5)
R, ev = {}, []
for a, b in cfg["segments"]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(a * fps)); n = round((b - a) * fps)
    for q in range(n):
        if not cap.grab(): break
        if q % 5: continue
        t = a + q / fps
        for ri, r in enumerate(A):
            k = round((t - r["t0"]) * 25)
            if 0 <= k < len(r["frames"]): break
        else: continue
        fs = r["frames"][k]
        if len(fs) < 2: continue
        sp = max(fs, key=lambda f: f["score"])
        _, im = cap.retrieve()
        for f in fs:
            if f is sp or f["score"] > -0.3: continue          # só quem NÃO está falando
            s = f["s"] * 2; x0, y0 = int(f["x"] - s), int(f["y"] - s)
            c = im[max(y0, 0):int(f["y"] + s), max(x0, 0):int(f["x"] + s)]
            if c.size == 0: continue
            c = cv2.resize(c, (320, 320)); _, d = det.detect(c)
            if d is None: continue
            d = max(d, key=lambda z: z[2] * z[3]); L = d[4:14].reshape(5, 2)
            eye = np.linalg.norm(L[0] - L[1]); sm = np.linalg.norm(L[3] - L[4]) / max(eye, 1)
            if eye < 25: continue                                # de perfil
            R.setdefault((ri, f["id"]), []).append((t, f["x"], f["y"], sm, L[2][1] / eye, c, sp["x"]))
for key, L in R.items():
    if len(L) < 6: continue
    sm = np.array([l[3] for l in L]); mv = np.abs(np.gradient(np.array([l[4] for l in L])))
    z = (sm - np.median(sm)) / 0.06 + mv / (np.median(mv) + 0.02) * 0.3
    for l, v in zip(L, z): ev.append((float(v), *l))
ev.sort(key=lambda e: -e[0]); out = []
for e in ev:
    if all(abs(e[1] - o[1]) > 2.0 for o in out): out.append(e)
    if len(out) == 12: break
out.sort(key=lambda e: e[1])
for e in out: print("%.2f s  x=%d (fala em x=%d)  força %.1f" % (e[1], e[2], e[7], e[0]))
if len(sys.argv) > 2 and out:
    T = []
    for e in out:
        c = e[6].copy(); cv2.putText(c, "%.1f  %.1f" % (e[1], e[0]), (8, 30), 0, 0.9, (0, 255, 255), 2); T.append(c)
    while len(T) % 6: T.append(np.zeros_like(T[0]))
    cv2.imwrite(sys.argv[2], cv2.vconcat([cv2.hconcat(T[i:i + 6]) for i in range(0, len(T), 6)]))
