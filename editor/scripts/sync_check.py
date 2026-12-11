"""Mede o sincronismo fala/imagem do corte FINAL contra a fonte (quadro a quadro).
uso: python sync_check.py <cfg.json> <final.mp4> [n_pontos=24]
Para cada ponto: acha na fonte o quadro que está na tela (registro da imagem) e o instante do áudio que está tocando
(correlação cruzada). erro = áudio_fonte - vídeo_fonte, em ms. Positivo = a fala toca ADIANTADA; negativo = ATRASADA.
"""
import sys, json, subprocess, os
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
FP = (FF[:-10] + "ffprobe.exe" if FF.endswith("ffmpeg.exe") else "ffprobe")
cfg = json.load(open(sys.argv[1], encoding="utf-8")); fin = sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 24
src = cfg["src"]
SR = 16000

def fps_of(f):
    a, b = subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.strip().strip(",").split("/")[:2]
    return int(a) / int(b)

def aud(f, ss=None, t=None):
    c = [FF, "-v", "error"] + (["-ss", f"{ss:.4f}"] if ss is not None else []) + (["-t", f"{t:.4f}"] if t else []) + ["-i", f, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    return np.frombuffer(subprocess.run(c, capture_output=True).stdout, np.int16).astype(np.float32)

def frames(f, i0, n, fps, w, h):
    c = [FF, "-v", "error", "-ss", f"{max(0, (i0 - 0.25) / fps):.5f}", "-i", f, "-frames:v", str(n), "-fps_mode", "passthrough", "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    b = subprocess.run(c, capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, h, w)

FS, FF_ = fps_of(src), fps_of(fin)
A = aud(fin); B = aud(src)
OFPS = 30.0
segs = cfg["segments"]; acc = 0.0; pts = []
for a, b in segs:
    f0, f1 = round(a * OFPS), round(b * OFPS); L = (f1 - f0) / OFPS
    pts.append((acc, L, f0 / OFPS)); acc += L
tot = acc; res = []
W, H = 960, 540; FW, FH = 540, int(cfg.get("out_h", 1350)) // 2
sift = cv2.SIFT_create(1500); bf = cv2.BFMatcher()
for q in np.linspace(0.6, tot - 0.6, NP):
    o, L, s0 = [p for p in pts if p[0] <= q][-1]
    if q - o < 0.4 or o + L - q < 0.4: q = o + min(max(q - o, 0.4), max(0.4, L - 0.4))
    if L < 0.9: continue
    ts = s0 + q - o
    fi = int(round(q * FF_)); tv_fin = fi / FF_
    F = frames(fin, fi, 1, FF_, FW, FH)
    if not len(F): continue
    F = F[0]
    K = 9; i0 = int(round(ts * FS)) - K
    S = frames(src, i0, 2 * K + 1, FS, W, H)
    if len(S) < 2 * K + 1: continue
    mask = np.full_like(F, 255); mask[int(FH * .66):int(FH * .84)] = 0        # fora a legenda
    k1, d1 = sift.detectAndCompute(F, mask); best = None
    for j in (K, 2, 2 * K - 2):
        k2, d2 = sift.detectAndCompute(S[j], None)
        if d1 is None or d2 is None: continue
        m = [x for x, y in (p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
        if len(m) < 12: continue
        M, inl = cv2.estimateAffinePartial2D(np.float32([k2[x.trainIdx].pt for x in m]), np.float32([k1[x.queryIdx].pt for x in m]), ransacReprojThreshold=1.5)
        if M is not None and (best is None or inl.sum() > best[1]): best = (M, int(inl.sum()))
    if best is None or best[1] < 12: continue
    M = best[0]; R = []
    T = F.astype(np.float32); m0 = mask > 0; m0[:8] = m0[-8:] = False; m0[:, :8] = m0[:, -8:] = False
    for j in range(2 * K + 1):
        X = cv2.warpAffine(S[j], M, (FW, FH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        x, y = X[m0], T[m0]; p = np.polyfit(x[::7], y[::7], 1); R.append(np.abs(p[0] * x + p[1] - y).mean())
    R = np.array(R); j = int(R.argmin())
    if np.sort(R)[3] - R.min() < 0.05 or j in (0, 2 * K): continue               # imagem parada: não dá para distinguir
    d = 0.0
    den = R[j - 1] - 2 * R[j] + R[j + 1]
    if den > 0: d = 0.5 * (R[j - 1] - R[j + 1]) / den
    tv = (i0 + j) / FS                                                            # instante da fonte que está na tela
    w = A[int((tv_fin - 0.35) * SR):int((tv_fin + 0.35) * SR)]
    lo = max(0, int((ts - 1.2) * SR)); bb = B[lo:int((ts + 1.2) * SR)]
    if len(w) < 1000 or np.abs(w).mean() < 60: continue
    n = len(bb) + len(w); X = np.fft.irfft(np.fft.rfft(bb, n) * np.conj(np.fft.rfft(w, n)))[:len(bb) - len(w)]
    if not len(X): continue
    e = np.sqrt(np.maximum(np.convolve(bb ** 2, np.ones(len(w)), "valid")[:len(X)], 1) * (w ** 2).sum()); c = X / e
    k = int(c.argmax())
    if c[k] < 0.5: continue
    ta = (lo + k) / SR + 0.35                                                     # instante da fonte que está tocando em tv_fin
    res.append((q, (ta - tv) * 1000, c[k], d, (ta - (s0 + tv_fin - o)) * 1000, (tv - (s0 + tv_fin - o)) * 1000))
E = np.array([r[1] for r in res])
print(f"{os.path.basename(fin)}: {len(E)} pontos | erro médio {E.mean():+.0f} ms | mediana {np.median(E):+.0f} | min {E.min():+.0f} | max {E.max():+.0f}" if len(E) else "sem pontos")
if len(E): print("   audio vs esperado %+.0f ms | video vs esperado %+.0f ms (medianas)" % (np.median([r[4] for r in res]), np.median([r[5] for r in res])))
for r in res:
    if abs(r[1]) > 60: print("   %.1f s: %+.0f ms (corr %.2f)" % r[:3])
