"""Atraso lábios/fala com o SyncNet (github.com/joonson/syncnet_python, MIT; pesos oficiais da VGG/Oxford). Precisão de 10 ms.
uso: python lip_sync.py <video com audio> [ini:fim ...]     (sem trechos = vídeo todo, em tomadas com um rosto só)
Saída por tomada e geral: POSITIVO = fala ATRASADA em relação aos lábios; NEGATIVO = fala adiantada; conf = confiança (>3 boa).
Regra: |resultado| <= 40 ms está bom."""
import sys, os, subprocess
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "_syncnet"))
import torch, python_speech_features
from SyncNetModel import S
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
FP = (FF[:-10] + "ffprobe.exe" if FF.endswith("ffmpeg.exe") else "ffprobe")
src = os.path.abspath(sys.argv[1])
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = S(1024); sd = torch.load(os.path.join(HERE, "_syncnet", "syncnet_v2.model"), map_location="cpu", weights_only=True); net.load_state_dict(sd); net = net.to(dev).eval()
info = subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "default=nw=1:nk=1", src], capture_output=True, text=True).stdout.split()
W0, H0 = int(info[0]), int(info[1]); DUR = float(info[-1])
sc = min(1.0, 1280 / max(W0, H0)); W, H = int(W0 * sc) // 2 * 2, int(H0 * sc) // 2 * 2
det = cv2.FaceDetectorYN.create(os.path.join(HERE, "models", "yunet.onnx"), "", (W // 2, H // 2), 0.7, 0.3, 20)
V = 30                                   # janela +-300 ms em passos de 10 ms
rngs = [tuple(map(float, r.split(":"))) for r in sys.argv[2:]] or [(0.0, DUR)]
tracks = []
for a, b in rngs:
    p = subprocess.Popen([FF, "-v", "error", "-ss", f"{a:.4f}", "-t", f"{b - a:.4f}", "-i", src, "-vf", f"fps=25,scale={W}:{H}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    cur = []; i = 0; pb = None; pg = None
    while True:
        x = p.stdout.read(W * H * 3)
        if len(x) < W * H * 3: break
        im = np.frombuffer(x, np.uint8).reshape(H, W, 3); sm = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA); g = cv2.cvtColor(cv2.resize(sm, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        _, fs = det.detect(sm); fs = [f * 2 for f in (fs if fs is not None else []) if f[2] * 2 > 0.065 * max(W, H)]
        cut = pg is not None and np.abs(g - pg).mean() > 14
        ok = len(fs) == 1 and (pb is None or abs(fs[0][0] - pb[0]) < 0.35 * pb[2])
        if (cut or not ok) and cur:
            tracks.append(cur); cur = []
        pb = fs[0][:4] if len(fs) == 1 else None; pg = g
        if len(fs) == 1:
            x0, y0, w, h = fs[0][:4]; cur.append((a + i / 25, im, x0 + w / 2, y0 + h / 2, max(w, h) / 2))
        i += 1
    if cur: tracks.append(cur)
    p.stdout.close(); p.wait()
D = []; tot = 0
with torch.no_grad():
    for tr in tracks:
        if len(tr) < 30: continue
        n = len(tr); med = lambda v: np.array([np.median(v[max(0, k - 6):k + 7]) for k in range(n)])
        mx, my, bs = med([t[2] for t in tr]), med([t[3] for t in tr]), med([t[4] for t in tr])
        ims = []
        for k, t in enumerate(tr):
            s = bs[k]; cs = 0.4; bsi = int(s * (1 + 2 * cs)); fr = cv2.copyMakeBorder(t[1], bsi, bsi, bsi, bsi, cv2.BORDER_CONSTANT, value=(110, 110, 110)); X, Y = mx[k] + bsi, my[k] + bsi
            ims.append(cv2.resize(fr[int(Y - s):int(Y + s * (1 + 2 * cs)), int(X - s * (1 + cs)):int(X + s * (1 + cs))], (224, 224)))
        t0 = tr[0][0]; pad = 0.6; s0 = t0 - pad
        dur = n / 25 + 2 * pad
        lead = max(0.0, -s0)
        au = np.frombuffer(subprocess.run([FF, "-v", "error", "-ss", f"{max(0, s0):.4f}", "-t", f"{dur - lead:.4f}", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout, np.int16)
        au = np.concatenate([np.zeros(int(lead * 16000), np.int16), au]); au = np.pad(au, (0, max(0, int(dur * 16000) - len(au)) + 800))
        mf = python_speech_features.mfcc(au, 16000).T.astype(np.float32)           # 13 x T, 100 Hz
        base = int(round(pad * 100))
        iv = torch.from_numpy(np.stack(ims).astype(np.float32)).permute(3, 0, 1, 2)[None]     # 1 x 3 x n x 224 x 224
        fi, fa = [], []
        for k in range(0, n - 4, 12):
            fi.append(net.forward_lip(torch.cat([iv[:, :, q:q + 5] for q in range(k, min(n - 4, k + 12))]).to(dev)).cpu())
        fi = torch.cat(fi)
        starts = np.arange(base - V, base + (n - 4) * 4 + V)
        M = torch.from_numpy(np.stack([mf[:, q:q + 20] for q in starts]))[:, None]
        for k in range(0, len(M), 128): fa.append(net.forward_aud(M[k:k + 128].to(dev)).cpu())
        fa = torch.cat(fa)
        d = np.stack([torch.nn.functional.pairwise_distance(fi[k:k + 1].repeat(2 * V + 1, 1), fa[k * 4:k * 4 + 2 * V + 1]).numpy() for k in range(n - 4)])
        md = d.mean(0); j = int(md.argmin()); conf = float(np.median(md) - md.min())
        D.append((d, conf)); tot += len(d)
        print("  %.1f-%.1f s: %+d ms (conf %.1f)" % (t0, t0 + n / 25, (j - V) * 10, conf), flush=True)
if not D: raise SystemExit("sem tomadas com um rosto só")
A = np.concatenate([d for d, _ in D]); md = A.mean(0); j = int(md.argmin())
print("%s: GERAL %+d ms | conf %.2f | %d quadros" % (os.path.basename(src), (j - V) * 10, np.median(md) - md.min(), tot))
