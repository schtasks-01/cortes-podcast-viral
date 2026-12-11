"""Motor de detecção de quem está falando (Light-ASD + YuNet), para os cortes de podcast.
uso: python asd_engine.py <video> <inicio_s> <fim_s> <saida.json>
Saída: por quadro (25 fps) -> lista de rostos {id, x, y, s, score} em coordenadas do vídeo original,
       e lista de cortes de câmera. score > 0 = falando.
"""
import os, sys, json, math, subprocess, wave
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "lightasd_src", "Light-ASD-main")
sys.path.insert(0, REPO)
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
FFPROBE = (FF[:-10] + "ffprobe.exe" if FF.endswith("ffmpeg.exe") else "ffprobe")
YUNET = os.path.join(HERE, "models", "yunet.onnx")
FPS = 25
DW, DH = 960, 540            # resolução de detecção

def probe_size(src):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)

def frames(src, t0, dur, W, H):
    p = subprocess.Popen([FF, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", src, "-vf", f"fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    sz = W * H * 3
    while True:
        b = p.stdout.read(sz)
        if len(b) < sz: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()

def audio16k(src, t0, dur):
    tmp = os.path.join(HERE, "_asd_tmp.wav")
    subprocess.run([FF, "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", src, "-vn", "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", tmp], check=True)
    with wave.open(tmp) as wf:
        a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16)
    os.remove(tmp)
    return a

def scene_cuts(src, t0, dur, thr=0.25):
    """cortes de câmera via detector de cena do ffmpeg -> índices de quadro (25 fps)."""
    tmpdir = os.path.join(HERE, "_tmp"); os.makedirs(tmpdir, exist_ok=True)
    out = os.path.join(tmpdir, "scenes.txt")
    if os.path.exists(out): os.remove(out)
    subprocess.run([FF, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", src, "-an",
                    "-vf", f"fps={FPS},scale=480:-1,select='gt(scene,{thr})',metadata=print:file=scenes.txt",
                    "-f", "null", "-"], cwd=tmpdir, check=True)
    res = []
    for line in open(out, encoding="utf-8", errors="ignore"):
        if "pts_time:" in line:
            res.append(int(round(float(line.split("pts_time:")[1]) * FPS)))
    return res

def analyse(src, t0, t1, exclude=None):
    W, H = probe_size(src)
    sx = W / DW
    det = cv2.FaceDetectorYN.create(YUNET, "", (DW, DH), 0.6, 0.3, 50)
    dets, small_prev, cuts, grays = [], None, [0], []
    full = []                                   # guardamos quadros em escala de cinza reduzida p/ recorte do rosto
    for k, fr in enumerate(frames(src, t0, t1 - t0, W, H)):
        small = cv2.resize(fr, (DW, DH))
        _, f = det.detect(small)
        dd = []
        if f is not None:
            for r in f:
                x, y, w, h = r[:4]
                cx, cy = (x + w / 2) * sx, (y + h / 2) * sx
                if exclude and cx > exclude[0] and cy > exclude[1]:
                    continue          # ignora rosto na área excluída (intérprete de Libras)
                dd.append((cx, cy, max(w, h) * sx / 2))
        dets.append(dd)
        full.append(cv2.cvtColor(cv2.resize(fr, (W // 2, H // 2)), cv2.COLOR_BGR2GRAY))  # meia resolução p/ ASD
    n = len(dets)
    cuts = [0] + [c for c in scene_cuts(src, t0, t1 - t0) if 0 < c < n] + [n]
    # ---- rastreamento por plano ----
    tracks = []
    for ci in range(len(cuts) - 1):
        a, b = cuts[ci], cuts[ci + 1]
        live = []
        for k in range(a, b):
            used = set()
            for tr in live:
                if k - tr["f"][-1] > 10: continue
                lx, ly, ls = tr["b"][-1]
                best, bd = None, 0.6 * 2 * ls
                for j, (x, y, s) in enumerate(dets[k]):
                    if j in used: continue
                    d = math.hypot(x - lx, y - ly)
                    if d < bd: best, bd = j, d
                if best is not None:
                    used.add(best); tr["f"].append(k); tr["b"].append(dets[k][best])
            for j, d in enumerate(dets[k]):
                if j not in used: live.append({"f": [k], "b": [d], "shot": ci})
        for tr in live:
            if len(tr["f"]) >= 10:
                fi = np.arange(tr["f"][0], tr["f"][-1] + 1)
                bb = np.array(tr["b"])
                interp = np.stack([np.interp(fi, tr["f"], bb[:, j]) for j in range(3)], 1)
                # suavização (mediana + média)
                from scipy.signal import medfilt
                for j in range(3):
                    interp[:, j] = medfilt(interp[:, j], 13 if len(fi) >= 13 else (len(fi) // 2) * 2 + 1)
                tracks.append({"f": fi, "b": interp, "shot": ci})
    # ---- Light-ASD ----
    import torch, python_speech_features
    from ASD import ASD
    model = ASD(); model.loadParameters(os.path.join(REPO, "weight", "finetuning_TalkSet.model")); model.eval()
    audio = audio16k(src, t0, t1 - t0)
    cs = 0.40
    for tr in tracks:
        feats = []
        for k, (x, y, s) in zip(tr["f"], tr["b"]):
            img = full[k]; x, y, s = x / 2, y / 2, s / 2
            bsi = int(s * (1 + 2 * cs))
            pad = np.pad(img, ((bsi, bsi), (bsi, bsi)), "constant", constant_values=110)
            my, mx = y + bsi, x + bsi
            face = pad[int(my - s):int(my + s * (1 + 2 * cs)), int(mx - s * (1 + cs)):int(mx + s * (1 + cs))]
            face = cv2.resize(face, (224, 224))[56:168, 56:168]
            feats.append(face)
        v = np.array(feats)
        a0 = int(tr["f"][0] / FPS * 16000); a1 = int((tr["f"][-1] + 1) / FPS * 16000)
        mf = python_speech_features.mfcc(audio[a0:a1], 16000, numcep=13, winlen=0.025, winstep=0.010)
        length = min((mf.shape[0] - mf.shape[0] % 4) / 100, v.shape[0] / FPS)
        mf = mf[:int(round(length * 100))]; v = v[:int(round(length * FPS))]
        allsc = []
        for dur in (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6):
            sc = []
            with torch.no_grad():
                for i in range(int(math.ceil(length / dur))):
                    ia = torch.FloatTensor(mf[i * dur * 100:(i + 1) * dur * 100]).unsqueeze(0).cuda()
                    iv = torch.FloatTensor(v[i * dur * FPS:(i + 1) * dur * FPS]).unsqueeze(0).cuda()
                    if ia.shape[1] < 4 or iv.shape[1] < 1: continue
                    out = model.model.forward_audio_visual_backend(model.model.forward_audio_frontend(ia),
                                                                   model.model.forward_visual_frontend(iv))
                    sc.extend(model.lossAV.forward(out, labels=None))
            allsc.append(sc[:len(v)])
        L = min(len(s) for s in allsc)
        score = np.mean([s[:L] for s in allsc], 0) if L else np.zeros(0)
        sc_full = np.full(len(tr["f"]), -5.0); sc_full[:len(score)] = score
        # suaviza o score (janela ~0.4s)
        ker = np.ones(11) / 11
        tr["score"] = np.convolve(np.pad(sc_full, 5, mode="edge"), ker, mode="valid")
    # ---- saída por quadro ----
    per = [[] for _ in range(n)]
    for ti, tr in enumerate(tracks):
        for k, (x, y, s), sc in zip(tr["f"], tr["b"], tr["score"]):
            per[k].append({"id": ti, "x": round(float(x), 1), "y": round(float(y), 1), "s": round(float(s), 1),
                           "score": round(float(sc), 2)})
    return {"t0": t0, "fps": FPS, "cuts": [t0 + c / FPS for c in cuts], "frames": per}

if __name__ == "__main__":
    src, a, b, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    exc = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
    res = analyse(src, a, b, exc)
    json.dump(res, open(out, "w"))
    print("OK", out, len(res["frames"]), "quadros,", len(res["cuts"]) - 2, "cortes")
