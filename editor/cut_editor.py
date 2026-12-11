"""Editor automático de cortes 4:5 (padrão PodDelas) usando Light-ASD.
uso: python cut_editor.py <config.json>
config: {"src": ..., "words": ..., "out": ..., "work": ..., "segments": [[ini, fim], ...],
         "exclude": [x0, y0] (opcional: canto inferior direito a evitar, ex. intérprete de Libras),
         "fix": {"errado": "certo"}}
"""
import json, os, re, subprocess, sys, wave, math
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
FPS, SR, OW, OH = 30, 48000, 1080, 1350
SW, SH = 1920, 1080
BASE_H = 1080.0
Z_MAX, Z_GROUP_MIN = 1.75, 1.08
FOLLOW_TAU = 0.12            # suavidade da câmera (s) — transições e tracking
DRIFT, PUNCH, PUNCH_D, FLASH_D = 0.04, 0.06, 0.30, 0.12
MIN_TURN = 0.6               # duração mínima de um turno de fala (s)

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
if cfg.get("preset"):   # presets nomeados de estilo (opcional, ver presets.py); a config vence o preset
    from presets import apply as _apply_preset
    print("preset:", cfg["preset"], "->", _apply_preset(cfg))
if cfg.get("tighten"):   # corte automático de pausas (opcional, ver tighten.py)
    from tighten import apply_to_cfg
    if isinstance(cfg["tighten"], dict) and cfg["tighten"].get("asd"):   # ASD dos segmentos originais (antes de apertar)
        _ap = os.path.join(cfg["work"], "asd.json")
        if not os.path.exists(_ap):
            from asd_engine import analyse
            os.makedirs(cfg["work"], exist_ok=True)
            _sp = []
            for _a, _b in sorted(cfg["segments"]):
                _a, _b = _a - 1.0, _b + 1.0
                if _sp and _a <= _sp[-1][1]: _sp[-1][1] = max(_sp[-1][1], _b)
                else: _sp.append([_a, _b])
            json.dump([analyse(cfg["src"], _a, _b, cfg.get("exclude")) for _a, _b in _sp], open(_ap, "w"))
    _d0, _d1 = apply_to_cfg(cfg, json.load(open(cfg["words"], encoding="utf-8")))
    print(f"tighten: {len(cfg['segments'])} segmentos | {_d0:.2f}s -> {_d1:.2f}s")
Z_MAX = cfg.get("z_max", Z_MAX)            # fonte 4K aguenta mais zoom (rosto pequeno em plano lateral)
OH = cfg.get("out_h", OH)                     # 1920 = 9:16 tela cheia
CAP_Y = cfg.get("cap_y", 1095 if OH == 1350 else 1330)
CAP_FS = cfg.get("cap_fs", 56 if OH == 1350 else 64)
DRIFT, PUNCH, FLASH_D = cfg.get("drift", DRIFT), cfg.get("punch", PUNCH), cfg.get("flash_d", FLASH_D)   # 0 desliga cada um
src, work = cfg["src"], cfg["work"]
os.makedirs(work, exist_ok=True)
EXC = cfg.get("exclude")
SEGF = [(round(a * FPS), round(b * FPS)) for a, b in cfg["segments"]]

# ---------------- análise (Light-ASD) ----------------
import bisect
# análise por segmento (só os trechos usados, com 1 s de margem) — evita processar o que fica fora do corte
asd_path = os.path.join(work, "asd.json")
if not os.path.exists(asd_path):
    from asd_engine import analyse
    spans = []
    for a, b in sorted(cfg["segments"]):
        a, b = a - 1.0, b + 1.0
        if spans and a <= spans[-1][1]: spans[-1][1] = max(spans[-1][1], b)
        else: spans.append([a, b])
    json.dump([analyse(src, a, b, EXC) for a, b in spans], open(asd_path, "w"))
ASDL = json.load(open(asd_path))
if isinstance(ASDL, dict): ASDL = [ASDL]
AT, AF, CUTS = [], [], []
for ri, r in enumerate(ASDL):          # junta tudo numa linha do tempo; ids únicos por trecho
    for k, fr in enumerate(r["frames"]):
        AT.append(r["t0"] + k / 25)
        AF.append([dict(f, id=f["id"] + 100000 * ri) for f in fr])
    CUTS += r["cuts"]
order = np.argsort(AT); AT = [AT[i] for i in order]; AF = [AF[i] for i in order]
CUTS = sorted(set(CUTS))
if EXC:   # garantia extra: descarta rostos na área excluída
    AF = [[f for f in fr if not (f["x"] > EXC[0] and f["y"] > EXC[1])] for fr in AF]
IGN = cfg.get("ignore_faces", [])   # [[x0, y0, x1, y1]] (1920): rostos falsos (foto em cartaz, QR code) que nunca devem ser seguidos
if IGN:
    AF = [[f for f in fr if not any(a <= f["x"] <= c and b <= f["y"] <= d for a, b, c, d in IGN)] for fr in AF]
AT0 = AT[0]

# "exact_cuts": tempos exatos (na taxa do vídeo) dos cortes de câmera. A análise roda a 25 fps e, sem isto,
# 1 quadro na virada podia sair com o enquadramento do plano vizinho (ou até fora da pessoa).
CUTX = sorted(c for c in cfg.get("exact_cuts", []) if any(abs(c - q) <= 0.09 for q in CUTS))

def aidx(t):
    i = bisect.bisect_left(AT, t)
    if i >= len(AT): i = len(AT) - 1
    elif i > 0 and abs(AT[i - 1] - t) < abs(AT[i] - t): i -= 1
    for c in CUTX:
        if abs(c - t) > 0.2: continue
        if t < c - 1e-4:
            while i > 0 and AT[i] > c - 0.045 and AT[i] - AT[i - 1] < 0.05: i -= 1
        else:
            while i + 1 < len(AT) and AT[i] < c + 0.03 and AT[i + 1] - AT[i] < 0.05: i += 1
    return i

def shot_of_a(k):
    t = AT[k]
    return sum(1 for c in CUTS if c <= t + 1e-6)

# score suavizado (~1 s) por rosto
from collections import defaultdict
hist = defaultdict(list)
for k, fr in enumerate(AF):
    for f in fr: hist[f["id"]].append((k, f["score"]))
smooth = {}
for tid, arr in hist.items():
    ks = np.array([a for a, _ in arr]); sc = np.array([b for _, b in arr])
    ker = np.ones(25) / 25
    sm = np.convolve(np.pad(sc, 12, mode="edge"), ker, mode="valid")
    for k, v in zip(ks, sm): smooth[(tid, int(k))] = float(v)

# decisão de quem fala com histerese (troca só com vantagem clara) + override manual
FORCE = cfg.get("force", [])   # [[ini, fim, "left"|"right"|"group"]]
lab, cur, cur_shot = [], None, None
for k, fr in enumerate(AF):
    t = AT[k]
    sh = shot_of_a(k)
    if sh != cur_shot: cur, cur_shot = None, sh
    forced = next((m for a, b, m in FORCE if a <= t < b), None)
    if not forced and cfg.get("left_if_x") and len(fr) >= 2 and min(f["x"] for f in fr) < cfg["left_if_x"]: forced = "left"   # plano aberto: fica na convidada (esquerda)
    if forced and fr:
        if forced == "group": cur = None
        else:
            f = (min if forced == "left" else max)(fr, key=lambda x: x["x"])
            cur = f["id"]
        lab.append(cur); continue
    sc = {f["id"]: smooth.get((f["id"], k), f["score"]) for f in fr}
    if not sc: lab.append(None); continue
    best = max(sc, key=sc.get)
    if cur not in sc:
        cur = best if sc[best] > 0 else None
    elif best != cur and sc[best] - sc[cur] > 1.0 and sc[best] > 0:
        cur = best
    if cur is not None and sc[cur] < -0.5 and sc[best] <= 0:
        cur = None
    lab.append(cur)
# remove turnos curtos (preenche com o vizinho anterior)
k = 0; minf = int(MIN_TURN * 25)
while k < len(lab):
    j = k
    while j < len(lab) and lab[j] == lab[k] and shot_of_a(j) == shot_of_a(k): j += 1
    if j - k < minf and k > 0 and shot_of_a(k - 1) == shot_of_a(k):
        for q in range(k, j): lab[q] = lab[k - 1]
    k = j
json.dump(lab, open(os.path.join(work, "labels.json"), "w"))
if len(sys.argv) > 2 and sys.argv[2] == "labels":
    print("labels ok"); sys.exit(0)

def clamp_win(cx, cy, z):
    z = min(max(z, 1.0), Z_MAX)
    h = BASE_H / z; w = h * OW / OH
    cx = min(max(cx, w / 2), SW - w / 2); cy = min(max(cy, h / 2), SH - h / 2)
    if EXC and cx + w / 2 > EXC[0] and cy + h / 2 > EXC[1] - 5:   # janela pegaria a área excluída
        up = (EXC[1] - 5) - h / 2                                    # 1º tenta subir o enquadramento
        if up >= h / 2 and cy - up < 0.18 * h: cy = up
        else: cx = min(cx, EXC[0] - 2 - w / 2)                      # senão, empurra para o lado
    return np.array([cx, cy, z])

FOCUS = cfg.get("focus", [])   # [[ini, fim, x, y, zoom]] — enquadramento manual (ex.: personagem de máscara)

REACT = cfg.get("react", [])   # [[ini, fim, x]] — take da reação de quem escuta (rosto mais perto de x, no mesmo plano); ver react.py
def react_id(t): return next((i for i, (a, b, _) in enumerate(REACT) if a <= t < b), None)

def target(t):
    for a, b, fx, fy, fz in FOCUS:
        if a <= t < b: return clamp_win(fx, fy, fz)
    k = aidx(t); faces = AF[k]
    ri = react_id(t)
    if ri is not None and faces:
        f = min(faces, key=lambda x: abs(x["x"] - REACT[ri][2]))
        if abs(f["x"] - REACT[ri][2]) < 220:
            z = min(max(BASE_H / (f["s"] * 2 * 4.4), 1.3), Z_MAX)
            return clamp_win(f["x"], f["y"] + 0.12 * BASE_H / z, z)
    if not faces:      # rosto sumiu (caneca, mão, cabeça virada): usa o quadro mais próximo do mesmo plano que tenha rosto
        sh0 = shot_of_a(k)
        for dd in range(1, 100):
            for q in (k - dd, k + dd):
                if 0 <= q < len(AF) and AF[q] and shot_of_a(q) == sh0 and abs(AT[q] - AT[k]) < 4.5:
                    k, faces = q, AF[q]; break
            if faces: break
    if not faces: return clamp_win(SW / 2, SH / 2, 1.0)
    sp = lab[k]
    f = next((x for x in faces if x["id"] == sp), None)
    if f is None and len(faces) == 1: f = faces[0]
    if f is None:   # plano aberto com rostos muito afastados: o "grupo" não cabe no 4:5 e mostraria só a mesa -> close em quem tem maior score
        xs = [x["x"] for x in faces]; ss = [x["s"] for x in faces]
        if max(xs) - min(xs) + 6 * max(ss) > BASE_H * OW / OH / Z_GROUP_MIN:
            f = max(faces, key=lambda x: smooth.get((x["id"], k), x["score"]))
    if f is not None:   # close no rosto de quem fala: rosto ocupa ~1/4.4 da altura
        z = BASE_H / (f["s"] * 2 * 4.4)
        z = min(max(z, 1.3), Z_MAX)
        h = BASE_H / z
        return clamp_win(f["x"], f["y"] + 0.12 * h, z)
    # ninguém falando claramente: enquadra o grupo
    xs = [x["x"] for x in faces]; ys = [x["y"] for x in faces]; ss = [x["s"] for x in faces]
    span = max(xs) - min(xs) + 6 * max(ss)
    z = min(max(BASE_H * OW / OH / span, Z_GROUP_MIN), 1.4)
    h = BASE_H / z
    return clamp_win((max(xs) + min(xs)) / 2, np.mean(ys) + 0.15 * h, z)

CUTO = sorted(CUTX + [q for q in CUTS if not any(abs(c - q) <= 0.09 for c in CUTX)])

def shot_id(t):
    return sum(1 for c in CUTO if c <= t + 1e-4)

# ---------------- vídeo ----------------
# "src_hi": mesma gravação em resolução maior (ex. 2160p do YouTube). A análise continua no 1080p (coordenadas 1920x1080);
# o recorte é feito no arquivo grande -> imagem final nativa, sem precisar de upscale.
HI = cfg.get("src_hi")
HW, HH = (cfg.get("hi_size", [3840, 2160]) if HI else (SW, SH))
HS = HW / SW
HOFF = cfg.get("hi_offset", 0) if HI else 0   # quadros: o 2160p do YouTube está 1 quadro adiantado em relação ao 1080p (medido) -> -1

def read_frames(f0, n):
    # no arquivo HI busca no MEIO do quadro: o webm tem pts em ms e buscar na borda às vezes cai no quadro vizinho
    ss = (f0 + HOFF - 0.5) / FPS if HI else f0 / FPS
    p = subprocess.Popen([FF, "-v", "error", "-threads", "0", "-ss", f"{max(0, ss):.4f}", "-i", HI or src, "-frames:v", str(n), "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=HW * HH * 3 * 2)
    sz = HW * HH * 3
    for _ in range(n):
        b = p.stdout.read(sz)
        if len(b) < sz: break
        yield np.frombuffer(b, np.uint8).reshape(HH, HW, 3)
    p.stdout.close(); p.wait()

UP = None
if cfg.get("sr", True) and not HI:
    from sr import Upscaler, upscale_to
    UP = Upscaler(cfg.get("sr_denoise", 0.5))

ZA = cfg.get("zoom_alt")     # {"min": 1.6, "max": 3.2, "levels": [0.8, 1.12]}: alterna plano médio/fechado em corte seco no início das frases
ZSW = []                     # por segmento: tempos (fonte) em que o plano alterna
if ZA:
    _W = sorted(json.load(open(cfg["words"], encoding="utf-8")), key=lambda w: w["s"])
    for _f0, _f1 in SEGF:
        _a, _b = _f0 / FPS, _f1 / FPS; _l = _a; _sw = []; _pv = None
        for _w in _W:
            if not (_a <= _w["s"] < _b): continue
            _l = max([_l] + [c for c in CUTS if _l < c <= _w["s"]])        # corte de câmera já conta como troca
            if any(0 < c - _w["s"] < 0.9 for c in CUTS): _pv = _w; continue  # não troca logo antes de um corte de câmera
            _ph = _pv is not None and (_pv["w"][-1:] in ",.?!" or _w["s"] - _pv["e"] > 0.18)
            if (_ph and _w["s"] - _l >= ZA.get("min", 1.6)) or _w["s"] - _l >= ZA.get("max", 3.2):
                if _b - _w["s"] > 0.7: _sw.append(_w["s"] - 0.03); _l = _w["s"]
            _pv = _w
        _sw = [x for x in _sw if not any(ra - 0.7 < x < rb + 0.7 for ra, rb, _ in REACT)]   # a reação já é troca de plano: sem zoom colado nela
        ZSW.append(_sw)

def zoom_level(si, t):
    n = si + sum(1 for x in ZSW[si] if x <= t)
    lv = ZA.get("levels", [0.8, 1.12])
    return n, lv[n % len(lv)]

MOM = set(cfg.get("moments", []))          # índices de segmento que começam um NOVO momento (compilado)
FLASH_ALL = cfg.get("flash_all", True)      # False: flash branco só na troca de momento
WHIP = int(cfg.get("whip_frames", 7))

def whip(img, a):
    sc = 1 + 0.25 * a ** 2
    M = cv2.getRotationMatrix2D((OW / 2, OH / 2), 0, sc)
    img = cv2.warpAffine(img, M, (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    L = int(1 + 110 * a ** 1.5)
    return cv2.blur(img, (L, 1)) if L > 2 else img

SNAP = cfg.get("pan_snap", 0)          # px (1920): acima disso a mudança de alvo vira corte seco
SNAP_HOLD = cfg.get("snap_hold", 0.8)
AVBR = cfg.get("avoid_br")             # [x, y] (1920): nada à direita de x e abaixo de y entra no quadro
AVBL = cfg.get("avoid_bl")             # [x, y] (1920): nada à esquerda de x e abaixo de y entra no quadro

def render_video(pipe):
    alpha = 1 - math.exp(-1 / (FPS * FOLLOW_TAU))
    for si, (f0, f1) in enumerate(SEGF):
        n = f1 - f0; cam = None; cur_shot = None; shot_start = 0; written = 0
        for k, fr in enumerate(read_frames(f0, n)):
            t = (f0 + k) / FPS
            tg = target(t)
            sh = shot_id(t)
            if ZA:
                zn, zf = zoom_level(si, t)
                tg = clamp_win(tg[0], tg[1], tg[2] * zf); sh = (sh, zn)      # troca de plano = corte seco
            if REACT: sh = (sh, react_id(t))      # entra e sai da reação em corte seco
            if SNAP and cam is not None and sh == cur_shot and abs(tg[0] - cam[0]) > SNAP:   # troca de pessoa no plano aberto: corte seco, sem passear pela mesa
                if k - shot_start >= SNAP_HOLD * FPS: cur_shot = None
                else: tg = cam.copy()     # troca rápida demais: segura o plano
            if sh != cur_shot:            # corte de câmera: câmera vai direto ao alvo
                cur_shot = sh; shot_start = k; cam = tg.copy()
            else:
                cam = cam + (tg - cam) * alpha
            ls = (k - shot_start) / FPS
            p = PUNCH * (1.5 if k == 0 and si > 0 else 1.0)
            z = cam[2] * (1 + DRIFT * min(ls / 6, 1)) * (1 + p * (1 - min(ls / PUNCH_D, 1)) ** 2)
            cx, cy, z = clamp_win(cam[0], cam[1], z) if z <= Z_MAX else (cam[0], cam[1], z)
            h = BASE_H / z; w = h * OW / OH
            cx = min(max(cx, w / 2), SW - w / 2); cy = min(max(cy, h / 2), SH - h / 2)
            if AVBL and cx - w / 2 < AVBL[0] and cy + h / 2 > AVBL[1] and cx - AVBL[0] > 90:   # intérprete no canto inferior esquerdo: aperta e desliza para a direita
                w2 = min(w, (cx - AVBL[0]) / 0.30); h2 = w2 * OH / OW
                cy = cy - 0.12 * h + 0.12 * h2; w, h = w2, h2
                cx = max(cx, AVBL[0] + w / 2); cy = min(max(cy, h / 2), SH - h / 2)
            if AVBR and cx + w / 2 > AVBR[0] and cy + h / 2 > AVBR[1] and AVBR[0] - cx > 90:   # intérprete no canto inferior direito: aperta e desliza para a esquerda
                if cfg.get("center_face"):   # rosto no centro: usa o maior quadro que evita a intérprete sem empurrar a pessoa para o lado
                    fy = cy - 0.12 * h
                    h2 = min(h, max((AVBR[0] - cx) / 0.5 * OH / OW, (AVBR[1] - fy) / 0.62)); w2 = h2 * OW / OH
                else:
                    w2 = min(w, (AVBR[0] - cx) / 0.30); h2 = w2 * OH / OW
                cy = cy - 0.12 * h + 0.12 * h2; w, h = w2, h2
                if not (cfg.get("center_face") and cy + h / 2 <= AVBR[1] + 1): cx = min(cx, AVBR[0] - w / 2)
                cx = max(cx, w / 2); cy = min(max(cy, h / 2), SH - h / 2)
            elif AVBR and cx + w / 2 > AVBR[0] and cy + h / 2 > AVBR[1]:   # pessoa bem acima da intérprete: aperta e sobe
                fy = cy - 0.12 * h; h2 = max(260.0, min(h, (AVBR[1] - fy) / 0.62)); w, h = h2 * OW / OH, h2
                cy = min(fy + 0.12 * h, AVBR[1] - h / 2); cx = min(max(cx, w / 2), SW - w / 2); cy = max(cy, h / 2)
            if HI:               # recorte direto no 4K -> reduz (ou amplia pouco) até 1080x1350
                cw, ch = int(round(w * HS)), int(round(h * HS))
                x0 = min(max(int(round((cx - w / 2) * HS)), 0), HW - cw)
                y0 = min(max(int(round((cy - h / 2) * HS)), 0), HH - ch)
                crop = fr[y0:y0 + ch, x0:x0 + cw]
                out = cv2.resize(crop, (OW, OH), interpolation=cv2.INTER_AREA if ch >= OH else cv2.INTER_LANCZOS4)
            elif UP is not None:   # recorte na resolução nativa -> Real-ESRGAN -> tamanho final
                cw, ch = int(round(w)), int(round(h))
                M = np.float32([[1, 0, -(cx - w / 2)], [0, 1, -(cy - h / 2)]])
                crop = cv2.warpAffine(fr, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out = upscale_to(UP, crop, (OW, OH), cfg.get("sr_blend", 0.65))
            else:
                s = OW / w
                M = np.float32([[s, 0, -(cx - w / 2) * s], [0, s, -(cy - h / 2) * s]])
                out = cv2.warpAffine(fr, M, (OW, OH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            wa = 0.0
            if si in MOM and si > 0 and k < WHIP: wa = 1 - k / WHIP
            elif si + 1 in MOM and k >= n - WHIP: wa = (k - (n - WHIP - 1)) / WHIP
            if wa > 0: out = whip(out, wa)
            if si > 0 and k < FLASH_D * FPS and (FLASH_ALL or si in MOM):
                a = 1 - k / (FLASH_D * FPS)
                fa = 0.6 * a if si in MOM else 0.85 * a
                out = cv2.addWeighted(out, 1 - fa, np.full_like(out, 255), fa, 0)
            pipe.write(out.tobytes()); written += 1
        if written != n: raise SystemExit(f"segmento {si}: {written}/{n} quadros — abortado p/ não dessincronizar")
        print(f"seg {si} ok ({n} quadros)", flush=True)

# ---------------- áudio (amostras exatas por segmento) ----------------
def build_audio(path):
    parts = []
    for si, (f0, f1) in enumerate(SEGF):
        n_s = round((f1 - f0) * SR / FPS)
        tmp = os.path.join(work, f"a{si}.wav")
        subprocess.run([FF, "-v", "error", "-y", "-ss", f"{f0 / FPS:.4f}", "-i", src, "-t", f"{(f1 - f0) / FPS + 0.2:.4f}",
                        "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le", tmp], check=True)
        with wave.open(tmp) as wf:
            a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).reshape(-1, 2).astype(np.float32)
        a = a[:n_s] if len(a) >= n_s else np.pad(a, ((0, n_s - len(a)), (0, 0)))
        fd = int(0.015 * SR); r = np.linspace(0, 1, fd)[:, None]
        a[:fd] *= r; a[-fd:] *= r[::-1]
        parts.append(a)
    allv = np.concatenate(parts).clip(-32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(allv.tobytes())
    return len(allv) / SR

# ---------------- legendas ----------------
def out_time(t, with_seg=False):
    acc = 0.0
    for si, (f0, f1) in enumerate(SEGF):
        a, b = f0 / FPS, f1 / FPS
        if a <= t <= b: return (acc + t - a, si) if with_seg else acc + t - a
        acc += b - a
    return (None, None) if with_seg else None

BS = "\\"
YEL, WHT = "{" + "\\" + "c&H00FFFF&}", "{" + "\\" + "c&HFFFFFF&}"

def write_karaoke(f, g, s, e, ts, clean_t):
    """palavra falada em amarelo, o resto branco (mesma fonte/tamanho -> layout não mexe)"""
    toks = [clean_t(x[0]) for x in g]
    if any(not t_ for t_ in toks): toks = [x[0] for x in g]
    fix = cfg.get("fix", {})
    toks2 = []
    for t_ in toks:
        for a_, b_ in fix.items(): t_ = t_.replace(a_, b_)
        toks2.append(t_)
    toks = toks2
    def line(hl):
        return " ".join((YEL + t_ + WHT) if j == hl else t_ for j, t_ in enumerate(toks))
    def tag(fad):
        return "{" + "\\an2" + "\\" + f"pos(540,{CAP_Y})" + fad + "}"
    last = len(g) - 1
    for k in range(len(g)):
        ks = g[k][1] if k else s
        ke = g[k + 1][1] if k < last else e
        if ke - ks < 0.02: continue
        fin = "\\fad(50,0)" if k == 0 else ""
        fout = "\\fad(0,40)" if k == last else ""
        we = g[k][2] + 0.12
        if ke - we > 0.25:   # pausa longa: depois da palavra, tudo branco
            f.write(f"Dialogue: 0,{ts(ks)},{ts(we)},Cap,,0,0,0,,{tag(fin)}{line(k)}\n")
            f.write(f"Dialogue: 0,{ts(we)},{ts(ke)},Cap,,0,0,0,,{tag(fout)}{line(-1)}\n")
        else:
            fd = "\\fad(50,40)" if (fin and fout) else (fin or fout)
            f.write(f"Dialogue: 0,{ts(ks)},{ts(ke)},Cap,,0,0,0,,{tag(fd)}{line(k)}\n")

_FUNC = set("a o as os um uma uns umas de do da dos das no na nos nas em e ou que se pra pro pras pros para por com sem ao à às aos mas eu ele ela você cê a gente meu minha seu sua "
            "é tá não já só muito mais tão como quando porque né tipo até nem isso esse essa esses essas aquele aquela foi era ia vai tem tinha fui".split())

def smart_groups(words, cap_words, cap_chars):
    """"cap_smart": quebra a legenda por sentido (programação dinâmica): equilibra o tamanho, quebra em pontuação/pausa
    e evita deixar artigo, preposição ou pronome pendurado no fim ou uma palavra sozinha."""
    blocks, cur = [], []
    for w in words:
        if cur and (w[3] != cur[-1][3] or w[1] - cur[-1][2] > 0.45): blocks.append(cur); cur = []
        cur.append(w)
        if re.search(r"[.?!…][”\"]?$", w[0]) and not w[0].endswith("..."): blocks.append(cur); cur = []
    if cur: blocks.append(cur)
    out = []
    for B in blocks:
        n = len(B); INF = 1e9; best = [INF] * (n + 1); prv = [0] * (n + 1); best[0] = 0.0
        tgt = cap_chars * 0.72
        for j in range(1, n + 1):
            for i in range(max(0, j - cap_words), j):
                L = len(" ".join(x[0] for x in B[i:j]))
                if L > cap_chars and j - i > 1: continue
                c = ((L - tgt) / tgt) ** 2 * 3 + 1.2
                if j - i == 1 and n > 1 and L < 10: c += 2.5            # palavra sozinha
                if B[j - 1][2] - B[i][1] < 0.6 and n > j - i: c += 1.5    # rápida demais para ler
                if j < n:
                    k = re.sub(r"[^\wà-ú]", "", B[j - 1][0].lower())
                    if B[j - 1][0].endswith((",", ":", ";", "...")): c -= 1.6
                    elif k in _FUNC: c += 2.2
                    c -= min(1.0, max(0.0, B[j][1] - B[j - 1][2]) * 4)     # pausa: bom lugar
                if best[i] + c < best[j]: best[j] = best[i] + c; prv[j] = i
        j, cuts = n, []
        while j > 0: cuts.append((prv[j], j)); j = prv[j]
        out += [B[i:j] for i, j in reversed(cuts)]
    return out

def write_ass(path):
    fix = cfg.get("fix", {})
    words = []
    W = json.load(open(cfg["words"], encoding="utf-8"))
    acc = 0.0
    for seg, (f0, f1) in enumerate(SEGF):       # por segmento: um trecho repetido (ex. gancho) ganha legenda nas 2 vezes
        sa, sb = f0 / FPS, f1 / FPS
        for w in W:
            m = (w["s"] + w["e"]) / 2
            if not (sa <= m <= sb): continue
            txt = w["w"]
            for a, b in fix.items(): txt = txt.replace(a, b)
            s = acc + max(w["s"], sa) - sa; e = acc + min(w["e"], sb) - sa
            words.append([txt, s, e, seg])
        acc += sb - sa
    words.sort(key=lambda x: x[1])            # ordem do VÍDEO FINAL (os trechos podem estar fora da ordem original)
    merged = []
    for w in words:                           # "Homem" + "-Aranha" / "pré" + "-postar" viram uma palavra só
        if merged and merged[-1][3] == w[3] and (w[0].startswith("-") or merged[-1][0].endswith("@")):
            merged[-1][0] += w[0]; merged[-1][2] = w[2]
        else:
            merged.append(w)
    words = [w for w in merged if w[0].strip()]
    groups, cur = [], []
    for t, s, e, seg in words:
        if cur and t.strip("?!.,") != "@" and (seg != cur[-1][3] or s - cur[-1][2] > 0.45 or len(cur) >= cfg.get("cap_words", 4) or
                    len(" ".join(x[0] for x in cur + [(t, s, e, seg)])) > cfg.get("cap_chars", 24)):
            groups.append(cur); cur = []
        cur.append((t, s, e, seg))
        if re.search(r"[.?!]$", t): groups.append(cur); cur = []
    if cur: groups.append(cur)
    if cfg.get("cap_smart"): groups = smart_groups([tuple(w) for w in words], cfg.get("cap_words", 4), cfg.get("cap_chars", 24))
    ts = lambda x: f"{int(x // 3600)}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"
    # "ticks": trechos (tempo do vídeo ORIGINAL) em que a legenda aparece palavra por palavra com um "tic"
    TR = []
    for a, b in cfg.get("ticks", []):      # um intervalo por segmento que contém o trecho (o mesmo trecho pode aparecer 2x, ex. gancho)
        acc, hit = 0.0, False
        for f0, f1 in SEGF:
            sa, sb = f0 / FPS, f1 / FPS
            if a < sb and b > sa:
                TR.append((acc + max(a, sa) - sa - 0.05, acc + min(b, sb) - sa)); hit = True
                if cfg.get("tick_once", True) and min(b, sb) >= b - 0.05: break   # trecho repetido (gancho) só ganha tic na 1ª vez
            acc += sb - sa
        if not hit: print("aviso: tick fora dos segmentos", a, b)
    in_tick = lambda x: any(a <= x < b for a, b in TR)
    clean_t = lambda t: re.sub(r"\.$", "", re.sub(r",+$", "", t.replace("...", "").replace("…", ""))).strip()
    tick_times = []
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"[Script Info]\nScriptType: v4.00+\nPlayResX: {OW}\nPlayResY: {OH}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n")
        f.write("[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
        f.write(f"Style: Cap,{cfg.get('cap_font', 'Segoe UI Semibold')},{CAP_FS},&H00FFFFFF,&H00FFFFFF,&H50000000,&H80000000,0,0,0,0,100,100,0,0,1,1.4,2.5,2,40,40,0,1\n")
        f.write("Style: Title,Segoe UI Black,104,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,1,0,1,0,6,5,40,40,0,1\n")
        f.write("Style: Label,Segoe UI Black,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H78000000,0,0,0,0,100,100,2,0,3,14,0,8,40,40,0,1\n\n")
        f.write("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
        total = sum(b - a for a, b in SEGF) / FPS
        if cfg.get("label"):   # selo fixo no topo (ex. nome do convidado)
            lp = "{" + BS + "an8" + BS + f"pos(540,{cfg.get('label_y', 230)})" + BS + "fad(300,0)}"
            f.write(f"Dialogue: 1,{ts(cfg.get('label_from', 0))},{ts(total)},Label,,0,0,0,,{lp}{cfg['label']}\n")
        for t0, t1, *lines in cfg.get("titles", []):   # títulos grandes animados (tempo do vídeo FINAL)
            for li, ln in enumerate(lines):
                col = (BS + "c&H00FFFF&") if li % 2 else ""
                tg = ("{" + BS + "an5" + BS + f"pos(540,{cfg.get("title_y", 560) + 120 * li})" + col + BS + "fad(60,180)" + BS + "fscx135" + BS +
                      "fscy135" + BS + "t(0,160," + BS + "fscx100" + BS + "fscy100)}")
                f.write(f"Dialogue: 2,{ts(t0 + 0.09 * li)},{ts(t1)},Title,,0,0,0,,{tg}{ln}\n")
        for i, g in enumerate(groups):
            s = g[0][1]; e = g[-1][2] + 0.25
            if cfg.get("cap_smart") and i + 1 < len(groups) and groups[i + 1][0][1] - g[-1][2] < 0.55: e = groups[i + 1][0][1]   # sem piscar entre legendas
            if i + 1 < len(groups): e = min(e, groups[i + 1][0][1])
            txt = " ".join(x[0] for x in g).replace("...", "").replace("…", "").strip()
            txt = re.sub(r"\s+-(?=\w)", "-", txt)          # "Homem -Aranha" -> "Homem-Aranha"
            for a_, b_ in fix.items(): txt = txt.replace(a_, b_)   # correções de frase inteira
            txt = re.sub(r",+$", "", txt); txt = re.sub(r"\.$", "", txt)
            e = max(e, s + 0.3)
            if TR and in_tick(s):   # revela palavra por palavra (layout fixo: as próximas ficam invisíveis)
                toks = [clean_t(x[0]) for x in g]
                toks = [t_ for t_ in toks if t_]
                if len(toks) != len(g): toks = [x[0] for x in g]
                for k in range(len(g)):
                    ks = g[k][1] if k else s
                    ke = g[k + 1][1] if k + 1 < len(g) else e
                    if ke - ks < 0.02: continue
                    vis = " ".join(toks[:k])
                    pop = "{\\alpha&HFF&\\t(0,70,\\alpha&H00&)}" + toks[k]   # entra com fade rápido (sem mexer no layout)
                    hid = " ".join(toks[k + 1:])
                    line = (vis + " " if vis else "") + pop + ("{\\alpha&HFF&} " + hid if hid else "")
                    fad = "\\fad(50,0)" if k == 0 else ("\\fad(0,40)" if k + 1 == len(g) else "")
                    f.write(f"Dialogue: 0,{ts(ks)},{ts(ke)},Cap,,0,0,0,,{{\\an2\\pos(540,{CAP_Y}){fad}}}{line}\n")
                    if not tick_times or ks - tick_times[-1] > 0.07: tick_times.append(ks)
                continue
            if cfg.get("karaoke"):
                write_karaoke(f, g, s, e, ts, clean_t)
                continue
            if cfg.get("cap_soft"):     # estilo limpo: sombra difusa por baixo, sem contorno e sem fade
                f.write(f"Dialogue: 0,{ts(s)},{ts(e)},Cap,,0,0,0,,{{\\an2\\pos(541,{CAP_Y + 2})\\1c&H000000&\\3c&H000000&\\1a&H38&\\3a&H58&\\b1\\bord3\\shad0\\blur6}}{txt}\n")
                if cfg.get("cap_strong"):   # roupa/fundo claro: 2ª sombra mais densa + contorno fino
                    f.write(f"Dialogue: 0,{ts(s)},{ts(e)},Cap,,0,0,0,,{{\\an2\\pos(540,{CAP_Y + 1})\\1c&H000000&\\3c&H000000&\\1a&H10&\\3a&H30&\\b1\\bord4\\shad0\\blur5}}{txt}\n")
                    f.write(f"Dialogue: 1,{ts(s)},{ts(e)},Cap,,0,0,0,,{{\\an2\\pos(540,{CAP_Y})\\3c&H101010&\\3a&H38&\\b1\\bord1.6\\shad0}}{txt}\n")
                    continue
                f.write(f"Dialogue: 1,{ts(s)},{ts(e)},Cap,,0,0,0,,{{\\an2\\pos(540,{CAP_Y})\\b1\\bord0\\shad0}}{txt}\n")
                continue
            f.write(f"Dialogue: 0,{ts(s)},{ts(e)},Cap,,0,0,0,,{{\\an2\\pos(540,{CAP_Y})\\fad(50,40)}}{txt}\n")
    return tick_times

def tick_wav(path, times, dur):
    """trilha só com os "tics" (mesmo nº de amostras do áudio do corte -> zero risco de dessincronia)"""
    n = int(round(dur * SR)); out = np.zeros(n, np.float32)
    t = np.arange(int(0.04 * SR)) / SR
    rng = np.random.default_rng(7)
    tk = (0.55 * np.sin(2 * np.pi * 3600 * t) * np.exp(-t / 0.005) +
          0.30 * np.sin(2 * np.pi * 1700 * t) * np.exp(-t / 0.010) +
          0.35 * rng.standard_normal(len(t)) * np.exp(-t / 0.0012))
    tk = tk / np.abs(tk).max() * cfg.get("tick_gain", 0.22)
    for x in times:
        i = int(round(x * SR)); j = min(n, i + len(tk))
        if 0 <= i < n: out[i:j] += tk[:j - i]
    st = (np.repeat(out[:, None], 2, 1) * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(st.tobytes())

def seg_start_out(si):
    return sum(b - a for a, b in SEGF[:si]) / FPS

def hit_list():
    """"hits" da cfg: número, [tempo, "sfx/x.wav"] ou [tempo, "sfx/x.wav" ou null, ganho] -> [(tempo, arquivo ou None, ganho)]
    sem arquivo = hit_sfx padrão; sem ganho = impact_gain"""
    out = []
    for h in cfg.get("hits", []):
        t, f, g = (list(h) + [None, None])[:3] if isinstance(h, (list, tuple)) else (h, None, None)
        g = cfg.get("impact_gain", 0.42) if g is None else float(g)
        if not 0 <= g <= 4: raise SystemExit(f"hit em {t} s: ganho deve ficar entre 0 e 4; veio {g}")
        out.append((t, f, g))
    return out

def hit_report(rows, speech_wav):
    """"hit_report": true -> diz no log quanto cada som fica acima/abaixo da fala (RMS) nos 0,4 s do hit; só mede"""
    with wave.open(speech_wav) as wf:
        sp = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).reshape(-1, 2).astype(np.float32) / 32768
    r = subprocess.run([FF, "-hide_banner", "-nostats", "-i", speech_wav, "-af", "ebur128", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    k = 10 ** ((-14 - float(m[-1])) / 20) if m else 1.0     # aproxima o loudnorm=I=-14 do mix final (ganho fixo)
    db = lambda x: 10 * np.log10(float(np.mean(x ** 2)) + 1e-12) if len(x) else -120.0
    for h, to, name, x, g in rows:
        i = max(0, int((to - 0.02) * SR)); w = int(0.4 * SR)
        sx = db(x[:w] * g); fa = db(sp[i:i + w] * k)
        st = "fala baixa/pausa" if fa < -40 else "abaixo da fala, pode sumir" if sx - fa < -10 else "acima da fala" if sx - fa > 3 else "ok"
        print(f"hit {h:.2f} s (saída {to:.2f} s) {name} ganho {g:.2f}: som {sx:.1f} dB, fala {fa:.1f} dB, diferença {sx - fa:+.1f} dB -> {st}")

def load_sfx(name):
    """WAV 16-bit estéreo relativo à pasta do editor -> float32 (n, 2)"""
    with wave.open(os.path.join(HERE, name)) as hw:
        if hw.getnchannels() != 2 or hw.getsampwidth() != 2 or hw.getframerate() != SR:
            raise SystemExit(f"{name}: o SFX precisa ser WAV 16-bit estéreo {SR} Hz")
        return np.frombuffer(hw.readframes(hw.getnframes()), np.int16).reshape(-1, 2).astype(np.float32) / 32768

def fx_wav(path, tick_times, dur, speech_wav):
    """trilha com ducking + whoosh nas trocas de momento + impacto nos 'hits'; mesmo nº de amostras do corte"""
    import fx_audio as FX
    n = int(round(dur * SR)); out = np.zeros((n, 2), np.float32)
    def put(x, t, g):
        i = int(round(t * SR)); j0 = max(0, -i); i = max(i, 0); j = min(n, i + len(x) - j0)
        if j > i: out[i:j] += x[j0:j0 + j - i] * g
    if tick_times:
        p = FX.pop()
        for x in tick_times: put(p, x, cfg.get("tick_gain", 0.22))
    mus = cfg.get("music")
    if mus:
        m = FX.music_bed(dur + 0.1, bpm=mus.get("bpm", 94), seed=mus.get("seed", 11))[:n]
        if len(m) < n: m = np.pad(m, ((0, n - len(m)), (0, 0)))
        with wave.open(speech_wav) as wf:
            sp = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).reshape(-1, 2).astype(np.float32).mean(1) / 32768
        sp = sp[:n] if len(sp) >= n else np.pad(sp, (0, n - len(sp)))
        hop = SR // 100
        idx = np.arange(0, n, hop)
        rms = np.sqrt(np.add.reduceat(sp ** 2, idx) / hop + 1e-12)
        db = 20 * np.log10(rms + 1e-9); thr = np.percentile(db, 90) - 22
        tgt = np.where(db > thr, mus.get("duck", 0.11), mus.get("open", 0.24))
        g = np.zeros_like(tgt); cur = tgt[0]
        for i, v in enumerate(tgt):
            tau = 0.06 if v < cur else 0.6
            cur += (v - cur) * (1 - math.exp(-0.01 / tau)); g[i] = cur
        tt = np.arange(len(g)) * 0.01
        for h, _, _ in hit_list():          # música some antes do "punch" e volta depois
            to = out_time(h)
            if to is None: continue
            d = np.ones_like(g)
            d = np.where((tt > to - 0.45) & (tt <= to), np.clip((to - tt) / 0.45, 0, 1), d)
            d = np.where((tt > to) & (tt < to + 1.4), np.clip((tt - to - 0.3) / 1.1, 0, 1), d)
            g *= d
        for si in sorted(MOM):                 # sobe um pouco na troca de momento
            if si == 0: continue
            g *= 1 + 0.9 * np.exp(-((tt - seg_start_out(si)) / 0.35) ** 2)
        gs = np.interp(np.arange(n) / SR, tt, g).astype(np.float32)
        fi = int(0.4 * SR); fo = int(2.0 * SR)
        gs[:fi] *= np.linspace(0, 1, fi); gs[-fo:] *= np.linspace(1, 0, fo) ** 1.5
        out += m * gs[:, None]
    if cfg.get("sfx", True):
        wd = cfg.get("whoosh_d", 0.6); w = FX.whoosh(wd)
        for si in sorted(MOM):
            if si > 0: put(w, seg_start_out(si) - wd / 2, cfg.get("whoosh_gain", 0.32))
        im = FX.impact()
        if cfg.get("hit_sfx"):              # amostra externa (ex. sfx/bah.wav) no lugar do boom
            im = load_sfx(cfg["hit_sfx"])
        rep_rows = []
        for h, hs, hg in hit_list():
            to = out_time(h)
            if to is None:
                print(f"AVISO: hit em {h:.2f} s não está em nenhum segmento do corte; som descartado")
                continue
            x = load_sfx(hs) if hs else im
            put(x, to - 0.02, hg)
            rep_rows.append((h, to, hs or cfg.get("hit_sfx") or "impacto", x, hg))
        if cfg.get("hit_report") and rep_rows: hit_report(rep_rows, speech_wav)
        for t0, *_ in cfg.get("titles", []):
            if cfg.get("title_sfx", "impact") == "impact": put(FX.impact(0.9, 4), t0, 0.3); put(FX.riser(0.8), t0 - 0.8, 0.12)
            elif cfg.get("title_sfx") == "whoosh": put(FX.whoosh(0.35), t0 - 0.17, cfg.get("whoosh_gain", 0.32))
    st = (out * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(st.tobytes())

def main():
    clean = os.path.join(work, "clean.mkv")       # vídeo final SEM legenda (alta qualidade) — permite refazer só a legenda
    subs_only = len(sys.argv) > 2 and sys.argv[2] == "subs" and os.path.exists(clean)
    if not subs_only:
        aud = os.path.join(work, "audio.wav"); adur = build_audio(aud)
        nfr = sum(b - a for a, b in SEGF)
        print(f"audio {adur:.3f}s | video {nfr / FPS:.3f}s")
        enc = subprocess.Popen([FF, "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-", "-i", aud,
                                "-c:v", "libx264", "-preset", "medium", "-crf", "10", "-pix_fmt", "yuv420p",
                                "-c:a", "pcm_s16le", clean], stdin=subprocess.PIPE)
        render_video(enc.stdin); enc.stdin.close(); enc.wait()
    ass = os.path.join(work, "caps.ass"); ticks = write_ass(ass)
    ass_f = ass.replace("\\", "/").replace(":", "\\:")
    dur = sum(b - a for a, b in SEGF) / FPS
    tw = os.path.join(work, "ticks.wav")
    if cfg.get("music") or cfg.get("hits") or MOM: fx_wav(tw, ticks, dur, os.path.join(work, "audio.wav"))
    else: tick_wav(tw, ticks, dur)
    print(f"tics: {len(ticks)}")
    tp_f = ""
    if cfg.get("tp"):     # limitador de true peak (opcional): "tp": true = -1.5 dBTP, ou um valor em dB (ex. -1.0)
        tp = -1.5 if cfg["tp"] is True else float(cfg["tp"])
        if not -24 <= tp < 0: raise SystemExit(f'"tp" deve ser negativo, em dB (ex. -1.5); veio {tp}')
        tp_f = f",aresample=192000,alimiter=limit={10 ** (tp / 20):.4f}:level=false:attack=3:release=60:latency=1,aresample=48000"
    r = subprocess.run([FF, "-hide_banner", "-v", "error", "-y", "-i", clean, "-i", tw,
                        "-filter_complex", f"[0:v]subtitles='{ass_f}':fontsdir='C\\:/Windows/Fonts'[v];"
                        "[0:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[sp];"
                        f"[sp][1:a]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95:level=false:latency=1{tp_f}[a]",
                        "-map", "[v]", "-map", "[a]",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", cfg["out"]])
    if r.returncode: raise SystemExit("falha ao gerar o arquivo final")
    print("OK", cfg["out"], flush=True)
    if cfg.get("check"):   # revisão pós-render (opcional): só avisa, nunca falha o render
        try:
            subprocess.run([sys.executable, os.path.join(HERE, "scripts", "check_render.py"), sys.argv[1],
                            "--json", os.path.join(work, "check.json")], env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=300)
        except Exception as ex: print("check: não foi possível revisar:", ex)

main()
