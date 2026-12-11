"""Trilha + efeitos sintetizados (sem direitos autorais) para os cortes.
music_bed(): lo-fi suave (pad, piano elétrico, baixo, bateria leve) com reverb.
whoosh(), impact(), riser(): efeitos de transição/ênfase.
Tudo em float32 estéreo, 48 kHz."""
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

SR = 48000

def _lp(x, fc, order=2):
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x, axis=0)

def _hp(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x, axis=0)

def _bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x, axis=0)

def _f(m):  # midi -> Hz
    return 440.0 * 2 ** ((m - 69) / 12)

def _reverb(x, secs=1.6, seed=3):
    rng = np.random.default_rng(seed)
    n = int(secs * SR); t = np.arange(n) / SR
    ir = np.stack([rng.standard_normal(n), rng.standard_normal(n)], 1) * np.exp(-t / (secs / 5))[:, None]
    ir = _lp(ir, 6000); ir /= np.sqrt((ir ** 2).sum(0))
    return np.stack([fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in range(2)], 1)

def music_bed(dur, bpm=94, seed=11):
    rng = np.random.default_rng(seed)
    n = int(dur * SR) + SR
    beat = 60 / bpm; bar = 4 * beat
    # Fmaj7 - G6 - Em7 - Am7 (clima leve, "storytelling")
    chords = [[53, 57, 60, 64], [55, 59, 62, 64], [52, 55, 59, 62], [57, 60, 64, 67]]
    roots = [41, 43, 40, 45]
    pad = np.zeros((n, 2)); keys = np.zeros((n, 2)); bass = np.zeros(n); drums = np.zeros((n, 2))
    nb = int(dur / bar) + 2
    for b in range(nb):
        ch = chords[b % 4]; t0 = b * bar
        i0 = int(t0 * SR); L = int((bar + 1.2) * SR)
        if i0 >= n: break
        L = min(L, n - i0); t = np.arange(L) / SR
        env = np.minimum(t / 0.6, 1) * np.where(t < bar, 1, np.exp(-(t - bar) / 0.4))
        for k, m in enumerate(ch):
            for c, det in ((0, -0.08), (1, 0.08)):
                fq = _f(m) * 2 ** (det / 12)
                pad[i0:i0 + L, c] += env * (np.sin(2 * np.pi * fq * t) + 0.25 * np.sin(4 * np.pi * fq * t + k)) * 0.11
        # piano elétrico: arpejo em colcheias, 1 oitava acima
        arp = [ch[0] + 12, ch[2] + 12, ch[1] + 12, ch[3] + 12, ch[2] + 12, ch[1] + 12, ch[3] + 12, ch[2]]
        for e in range(8):
            if rng.random() < 0.18: continue
            ti = t0 + e * beat / 2 + rng.normal(0, 0.006)
            j0 = int(ti * SR); Lk = int(0.9 * SR)
            if j0 < 0 or j0 + Lk > n: continue
            tk = np.arange(Lk) / SR; fq = _f(arp[e])
            v = (0.5 + 0.25 * rng.random()) * np.exp(-tk / 0.32)
            s = v * (np.sin(2 * np.pi * fq * tk) + 0.35 * np.sin(4 * np.pi * fq * tk) * np.exp(-tk / 0.08)
                     + 0.12 * np.sin(6 * np.pi * fq * tk) * np.exp(-tk / 0.04))
            pan = 0.5 + 0.35 * np.sin(e)
            keys[j0:j0 + Lk, 0] += s * (1 - pan) * 0.16; keys[j0:j0 + Lk, 1] += s * pan * 0.16
        # baixo
        for bt, lenb in ((0, 1.5), (2.5, 1.2)):
            j0 = int((t0 + bt * beat) * SR); Lb = int(lenb * beat * SR)
            if j0 + Lb > n: continue
            tb = np.arange(Lb) / SR; fq = _f(roots[b % 4])
            bass[j0:j0 + Lb] += (np.sin(2 * np.pi * fq * tb) + 0.2 * np.sin(4 * np.pi * fq * tb)) * \
                np.minimum(tb / 0.01, 1) * np.exp(-tb / 0.6) * 0.32
        # bateria leve
        for q in range(4):
            tq = t0 + q * beat
            if q in (0, 2) or (q == 3 and b % 2):   # bumbo
                tt = tq + (beat / 2 if q == 3 else 0)
                j0 = int(tt * SR); Lq = int(0.35 * SR)
                if j0 + Lq <= n:
                    tk = np.arange(Lq) / SR
                    ph = 2 * np.pi * np.cumsum(45 + 80 * np.exp(-tk / 0.03)) / SR
                    drums[j0:j0 + Lq] += (np.sin(ph) * np.exp(-tk / 0.12) * 0.55)[:, None]
            if q in (1, 3):   # "snap"
                j0 = int(tq * SR); Lq = int(0.2 * SR)
                if j0 + Lq <= n:
                    tk = np.arange(Lq) / SR
                    nz = _bp(rng.standard_normal(Lq), 1200, 6000) * np.exp(-tk / 0.05) * 0.22
                    drums[j0:j0 + Lq] += np.stack([nz * 0.9, nz], 1)
            for h in range(2):   # chimbal
                j0 = int((tq + h * beat / 2 + rng.normal(0, 0.004)) * SR); Lq = int(0.06 * SR)
                if 0 <= j0 and j0 + Lq <= n:
                    tk = np.arange(Lq) / SR
                    nz = _hp(rng.standard_normal(Lq), 7000) * np.exp(-tk / 0.012) * (0.06 if h else 0.09)
                    drums[j0:j0 + Lq] += np.stack([nz, nz * 0.7], 1)
    pad = _lp(pad, 2500)
    wet = _reverb(pad + keys)
    mix = 0.75 * (pad + keys) + 0.45 * wet + bass[:, None] + 0.8 * _lp(drums, 9000)
    mix = _hp(mix, 30)
    mix = np.tanh(mix * 1.2) / np.tanh(1.2)
    mix /= np.abs(mix).max() + 1e-9
    return mix[:int(dur * SR)].astype(np.float32)

def whoosh(d=0.55, seed=5):
    """ruído com filtro varrendo e envelope sobe/desce; pico no meio (alinhar o meio no corte)"""
    rng = np.random.default_rng(seed)
    n = int(d * SR); t = np.linspace(0, 1, n)
    x = rng.standard_normal((n, 2))
    X = np.fft.rfft(x, axis=0)
    # varredura tempo-frequência via blocos
    out = np.zeros_like(x); B = 1024; hop = 512; win = np.hanning(B)[:, None]
    for i in range(0, n - B, hop):
        seg = x[i:i + B] * win
        S = np.fft.rfft(seg, axis=0)
        fr = np.fft.rfftfreq(B, 1 / SR)
        p = (i + B / 2) / n
        fc = 300 * (12000 / 300) ** (np.sin(np.pi * p) ** 1.5)
        g = np.exp(-0.5 * (np.log(fr + 1) - np.log(fc)) ** 2 / 0.7 ** 2)[:, None]
        out[i:i + B] += np.fft.irfft(S * g, n=B, axis=0) * win
    env = np.sin(np.pi * t) ** 2.2
    out *= env[:, None]
    out[:, 0] *= np.linspace(1.2, 0.8, n); out[:, 1] *= np.linspace(0.8, 1.2, n)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)

def impact(d=1.3, seed=9):
    """'boom' cinematográfico grave + transiente"""
    rng = np.random.default_rng(seed)
    n = int(d * SR); t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(38 + 70 * np.exp(-t / 0.06)) / SR
    sub = np.sin(ph) * np.exp(-t / 0.45)
    nz = _lp(rng.standard_normal(n), 2500) * np.exp(-t / 0.05) * 0.5
    x = np.tanh(1.8 * (sub + nz))
    x = np.stack([x, x], 1)
    x = 0.8 * x + 0.35 * _reverb(x, 2.0, seed)
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)

def riser(d=1.2, seed=13):
    rng = np.random.default_rng(seed)
    n = int(d * SR); t = np.linspace(0, 1, n)
    x = _hp(rng.standard_normal((n, 2)), 2000) * (t ** 2.5)[:, None]
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)

def pop(seed=2):
    """'pop' curto e macio (bolha) — alternativa ao tic"""
    n = int(0.09 * SR); t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(500 + 900 * np.exp(-t / 0.012)) / SR
    x = np.sin(ph) * np.exp(-t / 0.025) * np.minimum(t / 0.002, 1)
    return np.stack([x, x], 1).astype(np.float32)
