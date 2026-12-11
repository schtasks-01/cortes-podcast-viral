"""Gera um LUT 3D (.cube) de correção de cor suave para um episódio.
uso: python make_grade.py saida.cube [chave=valor ...]
 bp=R,G,B  ponto preto medido    wp=R,G,B  ponto branco medido
 out_b / out_w  destino do preto / branco (R,G,B)    s  força da curva S    gamma   vib  vibração
 1) níveis por canal (tira o véu e a cor do preto/branco)  2) meio-tom  3) curva S
 4) vibração: realça o que está apagado, poupa pele e o que já é saturado
"""
import sys
import numpy as np

P = {"bp": (20, 13, 14), "wp": (238, 231, 226), "out_b": (4, 4, 5), "out_w": (247, 244, 240), "s": 0.16, "gamma": 1.06, "vib": 0.22, "protect": 0.65}
for kv in sys.argv[2:]:
    k, v = kv.split("=")
    P[k] = tuple(float(x) for x in v.split(",")) if "," in v else float(v)

def grade(rgb):
    """rgb float 0..1 (N,3)"""
    bp, wp, ob, ow = (np.array(P[k], float) / 255 for k in ("bp", "wp", "out_b", "out_w"))
    x = (rgb - bp) / (wp - bp) * (ow - ob) + ob
    hi = 0.93                                    # ombro suave: branco não estoura
    x = np.where(x > hi, hi + (1 - hi) * np.tanh((x - hi) / (1 - hi) * 0.8), x)
    x = np.clip(x, 0, 1)
    x = x ** (1 / P["gamma"])
    sm = x * x * (3 - 2 * x)                     # curva S
    x = x + P["s"] * (sm - x)
    L = (x * [0.2126, 0.7152, 0.0722]).sum(1, keepdims=True)
    mx, mn = x.max(1, keepdims=True), x.min(1, keepdims=True)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    r, g, b = x[:, :1], x[:, 1:2], x[:, 2:]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    d = np.abs((hue - 22 + 180) % 360 - 180)     # distância do matiz de pele (~22°)
    skin = np.exp(-(d / 16) ** 2) * np.exp(-((sat - 0.35) / 0.22) ** 2)
    k = P["vib"] * (1 - sat) ** 1.2 * np.clip(sat * 8, 0, 1) * (1 - P["protect"] * skin)
    x = L + (x - L) * (1 + k)
    return np.clip(x, 0, 1)

if __name__ == "__main__":
    N = 33
    g = np.linspace(0, 1, N)
    B, G, R = np.meshgrid(g, g, g, indexing="ij")
    y = grade(np.stack([R.ravel(), G.ravel(), B.ravel()], 1))
    with open(sys.argv[1], "w") as f:
        f.write(f"LUT_3D_SIZE {N}\n")
        for r in y: f.write("%.6f %.6f %.6f\n" % tuple(r))
    print("ok", sys.argv[1], P)
