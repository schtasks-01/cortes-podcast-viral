"""Quem fala em cada instante, a partir do asd.json do cut_editor (só lê).

Os ids de rosto só valem dentro do MESMO plano (a cada corte de câmera o rosto ganha outro id),
então só dá para comparar dois instantes sem corte de câmera entre eles; fora disso -> None (não sei).
"""
import bisect, json, os

ON, OFF = 0.3, -0.5       # score médio: >= ON fala em quadro; todos <= OFF = voz fora de quadro
MARGIN = 1.5              # vantagem mínima sobre o 2º rosto (na troca de turno os dois empatam e o ASD oscila)


class SpeakerMap:
    def __init__(self, regions, exclude=None):
        if isinstance(regions, dict): regions = [regions]
        rows, cuts = [], []
        for ri, r in enumerate(regions):
            fps = r.get("fps", 25)
            for k, fr in enumerate(r["frames"]):
                fs = [(f["id"] + 100000 * ri, f["score"]) for f in fr
                      if not (exclude and f["x"] > exclude[0] and f["y"] > exclude[1])]
                rows.append((r["t0"] + k / fps, fs))
            cuts += r["cuts"]
        rows.sort(key=lambda x: x[0])
        self.t = [x[0] for x in rows]; self.f = [x[1] for x in rows]
        self.cuts = sorted(set(cuts))

    def same_shot(self, t0, t1):
        a, b = min(t0, t1), max(t0, t1)
        return not any(a < c <= b for c in self.cuts)

    def speaker(self, t0, t1):
        """id do rosto que fala em [t0, t1], "off" (ninguém em quadro fala) ou None (incerto/sem dados)."""
        i, j = bisect.bisect_left(self.t, t0 - 1e-6), bisect.bisect_right(self.t, t1 + 1e-6)
        if j <= i: j = min(i + 1, len(self.t))
        # fora do que o ASD analisou
        if i >= len(self.t) or self.t[i] > t0 + 0.06 or self.t[j - 1] < t1 - 0.12: return None
        sc, seen = {}, 0
        for k in range(i, j):
            if self.f[k]: seen += 1
            for tid, v in self.f[k]: sc.setdefault(tid, []).append(v)
        if seen < 0.6 * (j - i): return None
        sc = {tid: sum(v) / len(v) for tid, v in sc.items() if len(v) >= 0.6 * (j - i)}
        if not sc: return None
        best = max(sc, key=sc.get)
        if any(sc[best] - v < MARGIN for t, v in sc.items() if t != best and v > OFF): return None   # empate
        if sc[best] >= ON: return best
        return "off" if sc[best] <= OFF else None

    def differ(self, kept, cut, reach=1.5, win=0.5):
        """True só se tiver certeza de que a palavra cortada `cut` é de outra pessoa.
        kept = palavras mantidas, da mais perto da borda para a mais longe; vale a 1ª com locutor certo
        a até `reach` s e no mesmo plano. O locutor de `cut` é lido em pelo menos `win` s, para fora do corte."""
        after = cut["s"] >= kept[0]["s"]
        c0, c1 = (cut["s"], max(cut["e"], cut["s"] + win)) if after else (min(cut["s"], cut["e"] - win), cut["e"])
        b = self.speaker(c0, c1)
        if b is None: return False
        for w in kept:
            if (cut["s"] - w["e"] if after else w["s"] - cut["e"]) > reach: break
            if not self.same_shot(min(w["s"], c0), max(w["e"], c1)): break
            a = self.speaker(w["s"], w["e"])
            if a is not None: return a != b
        return False


def load(path, exclude=None):
    if not os.path.exists(path): return None
    with open(path, encoding="utf-8") as f: return SpeakerMap(json.load(f), exclude)
