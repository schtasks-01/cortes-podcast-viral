"""Confere se a legenda aparece sobre o rosto de quem está falando (item 5). Só lê arquivos; não altera nada.

uso: python scripts/check_speaker.py <cfg.json> [--min 0.4] [--json saida.json]

Precisa do asd.json e do labels.json que o cut_editor deixa em cfg["work"]. Para cada palavra dos segmentos:
  certo     = o rosto enquadrado é o de quem fala            grupo = plano com mais de uma pessoa no quadro
  outro     = quem fala está na imagem original, mas o corte mostra OUTRA pessoa  -> AVISO
  fora      = ninguém visível na imagem original fala (a câmera do podcast está em quem escuta); só informa
  reacao    = trecho de "react" (cutaway de propósito); AVISO só se a pessoa mostrada for quem fala
  incerto   = o ASD não dá certeza (ou "focus" manual / sem rosto / intervalo sem análise)
O locutor vem do MESMO Light-ASD que escolhe o enquadramento: erro do ASD que engana os dois não aparece aqui.
Não reproduz o amortecimento da câmera nem o recorte do "avoid_*"; só qual rosto é o alvo.
"""
import bisect, json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from speaker_map import SpeakerMap
BASE_H, OW, Z_GROUP_MIN = 1080.0, 1080, 1.08


class Framing:
    """Repete a escolha de rosto do target() do cut_editor (sem renderizar)."""
    def __init__(self, cfg, regions, lab):
        self.oh = cfg.get("out_h", 1350); self.focus = cfg.get("focus", []); self.react = cfg.get("react", [])
        ex = cfg.get("exclude"); rows = []
        for ri, r in enumerate(regions):
            for k, fr in enumerate(r["frames"]):
                rows.append((r["t0"] + k / 25, [dict(f, id=f["id"] + 100000 * ri) for f in fr]))
        o = np.argsort([x[0] for x in rows])           # mesma ordenação do cut_editor (labels.json segue ela)
        self.t = [rows[i][0] for i in o]; self.f = [rows[i][1] for i in o]
        if ex: self.f = [[f for f in fr if not (f["x"] > ex[0] and f["y"] > ex[1])] for fr in self.f]
        if len(lab) != len(self.t): raise SystemExit(f"labels.json ({len(lab)}) não bate com asd.json ({len(self.t)}): rode 'cut_editor.py <cfg> labels'")
        self.lab = lab; h = defaultdict(list); self.sm = {}
        for k, fr in enumerate(self.f):
            for f in fr: h[f["id"]].append((k, f["score"]))
        for tid, arr in h.items():
            s = np.convolve(np.pad([b for _, b in arr], 12, mode="edge"), np.ones(25) / 25, mode="valid")
            for (k, _), v in zip(arr, s): self.sm[(tid, k)] = float(v)

    def at(self, t):
        """("id", rosto) | ("grupo", None) | ("react", rosto) | ("nada", None)"""
        if any(a <= t < b for a, b, *_ in self.focus): return "nada", None
        k = bisect.bisect_left(self.t, t)
        if k >= len(self.t): k = len(self.t) - 1
        elif k > 0 and abs(self.t[k - 1] - t) < abs(self.t[k] - t): k -= 1
        fr = self.f[k]
        if abs(self.t[k] - t) > 0.1 or not fr: return "nada", None
        for a, b, x in self.react:
            if a <= t < b:
                f = min(fr, key=lambda q: abs(q["x"] - x))
                if abs(f["x"] - x) < 220: return "react", f["id"]
        f = next((x for x in fr if x["id"] == self.lab[k]), None)
        if f is None and len(fr) == 1: f = fr[0]
        if f is None:
            xs = [x["x"] for x in fr]
            if max(xs) - min(xs) + 6 * max(x["s"] for x in fr) > BASE_H * OW / self.oh / Z_GROUP_MIN:
                f = max(fr, key=lambda x: self.sm.get((x["id"], k), x["score"]))
        return ("id", f["id"]) if f is not None else ("grupo", None)

    def over(self, a, b):
        c = defaultdict(int); n = 5
        for q in range(n): c[self.at(a + (b - a) * (q + 0.5) / n)] += 1
        best = max(c, key=c.get)
        return best if c[best] >= 3 else ("nada", None)   # trocou de plano no meio da palavra


def classify(kind, shown, sp):
    if kind == "nada" or (kind != "grupo" and sp is None): return "incerto"
    if kind == "react": return "reacao_errada" if sp == shown else "reacao"
    if sp == "off": return "fora"
    if kind == "grupo": return "grupo"
    return "certo" if sp == shown else "outro"


def check(cfg, words, regions, lab, min_s=0.4):
    sm, fm = SpeakerMap(regions, cfg.get("exclude")), Framing(cfg, regions, lab)
    dur, runs, out_t = defaultdict(float), [], 0.0
    for si, (a, b) in enumerate(cfg["segments"]):
        last = None
        for w in sorted((w for w in words if w["s"] < b and w["e"] > a), key=lambda w: w["s"]):
            s, e = max(w["s"], a), min(w["e"], b)
            if e - s < 0.04: continue
            kind, shown = fm.over(s, e)
            st = classify(kind, shown, sm.speaker(s, e)); dur[st] += e - s
            if last and last["tipo"] == st and s - last["fim"] < 0.6:
                last["fim"] = e; last["texto"] += " " + w["w"].strip(); last["dur"] += e - s
            else:
                last = {"seg": si, "tipo": st, "ini": s, "fim": e, "dur": e - s, "texto": w["w"].strip(), "corte_s": round(out_t + s - a, 2)}
                runs.append(last)
        out_t += b - a
    for r in runs:
        for k in ("ini", "fim", "dur"): r[k] = round(r[k], 2)
    return dict(dur), [r for r in runs if r["tipo"] in ("outro", "reacao_errada") and r["dur"] >= min_s]


def main():
    args = sys.argv[1:]; opt = {}
    for o in ("--min", "--json"):
        if o in args: k = args.index(o); opt[o] = args[k + 1]; del args[k:k + 2]
    cfg = json.load(open(args[0], encoding="utf-8")); words = json.load(open(cfg["words"], encoding="utf-8"))
    if cfg.get("preset"):
        from presets import apply as ap; ap(cfg)
    if cfg.get("tighten"):
        from tighten import apply_to_cfg; apply_to_cfg(cfg, words)
    L = lambda n: json.load(open(os.path.join(cfg["work"], n), encoding="utf-8"))
    reg = L("asd.json"); reg = [reg] if isinstance(reg, dict) else reg
    dur, bad = check(cfg, words, reg, L("labels.json"), float(opt.get("--min", 0.4)))
    tot = sum(dur.values()) or 1
    print("fala por tipo: " + " | ".join(f"{k} {v:.1f}s ({100 * v / tot:.0f}%)" for k, v in sorted(dur.items(), key=lambda x: -x[1])))
    print(f"{len(bad)} aviso(s):" if bad else "OK: nenhum aviso.")
    for r in bad:
        print(f"  - {r['tipo']} no corte {r['corte_s']} s (fonte {r['ini']}-{r['fim']}, seg {r['seg']}, {r['dur']} s): \"{r['texto'][:80]}\"")
    if "--json" in opt: json.dump({"dur": dur, "avisos": bad}, open(opt["--json"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
