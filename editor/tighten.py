"""Corte automático de pausas ("tighten").

Divide cada segmento [ini, fim] em sub-segmentos sempre que o silêncio entre
duas palavras consecutivas passar de `gap` s. Cada sub-segmento começa `pad` s
antes da 1ª palavra e termina `pad` s depois da última (sem sair do segmento
original). Retorna também o mapa índice_original -> índice do 1º sub-segmento,
para remapear "moments" na config.

Uso no cut_editor (desligado por padrão):
  "tighten": true            -> gap 0.3, pad 0.08
  "tighten": {"gap": 0.35, "pad": 0.1, "min_len": 0.25, "skip": [0, 3]}
     skip = índices de segmento que NÃO devem ser apertados (ex. gancho)
  "tighten": {"gaps": {"0": 0.8}}  -> gap próprio por segmento (modo "só pausas longas" p/ gancho)
  "tighten": {"asd": true}   -> usa o asd.json do "work" (speaker_map.py) para não começar/terminar
     um segmento com um pedaço cortado da fala de OUTRA pessoa. Só mexe quando a borda corta uma
     palavra e o ASD tem certeza da troca de locutor no mesmo plano; risada/silêncio ficam como estão.
     O asd.json precisa cobrir os segmentos ORIGINAIS; se não existir, o cut_editor calcula antes.

Teste isolado:
  python tighten.py <cfg.json> [--gap 0.3] [--pad 0.08]
"""
import json, os, sys


def trim_other_voice(segments, words, spk, pad=0.08, min_len=0.25, skip=(), tol=0.02):
    """Recua a borda que corta uma palavra de outra pessoa. Devolve (segmentos, lista de mudanças)."""
    words = sorted((w for w in words if w.get("e", 0) > w.get("s", 0)), key=lambda w: w["s"])
    out, log = [], []
    for si, (a, b) in enumerate(segments):
        na, nb = a, b
        ws = [w for w in words if w["e"] > a and w["s"] < b]
        if si not in skip and len(ws) >= 2:
            p, w = ws[-2], ws[-1]
            if w["e"] > b + tol and spk.differ(ws[-2::-1], w):
                nb = max(p["e"], min(w["s"] - 0.02, p["e"] + pad))
            p, w = ws[0], ws[1]
            if p["s"] < a - tol and spk.differ(ws[1:], p):
                na = min(w["s"], max(p["e"] + 0.02, w["s"] - pad))
            na, nb = round(max(a, na), 3), round(min(b, nb), 3)
            if nb - na < min_len: na, nb = a, b
            if na != a: log.append({"seg": si, "borda": "início", "de": a, "para": na, "palavra": ws[0]["w"].strip()})
            if nb != b: log.append({"seg": si, "borda": "fim", "de": b, "para": nb, "palavra": ws[-1]["w"].strip()})
        out.append([na, nb])
    return out, log


def tighten_segments(segments, words, gap=0.3, pad=0.08, min_len=0.25, skip=(), gaps=None):
    gaps = {int(k): float(v) for k, v in (gaps or {}).items()}
    words = sorted((w for w in words if w.get("e", 0) > w.get("s", 0)), key=lambda w: w["s"])
    out, first_idx = [], []
    for si, (a, b) in enumerate(segments):
        first_idx.append(len(out))
        ws = [w for w in words if w["e"] > a and w["s"] < b]
        if si in skip or not ws:
            out.append([a, b]); continue
        groups = [[ws[0]]]
        for w in ws[1:]:
            if w["s"] - groups[-1][-1]["e"] > gaps.get(si, gap): groups.append([w])
            else: groups[-1].append(w)
        subs = []
        for k, g in enumerate(groups):
            s0 = a if k == 0 else max(a, g[0]["s"] - pad)
            s1 = b if k == len(groups) - 1 else min(b, g[-1]["e"] + pad)
            # 1º e último sub-segmento mantêm as bordas originais (o editor humano já escolheu)
            if s1 - s0 < min_len and subs:        # pedaço minúsculo: junta ao anterior
                subs[-1][1] = s1; continue
            subs.append([round(s0, 3), round(s1, 3)])
        out.extend(subs)
    return out, first_idx


def apply_to_cfg(cfg, words, spk=None):
    """Aplica cfg["tighten"] na própria cfg (segments + moments). Devolve (antes, depois) em s."""
    t = cfg.get("tighten")
    if not t: return None
    opt = t if isinstance(t, dict) else {}
    old = base = cfg["segments"]
    if opt.get("asd"):      # bordas por locutor (spk = SpeakerMap; por padrão lê <work>/asd.json)
        if spk is None and cfg.get("work"):
            from speaker_map import load
            spk = load(os.path.join(cfg["work"], "asd.json"), cfg.get("exclude"))
        if spk is None: print("tighten: asd.json não encontrado, bordas por locutor ignoradas")
        else:
            base, log = trim_other_voice(old, words, spk, opt.get("pad", 0.08), opt.get("min_len", 0.25),
                                         set(opt.get("skip", [])))
            for x in log: print("tighten/asd:", x)
    new, fi = tighten_segments(base, words, opt.get("gap", 0.3), opt.get("pad", 0.08),
                               opt.get("min_len", 0.25), set(opt.get("skip", [])), opt.get("gaps"))
    if "moments" in cfg:
        cfg["moments"] = [fi[m] for m in cfg["moments"] if 0 <= m < len(fi)]
    cfg["segments"] = new
    dur = lambda S: sum(b - a for a, b in S)
    return dur(old), dur(new)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg"); ap.add_argument("--gap", type=float, default=0.3)
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--asd", action="store_true", help="usa <work>/asd.json para as bordas")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg, encoding="utf-8"))
    W = json.load(open(cfg["words"], encoding="utf-8"))
    cfg["tighten"] = {"gap": a.gap, "pad": a.pad, "asd": a.asd}
    n0, m0 = len(cfg["segments"]), list(cfg.get("moments", []))
    d0, d1 = apply_to_cfg(cfg, W)
    print(f"segmentos {n0} -> {len(cfg['segments'])} | duração {d0:.2f}s -> {d1:.2f}s (-{d0 - d1:.2f}s)")
    if m0: print("moments", m0, "->", cfg["moments"])
