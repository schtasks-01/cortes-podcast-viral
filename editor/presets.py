"""Presets nomeados de estilo para o cut_editor.

Uso na config:  "preset": "compilado_rapido"   ou   "preset": ["corte_poddelas", "outro"]
Os presets são lidos de editor-tools/presets/<nome>.json e aplicados em ordem;
chaves da própria config SEMPRE vencem o preset. Chaves que começam com "_" são comentário.

CLI:  python presets.py            -> lista os presets
      python presets.py <cfg.json> -> mostra a config final mesclada (sem render)
"""
import json, os, sys

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")


def load(name):
    p = os.path.join(DIR, name if name.endswith(".json") else name + ".json")
    if not os.path.exists(p):
        raise SystemExit(f"preset não encontrado: {name} (procurei em {DIR}); disponíveis: {', '.join(names())}")
    d = json.load(open(p, encoding="utf-8"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def names():
    return sorted(f[:-5] for f in os.listdir(DIR) if f.endswith(".json")) if os.path.isdir(DIR) else []


def apply(cfg):
    """Mescla os presets em cfg (in-place). Devolve a lista de chaves que vieram do preset."""
    pr = cfg.get("preset")
    if not pr:
        return []
    merged = {}
    for n in ([pr] if isinstance(pr, str) else pr):
        merged.update(load(n))
    added = [k for k in merged if k not in cfg]
    for k in added:
        cfg[k] = merged[k]
    return added


if __name__ == "__main__":
    if len(sys.argv) < 2:
        for n in names():
            print(n, "-", json.load(open(os.path.join(DIR, n + ".json"), encoding="utf-8")).get("_doc", ""))
    else:
        c = json.load(open(sys.argv[1], encoding="utf-8"))
        a = apply(c)
        print("do preset:", a)
        print(json.dumps({k: v for k, v in c.items() if k not in ("segments", "ticks", "titles", "fix", "force", "focus")}, ensure_ascii=False, indent=1))
