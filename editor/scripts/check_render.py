"""Revisão automática pós-render (só lê arquivos, não altera nada).

uso: python scripts/check_render.py <cfg.json> [out.mp4] [--json saida.json]

Checa:
  1. duração do vídeo vs áudio (A/V drift) e vs soma dos segmentos esperada
  2. loudness integrado (LUFS, alvo TikTok ~ -14) e true peak
  3. palavras cortadas no início/fim de cada segmento (borda caindo no meio de uma palavra)
A cfg passa pelo mesmo preset + tighten do cut_editor, então os segmentos checados são os renderizados.
Com "check_speaker": true na cfg (desligado por padrão) também avisa quando o rosto mostrado não é o de quem fala (check_speaker.py).
"""
import glob, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def ff_bin(name):
    pat = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages",
                       "Gyan.FFmpeg*", "ffmpeg-*", "bin", name + ".exe")
    hits = glob.glob(pat)
    return hits[0] if hits else name


def stream_durations(path):
    r = subprocess.run([ff_bin("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,duration",
                        "-of", "json", path], capture_output=True, text=True, encoding="utf-8", errors="replace")
    d = {}
    for s in json.loads(r.stdout or "{}").get("streams", []):
        if s.get("duration"): d.setdefault(s["codec_type"], float(s["duration"]))
    return d


def loudness(path):
    r = subprocess.run([ff_bin("ffmpeg"), "-hide_banner", "-nostats", "-i", path, "-vn",
                        "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = r.stderr[r.stderr.rfind("Summary:"):]
    i = re.search(r"I:\s*(-?[\d.]+) LUFS", txt)
    p = re.search(r"Peak:\s*(-?[\d.]+) dBFS", txt)
    return (float(i.group(1)) if i else None, float(p.group(1)) if p else None)


def cut_words(segments, words, min_frac=0.25):
    """Bordas que caem dentro de uma palavra, cortando pelo menos min_frac dela."""
    probs = []
    for si, (a, b) in enumerate(segments):
        for edge, t in (("início", a), ("fim", b)):
            for w in words:
                if w["s"] < t < w["e"]:
                    L = max(w["e"] - w["s"], 1e-3)
                    lost = (t - w["s"]) if edge == "início" else (w["e"] - t)
                    if lost / L >= min_frac:
                        # sugestão: incluir a palavra inteira ou tirá-la inteira
                        inc, exc = (w["s"], w["e"]) if edge == "início" else (w["e"], w["s"])
                        near = inc if abs(t - inc) <= abs(t - exc) else exc
                        probs.append({"seg": si, "borda": edge, "t": round(t, 2), "palavra": w["w"],
                                      "w_s": w["s"], "w_e": w["e"], "perdido": round(lost / L, 2),
                                      "incluir_em": round(inc, 2), "tirar_em": round(exc, 2), "sugestao": round(near, 2)})
    return probs


def main():
    args = sys.argv[1:]
    jout = None
    if "--json" in args:
        k = args.index("--json"); jout = args[k + 1]; del args[k:k + 2]
    cfg = json.load(open(args[0], encoding="utf-8"))
    out = args[1] if len(args) > 1 else cfg["out"]
    words = json.load(open(cfg["words"], encoding="utf-8"))
    if cfg.get("preset"):
        from presets import apply as ap; ap(cfg)
    if cfg.get("tighten"):
        from tighten import apply_to_cfg; apply_to_cfg(cfg, words)
    segs = cfg["segments"]
    rep = {"out": out, "avisos": []}
    W = rep["avisos"]

    d = stream_durations(out)
    v, a = d.get("video"), d.get("audio")
    exp = sum(b - x for x, b in segs)
    rep.update(video_s=v, audio_s=a, esperado_s=round(exp, 3))
    print(f"duração: vídeo {v} s | áudio {a} s | esperado (soma segmentos) {exp:.2f} s")
    if v is None or a is None: W.append("falta stream de vídeo ou áudio")
    else:
        if abs(v - a) > 0.12: W.append(f"vídeo e áudio diferem {v - a:+.3f} s")
        if abs(v - exp) > 0.25: W.append(f"vídeo difere da soma dos segmentos em {v - exp:+.2f} s")

    lufs, peak = loudness(out)
    rep.update(lufs=lufs, true_peak=peak)
    print(f"loudness: {lufs} LUFS | true peak {peak} dBFS (alvo ~ -14 LUFS, pico <= -1)")
    if lufs is not None and not (-16.5 <= lufs <= -11.5): W.append(f"loudness {lufs} LUFS fora de -16,5..-11,5")
    if peak is not None and peak > -0.5: W.append(f"true peak {peak} dBFS (risco de clipping)")

    cw = cut_words(segs, words)
    rep["palavras_cortadas"] = cw
    for p in cw:
        W.append(f"seg {p['seg']} {p['borda']} em {p['t']} s corta '{p['palavra']}' "
                 f"({p['w_s']}-{p['w_e']}, {int(p['perdido'] * 100)}% perdido) -> incluir: {p['incluir_em']} | tirar: {p['tirar_em']} "
                 f"(mais perto: {p['sugestao']})")

    if cfg.get("check_speaker"):
        sys.path.insert(0, os.path.join(HERE, "scripts"))
        from check_speaker import check as check_sp
        try:
            L = lambda n: json.load(open(os.path.join(cfg["work"], n), encoding="utf-8"))
            reg = L("asd.json"); reg = [reg] if isinstance(reg, dict) else reg
            dur, bad = check_sp(cfg, words, reg, L("labels.json"))
            rep["fala_por_tipo"] = {k: round(x, 2) for k, x in dur.items()}; rep["locutor"] = bad
            for r in bad:
                W.append(f"{r['tipo']}: o rosto mostrado não confere com quem fala no corte {r['corte_s']} s ({r['dur']} s): '{r['texto'][:60]}'")
        except (OSError, SystemExit) as e: W.append(f"check_speaker não rodou: {e}")

    print(f"\n{len(W)} aviso(s):" if W else "\nOK: nenhum aviso.")
    for x in W: print("  -", x)
    if jout: json.dump(rep, open(jout, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 1 if W else 0


if __name__ == "__main__":
    sys.exit(main())
