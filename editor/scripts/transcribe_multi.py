"""Transcreve vários trechos do vídeo com um único carregamento do modelo.
uso: python transcribe_multi.py <src> <outdir> nome:ini:fim [nome:ini:fim ...]
"""
import json, os, sys, glob, site, subprocess, wave
import numpy as np
for sp in site.getsitepackages():
    for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
        os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
src, outdir = sys.argv[1], sys.argv[2]
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
for spec in sys.argv[3:]:
    name, a, b = spec.split(":"); a, b = float(a), float(b)
    wav = os.path.join(outdir, name + ".wav")
    subprocess.run([FF, "-v", "error", "-y", "-ss", str(a), "-t", str(b - a), "-i", src, "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    with wave.open(wav) as wf:
        audio = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
    noprompt = os.environ.get("NOPROMPT") == "1"
    segs, _ = model.transcribe(audio, language="pt", word_timestamps=True, condition_on_previous_text=False,
                               no_speech_threshold=0.9, log_prob_threshold=-2.0,
                               initial_prompt=None if noprompt else "Podcast PodDelas com Tatá, Bianca Olivo e Letícia Stuchi.")
    words, lines = [], []
    for s in segs:
        for w in s.words:
            words.append({"w": w.word.strip(), "s": round(w.start + a, 3), "e": round(w.end + a, 3)})
        lines.append(f"[{s.start + a:8.2f}-{s.end + a:8.2f}] {s.text}")
    json.dump(words, open(os.path.join(outdir, name + "_words.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(outdir, name + "_lines.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("==", name); print("\n".join(lines), flush=True)
