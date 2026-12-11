import json, os, sys, glob, site

# make pip-installed CUDA DLLs (cublas/cudnn) discoverable
for sp in site.getsitepackages():
    for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel

import argparse
DEF_PROMPT = "PodDelas podcast especial de 15 anos da Tata Estaniecki. Conversa descontraída, risadas."
ap = argparse.ArgumentParser(description="Transcreve wav 16k com tempos por palavra")
ap.add_argument("wav"); ap.add_argument("out"); ap.add_argument("offset", type=float)
ap.add_argument("--prompt", default=DEF_PROMPT, help='initial_prompt do whisper; "" = nenhum. Sem a opção, usa o texto antigo (especial da Tata)')
a = ap.parse_args()
wav, out, offset, prompt = a.wav, a.out, a.offset, (a.prompt.strip() or None)
try:
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
except Exception as e:
    print("CUDA failed, using CPU:", e)
    model = WhisperModel("medium", device="cpu", compute_type="int8")

import wave, numpy as np
with wave.open(wav) as wf:
    audio = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
segs, info = model.transcribe(audio, language="pt", word_timestamps=True, vad_filter=True,
                              initial_prompt=prompt)
words = []
for s in segs:
    for w in s.words:
        words.append({"w": w.word.strip(), "s": round(w.start + offset, 3), "e": round(w.end + offset, 3)})
    print(f"[{s.start+offset:8.2f}-{s.end+offset:8.2f}] {s.text}")
json.dump(words, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
