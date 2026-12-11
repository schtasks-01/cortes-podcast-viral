import json, os, sys, glob, site

# make pip-installed CUDA DLLs (cublas/cudnn) discoverable
for sp in site.getsitepackages():
    for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel

wav, out, offset = sys.argv[1], sys.argv[2], float(sys.argv[3])
try:
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
except Exception as e:
    print("CUDA failed, using CPU:", e)
    model = WhisperModel("medium", device="cpu", compute_type="int8")

import wave, numpy as np
with wave.open(wav) as wf:
    audio = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
segs, info = model.transcribe(audio, language="pt", word_timestamps=True, vad_filter=False,
                              initial_prompt="Podcast PodDelas com Tatá, Bianca Olivo e Letícia Stuchi. Japão, prisão, TikTok.")
words = []
for s in segs:
    for w in s.words:
        words.append({"w": w.word.strip(), "s": round(w.start + offset, 3), "e": round(w.end + offset, 3)})
    print(f"[{s.start+offset:8.2f}-{s.end+offset:8.2f}] {s.text}")
json.dump(words, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
