import os
"""Procura quadros-relâmpago: um plano que dura <= N quadros entre dois saltos grandes de imagem.
uso: python flash_check.py video.mp4 [max_quadros=4]"""
import sys, subprocess, numpy as np
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
f = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
W, H = 72, 90
b = subprocess.run([FF, "-v", "error", "-i", f, "-vf", f"scale={W}:{H}:flags=area,crop={W}:66:0:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
A = np.frombuffer(b, np.uint8).reshape(-1, 66, W, 3).astype(np.float32)
d = np.abs(A[1:] - A[:-1]).mean((1, 2, 3))
j = [i + 1 for i in range(len(d)) if d[i] > 22]
print(f, len(A), "quadros;", len(j), "saltos")
for a, c in zip(j, j[1:]):
    if c - a <= N: print("  RELAMPAGO em %.2f s (%d quadros)" % (a / 30, c - a))
