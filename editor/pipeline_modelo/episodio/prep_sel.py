"""uso: python prep_sel.py <pasta_sel>  -> gera cuts.txt (cortes de câmera) e sel16.wav (16 kHz mono) a partir de sel1080.mov
Rode depois do mksel_sync.py (e da conversão para 30 fps, se houve) e antes do make.py."""
import os, re, subprocess, sys, shutil
FF = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
B = os.path.abspath(sys.argv[1]); src = os.path.join(B, "sel1080.mov")
r = subprocess.run([FF, "-hide_banner", "-i", src, "-vf", "select='gt(scene,0.1)',showinfo", "-an", "-f", "null", "-"],
                   capture_output=True, text=True, errors="replace").stderr
c = [float(x) for x in re.findall(r"pts_time:([\d.]+)", r)]
open(os.path.join(B, "cuts.txt"), "w").write("\n".join("%.6f" % x for x in c))
print(len(c), "cortes de câmera")
subprocess.run([FF, "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", os.path.join(B, "sel16.wav")], check=True)
print("sel16.wav ok")
