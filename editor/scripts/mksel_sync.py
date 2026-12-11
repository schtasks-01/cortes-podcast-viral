"""Monta a seleção (sel1440.mp4 + sel1080.mov + map.json + words.json) com sincronismo EXATO.
uso: python mksel_sync.py <pasta_do_episodio> <video> <audio> <pasta_sel> <atraso_fala_ms> "[(ini,fim),...]" [lut.cube] [x,y,w,h_preto]
- cada trecho começa em um quadro exato do vídeo e o áudio é cortado nesse mesmo instante (antes a fala atrasava até 33 ms)
- atraso_fala_ms: quanto a fala já vem atrasada no episódio (medido com lip_sync.py); é descontado aqui. Use 0 se estiver certo.
"""
import sys, json, os, subprocess, math
FF = (os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or "ffmpeg")
FP = (FF[:-10] + "ffprobe.exe" if FF.endswith("ffmpeg.exe") else "ffprobe")
os.chdir(sys.argv[1]); V, AU, SD, LAG = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) / 1000
S = eval(sys.argv[6]); LUT = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else None; BOX = sys.argv[8].split(",") if len(sys.argv) > 8 else None
os.makedirs(SD, exist_ok=True)
a_, b_ = subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", V], capture_output=True, text=True).stdout.strip().strip(",").split("/")
R = f"{a_}/{b_}"; FPS = int(a_) / int(b_)
inp, fc, m, o = [], "", [], 0
seg = []
for a, b in S:
    k = math.ceil(a * FPS - 1e-6); n = round((b - a) * FPS); seg.append((k, n)); m.append([k / FPS, (k + n) / FPS, o / FPS]); o += n
for k, n in seg: inp += ["-ss", f"{max(0, (k - 0.5) / FPS):.5f}", "-t", f"{n / FPS + 1:.3f}", "-i", V]
for k, n in seg: inp += ["-ss", f"{k / FPS + LAG:.5f}", "-t", f"{n / FPS + 1:.3f}", "-i", AU]
N = len(S)
for i, (k, n) in enumerate(seg):
    fc += f"[{i}:v]setpts=PTS-STARTPTS,fps={R}:start_time=0:round=near,trim=end_frame={n},setpts=PTS-STARTPTS[v{i}];"
    fc += f"[{i + N}:a]aresample=44100:async=0,atrim=end_sample={round(n / FPS * 44100)},asetpts=PTS-STARTPTS[a{i}];"
fc += "".join(f"[v{i}][a{i}]" for i in range(N)) + f"concat=n={N}:v=1:a=1[v][a];[v]split[h0][l0];"
fc += (f"[h0]lut3d={LUT}:interp=tetrahedral,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[h];" if LUT else "[h0]format=yuv420p[h];")
fc += "[l0]scale=1920:1080:flags=lanczos" + (f",drawbox=x={BOX[0]}:y={BOX[1]}:w={BOX[2]}:h={BOX[3]}:color=black:t=fill" if BOX else "") + "[l]"
q = ["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
subprocess.run([FF, "-y", "-loglevel", "error"] + inp + ["-filter_complex", fc, "-map", "[h]", "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "12", "-g", "30"] + q + [f"{SD}/sel1440.mp4",
               "-map", "[l]", "-map", "[a]", "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "16", "-g", "30"] + q + ["-c:a", "pcm_s16le", f"{SD}/sel1080.mov"], check=True)
json.dump(m, open(f"{SD}/map.json", "w"))
if os.path.exists("ep_words.json"):
    out = []
    for a, b, off in m:
        for w in json.load(open("ep_words.json", encoding="utf-8")):
            if a <= w["s"] - LAG and w["e"] - LAG <= b: out.append({"w": w["w"], "s": round(w["s"] - LAG - a + off, 3), "e": round(w["e"] - LAG - a + off, 3)})
    json.dump(out, open(f"{SD}/words.json", "w", encoding="utf-8"), ensure_ascii=False)
print("ok", m, o, "quadros", R)
