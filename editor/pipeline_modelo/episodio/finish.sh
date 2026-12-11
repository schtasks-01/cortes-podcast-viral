# uso: bash finish.sh nome ganho_dB  -> antecipa a fala 45 ms, ajusta volume, gera upload + partes
cd "$(dirname "$0")"
D="${CORTES_DIR:?defina CORTES_DIR (pasta onde saem os cortes)}"; N=$1; G=$2; S=${3:-0.000}
[ -f trash/$N.orig.mp4 ] || cp "$D/$N.mp4" trash/$N.orig.mp4
ffmpeg -y -v error -i trash/$N.orig.mp4 -filter_complex "[0:a]atrim=start=${S},asetpts=PTS-STARTPTS,afade=t=in:d=0.005,volume=${G}dB,aresample=192000,alimiter=limit=0.8222:level=false:attack=4:release=70:latency=1,aresample=48000,apad=pad_dur=${S}1[x]" -map 0:v -map "[x]" -c:v copy -c:a aac -b:a 256k -movflags +faststart trash/$N.mp4
mv trash/$N.mp4 "$D/$N.mp4"
ffmpeg -y -v error -i "$D/$N.mp4" -c:v libx264 -preset medium -crf 18 -maxrate 5500k -bufsize 11000k -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a copy -movflags +faststart "$D/_upload/$N.mp4"
mkdir -p "$D/_partes/$N"; rm -f "$D/_partes/$N/"*; split -b 9500000 "$D/_upload/$N.mp4" "$D/_partes/$N/p_"
ls "$D/_partes/$N" | tr '\n' ' '; sha256sum "$D/_upload/$N.mp4" | cut -d' ' -f1
python ../../scripts/lip_sync.py "$D/_upload/$N.mp4" 2>/dev/null | tail -1
ffmpeg -hide_banner -i "$D/_upload/$N.mp4" -af ebur128=peak=true -f null - 2>&1 | grep -E "I:|Peak:" | tail -2
