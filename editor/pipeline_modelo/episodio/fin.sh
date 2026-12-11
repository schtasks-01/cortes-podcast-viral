# uso: bash fin.sh NOME  -> tira relâmpagos, finaliza (volume, upload, partes), folha de quadros
[ -n "$FFMPEG_DIR" ] && export PATH="$FFMPEG_DIR:$PATH"
cd "$(dirname "$0")"; D="${CORTES_DIR:?defina CORTES_DIR (pasta onde saem os cortes)}"; N=$1
[ -f trash/$N.orig.mp4 ] || cp "$D/$N.mp4" trash/$N.orig.mp4
F=$(python ../../scripts/flash_check.py trash/$N.orig.mp4 | grep -o "RELAMPAGO em [0-9.]* s ([0-9]* quadros)" | awk '{printf "%d:%d ", $3*30+0.5, substr($5,2)}')
echo "flashes: $F"; [ -n "$F" ] && python fixflash.py trash/$N.orig.mp4 $F && python ../../scripts/flash_check.py trash/$N.orig.mp4 | grep -c RELAMPAGO
bash finish.sh $N ${2:-0.3} 2>&1 | tail -4
ffprobe -v error -show_entries stream=codec_type,duration -of csv=p=0 "$D/$N.mp4" | tr '\n' ' '; echo
ffmpeg -v error -y -i "$D/$N.mp4" -vf "fps=1/4,scale=160:-1,tile=12x2" -frames:v 1 "$TEMP/rt/s_${N%%_*}.jpg"
