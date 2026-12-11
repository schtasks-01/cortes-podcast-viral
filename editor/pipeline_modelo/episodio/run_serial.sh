cd "$(dirname "$0")"
for k in "$@"; do
  N=$(python -c "import json,os;print(os.path.basename(json.load(open('${SEL:-sel}/$k/cfg.json',encoding='utf-8'))['out'])[:-4])")
  echo "start $N $(date +%H:%M:%S)"
  PYTHONIOENCODING=utf-8 python ../../cut_editor.py ${SEL:-sel}/$k/cfg.json > ${SEL:-sel}/$k/render.log 2>&1
  echo "render rc=$? $(date +%H:%M:%S)"; grep -iE "warn|aviso|erro" ${SEL:-sel}/$k/render.log | tail -3
  bash fin.sh $N 0
done
echo TUDO_PRONTO
