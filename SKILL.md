---
name: cortes-podcast-viral
description: Transforma um episódio longo de podcast (YouTube) em cortes virais 9:16 de 62-90 s para TikTok/Reels/Shorts. Baixa o vídeo em 4K, transcreve com faster-whisper, escolhe os momentos, monta a seleção com sincronia exata, enquadra o rosto de quem fala (detecção de falante ativo), corta pausas, põe legenda corrigida e alinhada palavra a palavra, corrige cor, normaliza o áudio em -14,5 LUFS e confere lábio/áudio/legenda antes de entregar. Use quando o usuário pedir cortes de podcast, "corta esse episódio", "faz os cortes do PodDelas/MaterniDelas/Podcats", ou mandar um link de episódio para virar cortes.
---

# Cortes virais de podcast

Pipeline completo que gera cortes prontos para postar. Tudo roda localmente (Windows, GPU NVIDIA).
O editor fica em `editor/` (dentro desta skill). Regras editoriais detalhadas: `references/regras.md`.
Leia as regras antes do primeiro corte da sessão.

## Requisitos (conferir uma vez)

- Python 3.12 com: `faster-whisper`, `torch` (CUDA), `opencv-python`, `numpy`, `scipy`, `python_speech_features`.
  O `stable-ts` vem isolado em `editor/_stablets`; o SyncNet em `editor/_syncnet`; Light-ASD em `editor/lightasd_src`.
- FFmpeg completo (com `h264_nvenc`, `lut3d`, `ebur128`). Se não estiver no PATH:
  `set FFMPEG=C:\...\bin\ffmpeg.exe` (Python) e `FFMPEG_DIR=C:/.../bin` (scripts .sh).
- `yt-dlp`. Se o YouTube pedir "Sign in to confirm you're not a bot", peça ao usuário para exportar
  `www.youtube.com_cookies.txt` (extensão "Get cookies.txt LOCALLY") e use `--cookies arquivo`. Apague o arquivo no fim.
- Git Bash para os `.sh`. Sempre `PYTHONIOENCODING=utf-8`.
- Variável `CORTES_DIR` = pasta onde saem os cortes finais (com subpastas `_upload` e `_partes`).

## Passo a passo

### 1. Preparar o episódio
1. Copie `editor/pipeline_modelo/episodio/` para `editor/src/<nome_ep>/` (os scripts usam `../../scripts`).
2. Baixe primeiro o ÁUDIO (rápido) e transcreva enquanto o vídeo baixa:
   - áudio: `yt-dlp -f 140 ...` (se houver várias faixas, a pt-BR costuma ser `140-1` ou `140-2`: confira com `-F`).
   - vídeo: 4K `-f 313` (ou o maior disponível: 620/1440p, etc.). Nunca cair para 1080p sem perguntar.
3. Converta o áudio para wav 16 kHz mono e transcreva:
   `python transcribe.py ep16.wav ep_words.json 0` (faster-whisper large-v3, `word_timestamps`).
   - Se o Whisper pular fala com música/ruído ou alucinar ("Legenda por ..."), refaça o trecho com
     `scripts/transcribe_noprompt.py` (`vad_filter=True`, sem prompt, `condition_on_previous_text=False`).
4. Gere uma cópia 1080p de análise (para detecção de rosto/falante). Se houver intérprete de Libras ou QR code
   num canto, pinte de preto nessa cópia (drawbox) e use `avoid_br`/`avoid_bl`/`ignore_faces` na config.

### 2. Escolher os momentos
- Leia a transcrição em blocos de ~40 s e liste candidatos: história completa, virada/punchline, tema que as
  pessoas BUSCAM (nome do convidado + assunto do momento).
- Antes de propor: pesquise no TikTok se o momento já foi cortado por páginas de fã e pergunte ao usuário o que
  ele já postou. Descarte o que já existe.
- Apresente a lista numerada (tema, início-fim, por que viraliza) e espere o usuário escolher.
- Duração: final entre 62 s e 90 s (planeje ~68 s brutos, porque o corte de pausas encurta). Nunca abaixo de 1:02.

### 3. Medir a sincronia da FONTE
Antes de renderizar o lote, meça o atraso da fala no episódio em um plano fechado:
`python ../../scripts/lip_sync.py trecho.mp4` (negativo = fala adiantada, positivo = atrasada).
Lives costumam vir ~100-110 ms atrasadas; VODs variam de -50 a +100 ms. Esse valor vira o `lag` do passo 4.

### 4. Montar a seleção (sincronia exata)
`python ../../scripts/mksel_sync.py <pasta_ep> <video> <audio> sel <lag_ms> "[(ini,fim),...]" grade.cube [x,y,w,h_preto]`
- Gera `sel/sel1440.mp4` (alta, com correção de cor), `sel/sel1080.mov` (análise + áudio PCM) e `sel/map.json`.
- Cada trecho começa num quadro exato e o áudio é cortado no mesmo instante. NUNCA concatenar pedaços
  codificados separadamente nem usar `-ss` + setpts à mão (dá dessincronia).
- Fonte 29,97 ou 23,976 fps: depois converta sel1440/sel1080 com `-vf fps=30:round=near` (o editor é 30 fps fixo).
- Cor: `python ../../scripts/make_grade.py grade.cube bp=.. wp=.. out_w=244,238,230 vib=0.36 protect=0.45 gamma=1.04 s=0.2`
  (meça preto/branco em quadros antes). Tom agradável e equilibrado, sem estourar pele.
- `python prep_sel.py sel` → gera `sel/cuts.txt` (cortes de câmera em tempo da seleção) e `sel/sel16.wav`.

### 5. Corrigir a legenda (texto) e definir os cortes
- `fixwords.py`: junta re-transcrição sem VAD da seleção de volta ao tempo do episódio e aplica correções
  de nomes/palavras → `words_fix.json`. Palavrões: censure na legenda (p*rra) e bip no áudio se for TikTok.
- Em `sel/segs.py` defina `CUTSEG = {"01_tema_curto": [[ini, fim], ...]}` em tempo do EPISÓDIO
  (veja `segs_exemplo.py`). O primeiro segmento é o GANCHO: a frase mais forte do corte, repetida depois no lugar dela.
- Use `ph.py` (`ph(t, "frase de início", "frase de fim")`) para pegar os tempos EXATOS das palavras. Bordas
  chutadas cortam palavras.
- Opcionais em `segs.py`: `FORCE` (forçar lado/grupo onde risada engana o detector), `FOC` (`[ini, fim, x, y, z]`
  enquadramento manual), `REACT` (cortes para reação de quem escuta), `EXTRA` (chaves extras da config).
- `python make.py sel` → cria `sel/NN/cfg.json` + `words.json` por corte: encaixa bordas nas palavras, remove
  silêncios > 0,55 s, alinha bordas com os cortes de câmera. Leia o AVISO e as primeiras/últimas palavras de
  cada segmento que ele imprime: nenhuma palavra pode sair cortada.
- `python realign.py sel/NN/cfg.json` → força o alinhamento (stable-ts) do texto corrigido ao áudio. Nunca
  distribuir palavras por contagem de letras.

### 6. Renderizar
- Teste qualquer mudança de estilo num trecho de 10 s antes do render completo.
- `bash run_serial.sh 01 02` (um por vez; com outra sessão pesada aberta, nunca mais de 1 render). Cada render
  leva ~4-6 min. Renders em paralelo compartilham `_tmp/scenes.txt`: só comece o próximo depois que existir
  `work/asd.json` do anterior.
- O editor (`editor/cut_editor.py cfg.json`) faz: detecção de rosto (YuNet) + falante ativo (Light-ASD na GPU),
  câmera que segue o rosto de quem fala centralizado em 9:16 1080x1920, zoom alternado médio/fechado a cada
  1,5-3 s, corte seco, legenda branca suave quebrada por sentido (`cap_smart`), áudio em fluxo único com
  contagem exata de amostras (aborta se os quadros não baterem).
- Só refazer legenda (segundos): `python ../../cut_editor.py sel/NN/cfg.json subs`.
- `fin.sh NOME` (chamado pelo run_serial): acha e congela relâmpagos de 1-4 quadros (`flash_check` + `fixflash`),
  ajusta volume para ~-14,5 LUFS com limiter, gera cópia de upload (x264 CRF18), partes de 9,5 MB e folha de quadros.

### 7. Conferir ANTES de entregar (obrigatório, nunca pular)
1. `python ../../scripts/sync_check.py cfg final.mp4` → mediana dentro de ±15 ms.
2. `python ../../scripts/lip_sync.py final.mp4` → aceitar -90..+20 ms (ideal perto de -20). Plano de reação de quem
   escuta pode dar positivo, é normal.
3. `python ../../scripts/cap_sync.py cfg` → no máximo ~5% das palavras fora por > 250 ms.
4. `ffprobe`: duração de vídeo = áudio, e final ≥ 62 s.
5. OLHE a folha de quadros (rosto certo, centralizado, sem intérprete/QR no quadro) e LEIA o texto da legenda.
Se algo falhar, corrija e renderize de novo. "Mesmo que demore mais, não deixa a fala atrasar."

### 8. Entregar
Para cada corte: arquivo final, título/legenda curta com a frase que as pessoas buscam + exatamente 5 hashtags
do tema. Divida os cortes entre as contas do usuário (nunca o mesmo corte em duas contas). Postagem só com o
ok do usuário; detalhes em `references/regras.md`.

## Chaves úteis da config (cut_editor)
`preset: "estilo_poddelas"`, `out_h: 1920`, `center_face`, `cap_smart`, `cap_words: 7`, `cap_strong`, `cap_fs: 58`,
`cap_y: 1330`, `tp: true`, `exact_cuts` (sempre passar), `z_max` (2.3 para 4K), `pan_snap`, `force`, `focus`,
`react`, `avoid_br`/`avoid_bl`, `ignore_faces`, `exclude`, `karaoke`, `ticks`, `hits`/`hit_sfx` (compilados),
`moments`, `titles`, `src_hi`/`hi_offset`/`hi_size`. Veja o cabeçalho de `editor/cut_editor.py` e `editor/presets/`.
