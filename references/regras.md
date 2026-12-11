# Regras editoriais (aprendidas com o usuário, nov-dez/2026)

## Formato aprovado
- 9:16 1080x1920, tela cheia, rosto de QUEM FALA sempre centralizado ("está ótimo, os vídeos estão viralizando").
- Corte seco. Alterna plano médio/fechado a cada ~1,5-3 s (zoom digital na mesma câmera). Sem flash, sem whoosh
  nos cortes normais. Tela preta piscando foi REJEITADA, não propor de novo.
- Reação: quando quem escuta reage (riso, susto), corta 1,2-1,5 s para essa reação, 2-4 por corte, nunca em cima
  da punchline. Candidatos: `python react.py cfg.json folha.jpg` (olhe a folha antes de escolher). O áudio de
  quem fala continua.
- Abre direto no GANCHO (frase mais forte/chocante), sem cartela de título. Depois volta para o começo da história.
- Legenda: branca, sombra suave, 6-7 palavras quebradas por sentido (sem artigo sobrando no fim), y≈1330, fonte 58.
  Karaokê amarelo e som "tic" existem no editor mas NÃO são o padrão atual.
- "bah!" (`sfx/bah.wav`) só em compilados de melhores momentos, e de vez em quando. Precisa de ≥0,7 s sem fala
  depois da última palavra (confira numericamente nos tempos e ouça).

## Duração e conteúdo
- Final entre 62 s e 90 s. Abaixo de 1:02 não monetiza bem. Melhor RPM: 65-90 s com UMA história completa.
- Qualidade acima de quantidade: nunca encher com corte médio/fraco. ~15-18 cortes fortes por episódio de 1 h.
- Postar primeiro o tema "de notícia" (o que as pessoas vão buscar), depois o humor.
- Primeiras palavras e a legenda do post usam a frase exata que as pessoas buscam ("cássia fala do ex").
- Evite no TikTok trechos sexuais explícitos e ofensas (slurs). Palavrão: bip + legenda censurada (p*rra).
- Episódio antigo costuma já estar todo cortado por páginas de fã: episódio novo (noite do lançamento) rende mais.
- Lives: NÃO cortar durante a live. Esperar o VOD em 4K (sai ~10 min depois do fim), mas já baixar o áudio,
  transcrever e montar a lista assim que a live acabar. Fazer em pares (um por conta): os 2 primeiros postados na
  hora, o resto agendado, o mais viral primeiro.

## Sincronia (regra dura)
- Fala atrasada é o pior defeito. Sempre medir a fonte, montar com `mksel_sync`, alinhar legenda com stable-ts e
  rodar `sync_check` + `lip_sync` + `cap_sync` em TODO corte antes de entregar.
- Sinal do lip_sync: negativo = fala adiantada, positivo = atrasada. Alvo ≈ -20 ms.
- O lag varia por episódio: renderize o corte 01 sozinho, meça, ajuste o lag e só então rode o lote.
- Fonte 29,97/23,976 fps: converter seleção para 30 fps (`fps=30:round=near`), senão a imagem escorrega até 50 ms.

## Problemas conhecidos e soluções
- Intérprete de Libras no canto é detectado como "falando": `exclude`/`avoid_br`/`avoid_bl` + caixa preta na cópia de análise.
- Pôster/QR com foto de pessoa rouba o enquadramento: `ignore_faces: [[x0,y0,x1,y1]]`.
- Caneca ou objeto detectado como rosto, ou personagem mascarado: `focus: [ini, fim, x, y, z]`.
- Risada alta engana o detector de falante: `force: [ini, fim, "left"/"right"/"group"]`.
- Em plano aberto com troca de falante: `pan_snap` (corte seco em vez de panorâmica atravessando a mesa).
- Relâmpago de 1-4 quadros no zoom: `flash_check.py` + `fixflash.py` (o `fin.sh` já faz).
- Cortes de câmera a < 0,35 s da borda de um segmento geram quadro piscando: o make.py avisa, ajuste a borda.
- Parar um processo em lote pode deixar python/ffmpeg filhos rodando: mate-os antes de renderizar de novo.
- faster-whisper: passar áudio como numpy (av 19 quebra o decode_audio). `PYTHONIOENCODING=utf-8` sempre.

## Postagem (só com ok do usuário)
- Divida os cortes entre as contas ativas, mesmo número em cada uma, NUNCA o mesmo corte em duas contas
  (conteúdo duplicado já gerou restrição).
- Legenda curta com a frase buscada + exatamente 5 hashtags do tema. No TikTok, hashtag colada vira texto:
  digite "#tag", espere a sugestão e clique nela.
- Horários que funcionaram: 00:00 e 06:00, depois de 2 em 2 h ou 3 em 3 h até 21:00. Nada de madrugada.
- Confira o @ da conta logada antes de cada upload. Códigos de e-mail e senhas são do usuário: salve rascunho e
  deixe ele publicar quando a plataforma pedir verificação.
