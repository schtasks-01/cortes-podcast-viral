# Biblioteca de efeitos sonoros (sfx/)

Todos os arquivos são WAV PCM 16-bit, estéreo, 48 kHz — o formato que o `cut_editor.py` lê em `"hit_sfx"`.

| Arquivo | Duração | Origem | Uso sugerido |
|---|---|---|---|
| `bah.wav` | 0,71 s | adicionado pelo usuário | "hit" padrão nos cortes PodDelas |
| `pop.wav` | 0,12 s | sintetizado (`scripts/make_sfx.py`) | aparição de texto/emoji, ênfase leve |
| `ding.wav` | 1,40 s | sintetizado | revelação, "resposta certa", virada da história |
| `record_scratch.wav` | 0,55 s | sintetizado | "pera aí…", quebra de expectativa antes do punchline |
| `laugh_short.wav` | 0,98 s | sintetizado (risada estilizada, não é voz real) | reforço cômico depois da piada |

Os sons sintetizados não têm direitos autorais (gerados por código numpy, sem amostras externas).
Para regerar: `python scripts/make_sfx.py --force` (nunca mexe no `bah.wav`).

## Como usar no corte
```json
"hits": [658.0],
"hit_sfx": "sfx/ding.wav",
"impact_gain": 0.42
```
O RMS dos sintetizados (~0,11–0,17) é parecido com o do `bah.wav` (0,15), então o mesmo `impact_gain` funciona.
Som e volume por hit: `"hits": [658.0, [700.0, "sfx/pop.wav"], [720.0, "sfx/ding.wav", 0.9], [730.0, null, 0.3]]`
(número = `hit_sfx`; 2º valor = arquivo, ou `null` para o `hit_sfx`; 3º = volume de 0 a 4, no lugar do `impact_gain`).
`"hit_report": true` mostra no log quantos dB cada som fica acima ou abaixo da fala.
