# Setup de campo

Três etapas: instalar no Pi, medir a pista, voar. `<usuario>@<ip-do-pi>` é o acesso SSH
ao Raspberry do drone. Detalhes e explicações estão no README.

## 0. Antes de sair (notebook, com internet)

```bash
cd drone-mission-delivery
git pull
ssh <usuario>@<ip-do-pi> python3 --version        # ex.: Python 3.11.2 → use 3.11
pi/deploy.sh --pack 3.11                          # baixa o modelo e empacota tudo para instalar sem internet
```

O `--pack` baixa o modelo `.onnx` da Release do GitHub para `models/` se ele ainda não
estiver lá. Se o notebook tiver internet no campo, o `--pack` é opcional: o passo 1 faz
o mesmo sozinho.

## 1. Levar a missão para o Pi e instalar (notebook)

Notebook e Pi na mesma rede, Pi ligado:

```bash
pi/deploy.sh <usuario>@<ip-do-pi>
```

- Copia a pasta (com o modelo) para `~/drone-mission-delivery` no Pi, instala tudo num
  `.venv` e roda o modelo uma vez (mostra o tempo por foto).
- Rode de novo a cada mudança de código: se só o código mudou, ele apenas copia.
- Precisa de Raspberry Pi OS 64 bits. A UAV API não é instalada nem alterada.
- Se ele pedir `pi/deploy.sh --pack <versão>`, faltou empacotar com internet (passo 0).

## 2. Montar a pista

Distâncias de espaço livre, borda a borda, medidas com o planejador atual
(`PlannerConfig`). Abaixo do mínimo o drone não passa (pousa onde está). O recomendado
soma 0,2 m de folga para erro de detecção e de GPS. Valem em qualquer direção, com a
pista inclinada ou não.

| Distância | Mínimo | Recomendado |
|---|---|---|
| Cartolina → borda da pista (drone inteiro dentro) | 1,0 m | 1,2 m |
| Entre cartolinas lado a lado (passagem) | 1,6 m | 1,8 m |
| Entre cartolinas uma depois da outra, ao longo da pista | 1,6 m | 1,8 m |
| Alvo → cartolina | 0,8 m | 1,0 m |
| Alvo e decolagem → borda da pista | 0,28 m (a missão recusa abaixo) | 0,5 m |
| Decolagem → cartolina | — | 1,0 m |

- Com 0,72 m entre cartolina e borda o centro do drone ainda passa, mas a hélice sai da
  pista.
- Não marque as bordas da pista no chão com fita ou tinta: a câmera pode confundi-las com
  cartolina.
- Os números mudam se `PlannerConfig` (raio do drone, margem, célula) mudar.

## 3. Medir os pontos (Pi)

1. Ligue o drone (em qualquer lugar), espere o GPS fixar e suba a UAV API.
2. No notebook:

   ```bash
   ssh <usuario>@<ip-do-pi>
   tmux new -s missao                  # se a SSH cair: tmux attach -t missao
   cd drone-mission-delivery
   .venv/bin/python -m mission_delivery.points
   ```

   Acrescente `--base-url http://127.0.0.1:<porta>` se a UAV API não estiver em
   `http://127.0.0.1:8000`.
3. Leve o drone na mão até cada um dos **4 cantos da pista, na ordem da borda** (horário
   ou anti-horário), e por último até o **alvo**, apertando Enter em cada ponto.
   `r` + Enter refaz o ponto anterior.
4. No fim aparece o comando da missão, também salvo em `points/<data>_<hora>.txt`. Se os
   pontos tiverem problema, ele mostra o motivo e pergunta de qual ponto refazer.

**Não desligue nem troque a bateria do drone daqui até o voo.** Se isso acontecer, meça de
novo.

## 4. Voar (Pi)

1. Coloque o drone no ponto de decolagem, dentro da pista (a pelo menos 0,28 m da borda).
2. No mesmo `tmux`, cole o comando gerado no passo 3:

   ```bash
   .venv/bin/python -m mission_delivery.mission --target <N> <L> --track <N1> <L1> <N2> <L2> <N3> <L3> <N4> <L4>
   ```

- O drone vai até o alvo desviando das cartolinas, abre o gripper, volta e pousa onde
  decolou. Sem caminho livre, pousa onde está.
- Se o drone estiver fora da pista ou perto demais da borda, a missão para antes de armar.
- Ctrl+C: a missão tenta pousar.
- Logs e mapa do voo: `flight_logs/<run_id>/` (`mission_map.png`).
- Destino da prova dado a partir do HOME: só vale direto no `--target` se o drone foi
  ligado no próprio ponto de decolagem.
