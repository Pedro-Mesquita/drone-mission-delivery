# Mission Delivery

Missão autônoma: decolar, navegar até uma coordenada desviando de obstáculos
no chão (câmera apontada para baixo) e abrir o gripper no destino.

Este repositório contém só a lógica específica da missão. Comandos de voo e
log vêm de `drone-mission-core`; detecção em imagem vem de `drone-vision-core`.

## Instalação

```bash
pip install -e ".[dev]"        # roda o modelo .onnx (onnxruntime)
pip install -e ".[dev,pt]"     # também o .pt (ultralytics + torch), para exportar
```

## Modelo

O modelo YOLO-OBB não fica no git; o `.pt` é publicado como Release.

```bash
curl -L -o models/ground-obstacle-v2.pt \
  https://github.com/Pedro-Mesquita/drone-mission-delivery/releases/download/ground-obstacle-v2/ground-obstacle-v2.pt
```

SHA-256: `82abc1966ece5d4b5ad917101ee2eb0296feda982bb62523c5b0d73fd13d08c2`

A missão usa o `.onnx` (roda só com `onnxruntime`, sem torch), publicado na mesma Release:

```bash
curl -L -o models/ground-obstacle-v2.onnx \
  https://github.com/Pedro-Mesquita/drone-mission-delivery/releases/download/ground-obstacle-v2/ground-obstacle-v2.onnx
```

SHA-256: `7f9f5f56662c7244012ccfd44f4981c0fd35734b27a31344e86eb9244f05fe34`

Ele foi exportado do `.pt` com entrada fixa 640×384, a proporção das fotos
1280×720 (precisa do extra `pt`):

```bash
python -c 'from ultralytics import YOLO; YOLO("models/ground-obstacle-v2.pt").export(format="onnx", imgsz=[384, 640], simplify=True)'
```

Nas fotos 1280×720 ele acha as mesmas caixas que o `.pt`.

## Raspberry Pi

Guia direto para o campo, com as distâncias mínimas da pista: [`setup.md`](setup.md).

A missão roda no próprio Pi; o PC só prepara os pacotes, copia o repositório e
acompanha pela SSH. O Pi não precisa de internet nem de acesso aos repositórios
da equipe. Nos comandos, `<usuario>@<ip-do-pi>` é o acesso SSH ao Pi.

### 1. Instalar ou atualizar (PC, com internet)

Na `main`, com o `.onnx` em `models/` (ver Modelo) e acesso SSH à `puc-aerorio`
(as libs são montadas a partir da `develop`), um comando faz tudo:

```bash
pi/deploy.sh <usuario>@<ip-do-pi>
```

Ele pergunta ao Pi a versão do Python, empacota em `pi/wheels/` tudo o que a
missão usa compilado para ARM 64 bits (`pi/pack.sh`, só quando a `develop` das
libs, o `pyproject.toml` ou o Python do Pi mudaram), copia o repositório para
`~/drone-mission-delivery` no Pi e roda lá o `pi/setup.sh` (só quando os pacotes
mudaram). O `setup.sh` cria o `.venv`, instala tudo sem internet e roda o modelo
uma vez, mostrando o tempo por foto. Precisa de Raspberry Pi OS 64 bits. A UAV
API não é instalada. Rode o mesmo comando a cada mudança; se só o código da
missão mudou, ele apenas copia. Para forçar o empacotamento, apague `pi/wheels/`.

Sem internet no campo: empacote antes, onde houver internet, com a versão do
Python do Pi (não precisa do Pi). No campo o `deploy.sh` usa esses pacotes e
avisa que não conferiu a `develop`.

```bash
pi/deploy.sh --pack 3.11          # antes, com internet
pi/deploy.sh <usuario>@<ip-do-pi> # no campo, sem internet
```

### 2. Passo a passo (o que o `deploy.sh` faz)

```bash
ssh <usuario>@<ip-do-pi> python3 --version   # ex.: Python 3.11.2 → 3.11
pi/pack.sh 3.11
rsync -a --exclude .venv --exclude flight_logs --exclude sim ./ <usuario>@<ip-do-pi>:drone-mission-delivery/
ssh <usuario>@<ip-do-pi> drone-mission-delivery/pi/setup.sh
```

### 3. Medir a pista e o destino (campo)

Os cantos do `--track` e o `--target` são medidos com o próprio drone, no mesmo
referencial em que ele voa (norte/leste da UAV API, com origem onde o GPS fixou
depois de ligado):

1. Ligue o drone (em qualquer lugar), espere o GPS fixar e deixe a UAV API rodando.
2. No Pi, rode o coletor e siga as perguntas:

   ```bash
   cd drone-mission-delivery
   .venv/bin/python -m mission_delivery.points      # --base-url se a API não for a padrão
   ```

   Leve o drone na mão até cada um dos 4 cantos da pista, **na ordem em que se
   percorre a borda** (horário ou anti-horário), e por último até o destino,
   apertando Enter em cada ponto. `r` + Enter refaz o ponto anterior.
3. No fim ele confere os pontos como a missão confere antes de decolar (cantos
   repetidos, em linha ou fora de ordem; destino fora da pista ou a menos de 0,28 m
   da borda) e, se algo estiver errado, pergunta a partir de qual ponto refazer.
   Com os pontos certos, imprime o comando da missão pronto e o salva em
   `points/<data>_<hora>.txt`.

**Não desligue nem troque a bateria do drone entre medir e voar**: a origem das
coordenadas muda e os pontos deixam de valer. Se isso acontecer, meça de novo.

Na prova o destino já é informado como `(norte, leste, altitude)` a partir do HOME
(o ponto de decolagem). Como `--target` usa a origem da UAV API, esses valores só
valem direto se o drone for **ligado no próprio ponto de decolagem** (aí as duas
origens coincidem): nesse caso troque o `--target` do comando por eles (a altitude é
ignorada).

Antes de decolar, a missão recusa (e não decola):

- `--track` com menos de 3 cantos, cantos repetidos, todos em linha ou bordas que se
  cruzam. Os cantos são ligados na ordem dada (o último volta ao primeiro); o sentido,
  horário ou anti-horário, tanto faz.
- Destino ou posição do drone ao iniciar a missão (o HOME) onde o drone inteiro
  (raio 0,28 m) não cabe dentro da pista, ou seja, a menos de 0,28 m da borda ou fora dela.

### 4. Voar (Pi)

A UAV API precisa estar rodando no Pi e conectada à controladora. Rode a missão
dentro do `tmux`, para ela não morrer se a SSH cair:

```bash
ssh <usuario>@<ip-do-pi>
tmux new -s missao            # se a SSH cair: tmux attach -t missao
cd drone-mission-delivery
.venv/bin/python -m mission_delivery.mission --target <NORTE> <LESTE> \
    --track <N1> <E1> <N2> <E2> <N3> <E3> <N4> <E4>
```

- `--target`: destino em metros a partir do ponto de decolagem (HOME).
- `--track`: cantos da pista real em metros a partir do HOME (3 ou mais pares).
  Sem ele vale a pista provisória de `config.py` (30 × 10 m): no campo, passe
  sempre a pista medida.
- `--base-url`: endereço da UAV API, se não for o padrão `http://127.0.0.1:8000`.
- Ctrl+C: a missão tenta pousar e mostra o erro.

### 5. Trazer os logs (PC)

```bash
rsync -a <usuario>@<ip-do-pi>:drone-mission-delivery/flight_logs/ flight_logs/
```

### 6. Recriar o voo a partir do log (PC)

O `mission_core.jsonl` de cada voo guarda a configuração da missão (`mission_config`:
alvo, `--track`, todos os parâmetros e o comando) e, a cada troca de estado, um
`mission_snapshot`: posição e rumo do drone, objetivo, ida ou volta, último plano A*,
trecho voado, motivo do pouso, as fotos da última parada (pose, caixas em pixels e no
chão) e o mapa inteiro (RLE). O replay refaz o mapa e os planos com o próprio código da
missão e confere com o que foi gravado:

```bash
.venv/bin/python -m mission_delivery.replay flight_logs/<run_id> --png mapas/
```

Imprime uma linha por troca de estado (`MISMATCH` se o mapa ou o plano refeito diverge
do log) e, com `--png`, desenha o mapa de cada snapshot: cinza = visto, preto = não
visto, amarelo = área que o planejador evita, laranja = pendente, vermelho = cartolina
confirmada, azul = plano, verde = trecho voado, rosa = drone. Um voo de 15 m ida e volta
gera cerca de 2 MB de log.

### 7. Mapa da missão inteira

Depois do pouso a missão desenha `flight_logs/<run_id>/mission_map.png`: todas as fotos
projetadas no chão com a pose de cada uma (mosaico visto de cima, norte para cima,
1 cm por pixel) e, por cima, um painel para a ida e outro para a volta, com o mapa final
de cada perna (todas as células de 10 cm: inflado, pendente, cartolina), as caixas
detectadas, todos os planos A*, as paradas, a borda da pista, HOME, alvo e os avisos
`track_edge`. Se o desenho falhar, a missão só registra o erro. Para redesenhar a partir
do log:

```bash
.venv/bin/python -m mission_delivery.replay flight_logs/<run_id> --map
```

### Antes do primeiro voo real

- Confira no Pi que o `rpicam-still` funciona (o `/take_photo` da UAV API usa ele).
- Veja o tempo por foto mostrado pelo `setup.sh`: são 3 fotos por parada e cerca
  de 75 paradas em cada perna (ida e volta) de 15 m; confira se cabe na bateria.
- Comece com um `--target` curto, com a cerca do Mission Planner ativa como
  proteção extra.

## Como a missão voa

Foto a foto, sempre a 4 m de altura:

1. Decola até 4 m.
2. Para, espera o drone estabilizar e tira 3 fotos (`/take_photo`, `rpicam-still`, 1280×720).
3. Projeta no chão as cartolinas detectadas pelo `ObbDetector`; uma cartolina vira
   obstáculo quando aparece em 2 das 3 fotos. O chão coberto pela foto fica marcado como visto.
4. Planeja com A* até o alvo e voa só a parte da rota sobre chão já visto. O centro do
   drone fica a pelo menos 0,72 m de cada cartolina (raio 0,28 m + margem 0,30 m + 0,14 m
   de arredondamento da grade de 10 cm). A borda da pista não tem margem: só o centro do
   drone precisa ficar dentro dela, e o log registra um aviso (`track_edge`) quando a
   hélice encosta ou passa da borda. Volta ao passo 2.
5. No destino, abre o gripper (canal 9, PWM 1400) e volta ao HOME do mesmo jeito, foto a foto,
   com o mapa recomeçando vazio (o que foi visto na ida não conta). No HOME, pousa.

Pousa onde está se não houver caminho livre ou se uma foto falhar 5 vezes. Em qualquer
outro erro (inclusive Ctrl+C), tenta pousar e mostra o erro. Os valores (altura, número
de fotos, pista, tolerâncias) ficam em `src/mission_delivery/config.py`; a pista padrão
é provisória (30 × 10 m a partir do ponto de decolagem).

```bash
python -m mission_delivery.mission --target 28 0 --base-url http://127.0.0.1:8020
```

`--target` é `NORTE LESTE [ALTITUDE]` em metros a partir do HOME; a altitude é ignorada.
`--model` troca o arquivo do modelo (padrão `models/ground-obstacle-v2.onnx`; um `.pt` também serve).

## Simulação (Gazebo + ArduPilot SITL)

`sim/` tem a pista de referência: cartolina à direita (norte 8 m), à esquerda (15 m) e
duas deixando uma só passagem (22 m); destino norte 28 m. O drone (`iris_downcam`) é o
iris do ArduPilot com uma câmera fixa para baixo com os parâmetros da Camera Module 3.

Na simulação, `sim/bin/rpicam-still` substitui a câmera: a UAV API roda com `sim/bin` no
`PATH` e o `/take_photo` devolve o quadro do Gazebo. O código da missão é o mesmo do drone.

```bash
UAV_API_PYTHON=/caminho/para/python-com-uav_api \
UAV_API_CONFIG=/caminho/para/config.ini \
sim/run_sim.sh            # GUI=1 abre a janela do Gazebo

# em outro terminal, depois de "uav api: starting"
python -m mission_delivery.mission --target 28 0 --base-url http://127.0.0.1:8020
```

Requisitos: ArduPilot (`~/ardupilot`), plugin `~/ardupilot_gazebo` compilado, MAVProxy em
`~/venv-ardupilot` com `gz` e OpenCV no mesmo Python. `sim/make_world.py` regenera o mundo.
