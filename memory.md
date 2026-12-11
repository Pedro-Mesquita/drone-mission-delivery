# Project Memory

Contexto para outra sessão do Claude (ex.: no notebook de campo). Estado em 2026-12-10.

## Current Status
- Milestone: preparação do 1º voo real com pista diagonal, câmera girada e deploy no Pi.
- Last completed: origem do NED ≠ decolagem, câmera girada 90°, `pi/deploy.sh`, cenários `diagonal_track`/`offset_home`/`origin_shift`.
- Blocker: nenhum.
- Next step: no notebook, `git pull`, `pi/deploy.sh --pack <python do Pi>` com internet; no campo, `pi/deploy.sh <usuario>@<ip-do-pi>` e voo.

## Technical Decisions
- **Coordenadas (decisão do usuário):** `--target`/`--track` no NED da UAV API, cuja origem é onde o drone pegou GPS a 1ª vez depois de ligado (não o HOME). Medidos levando o drone com a mão a cada canto e lendo o NED pela API. O drone pode ser ligado em qualquer lugar; **não reiniciar/trocar bateria entre medir e voar** (a origem muda).
- **HOME = posição do drone quando a missão começa** (`Mission.start_from`): antes de armar, exige que o drone caiba na pista ali (centro ≥ 0,28 m da borda); senão para com erro e não arma. A volta mira esse ponto. Também checa antes: pista válida e alvo dentro com folga.
- **Câmera real girada:** topo da foto = direita do drone, nariz na esquerda da foto (conferido com foto real). `CameraConfig.image_top_angle = 90` (graus, horário a partir do nariz: 0 frente, 90 direita, 180 trás, 270 esquerda). Logs antigos sem o campo são lidos como 0 (`CameraConfig.from_log`). Com o giro, visão à frente ~2,6 m e lateral ~1,46 m a 4 m.
- **Simulador:** câmera do `iris_downcam` girada igual (yaw -90° no SDF, modelo FLU). No SITL a origem do NED é a origem do mundo Gazebo, não onde o drone nasce; `make_world.py` já soma `world_offset` no comando da missão.
- **Bordas da pista no Gazebo** (`edge_lines`) só aparecem na janela: `visibility_flags` 2 + `visibility_mask` da câmera. Vistas pela câmera, viraram cartolina falsa e o drone pousou.
- **Deploy no Pi:** `pi/deploy.sh USER@HOST` (pack só se a `develop` das libs, `pyproject.toml` ou Python do Pi mudar; rsync; `setup.sh` só se os wheels mudaram). Sem internet: `pi/deploy.sh --pack <python>` antes; no campo usa `pi/wheels/`. Libs vêm da `develop` no GitHub. Rodar a missão: `.venv/bin/python -m mission_delivery.mission ...` (sem env/ativar; `--base-url` se a API não estiver na porta padrão).

## Recent Progress
- Cenários novos: `diagonal_track` (pista girada 30°, paredes do serpentine), `offset_home` (arena longe da origem, decolagem fora do centro), `origin_shift` (drone ligado 5 m antes; `sim/move_drone.py` leva até a decolagem). `has_path` exige que o drone caiba no HOME e no alvo (mudou `offset_target` para 4,8 m).
- SITL: `origin_shift` entrega (21 paradas, 0 `track_edge`, replay 0 divergências); antes decolava 25 m fora da pista. `diagonal_track` com câmera girada entrega (16 paradas, replay 0 divergências, 3 `track_edge` com centro a 0,17 m da borda na passagem da 2ª parede).
- Bug corrigido em `make_world.py`: distratores eram postos na posição da última cartolina.
- `pi/deploy.sh` testado com Pi falso (ssh/rsync locais): pack, cópia, modo sem internet e mensagens de erro. Etapa `setup.sh` real (aarch64) não testada.

## Open Issues
- SITL com a volta (ida+volta) não rodado com as mudanças de hoje; só testes unitários (163 passam).
- Os 17 cenários antigos não foram re-rodados com a câmera girada.
- Cenários antigos `staggered_pair` e `dense` têm cartolinas passando da borda da pista (pré-existente).
- Altitude não é corrigida se o chão da decolagem tiver altura diferente da origem do NED.
- Se a pista real tiver bordas marcadas no chão (fita/tinta), o modelo pode detectá-las como cartolina.
