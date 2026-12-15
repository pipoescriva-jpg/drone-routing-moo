# Planificación multiobjetivo de rutas de drones en entornos urbanos

Actividad 2 – Diseño y Análisis de Algoritmos (UNIR). Autor: Pedro Escrivá de Balaguer.

Un dron sale del *hub*, visita todos los destinos una sola vez y vuelve al *hub*
(circuito hamiltoniano) minimizando a la vez:

1. **distancia** total recorrida,
2. **riesgo** acumulado al sobrevolar zonas sensibles (hospitales, colegios…),
3. **número de paradas de recarga**,

sin cruzar nunca las zonas **no-fly** (polígonos).

## Estructura

```
common/          modelo, geometría (tema 7), Pareto/NSGA-II, métricas, gráficas
exact_bb/        Branch-and-Bound multiobjetivo con poda por dominancia de cotas
geo_heuristic/   heurística geométrica: grafo de visibilidad + envolvente convexa,
                 barrido angular y vecino más cercano + 2-opt/Or-opt
metaheuristic/   recocido simulado multiobjetivo con archivo de Pareto
instances/       generador y dataset (n10, n15, n20, n25 .json)
experiments/     banco de pruebas y generación de gráficas
tests/           pruebas unitarias (incluye B&B vs. fuerza bruta)
results/         resultados (CSV/JSON) y figuras
```

## Requisitos

Python ≥ 3.10 y `matplotlib` (solo para las gráficas). Los algoritmos usan
únicamente la biblioteca estándar.

```bash
pip install matplotlib
```

## Ejecución (un comando)

```bash
make run                                   # los 3 algoritmos sobre instances/n10.json
make run INSTANCE=instances/n15.json ALGO=metaheuristic
python main.py instances/n20.json --algo exact_bb --time-limit 60 --out results/n20
```

Otros objetivos del Makefile:

| comando            | qué hace                                                 |
|--------------------|----------------------------------------------------------|
| `make instances`   | regenera el dataset (semilla 2026)                       |
| `make test`        | ejecuta las pruebas unitarias                            |
| `make experiments` | 4 instancias × 3 algoritmos × 5 réplicas + memoria pico  |
| `make plots`       | genera las figuras de `results/`                         |
| `make all`         | todo lo anterior                                         |

## Formato de instancia (.json)

```json
{
  "name": "n10",
  "hub": [10.0, 10.0],
  "destinations": [[x, y], ...],
  "stations": [[x, y], ...],
  "no_fly": [[[x, y], [x, y], ...], ...],
  "risk_zones": [{"center": [x, y], "radius": r, "weight": w}],
  "battery": {"capacity": 22.17, "rate": 1.0},
  "wind": [wx, wy],
  "margin": 0.4
}
```

Unidades en km. El viento hace que el consumo dependa del sentido de vuelo
(grafo **dirigido**). `margin` es la distancia de seguridad con la que se
inflan los vértices de los polígonos para el grafo de visibilidad.

## Salida

Cada algoritmo imprime su frente de Pareto (distancia, riesgo, recargas). Con
`--out` se guardan además el JSON con las permutaciones, la gráfica del frente
y el mapa con la ruta de compromiso.
