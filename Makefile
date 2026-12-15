PY ?= python3
INSTANCE ?= instances/n10.json
ALGO ?= all
TIME_LIMIT ?= 30

.PHONY: run instances experiments plots test all clean

## make run [INSTANCE=instances/n15.json] [ALGO=exact_bb|geo_heuristic|metaheuristic|all]
run:
	$(PY) main.py $(INSTANCE) --algo $(ALGO) --time-limit $(TIME_LIMIT) --out results/run

instances:
	$(PY) -m instances.generate

experiments:
	$(PY) -m experiments.run_experiments --time-limit 20 --reps 5

plots:
	$(PY) -m experiments.make_plots

test:
	$(PY) -m unittest discover tests -v

all: instances test experiments plots

clean:
	rm -rf results/run results/demo __pycache__ */__pycache__
