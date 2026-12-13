#!/usr/bin/env bash
# Phase P0 end to end: prepare shared data, build every scenario preset for seed 100, run tests.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m fdia prepare -v
python -m fdia build-scenarios --seed 100
python -m fdia build-run --scenario C_coordinated --seed 105 --overlay config/scenarios/shifted.yaml
python -m pytest -q
