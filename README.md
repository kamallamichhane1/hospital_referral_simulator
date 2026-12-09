# Gandaki referral simulator: code package (v3)

All network values (beds, coordinates, ICU/obstetric LOS) are ASSUMED unless loaded from the register; see the register for sources.

## Setup
Windows PowerShell:  `python -m venv .venv` then `.venv\Scripts\Activate.ps1` then `pip install -r requirements.txt` then `python -m pytest -q`
macOS/Linux:         `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python -m pytest -q`

## Run everything in one command
`python run_all.py` runs every pipeline step whose outputs are missing, in order, then rebuilds the tables and figures.
`python run_all.py --list` shows steps and rough times; `--dry-run`, `--only`, `--from`, `--skip`, `--quick` and `--force` are described in
`python run_all.py --help`. It checks that all needed packages are installed before the first step starts and stops at the first failure
(log in results/pipeline_log.txt). Tests: `python -m pytest -q`.

## Core (your original files, unchanged)
referral_sim_core.py, run_experiments_E1_E2_E4.py, test_referral_sim.py

## Simulator additions
| File | Role |
|---|---|
| referral_sim_simpy.py | SimPy event loop; identical results to the core engine (test_simpy_engine.py) |
| strategies_extra.py | S6 static prior, S7 dead reckoning, S4h-hard (hard-threshold forecaster, `tau`) |
| sensitivity_common.py | bed scale at constant demand (core untouched) |
| herding.py | herding index |
| run_closure_E4b.py | monsoon closures for S0, S2, S3, S5 and the information-free spreader (S5 with every report lost), closure 0 to 0.25; `--force` reruns |
| run_all.py | the whole pipeline in order (see above) |
| predictors_io.py, train_forecaster.py | LightGBM/logistic forecasters; `python train_forecaster.py [load] [referral_share]` |

## Experiments (each prints or writes to ./results; long ones are resumable)
| Command | Time | What |
|---|---|---|
| python train_forecaster.py ; train_forecaster.py 0.5 ; train_forecaster.py 0.9 (repeat with referral share 0.4) | 2 min each | forecasters per load and referral share; default register share is 0.10, 0.40 is sensitivity |
| python run_experiment_E3.py ; python analyse_E3.py | 12 min | forecast vs stale |
| python run_ablation_E3b.py | 4 min | report attribution (see warning in tables) |
| python run_experiment_E3c.py ; analyse_E3c.py ; analyse_E3d.py | 5 min | information-free baselines |
| python run_experiment_E3e.py ; python run_threshold_sweep.py | 4 + 3 min | hard-rule forecaster; tune tau on seeds 101-130 and report held-out seeds 1-30; includes S3-soft control |
| python run_herding_test.py | 3 min | herding, S5 vs S2 |
| python run_sensitivity_salib.py morris ; ... sobol 128 (re-run until done) | 3 + 12 min | SALib sensitivity, 8 inputs incl. beds |
| python run_oat_joint.py oat ; python run_oat_joint.py joint | 6 + 2 min | one-at-a-time, then joint (Latin hypercube) |
| python validate_simulator.py checks ; ... calibrated | 1 + 2 min | register concordance, structural checks, register-base re-run |
| python make_results.py | seconds | thesis tables (results/tables.md, results/tables/*.csv), figures (results/figures), verdicts |

## Prototype (prototype/)
Dashboard (http://localhost:8501): capacity map with hospital names, staffed and free beds, report age, and a cyan ring for facilities
loaded from the register; referring places come from the API (`/origins`); recommendations can use S3, S3-soft, or the LightGBM S4h
forecast (S4h requires trained `models/predictors_load0.7_ref0.1.pkl` and matching LightGBM model); the results tab
shows the generated figures and tables from `results/`. Data preparation is in `prototype/dash_data.py` (unit-tested).
`python start.py` runs API (http://localhost:8000/docs) + dashboard (http://localhost:8501) on SQLite.
Register data: `python prototype/load_register.py <register.xlsx>` (fill blank coordinates in prototype/register_coordinates.csv first).
Real road times: run an OSRM server with Nepal OSM data, `set OSRM_URL=http://localhost:5000` then `python prototype/routing.py build` (not tested against a live OSRM; parsing is unit-tested with a mock).
PostgreSQL/PostGIS: `docker compose up --build`. Tested here without Docker on PostgreSQL 16 + PostGIS 3.4:
`TEST_DATABASE_URL=postgresql+psycopg2://user:pw@localhost/db python -m pytest prototype/test_prototype.py test_fhir.py`
FHIR: Location, HealthcareService, ServiceRequest, Bundle validated with fhir.resources (R4B); no SANER profile validation.
