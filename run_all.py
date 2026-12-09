"""One command for the whole pipeline, in the right order.

    python run_all.py                 run every step whose outputs are missing, then build tables and figures
    python run_all.py --list          show the steps, expected outputs and rough times
    python run_all.py --dry-run       show what would run now, run nothing
    python run_all.py --only E3,make_results     run named steps only (names from --list)
    python run_all.py --from E3c      start at a step
    python run_all.py --skip sobol    skip steps
    python run_all.py --force         rerun even when outputs exist (scripts that checkpoint their own work, such as
                                      E3, E3c, E3e and sobol, reuse those checkpoints: delete the files in results/ to recompute)
    python run_all.py --quick         skip the long steps (marked slow in --list)
    python run_all.py --no-tests      skip the pytest run at the start

A step counts as finished when all its output files exist (delete a file, or use --force, to redo it).
Before anything runs, every package the chosen steps need is checked, so a missing install shows up in seconds,
not after twenty minutes. The pipeline stops at the first failure and writes results/pipeline_log.txt.
Times are single-core estimates from the README, not measurements on your machine."""
import argparse, importlib, os, subprocess, sys, time, datetime as dt
from dataclasses import dataclass, field
from typing import List

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


@dataclass
class Step:
    name: str
    cmds: List[List[str]]                 # run in order; each is an argv after the python executable
    outputs: List[str]                    # paths relative to HERE; the step is done when all exist
    minutes: float
    needs: List[str] = field(default_factory=list)   # importable module names
    slow: bool = False
    repeat_until_done: int = 1            # re-run cmds until outputs exist (budgeted, resumable scripts)
    force_flag: List[str] = field(default_factory=list)   # extra argv for scripts with their own 'already done' guard


STEPS: List[Step] = [
    Step("forecasters", [["train_forecaster.py"], ["train_forecaster.py", "0.5"], ["train_forecaster.py", "0.9"],
                         ["train_forecaster.py", "0.7", "0.4"], ["train_forecaster.py", "0.5", "0.4"],
                         ["train_forecaster.py", "0.9", "0.4"]],
         ["models/predictors_load0.7_ref0.1.pkl", "models/predictors_load0.5_ref0.1.pkl",
          "models/predictors_load0.9_ref0.1.pkl", "models/predictors_load0.7_ref0.4.pkl",
          "models/predictors_load0.5_ref0.4.pkl", "models/predictors_load0.9_ref0.4.pkl",
          "models/lightgbm_occupancy_load0.7_ref0.1.txt", "models/lightgbm_occupancy_load0.5_ref0.1.txt",
          "models/lightgbm_occupancy_load0.9_ref0.1.txt", "models/lightgbm_occupancy_load0.7_ref0.4.txt",
          "models/lightgbm_occupancy_load0.5_ref0.4.txt", "models/lightgbm_occupancy_load0.9_ref0.4.txt",
          "results/forecaster_eval.csv"], 12,
         ["lightgbm", "sklearn", "pandas"]),
    Step("E1_E2_E4", [["run_experiments_E1_E2_E4.py"]], ["results/raw.csv"], 8, ["pandas"]),
    Step("E3", [["run_experiment_E3.py"], ["analyse_E3.py"]], ["results/E3/refs.csv", "results/E3_summary.csv"], 12, ["lightgbm", "simpy", "pandas"], slow=True),
    Step("E3b", [["run_ablation_E3b.py"]], ["results/E3b_report_attribution.csv"], 4, ["lightgbm", "simpy", "pandas"]),
    Step("E3c", [["run_experiment_E3c.py"], ["analyse_E3c.py"], ["analyse_E3d.py"]],
         ["results/E3c/load0.5.csv", "results/E3c/load0.7.csv", "results/E3c/load0.9.csv", "results/E3c_summary.csv", "results/E3d_vs_noinfo.csv"],
         5, ["lightgbm", "simpy", "pandas"]),
    Step("E3e", [["run_experiment_E3e.py"], ["run_threshold_sweep.py"]], ["results/E3e/N168.csv", "results/E3f_threshold_sweep.csv"], 7, ["lightgbm", "simpy", "pandas"]),
    Step("herding", [["run_herding_test.py"]], ["results/herding_test.csv"], 3, ["simpy", "pandas"]),
    Step("morris", [["run_sensitivity_salib.py", "morris", "0.1"],
                    ["run_sensitivity_salib.py", "morris", "0.4"]],
         ["results/E4_morris_ref0.1.csv", "results/E4_morris_ref0.4.csv"], 6, ["SALib", "simpy", "pandas"]),
    Step("sobol", [["run_sensitivity_salib.py", "sobol", "128", "0.1"],
                   ["run_sensitivity_salib.py", "sobol", "128", "0.4"]],
         ["results/E4_sobol_ref0.1.csv", "results/E4_sobol_ref0.4.csv"], 24,
         ["SALib", "simpy", "pandas"], slow=True, repeat_until_done=40),
    Step("oat_joint", [["run_oat_joint.py", "oat"], ["run_oat_joint.py", "joint"]], ["results/E4_oat.csv", "results/E4_joint_robustness.csv"], 8, ["simpy", "pandas"]),
    Step("validate", [["validate_simulator.py", "checks"], ["validate_simulator.py", "calibrated"]],
         ["results/validation_structural.csv", "results/validation_calibrated.csv"], 3, ["simpy", "pandas"]),
    Step("closures", [["run_closure_E4b.py"]], ["results/E4b_closure.csv"], 1, ["pandas"], force_flag=["--force"]),
    Step("make_results", [["make_results.py"]], ["results/tables.md"], 0.2, ["pandas", "matplotlib", "tabulate"]),
]
ALWAYS_LAST = "make_results"             # tables are rebuilt on every run so they reflect the latest results


def by_name(steps):
    return {s.name: s for s in steps}


def done(step, root=HERE):
    return all(os.path.exists(os.path.join(root, o)) for o in step.outputs)


def select(steps, only=None, start=None, skip=(), quick=False, force=False, root=HERE):
    """Return (to_run, skipped) lists of (step, reason). Order of `steps` is always kept."""
    names = [s.name for s in steps]
    for n in list(only or []) + list(skip) + ([start] if start else []):
        if n not in names:
            raise SystemExit(f"unknown step '{n}'. Valid steps: {', '.join(names)}")
    run, skipped, started = [], [], start is None
    for s in steps:
        started = started or s.name == start
        if not started:
            skipped.append((s, "before --from")); continue
        if only and s.name not in only:
            skipped.append((s, "not in --only")); continue
        if s.name in skip:
            skipped.append((s, "--skip")); continue
        if quick and s.slow and not (only and s.name in only):
            skipped.append((s, "--quick (slow step)")); continue
        if done(s, root) and not force and s.name != ALWAYS_LAST:
            skipped.append((s, "outputs exist")); continue
        run.append(s)
    return run, skipped


def missing_packages(steps):
    miss = {}
    for s in steps:
        for m in s.needs:
            try:
                importlib.import_module(m)
            except Exception:
                miss.setdefault(m, []).append(s.name)
    return miss


def run_steps(steps, root=HERE, log=None, python=PY, runner=subprocess.run, force=False):
    """Run steps in order, stop at the first failure. Returns list of (name, status, seconds)."""
    results = []

    def say(msg):
        print(msg, flush=True)
        if log:
            log.write(msg + "\n"); log.flush()

    for s in steps:
        t0 = time.time(); say(f"\n=== {s.name} (about {s.minutes:g} min) {dt.datetime.now():%H:%M:%S}")
        ok = True
        for attempt in range(s.repeat_until_done):
            for cmd in s.cmds:
                if force and s.force_flag and cmd is s.cmds[0]:
                    cmd = cmd + s.force_flag
                say("$ python " + " ".join(cmd))
                rc = runner([python] + cmd, cwd=root).returncode
                if rc != 0:
                    ok = False; say(f"!! {' '.join(cmd)} exited with code {rc}"); break
            if not ok or done(s, root):
                break
        if ok and not done(s, root):
            ok = False; say(f"!! {s.name} finished its commands but these outputs are still missing: "
                            f"{[o for o in s.outputs if not os.path.exists(os.path.join(root, o))]}")
        results.append((s.name, "ok" if ok else "FAILED", time.time() - t0))
        if not ok:
            break
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=""); ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--skip", default=""); ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-preflight", action="store_true")
    a = ap.parse_args(argv)
    csv = lambda t: [x.strip() for x in t.split(",") if x.strip()]
    if a.list:
        print(f"{'step':14s} {'min':>5s}  {'state':8s} outputs")
        for s in STEPS:
            print(f"{s.name:14s} {s.minutes:5g}  {'done' if done(s) else 'todo':8s} {', '.join(s.outputs)}{'  [slow]' if s.slow else ''}")
        return 0
    to_run, skipped = select(STEPS, csv(a.only), a.start, csv(a.skip), a.quick, a.force)
    print("Will run: " + (", ".join(s.name for s in to_run) or "nothing"))
    for s, why in skipped:
        print(f"  skip {s.name}: {why}")
    print(f"Estimated time: about {sum(s.minutes for s in to_run):g} minutes (single core)")
    if a.dry_run:
        return 0
    if not a.no_preflight:
        miss = missing_packages(to_run)
        if miss:
            print("\nMissing packages (install them, then run again):")
            for m, who in miss.items():
                print(f"  {m}  (needed by: {', '.join(who)})")
            print("  pip install -r requirements.txt")
            return 2
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "pipeline_log.txt"), "a") as log:
        log.write(f"\n##### {dt.datetime.now():%Y-%m-%d %H:%M} run_all {' '.join(argv or sys.argv[1:])}\n")
        if not a.no_tests and not a.only:
            print("\n=== tests"); log.write("=== tests\n")
            rc = subprocess.run([PY, "-m", "pytest", "-q", "-x"], cwd=HERE).returncode
            if rc != 0:
                print("Tests failed: fix them first, or use --no-tests."); return rc
        res = run_steps(to_run, log=log, force=a.force)
        print("\nSummary"); log.write("\nSummary\n")
        for n, st, sec in res:
            line = f"  {n:14s} {st:7s} {sec / 60:5.1f} min"; print(line); log.write(line + "\n")
    return 0 if all(st == "ok" for _, st, _ in res) else 1


if __name__ == "__main__":
    sys.exit(main())
