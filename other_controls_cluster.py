#!/usr/bin/env python3
"""Culling-trigger and permanent-poult scenarios, paired with the main run.

One array task is one arm of N_SEEDS simulations: 25 mortality-trigger levels
crossed with no vaccination and one visit, giving 50 tasks, plus one task for
permanent poult vaccination. Model settings are forced to match the main run,
so the permanent-poult arm is compared with the main run's existing
no-vaccination and best-week results rather than rerunning them.

Usage:
    python other_controls_cluster.py count | list
    python other_controls_cluster.py arm INDEX
    python other_controls_cluster.py finalise
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ============================ SETTINGS =======================================
N_SEEDS = 10_000
START_SEED = 10_000_000              # same seeds as the main run
CULLING = "farm"
TRIGGER_MIN, TRIGGER_MAX, TRIGGER_POINTS = 1.5, 10.0, 25
INCLUDE_BASELINE_TRIGGER = 2.9       # snapped onto the grid; None to disable
VACCINATION_WEEK = None              # None = best farm week from main run

MAIN_DIR = HERE / "new_unconditioned_vaccination_optimization_coupled"
OUT = HERE / "other_control_decisions"

# Shared with the main run (run_settings.py).
import run_settings as rs
START_AGES = rs.INITIAL_AGES_WEEKS
MODEL_OVERRIDES = dict(rs.MODEL_PARAMETER_OVERRIDES)
# =============================================================================


def _configure():
    """Point the shared runner at the main-run settings, in workers too.

    Returns: the configured other_controls_common module
    """
    import other_controls_common as occ
    occ.START_AGES = START_AGES
    occ.MODEL_OVERRIDES = dict(MODEL_OVERRIDES)
    occ.ODE_METHOD = rs.ODE_METHOD
    occ.EULER_SUBSTEP = rs.EULER_MAX_SUBSTEP_DAYS
    return occ


def n_jobs() -> int:
    """Number of worker processes to use."""
    v = os.environ.get("SLURM_CPUS_PER_TASK")
    if v:
        return max(1, int(v))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def seeds() -> range:
    """The seed range shared with the main run."""
    return range(START_SEED, START_SEED + N_SEEDS)


def trigger_levels() -> np.ndarray:
    """The mortality-trigger grid, with the baseline snapped onto it.

        Returns: array of trigger multipliers
    """
    levels = np.linspace(TRIGGER_MIN, TRIGGER_MAX, TRIGGER_POINTS)
    b = INCLUDE_BASELINE_TRIGGER
    if b is not None and TRIGGER_MIN <= b <= TRIGGER_MAX:
        levels[np.argmin(np.abs(levels - b))] = b
        levels = np.sort(levels)
    return levels


def best_week() -> int:
    """The best whole-farm vaccination week from the main run."""
    if VACCINATION_WEEK is not None:
        return int(VACCINATION_WEEK)
    best = pd.read_csv(MAIN_DIR / "best_week_by_culling.csv")
    row = best.loc[best.culling_strategy.eq(CULLING)]
    if len(row) != 1:
        raise RuntimeError(f"No unique {CULLING} row in best_week_by_culling.csv")
    return int(row.iloc[0].vaccination_week_slot)


def arms() -> list[dict]:
    """Every arm this script can run, one per array index."""
    out = []
    for level in trigger_levels():
        for policy in ("no_vaccination", "one_visit"):
            out.append(dict(kind="trigger", level=float(level), policy=policy))
    out.append(dict(kind="poult", level=None, policy="permanent_poults"))
    return out


def arm_path(arm: dict) -> Path:
    """Output CSV path for one arm."""
    if arm["kind"] == "trigger":
        return (OUT / "culling_trigger" /
                f"raw_{CULLING}_trigger_{arm['level']:.4f}_{arm['policy']}.csv")
    return OUT / "permanent_poult_vaccination" / f"raw_{CULLING}_permanent_poults.csv"


def arm_tasks(arm: dict) -> list[dict]:
    """One simulation task per seed for an arm."""
    week = best_week() if arm["policy"] == "one_visit" else None
    tasks = []
    for s in seeds():
        t = dict(seed=s, culling=CULLING, policy=arm["policy"], week=week,
                 permanent=(arm["policy"] == "permanent_poults"))
        if arm["kind"] == "trigger":
            t["mortality_trigger_multiplier"] = arm["level"]
        tasks.append(t)
    return tasks


def _run(task):
    """Worker entry point that configures the runner first."""
    return _configure().run_one(task)


def run_arm(arm: dict) -> pd.DataFrame:
    """Run one arm in parallel, resuming from any checkpoint.

        Inputs:  arm
        Returns: DataFrame with one row per seed
        Modifies: writes the arm CSV
    """
    occ = _configure()
    occ.check_model()
    path = arm_path(arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    tasks = arm_tasks(arm)
    done = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    have = set(done.seed.astype(int)) if len(done) else set()
    todo = [t for t in tasks if int(t["seed"]) not in have]
    print(f"{path.name}: {len(todo):,} remaining of {len(tasks):,}", flush=True)
    if todo:
        workers = n_jobs()
        batch = max(200, 8 * workers)
        with ProcessPoolExecutor(max_workers=workers, initializer=_configure) as pool:
            for begin in range(0, len(todo), batch):
                rows = list(pool.map(_run, todo[begin:begin + batch]))
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done = done.drop_duplicates("seed", keep="last")
                tmp = path.with_suffix(".tmp")
                done.to_csv(tmp, index=False)
                os.replace(tmp, path)
                print(f"  saved {len(done):,}/{len(tasks):,}", flush=True)
    done = done.loc[done.seed.astype(int).isin(set(seeds()))]
    if len(done) != N_SEEDS:
        raise RuntimeError(f"Incomplete {path}: {len(done)} / {N_SEEDS}")
    return done


def load_main(label: str) -> pd.DataFrame:
    """Load one arm of the main run.

        Inputs:  label
        Returns: DataFrame restricted to this script's seeds
    """
    path = MAIN_DIR / f"raw_{CULLING}_{label}.csv"
    df = pd.read_csv(path)
    df = df.loc[df.seed.astype(int).isin(set(seeds()))]
    if len(df) != N_SEEDS:
        raise RuntimeError(f"{path} has {len(df)} of {N_SEEDS} seeds")
    return df


def finalise() -> None:
    """Summarise both scenarios and check the baseline arm against the main run.

        Modifies: writes a summary CSV for each scenario
    """
    occ = _configure()
    week = best_week()
    print(f"Culling: {CULLING}; one-visit week: {week}")

    # ---- culling trigger
    rows, by_level = [], {}
    for arm in (a for a in arms() if a["kind"] == "trigger"):
        by_level.setdefault(arm["level"], {})[arm["policy"]] = run_arm(arm)
    for level, d in sorted(by_level.items()):
        c, v = d["no_vaccination"], d["one_visit"]
        occ.validate_seed_sets(c, v)
        rows.append(dict(culling_strategy=CULLING, mortality_trigger_multiplier=level,
                         policy="no_vaccination", **occ.policy_summary(c)))
        rows.append(dict(culling_strategy=CULLING, mortality_trigger_multiplier=level,
                         policy="one_visit", vaccination_week_slot=week,
                         **occ.policy_summary(v), **occ.paired_summary(v, c)))
    out = OUT / "culling_trigger"
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame({"mortality_trigger_multiplier": trigger_levels()}).to_csv(
        out / "parameter_levels.csv", index=False)
    print("Saved", out / "summary.csv")

    # Consistency check: baseline trigger arm must reproduce the main run.
    import turkey_vaccination_model_v2 as tvm
    default = float(tvm.TurkeyFarmParameters(**MODEL_OVERRIDES).mortality_trigger_multiplier)
    if default in by_level:
        new = by_level[default]["no_vaccination"][["seed", "profit"]]
        old = load_main("no_vaccination")[["seed", "profit"]]
        diff = new.merge(old, on="seed", suffixes=("_new", "_main"))
        gap = float((diff.profit_new - diff.profit_main).abs().max())
        print(f"CHECK trigger {default} control vs main control: max |profit diff| = {gap:.6g}"
              + ("  (OK)" if gap < 1e-6 else "  <-- settings do NOT match main run"))

    # ---- permanent poult vaccination, paired with existing main-run arms
    perm = run_arm(next(a for a in arms() if a["kind"] == "poult"))
    control = load_main("no_vaccination")
    one = load_main(f"weekslot_{week:02d}")
    for d in (one, perm):
        occ.validate_seed_sets(d, control)
    rows = [
        dict(culling_strategy=CULLING, policy="no_vaccination", **occ.policy_summary(control)),
        dict(culling_strategy=CULLING, policy="one_visit", vaccination_week_slot=week,
             **occ.policy_summary(one), **occ.paired_summary(one, control)),
        dict(culling_strategy=CULLING, policy="permanent_poults",
             **occ.policy_summary(perm), **occ.paired_summary(perm, control)),
        dict(culling_strategy=CULLING, policy="permanent_minus_one_visit",
             **occ.paired_summary(perm, one)),
    ]
    out = OUT / "permanent_poult_vaccination"
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print("Saved", out / "summary.csv")


def main() -> None:
    """Dispatch the count, list, arm and finalise commands."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    sub.add_parser("list")
    a_ = sub.add_parser("arm")
    a_.add_argument("index", type=int)
    sub.add_parser("finalise")
    a = p.parse_args()
    if a.cmd == "count":
        print(len(arms()))
    elif a.cmd == "list":
        for i, arm in enumerate(arms()):
            lvl = "" if arm["level"] is None else f"{arm['level']:.4f}"
            print(f"{i}\t{arm['kind']}\t{lvl}\t{arm['policy']}")
    elif a.cmd == "arm":
        rs.guard(OUT)
        rs.guard(MAIN_DIR)      # main run must use the same settings
        all_arms = arms()
        if not 0 <= a.index < len(all_arms):
            raise SystemExit(f"Index out of range 0..{len(all_arms) - 1}")
        print(f"Array index {a.index}: {all_arms[a.index]}, {n_jobs()} workers", flush=True)
        run_arm(all_arms[a.index])
    else:
        rs.guard(OUT)
        rs.guard(MAIN_DIR)
        finalise()


if __name__ == "__main__":
    main()
