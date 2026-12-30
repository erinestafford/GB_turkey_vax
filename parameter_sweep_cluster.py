#!/usr/bin/env python3
"""One-at-a-time parameter sweep, with the vaccination week re-optimised per value.

Uses robustness_cluster.simulate, so the model call, seeds and pairing match
the main run. One array task is one parameter value.

    screen    control and weeks 00-51 on the first SCREEN_SEEDS seeds
    confirm   control and the TOP_K screened weeks on all seeds
    finalise  best week and paired gain against that value's own control

Usage:
    python parameter_sweep_cluster.py count | list
    python parameter_sweep_cluster.py run screen|confirm INDEX
    python parameter_sweep_cluster.py finalise
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robustness_cluster as rc   # shared simulate(); not modified here

# ============================ SETTINGS =======================================
OUT = Path(os.environ.get("SWEEP_OUT", HERE / "robustness" / "parameter_sweep"))
N_POINTS = 15
SCREEN_SEEDS = 1_000
TOP_K = 10
N_WEEKS = 52


def _inv_days(d):          # period in days -> rate per day
    """Convert a period in days to a rate per day."""
    return 1.0 / d


def _inv_weeks(w):         # duration in weeks -> rate per day
    """Convert a duration in weeks to a rate per day."""
    return 1.0 / (7.0 * w)


def _ident(x):
    """Pass the axis value through unchanged."""
    return x


# (group, model attribute, axis label, values on the axis, axis->model, log axis)
PARAMETERS = [
    # ---- vaccine effects (main text)
    ("vaccine", "immunity_rate", "Time to protection (days)",
     np.linspace(1, 30, N_POINTS), _inv_days, False),
    ("vaccine", "v_to_s_rate", "Mean duration of protection (weeks)",
     np.linspace(2, 52, N_POINTS), _inv_weeks, False),
    ("vaccine", "vaccine_susceptibility_multiplier_V", "Relative susceptibility after vaccination",
     np.geomspace(0.001, 1.0, N_POINTS), _ident, True),
    ("vaccine", "prop_clinical_vax", "Clinical fraction when vaccinated",
     np.linspace(0.01, 1.0, N_POINTS), _ident, False),
    # ---- breach / between-cohort transmission
    ("breach", "breach_probability", "Breach probability",
     np.linspace(0, 1, N_POINTS), _ident, False),
    ("breach", "max_contamination_dose", "Maximum contamination dose (EID50)",
     np.logspace(1, 6, N_POINTS), _ident, True),
    ("breach", "infectious_dose_50", "Infectious dose D50 (EID50)",
     np.logspace(1, 6, N_POINTS), _ident, True),
    ("breach", "transfer_efficiency", "Transfer efficiency",
     np.linspace(0, 1, N_POINTS), _ident, False),
    ("breach", "movements_per_day", "Movements per day",
     np.round(np.linspace(0, 20, N_POINTS)), _ident, False),   # model uses whole movements
    # ---- infection
    ("infection", "beta_within", "Within-cohort transmission rate",
     np.linspace(0, 10, N_POINTS), _ident, False),
    ("infection", "wild_bird_contact_rate", "Wild-bird contact rate",
     np.linspace(0, 0.1, N_POINTS), _ident, False),
    ("infection", "latent_rate", "Latent period (days)",
     np.linspace(0.1, 14, N_POINTS), _inv_days, False),
    ("infection", "mortality_rate_c", "Clinical mortality rate (per day)",
     np.linspace(0.001, 0.99, N_POINTS), _ident, False),
    ("infection", "recovery_rate_s", "Subclinical recovery period (days)",
     np.linspace(1, 30, N_POINTS), _inv_days, False),
    # ---- production
    ("production", "harvest_age_weeks", "Harvest age (weeks)",
     np.linspace(12, 20, N_POINTS), _ident, False),
    ("production", "restock_delay_weeks", "Restocking delay (weeks)",
     np.linspace(1, 6, N_POINTS), _ident, False),
]
# =============================================================================


def levels() -> list[dict]:
    """Every parameter value this script can sweep, one per array index.

        Returns: list of dicts holding the axis value and the model value
    """
    out = []
    for group, attr, label, values, to_model, log in PARAMETERS:
        for i, v in enumerate(values):
            out.append(dict(name=f"{attr}_{i:02d}", group=group, parameter=attr, label=label,
                            point=i, value=float(v), model_value=float(to_model(float(v))),
                            log_axis=log))
    return out


def level_by_name(name: str) -> dict:
    """Look up one sweep level by name."""
    return next(l for l in levels() if l["name"] == name)


def arm_path(level: dict, slots) -> Path:
    """Output CSV path for one level and schedule."""
    return OUT / "scenarios" / level["name"] / f"raw_{rc.label_for(slots)}.csv"


def run_arm(level: dict, slots, seeds: list[int]) -> pd.DataFrame:
    """Run one level and schedule on a seed set, resuming from any checkpoint.

        Inputs:  level, slots, seeds
        Returns: DataFrame with one row per seed
        Modifies: writes the arm CSV
    """
    path = arm_path(level, slots)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    have = set(done.seed.astype(int)) if len(done) else set()
    overrides = {level["parameter"]: level["model_value"]}
    todo = [dict(overrides=overrides, slots=tuple(slots), seed=s) for s in seeds if s not in have]
    if todo:
        print(f"{level['name']} {rc.label_for(slots)}: {len(todo):,} to run", flush=True)
        workers = rc.n_jobs()
        batch = max(100, 8 * workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for b in range(0, len(todo), batch):
                rows = list(pool.map(rc.simulate, todo[b:b + batch]))
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done = done.drop_duplicates("seed", keep="last")
                tmp = path.with_suffix(".tmp")
                done.to_csv(tmp, index=False)
                os.replace(tmp, path)
    done = done.loc[done.seed.astype(int).isin(set(seeds))].sort_values("seed")
    if len(done) != len(seeds):
        raise RuntimeError(f"Incomplete {path}: {len(done)} / {len(seeds)}")
    return done.reset_index(drop=True)


def screen_seeds() -> list[int]:
    """The first SCREEN_SEEDS seeds of the main run."""
    return rc.train_seeds(SCREEN_SEEDS)


def screened(level: dict) -> pd.DataFrame:
    """Rank the weeks by screened mean profit.

    Weeks in which no birds are vaccinated are not options.

    Inputs:  level
    Returns: DataFrame of week and screened mean profit, best first
    """
    rows = []
    for w in range(N_WEEKS):
        d = run_arm(level, (w,), screen_seeds())
        if d.birds_vaccinated.max() <= 0:
            continue
        rows.append(dict(week=w, screen_profit_mean=float(d.profit.mean())))
    return pd.DataFrame(rows).sort_values(["screen_profit_mean", "week"],
                                          ascending=[False, True]).reset_index(drop=True)


def run_screen(level: dict) -> None:
    """Screen the control and every week for one level."""
    for slots in [()] + [(w,) for w in range(N_WEEKS)]:
        run_arm(level, slots, screen_seeds())


def run_confirm(level: dict) -> None:
    """Run the control and the TOP_K screened weeks for one level."""
    run_arm(level, (), rc.train_seeds())
    for w in screened(level).week.head(TOP_K):
        run_arm(level, (int(w),), rc.train_seeds())


def finalise() -> None:
    """Select the best week for every level and pair it with that level's control.

        Modifies: writes the screening and best-week CSVs
    """
    best_rows, screen_rows = [], []
    for lv in levels():
        meta = {k: lv[k] for k in ("group", "parameter", "label", "point", "value", "model_value")}
        ctrl_s = run_arm(lv, (), screen_seeds())
        for w in range(N_WEEKS):
            d = run_arm(lv, (w,), screen_seeds())
            if d.birds_vaccinated.max() <= 0:
                continue
            screen_rows.append(dict(**meta, week=w, **rc.paired(d, ctrl_s)))
        ctrl = run_arm(lv, (), rc.train_seeds())
        conf = []
        for w in screened(lv).week.head(TOP_K):
            d = run_arm(lv, (int(w),), rc.train_seeds())
            conf.append((float(d.profit.mean()), int(w), d))
        conf.sort(key=lambda t: (-t[0], t[1]))
        _, bw, bd = conf[0]
        best_rows.append(dict(**meta, best_week=bw,
                              confirmed_weeks=";".join(str(c[1]) for c in conf),
                              control_profit_mean=float(ctrl.profit.mean()),
                              control_outbreak_probability=float(ctrl.had_outbreak.mean()),
                              **rc.level(bd), **rc.paired(bd, ctrl)))
        print(f"{lv['name']}: best week {bw}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(screen_rows).to_csv(OUT / "sweep_screen_all_weeks.csv", index=False)
    pd.DataFrame(best_rows).to_csv(OUT / "sweep_best_week.csv", index=False)
    print("Saved", OUT / "sweep_best_week.csv")


def main() -> None:
    """Dispatch the count, list, run and finalise commands."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["count", "list", "run", "finalise"])
    p.add_argument("stage", nargs="?", choices=["screen", "confirm"])
    p.add_argument("index", nargs="?", type=int)
    a = p.parse_args()
    if a.cmd in ("run", "finalise"):
        rc.rs.guard(OUT)
    if a.cmd == "count":
        print(len(levels()))
    elif a.cmd == "list":
        for i, l in enumerate(levels()):
            print(i, l["name"], f"{l['value']:g}", f"(model value {l['model_value']:g})")
    elif a.cmd == "run":
        lv = levels()[a.index]
        print(f"{a.stage} {a.index}: {lv['name']} = {lv['value']:g}, {rc.n_jobs()} workers", flush=True)
        (run_screen if a.stage == "screen" else run_confirm)(lv)
    else:
        finalise()


if __name__ == "__main__":
    main()
