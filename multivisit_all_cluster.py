#!/usr/bin/env python3
"""Exhaustive two- and three-visit vaccination schedules under whole-farm culling.

Every schedule of two or three visits in weeks with birds on the farm, at
least MIN_GAP_WEEKS apart. Reuses robustness_cluster.simulate, so the model
call, seeds and coupling match the main run and every result pairs with it.

    screen    all schedules on the first SCREEN_SEEDS seeds, CHUNK per task
    confirm   the TOP_K screened schedules per visit count, on all seeds
    finalise  best schedule per visit count, then the validation seeds, paired
              with no vaccination and with the best single visit

Usage:
    python multivisit_all_cluster.py count screen|confirm
    python multivisit_all_cluster.py list  screen|confirm
    python multivisit_all_cluster.py run   screen|confirm INDEX
    python multivisit_all_cluster.py finalise
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import robustness_cluster as rc          # simulate(), seeds, labels, periods
import run_settings as rs

# ============================ SETTINGS =======================================
MIN_GAP_WEEKS = 5        # protection peaks about 4.3 weeks after a dose
VISITS = (2, 3)
SCREEN_SEEDS = 1_000     # first 1,000 of the main-run seeds
CHUNK = 50               # schedules per screening task
TOP_K = 20               # screened schedules per number of visits re-run on 10,000 seeds
OUT = Path(os.environ.get("MULTIVISIT_OUT", HERE / "multivisit_all"))
MAIN_DIR = rc.MAIN_DIR
SLIM = ["seed", "profit", "had_outbreak", "birds_culled", "birds_vaccinated"]
# =============================================================================


def active_weeks() -> list[int]:
    """Weeks in which a visit would find birds on the farm."""
    return sorted(w for period in rc.compute_periods() for w in period)


def all_schedules() -> list[tuple[int, ...]]:
    """Every schedule meeting the visit-count and gap rules.

        Returns: list of week tuples
    """
    weeks = active_weeks()
    out = []
    for v in VISITS:
        for c in itertools.combinations(weeks, v):
            if all(b - a >= MIN_GAP_WEEKS for a, b in zip(c, c[1:])):
                out.append(tuple(c))
    return out


def chunks() -> list[list[tuple[int, ...]]]:
    """The schedules split into screening tasks of CHUNK each."""
    s = all_schedules()
    return [s[i:i + CHUNK] for i in range(0, len(s), CHUNK)]


# ----------------------------------------------------------------- screening
def _sim(task):
    """Simulate one schedule and seed, keeping only the slim columns."""
    row = rc.simulate(task)
    return {"schedule_label": row["schedule_label"], "visits": len(task["slots"]),
            **{k: row[k] for k in SLIM}}


def run_screen(index: int) -> None:
    """Screen one chunk of schedules on the screening seeds.

        Inputs:  index into chunks()
        Modifies: writes that chunk's CSV
    """
    group = chunks()[index]
    path = OUT / "screen" / f"chunk_{index:04d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    have = set(zip(done.schedule_label, done.seed.astype(int))) if len(done) else set()
    seeds = rc.train_seeds(SCREEN_SEEDS)
    todo = [dict(overrides={}, slots=s, seed=seed) for s in group for seed in seeds
            if (rc.label_for(s), seed) not in have]
    print(f"chunk {index}: {len(group)} schedules, {len(todo):,} simulations to run", flush=True)
    workers = rc.n_jobs()
    batch = max(200, 16 * workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for b in range(0, len(todo), batch):
            rows = list(pool.map(_sim, todo[b:b + batch], chunksize=4))
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            tmp = path.with_suffix(".tmp")
            done.to_csv(tmp, index=False)
            os.replace(tmp, path)
            print(f"  saved {len(done):,}", flush=True)


def screen_summary() -> pd.DataFrame:
    """Rank the screened schedules by mean profit within visit count.

        Returns: DataFrame of every schedule with its screening statistics
    """
    expected = {rc.label_for(s): s for s in all_schedules()}
    files = sorted((OUT / "screen").glob("chunk_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d.drop_duplicates(["schedule_label", "seed"], keep="last")
    g = d.groupby("schedule_label").agg(visits=("visits", "first"), n=("seed", "size"),
                                        profit_mean=("profit", "mean"),
                                        outbreak_probability=("had_outbreak", "mean"),
                                        birds_culled_mean=("birds_culled", "mean")).reset_index()
    missing = set(expected) - set(g.schedule_label[g.n == SCREEN_SEEDS])
    if missing:
        raise RuntimeError(f"Screening incomplete: {len(missing)} schedules missing seeds")
    g["slots"] = g.schedule_label.map(lambda l: ";".join(map(str, expected[l])))
    g["rank_within_visits"] = g.groupby("visits").profit_mean.rank(ascending=False, method="first").astype(int)
    return g.sort_values(["visits", "rank_within_visits"]).reset_index(drop=True)


# ----------------------------------------------------------------- full runs
def run_full(slots, seeds, validation=False) -> pd.DataFrame:
    """Run one schedule on a seed set, resuming from any checkpoint.

    Inputs:  slots, seeds, validation
    Returns: DataFrame with one row per seed
    Modifies: writes the arm CSV
    """
    prefix = "validation_raw" if validation else "raw"
    path = OUT / "arms" / f"{prefix}_{rc.label_for(slots)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    have = set(done.seed.astype(int)) if len(done) else set()
    todo = [dict(overrides={}, slots=tuple(slots), seed=s) for s in seeds if s not in have]
    print(f"{path.name}: {len(todo):,} remaining of {len(seeds):,}", flush=True)
    if todo:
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
        raise RuntimeError(f"Incomplete {path}")
    return done.reset_index(drop=True)


def confirm_list() -> list[tuple[int, ...]]:
    """The TOP_K screened schedules for each visit count."""
    s = screen_summary()
    top = s.loc[s.rank_within_visits <= TOP_K]
    return [tuple(int(x) for x in t.split(";")) for t in top.slots]


def run_confirm(index: int) -> None:
    """Run one confirmation schedule on the full seed set."""
    run_full(confirm_list()[index], rc.train_seeds())


# ----------------------------------------------------------------- finalise
def finalise() -> None:
    """Confirm, select and validate the best schedule per visit count.

        Modifies: writes the screening, confirmation and best-by-visits CSVs
    """
    summary = screen_summary()
    summary.to_csv(OUT / "screen_all_schedules.csv", index=False)
    seeds = rc.train_seeds()
    ctrl = rc.load_main("no_vaccination")
    v_ctrl = rc.load_main("no_vaccination", validation=True)
    best1 = pd.read_csv(MAIN_DIR / "best_week_by_culling.csv")
    w1 = int(best1.loc[best1.culling_strategy.eq(rc.CULLING)].iloc[0].vaccination_week_slot)
    single = rc.load_main(f"weekslot_{w1:02d}")
    vfile = MAIN_DIR / f"validation_raw_{rc.CULLING}_weekslot_{w1:02d}.csv"
    v_single = (rc.load_main(f"weekslot_{w1:02d}", validation=True) if vfile.is_file()
                else run_full((w1,), rc.validation_seeds(), validation=True))

    confirmed = []
    for slots in confirm_list():
        d = run_full(slots, seeds)
        confirmed.append(dict(visits=len(slots), schedule_label=rc.label_for(slots),
                              slots=";".join(map(str, slots)), **rc.level(d),
                              **rc.paired(d, ctrl), **rc.paired(d, single, prefix="vs_best_single")))
    conf = pd.DataFrame(confirmed).sort_values(["visits", "profit_mean"], ascending=[True, False])
    conf.to_csv(OUT / "confirmed_top_schedules.csv", index=False)

    rows = [dict(visits=1, schedule_label=rc.label_for((w1,)), slots=str(w1), **rc.level(single),
                 **rc.paired(single, ctrl), **rc.paired(v_single, v_ctrl, prefix="validation_delta"))]
    best_by_v = {}
    for v, g in conf.groupby("visits"):
        b = g.iloc[0]
        slots = tuple(int(x) for x in b.slots.split(";"))
        train = run_full(slots, seeds)
        val = run_full(slots, rc.validation_seeds(), validation=True)
        best_by_v[int(v)] = (slots, train, val)
        rows.append(dict(visits=int(v), schedule_label=rc.label_for(slots), slots=b.slots,
                         **rc.level(train), **rc.paired(train, ctrl),
                         **rc.paired(train, single, prefix="vs_best_single"),
                         **rc.paired(val, v_ctrl, prefix="validation_delta"),
                         **rc.paired(val, v_single, prefix="validation_vs_best_single")))
    if 2 in best_by_v and 3 in best_by_v:
        _, t2, v2 = best_by_v[2]
        _, t3, v3 = best_by_v[3]
        rows[-1].update(rc.paired(t3, t2, prefix="vs_best_two"))
        rows[-1].update(rc.paired(v3, v2, prefix="validation_vs_best_two"))
    pd.DataFrame(rows).to_csv(OUT / "best_by_visits.csv", index=False)
    print("Saved", OUT / "best_by_visits.csv", flush=True)


# ----------------------------------------------------------------- CLI
def main() -> None:
    """Dispatch the count, list, run and finalise commands."""
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("count", "list"):
        sp = sub.add_parser(c)
        sp.add_argument("kind", choices=("screen", "confirm"))
    sp = sub.add_parser("run")
    sp.add_argument("kind", choices=("screen", "confirm"))
    sp.add_argument("index", type=int)
    sub.add_parser("finalise")
    a = p.parse_args()

    if a.cmd in ("run", "finalise"):
        rs.guard(OUT)
        rs.guard(MAIN_DIR)
    if a.cmd == "count":
        print(len(chunks()) if a.kind == "screen" else TOP_K * len(VISITS))
    elif a.cmd == "list":
        if a.kind == "screen":
            for i, g in enumerate(chunks()):
                print(i, rc.label_for(g[0]), "...", rc.label_for(g[-1]), f"({len(g)} schedules)")
        else:
            print(f"Top {TOP_K} screened schedules for each of {VISITS} visits "
                  "(chosen after screening finishes)")
    elif a.cmd == "run":
        (run_screen if a.kind == "screen" else run_confirm)(a.index)
    else:
        finalise()


if __name__ == "__main__":
    main()
