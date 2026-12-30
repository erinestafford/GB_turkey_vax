#!/usr/bin/env python3
"""Main single-visit vaccination-timing optimisation.

One array element per arm: for each culling policy, the no-vaccination
control, weeks 00-51, and the validation control, which does not depend on the
chosen week and so runs alongside. finalise then writes the all-week summary
and ranking, selects the best week per policy, and validates it on the
independent seed set. Each arm writes its own checkpoint, so array tasks never
share a file and any rerun resumes.

Usage:
    python vax_weeks_cluster.py count          # number of stage-1 array tasks
    python vax_weeks_cluster.py list           # index -> arm table
    python vax_weeks_cluster.py arm INDEX      # run one stage-1 arm
    python vax_weeks_cluster.py finalise       # stage 2
"""
from __future__ import annotations

import os

# One thread per worker process: stops numpy/BLAS oversubscribing the allocation.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

# =============================================================================
# CONFIGURATION (identical to the local script)
# =============================================================================

OUTPUT_DIR = Path(os.environ.get(
    "VAX_OUTPUT_DIR",
    SCRIPT_DIR / "new_unconditioned_vaccination_optimization_coupled"))
N_SEEDS = 10000  # for EACH vaccination week and no-vaccination control
START_SEED = 10_000_000
VALIDATION_N_SEEDS = 20_000  # independent seed holdout; selected week and control only
VALIDATION_START_SEED = 30_000_000
CULLING_STRATEGIES = ["farm", "cohort"]  # farm arms resume from existing results
N_WEEKS = 52
N_DAYS = 365
DT_DAYS = 1.0
PERIOD_LENGTH_DAYS = 7
import run_settings as rs   # shared with every other script in this folder
INITIAL_AGES_WEEKS = rs.INITIAL_AGES_WEEKS
MODEL_PARAMETER_OVERRIDES = dict(rs.MODEL_PARAMETER_OVERRIDES)
ECONOMIC_PARAMETER_OVERRIDES: dict[str, Any] = {}
ODE_METHOD = rs.ODE_METHOD
EULER_MAX_SUBSTEP_DAYS = rs.EULER_MAX_SUBSTEP_DAYS
BOOSTING = False
MIN_WEEKS_BETWEEN_VACCINATIONS = None
INFECTION_THRESHOLD = 1.0
N_JOBS = -1          # -1 = use the CPUs SLURM allocated to this job
BATCH_SIZE = 200     # tasks per checkpoint (raised automatically for big allocations)
CONFIDENCE_LEVEL = 0.95

TRAIN_PHASE = "unconditional_optimization"
VALID_PHASE = "unconditional_validation"


def _model():
    """Import the model and economics modules inside a worker."""
    import turkey_vaccination_model_v2 as tvm
    import turkey_profit_optimization_v2 as tpo
    return tvm, tpo


def resolve_n_jobs() -> int:
    """Number of worker processes to use."""
    if N_JOBS != -1:
        if N_JOBS < 1:
            raise ValueError("N_JOBS must be -1 or a positive integer")
        return int(N_JOBS)
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return max(1, int(slurm))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def training_seeds() -> np.ndarray:
    """The seed set every training arm shares."""
    return np.arange(START_SEED, START_SEED + N_SEEDS, dtype=np.int64)


def validation_seeds() -> np.ndarray:
    """The independent validation seed set."""
    return np.arange(VALIDATION_START_SEED,
                     VALIDATION_START_SEED + VALIDATION_N_SEEDS, dtype=np.int64)


# =============================================================================
# SCHEDULES
# =============================================================================

def no_vaccination_schedule() -> np.ndarray:
    """An all-zero schedule of the right length."""
    n_periods = int(math.ceil(N_DAYS / PERIOD_LENGTH_DAYS))
    return np.zeros(n_periods, dtype=int)


def schedule_for_slot(slot: int) -> np.ndarray:
    """A schedule with one visit in the given week."""
    schedule = no_vaccination_schedule()
    schedule[int(slot)] = 1
    return schedule


def schedule_label(schedule: Sequence[int]) -> str:
    """File-name label for a schedule."""
    slots = np.flatnonzero(np.asarray(schedule, dtype=int) == 1)
    if len(slots) == 0:
        return "no_vaccination"
    return "_".join(f"weekslot_{int(slot):02d}" for slot in slots)


def vaccination_day(schedule: Sequence[int]) -> float:
    """Day of year of the first visit, or nan if there is none."""
    slots = np.flatnonzero(np.asarray(schedule, dtype=int) == 1)
    if len(slots) == 0:
        return np.nan
    return float(int(slots[0]) * PERIOD_LENGTH_DAYS + 1)


# =============================================================================
# SIMULATION
# =============================================================================

def build_daily_summary(out: pd.DataFrame) -> pd.DataFrame:
    """Collapse cohort-level output to one row per day.

        Inputs:  out
        Returns: daily DataFrame with an outbreak_active flag
    """
    tvm, _ = _model()
    work = out.copy()
    work["living_birds_cohort"] = work[tvm.LIVING_STATE_NAMES].sum(axis=1)
    work["latent_birds_cohort"] = work["E_s"] + work["E_c"]
    work["infectious_birds_cohort"] = work["Is"] + work["Ic"]
    work["infected_birds_cohort"] = (
        work["latent_birds_cohort"] + work["infectious_birds_cohort"]
    )
    daily = (
        work.groupby("day", sort=True)
        .agg(
            living_birds=("living_birds_cohort", "sum"),
            latent_birds=("latent_birds_cohort", "sum"),
            infectious_birds=("infectious_birds_cohort", "sum"),
            infected_birds=("infected_birds_cohort", "sum"),
            daily_vaccinated=("daily_vaccinated", "max"),
            daily_boosted=("daily_boosted", "max"),
            daily_culled=("daily_culled", "max"),
            daily_harvested=("daily_harvested", "max"),
            wild_bird_introductions=("daily_wild_bird_introductions", "max"),
            between_cohort_introductions=("daily_between_cohort_introductions", "max"),
        )
        .reindex(range(N_DAYS), fill_value=0.0)
        .rename_axis("day")
        .reset_index()
    )
    daily["outbreak_active"] = (
        daily["infectious_birds"] >= INFECTION_THRESHOLD
    ).astype(int)
    return daily


def count_outbreak_episodes(active: Sequence[int]) -> int:
    """Number of separate runs of outbreak-active days."""
    active = np.asarray(active, dtype=bool)
    padded = np.concatenate(([False], active, [False]))
    return int(np.sum(np.diff(padded.astype(int)) == 1))


def first_outbreak_day(daily: pd.DataFrame) -> float:
    """First outbreak-active day, or nan if there is none."""
    hits = np.flatnonzero(daily["outbreak_active"].to_numpy(dtype=bool))
    return float(hits[0]) if len(hits) else np.nan


def first_positive_day(daily: pd.DataFrame, column: str) -> float:
    """First day on which a column is positive, or nan."""
    idx = np.flatnonzero(daily[column].to_numpy(float) > 0)
    return float(daily["day"].iloc[idx[0]]) if len(idx) else np.nan


def outbreak_onset_days(daily: pd.DataFrame) -> list[int]:
    """Day of each outbreak onset."""
    active = daily["outbreak_active"].to_numpy(dtype=bool)
    return daily.loc[active & ~np.r_[False, active[:-1]], "day"].astype(int).tolist()


def simulate_one(task: dict[str, Any]) -> dict[str, Any]:
    """Simulate one arm and seed.

        Inputs:  task with phase, culling_strategy, vaccination, schedule and seed
        Returns: dict of epidemic and economic outcomes for that run
    """
    tvm, tpo = _model()
    kwargs = dict(MODEL_PARAMETER_OVERRIDES)
    kwargs["culling_strategy"] = task["culling_strategy"]
    params = tvm.TurkeyFarmParameters(**kwargs)
    econ = tpo.EconomicParameters()
    for name, value in ECONOMIC_PARAMETER_OVERRIDES.items():
        if not hasattr(econ, name):
            raise AttributeError(f"Unknown economic parameter {name!r}.")
        setattr(econ, name, value)

    farm = tvm.build_farm(params=params, initial_ages_weeks=INITIAL_AGES_WEEKS,
                          vaccinate_on_creation=False)
    opening_ids = {int(c.cohort_id) for c in farm.active_cohorts()
                   if float(c.age_weeks) > 1e-8}
    rng = np.random.default_rng(int(task["seed"]))

    out = tvm.simulate_farm(
        farm=farm,
        n_days=N_DAYS,
        start_day=0,
        dt_days=DT_DAYS,
        vaccinate=bool(task["vaccination"]),
        vaccination_schedule=np.asarray(task["schedule"], dtype=int),
        period_length_days=PERIOD_LENGTH_DAYS,
        boosting=BOOSTING,
        min_weeks_between_vaccinations=MIN_WEEKS_BETWEEN_VACCINATIONS,
        apply_culling=True,
        apply_harvest=True,
        ode_method=ODE_METHOD,
        record=True,
        stochastic_wild_bird_introductions=True,
        rng=rng,
        counterfactual_seed=int(task["seed"]),
        euler_max_substep_days=EULER_MAX_SUBSTEP_DAYS,
    )
    daily = build_daily_summary(out)
    economics = tpo.evaluate_profit_from_output(
        out=out, params=params, econ=econ, dt_days=DT_DAYS,
        return_components=True, opening_cohort_ids=opening_ids,
    )
    return {
        "phase": task["phase"],
        "culling_strategy": task["culling_strategy"],
        "vaccination": int(task["vaccination"]),
        "schedule_label": schedule_label(task["schedule"]),
        "vaccination_day": vaccination_day(task["schedule"]),
        "seed": int(task["seed"]),
        "had_outbreak": int(daily["outbreak_active"].any()),
        "n_outbreaks": count_outbreak_episodes(daily["outbreak_active"].to_numpy()),
        "first_outbreak_day": first_outbreak_day(daily),
        "first_wild_bird_introduction_day": first_positive_day(daily, "wild_bird_introductions"),
        "first_between_cohort_introduction_day": first_positive_day(daily, "between_cohort_introductions"),
        "outbreak_onset_days": ";".join(map(str, outbreak_onset_days(daily))),
        "outbreak_days": int(daily["outbreak_active"].sum()),
        "peak_infected_birds": float(daily["infected_birds"].max()),
        "peak_infectious_birds": float(daily["infectious_birds"].max()),
        "peak_latent_birds": float(daily["latent_birds"].max()),
        "infectious_bird_days": float(daily["infectious_birds"].sum()),
        "infected_bird_days": float(daily["infected_birds"].sum()),
        "wild_bird_introductions": float(daily["wild_bird_introductions"].sum()),
        "birds_culled": float(daily["daily_culled"].sum()),
        "birds_harvested": float(daily["daily_harvested"].sum()),
        "birds_vaccinated": float(daily["daily_vaccinated"].sum()),
        "birds_boosted": float(daily["daily_boosted"].sum()),
        **{key: float(value) for key, value in economics.items()},
    }


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point for one task."""
    return simulate_one(task)


# =============================================================================
# CHECKPOINTED TASK RUNNER
# =============================================================================

KEY_COLS = ["phase", "culling_strategy", "vaccination", "schedule_label", "seed"]


def task_key(task: dict[str, Any]) -> tuple:
    """Identity of one task, used to resume from a checkpoint."""
    return (str(task["phase"]), str(task["culling_strategy"]),
            int(task["vaccination"]), schedule_label(task["schedule"]),
            int(task["seed"]))


def row_key(row) -> tuple:
    """Identity of one checkpoint row, matching task_key."""
    return (str(row.phase), str(row.culling_strategy), int(row.vaccination),
            str(row.schedule_label), int(row.seed))


def run_tasks(tasks: list[dict[str, Any]], checkpoint_file: Path,
              description: str) -> pd.DataFrame:
    """Run a list of tasks in parallel, saving results as they finish.

        Inputs:  tasks, checkpoint_file, description
        Returns: DataFrame of the requested tasks only
        Modifies: writes the checkpoint CSV
    """
    print(f"\n{description}")
    print(f"Requested: {len(tasks):,}", flush=True)

    if checkpoint_file.exists():
        completed = pd.read_csv(checkpoint_file)
        completed_keys = {row_key(r) for r in completed.itertuples(index=False)}
        print(f"Checkpoint rows: {len(completed):,}", flush=True)
    else:
        completed = pd.DataFrame()
        completed_keys = set()

    remaining = [t for t in tasks if task_key(t) not in completed_keys]
    print(f"Remaining: {len(remaining):,}", flush=True)

    if remaining:
        def save_rows(rows):
            """Merge new rows into the checkpoint and write it."""
            nonlocal completed
            if not rows:
                return
            new = pd.DataFrame(rows)
            completed = (new.copy() if completed.empty
                         else pd.concat([completed, new], ignore_index=True))
            completed = completed.drop_duplicates(subset=KEY_COLS, keep="last")
            tmp = checkpoint_file.with_suffix(".csv.tmp")
            completed.to_csv(tmp, index=False)
            tmp.replace(checkpoint_file)

        n_jobs = resolve_n_jobs()
        batch_size = max(BATCH_SIZE, 8 * n_jobs)
        print(f"Workers: {n_jobs}, batch size: {batch_size}", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for start in range(0, len(remaining), batch_size):
                batch = remaining[start:start + batch_size]
                futures = [executor.submit(_worker, t) for t in batch]
                rows = []
                for future in as_completed(futures):
                    rows.append(future.result())
                    done += 1
                save_rows(rows)
                print(f"  {done:,}/{len(remaining):,} done; "
                      f"checkpoint rows: {len(completed):,}", flush=True)

    # Keep only rows for the requested tasks (ignores stale rows from other seed sets).
    wanted = {task_key(t) for t in tasks}
    mask = [row_key(r) in wanted for r in completed.itertuples(index=False)]
    return completed.loc[mask].reset_index(drop=True)


def arm_path(phase: str, culling: str, slot: int | None) -> Path:
    """Checkpoint CSV path for one arm."""
    label = "no_vaccination" if slot is None else f"weekslot_{slot:02d}"
    prefix = "raw" if phase == TRAIN_PHASE else "validation_raw"
    return OUTPUT_DIR / f"{prefix}_{culling}_{label}.csv"


def run_arm(phase: str, culling: str, slot: int | None) -> pd.DataFrame:
    """Run one arm, or load it if the array has already done so.

        Inputs:  phase, culling, slot (None for the control)
        Returns: DataFrame with one row per seed
    """
    seeds = training_seeds() if phase == TRAIN_PHASE else validation_seeds()
    schedule = no_vaccination_schedule() if slot is None else schedule_for_slot(slot)
    tasks = [dict(phase=phase, culling_strategy=culling,
                  vaccination=(slot is not None), schedule=schedule, seed=int(s))
             for s in seeds]
    path = arm_path(phase, culling, slot)
    label = "no_vaccination" if slot is None else f"weekslot_{slot:02d}"
    tag = "VALIDATION " if phase == VALID_PHASE else ""
    raw = run_tasks(tasks, path, f"{tag}{culling} / {label}")
    if len(raw) != len(seeds):
        raise RuntimeError(f"Incomplete results in {path}: {len(raw)} / {len(seeds)}")
    return raw


# =============================================================================
# STAGE 1: ARRAY TASK TABLE
# =============================================================================

def stage1_arms() -> list[tuple[str, str, int | None]]:
    """Every stage-1 arm, one per array index."""
    arms = []
    for culling in CULLING_STRATEGIES:
        arms.append((TRAIN_PHASE, culling, None))
        arms.extend((TRAIN_PHASE, culling, slot) for slot in range(N_WEEKS))
        if VALIDATION_N_SEEDS > 0:
            arms.append((VALID_PHASE, culling, None))
    return arms


def cmd_arm(index: int) -> None:
    """Run the stage-1 arm at one array index."""
    arms = stage1_arms()
    if not 0 <= index < len(arms):
        raise SystemExit(f"Array index {index} out of range 0..{len(arms) - 1}")
    phase, culling, slot = arms[index]
    print(f"Array index {index}: phase={phase}, culling={culling}, "
          f"slot={'control' if slot is None else slot}", flush=True)
    raw = run_arm(phase, culling, slot)
    print(f"Done: {len(raw):,} rows, mean profit {raw['profit'].mean():,.2f}")


# =============================================================================
# STAGE 2: SUMMARY, SELECTION, VALIDATION
# =============================================================================

OUTCOMES = (
    "profit", "harvest_revenue", "hatchling_cost", "culling_cost",
    "maintenance_cost", "vaccination_cost", "birds_culled",
    "birds_harvested", "birds_vaccinated", "birds_boosted",
    "had_outbreak", "n_outbreaks", "outbreak_days", "first_outbreak_day",
    "peak_infected_birds", "peak_infectious_birds", "peak_latent_birds",
    "infectious_bird_days", "infected_bird_days", "wild_bird_introductions",
    "first_wild_bird_introduction_day", "first_between_cohort_introduction_day",
)


def mean_ci(x):
    """Two-sided t confidence interval for a sample mean.

    Inputs:  x
    Returns: (lower, upper)
    """
    from scipy.stats import t as student_t
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    avg = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
    half = float(student_t.ppf((1 + CONFIDENCE_LEVEL) / 2, len(x) - 1) * se)
    return avg - half, avg + half


def summarise(raw, control=None):
    """Summarise one arm, with paired differences if a control is given.

        Inputs:  raw, control
        Returns: dict of summary statistics
    """
    _, tpo = _model()
    row = {"n_seeds": len(raw),
           "fraction_runs_vaccinated": float((raw.birds_vaccinated > 0).mean()),
           "median_birds_vaccinated": float(raw.birds_vaccinated.median())}
    for key in OUTCOMES:
        if key not in raw.columns:
            continue
        x = raw[key].to_numpy(dtype=float)
        finite = np.isfinite(x).any()
        row[f"{key}_mean"] = float(np.nanmean(x)) if finite else np.nan
        row[f"{key}_median"] = float(np.nanmedian(x)) if finite else np.nan
        lo, hi = mean_ci(x)
        row[f"{key}_ci95_lower"] = lo
        row[f"{key}_ci95_upper"] = hi
    successes = int(raw.had_outbreak.sum())
    row["outbreak_probability"] = successes / len(raw)
    lo, hi = tpo.wilson_interval(successes, len(raw), confidence_level=CONFIDENCE_LEVEL)
    row["outbreak_probability_ci95_lower"] = lo
    row["outbreak_probability_ci95_upper"] = hi
    if control is not None:
        metrics = ["profit", "birds_culled", "birds_harvested", "birds_vaccinated", "had_outbreak"]
        paired = raw[["seed"] + metrics].merge(
            control[["seed"] + metrics], on="seed", suffixes=("_vax", "_control"),
            validate="one_to_one")
        if len(paired) != len(raw) or len(paired) != len(control):
            raise RuntimeError("Missing paired seed results")
        for metric in metrics:
            delta = paired[f"{metric}_vax"] - paired[f"{metric}_control"]
            row[f"delta_{metric}_mean"] = float(delta.mean())
            row[f"delta_{metric}_median"] = float(delta.median())
            lo, hi = mean_ci(delta)
            row[f"delta_{metric}_ci95_lower"] = lo
            row[f"delta_{metric}_ci95_upper"] = hi
    return row


def cmd_finalise() -> None:
    """Summarise every week, select the best, and validate it.

        Modifies: writes the all-week, ranking, best-week and validation CSVs
    """
    train = training_seeds()
    valid = validation_seeds()
    if set(map(int, valid)) & set(map(int, train)):
        raise ValueError("Training and validation seed sets overlap")
    pd.DataFrame({"seed": train}).to_csv(OUTPUT_DIR / "seeds.csv", index=False)

    # ---- all-week summary (arms already computed by the array; run_arm just loads)
    summaries = []
    for culling in CULLING_STRATEGIES:
        control = run_arm(TRAIN_PHASE, culling, None)
        summaries.append({"culling_strategy": culling, "schedule_label": "no_vaccination",
                          "vaccination_week_slot": -1, "vaccination_day": np.nan,
                          **summarise(control)})
        for slot in range(N_WEEKS):
            arm = run_arm(TRAIN_PHASE, culling, slot)
            s = {"culling_strategy": culling,
                 "schedule_label": f"weekslot_{slot:02d}",
                 "vaccination_week_slot": slot,
                 "vaccination_day": slot * PERIOD_LENGTH_DAYS + 1,
                 **summarise(arm, control)}
            summaries.append(s)
            print(f"{culling} week {slot:02d}: mean profit = {s['profit_mean']:,.2f}, "
                  f"paired profit gain = {s['delta_profit_mean']:,.2f}", flush=True)

    summary = pd.DataFrame(summaries)
    summary.to_csv(OUTPUT_DIR / "all_week_summary.csv", index=False)

    vaccines = summary.loc[summary.vaccination_week_slot >= 0].copy()
    vaccines["rank_within_culling"] = (vaccines.groupby("culling_strategy")
                                       ["profit_mean"].rank(ascending=False, method="min"))
    vaccines.sort_values(["culling_strategy", "rank_within_culling"]).to_csv(
        OUTPUT_DIR / "ranked_vaccination_weeks.csv", index=False)
    best = (vaccines.sort_values(["culling_strategy", "profit_mean"],
                                 ascending=[True, False])
                    .groupby("culling_strategy", as_index=False).head(1).copy())
    best["vaccination_improves_expected_profit_vs_no_vax"] = best.delta_profit_mean > 0
    best.to_csv(OUTPUT_DIR / "best_week_by_culling.csv", index=False)

    print("\nBest week per culling strategy (irrespective of profitability vs no vaccination):")
    print(best[["culling_strategy", "vaccination_week_slot", "vaccination_day",
                "profit_mean", "delta_profit_mean", "delta_profit_ci95_lower",
                "delta_profit_ci95_upper", "fraction_runs_vaccinated",
                "vaccination_improves_expected_profit_vs_no_vax"]].to_string(index=False))

    # ---- independent validation of the selected week(s)
    if VALIDATION_N_SEEDS > 0:
        pd.DataFrame({"seed": valid}).to_csv(OUTPUT_DIR / "validation_seeds.csv", index=False)
        val_rows = []
        for row in best.itertuples(index=False):
            culling = str(row.culling_strategy)
            week = int(row.vaccination_week_slot)
            control = run_arm(VALID_PHASE, culling, None)   # computed by the array
            vaccinated = run_arm(VALID_PHASE, culling, week)  # computed here
            val_rows.append(dict(culling_strategy=culling, vaccination_week_slot=week,
                                 schedule_label=f"weekslot_{week:02d}",
                                 **summarise(vaccinated, control)))
            v = val_rows[-1]
            print(f"VALIDATION: {culling}, week {week}, "
                  f"paired gain {v['delta_profit_mean']:,.2f} "
                  f"(95% CI {v['delta_profit_ci95_lower']:,.2f} to "
                  f"{v['delta_profit_ci95_upper']:,.2f})")
        pd.DataFrame(val_rows).to_csv(OUTPUT_DIR / "independent_validation_summary.csv",
                                      index=False)

    with open(OUTPUT_DIR / "coupling_method.txt", "w") as f:
        f.write("Potential-event CRN coupling: common per-day, per-house wild-bird exposure "
                "and per-day, per-movement between-cohort uniform random variables.\n"
                "House IDs remain stable through harvest/culling and restocking.\n"
                "This couples underlying exposure opportunities, not infection trajectories.\n")
    print(f"\nAll raw results and summaries saved under {OUTPUT_DIR.resolve()}")


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    """Dispatch the count, list, arm and finalise commands."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count", help="print the number of stage-1 array tasks")
    sub.add_parser("list", help="print the array index -> arm table")
    p_arm = sub.add_parser("arm", help="run one stage-1 arm")
    p_arm.add_argument("index", type=int, nargs="?",
                       default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    sub.add_parser("finalise", help="summaries, best week, validation")
    args = parser.parse_args()

    if args.cmd == "count":
        print(len(stage1_arms()))
        return
    if args.cmd == "list":
        for i, (phase, culling, slot) in enumerate(stage1_arms()):
            print(f"{i}\t{phase}\t{culling}\t{'no_vaccination' if slot is None else slot}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rs.guard(OUTPUT_DIR)
    if args.cmd == "arm":
        if args.index is None:
            raise SystemExit("Give an index or run inside a SLURM array")
        cmd_arm(int(args.index))
    elif args.cmd == "finalise":
        cmd_finalise()


if __name__ == "__main__":
    main()
