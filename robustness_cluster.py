#!/usr/bin/env python3
"""Regional, demographic and multi-visit robustness analyses.

Every run uses whole-farm culling and the same model settings, seeds and
coupling as the main single-visit run, so results pair with its controls.

    stage1      baseline arms rerun to store the per-simulation price
                statistics price_A and price_B, so the price sensitivity can be
                done offline, and each region and demographic scenario screened
                on the first SCREEN_SEEDS seeds
    multivisit  one job per visit count and production-period combination;
                coordinate search, at most one visit per period, stopping in
                each direction after PATIENCE weeks without improvement
    confirm     per scenario, the control and TOP_K screened weeks on all seeds
    finalise    summaries, a consistency check against the main run, and
                validation of the best two- and three-visit schedules

Usage:
    python robustness_cluster.py periods          # find production periods
    python robustness_cluster.py count stage1|multivisit|confirm
    python robustness_cluster.py list  stage1|multivisit|confirm
    python robustness_cluster.py run   stage1|multivisit|confirm INDEX
    python robustness_cluster.py finalise
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ============================ SETTINGS =======================================
MAIN_DIR = HERE / "new_unconditioned_vaccination_optimization_coupled"
OUT = Path(os.environ.get("ROBUST_OUT", HERE / "robustness"))

CULLING = "farm"
START_SEED = 10_000_000          # same seeds as the main run
N_SEEDS = 10_000
SCREEN_SEEDS = 2_000             # first 2,000 of the same seeds
TOP_K = 5                        # screened weeks confirmed on all seeds
VALIDATION_START_SEED = 30_000_000
VALIDATION_N_SEEDS = 20_000

N_WEEKS = 52
N_DAYS = 365
PERIOD_DAYS = 7
import run_settings as rs        # identical to the main run
INITIAL_AGES = rs.INITIAL_AGES_WEEKS
BASE_MODEL = dict(rs.MODEL_PARAMETER_OVERRIDES)

# Regional double-Gaussian fits: h, p, m1, s1, m2, s2
REGIONS = {
    "East of England": [1.34260075, 0.28324852, 50.89251166, 102.13817834, 271.10098449, 38.08295893],
    "North East": [1.65812901, 0.3969049, 4.72030875, 61.76882231, 317.85711841, 30.20336898],
    "North West": [1.96435405, 0.50908247, 3.60590733, 64.65259719, 303.65656509, 55.06958149],
    "Scotland": [1.60939888, 0.3787163, 13.07352992, 65.09050448, 279.4679697, 53.67067213],
    "South East": [1.60828677, 0.6183429, 148.52922739, 18.02770719, 320.12333889, 56.11074626],
    "South West": [1.18713501, 0.263506792, 69.0175083, 159.998247, 285.653727, 32.1491114],
    "Wales": [1.85126221, 0.45989481, 44.60771714, 59.40335506, 293.88786279, 45.55527744],
    "West Midlands": [1.9460165, 0.48629403, 20.29643239, 69.82175564, 298.81261316, 45.34216583],
    "Yorkshire and The Humber": [1.26707393, 0.215723557, 18.2485181, 101.398475, 296.440077, 24.9915581],
}
# Demographic sensitivity (default 16 and 3 are the main run)
DEMOGRAPHICS = {
    "harvest_age_weeks": [12.0, 14.0, 18.0, 20.0],
    "restock_delay_weeks": [1.0, 2.0, 4.0, 6.0],
}

MULTI_VISITS = (2, 3)
PATIENCE = 2                     # stop after this many weeks without improvement
MAX_ROUNDS = 3                   # coordinate-search passes over the visits
# =============================================================================


def slug(text: str) -> str:
    """Lower-case name with every non-alphanumeric character replaced."""
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def scenarios() -> list[dict]:
    """Every region and demographic scenario.

        Returns: list of dicts holding the label and the model overrides
    """
    out = []
    for name, v in REGIONS.items():
        out.append(dict(name=f"region_{slug(name)}", group="region", label=name,
                        parameter="region", value=np.nan,
                        overrides=dict(zip(["h", "p", "m1", "s1", "m2", "s2"], map(float, v)))))
    for param, values in DEMOGRAPHICS.items():
        for value in values:
            out.append(dict(name=f"{param}_{value:g}", group="demographic", label=f"{param}={value:g}",
                            parameter=param, value=float(value), overrides={param: float(value)}))
    return out


BASELINE = dict(name="baseline", group="baseline", label="Baseline",
                parameter="none", value=np.nan, overrides={})


def scenario_by_name(name: str) -> dict:
    """Look up one scenario by name."""
    if name == "baseline":
        return BASELINE
    return next(s for s in scenarios() if s["name"] == name)


def n_jobs() -> int:
    """Number of worker processes to use."""
    v = os.environ.get("SLURM_CPUS_PER_TASK")
    if v:
        return max(1, int(v))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def train_seeds(n: int | None = None) -> list[int]:
    """The first n seeds of the main run."""
    n = N_SEEDS if n is None else n
    return list(range(START_SEED, START_SEED + n))


def validation_seeds() -> list[int]:
    """The independent validation seed set."""
    return list(range(VALIDATION_START_SEED, VALIDATION_START_SEED + VALIDATION_N_SEEDS))


def label_for(slots) -> str:
    """File-name label for a set of vaccination weeks."""
    slots = sorted(int(s) for s in slots)
    if not slots:
        return "no_vaccination"
    return "weekslots_" + "_".join(f"{s:02d}" for s in slots)


# =============================================================================
# SIMULATION (same model call as the main run, plus price statistics)
# =============================================================================

def _model():
    """Import the model and economics modules inside a worker."""
    import turkey_vaccination_model_v2 as tvm
    import turkey_profit_optimization_v2 as tpo
    return tvm, tpo


def price_statistics(out: pd.DataFrame, econ) -> tuple[float, float]:
    """Split harvest revenue into the two price terms.

    Revenue is exactly base_price * A + christmas_peak_price_per_bird * B,
    because per bird it is meat(age) * base * (1 - pulse) + peak * pulse. A and
    B are stored so the price sensitivity can be redone without rerunning.

    Inputs:  out, econ
    Returns: (A, B)
    """
    _, tpo = _model()
    A = B = 0.0
    for _, df_c in out.groupby("cohort_id", sort=False):
        rows = df_c.sort_values("day")
        rows = rows.loc[rows["H"] > 0]
        if rows.empty:
            continue
        r = rows.iloc[0]
        n = float(r["H"])
        age = float(r["age_weeks"])
        doy = (int(r["day"]) % 365) + 1
        dist = min(abs(doy - econ.price_peak_day), 365 - abs(doy - econ.price_peak_day))
        pulse = float(np.exp(-0.5 * (dist / econ.price_peak_width_days) ** 2))
        meat = float(tpo.saleable_meat_kg(age, econ))
        A += n * meat * (1.0 - pulse)
        B += n * pulse
    return A, B


def simulate(task: dict) -> dict:
    """Simulate one scenario, schedule and seed.

        Inputs:  task with overrides, slots and seed
        Returns: dict of epidemic and economic outcomes, with price_A and price_B
    """
    tvm, tpo = _model()
    params = tvm.TurkeyFarmParameters(culling_strategy=CULLING,
                                      **{**BASE_MODEL, **task["overrides"]})
    econ = tpo.EconomicParameters()
    farm = tvm.build_farm(params=params, initial_ages_weeks=INITIAL_AGES,
                          vaccinate_on_creation=False)
    opening = {int(c.cohort_id) for c in farm.active_cohorts() if float(c.age_weeks) > 1e-8}
    schedule = np.zeros(int(math.ceil(N_DAYS / PERIOD_DAYS)), dtype=int)
    for s in task["slots"]:
        schedule[int(s)] = 1
    seed = int(task["seed"])
    out = tvm.simulate_farm(
        farm=farm, n_days=N_DAYS, start_day=0, dt_days=1.0,
        vaccinate=bool(len(task["slots"])), vaccination_schedule=schedule,
        period_length_days=PERIOD_DAYS, boosting=False,
        min_weeks_between_vaccinations=None, apply_culling=True, apply_harvest=True,
        ode_method=rs.ODE_METHOD, record=True, stochastic_wild_bird_introductions=True,
        rng=np.random.default_rng(seed), counterfactual_seed=seed,
        euler_max_substep_days=rs.EULER_MAX_SUBSTEP_DAYS)
    ec = tpo.evaluate_profit_from_output(out=out, params=params, econ=econ, dt_days=1.0,
                                         return_components=True, opening_cohort_ids=opening)
    A, B = price_statistics(out, econ)
    work = out.assign(infectious=out["Is"] + out["Ic"],
                      infected=out["E_s"] + out["E_c"] + out["Is"] + out["Ic"])
    daily = work.groupby("day", sort=True).agg(
        infectious=("infectious", "sum"), infected=("infected", "sum"),
        culled=("daily_culled", "max"), harvested=("daily_harvested", "max"),
        vaccinated=("daily_vaccinated", "max"))
    active = daily["infectious"].to_numpy() >= 1.0
    return {
        "seed": seed, "schedule_label": label_for(task["slots"]),
        "had_outbreak": int(active.any()), "outbreak_days": int(active.sum()),
        "birds_culled": float(daily.culled.sum()),
        "birds_harvested": float(daily.harvested.sum()),
        "birds_vaccinated": float(daily.vaccinated.sum()),
        "infected_bird_days": float(daily.infected.sum()),
        "price_A": A, "price_B": B,
        **{k: float(v) for k, v in ec.items()},
    }


def arm_path(scenario: str, slots, validation: bool = False) -> Path:
    """Output CSV path for one scenario and schedule."""
    prefix = "validation_raw" if validation else "raw"
    return OUT / "scenarios" / scenario / f"{prefix}_{label_for(slots)}.csv"


def run_arm(scenario: str, slots, seeds: list[int], validation: bool = False) -> pd.DataFrame:
    """Run one scenario and schedule on a seed set, resuming from any checkpoint.

    Extending the seed list later runs only the new seeds.

    Inputs:  scenario, slots, seeds, validation
    Returns: DataFrame with one row per seed
    Modifies: writes the arm CSV
    """
    sc = scenario_by_name(scenario) if scenario != "multivisit" else BASELINE
    path = arm_path(scenario, slots, validation)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    have = set(done.seed.astype(int)) if len(done) else set()
    todo = [dict(overrides=sc["overrides"], slots=tuple(slots), seed=s)
            for s in seeds if s not in have]
    print(f"{path.relative_to(OUT)}: {len(todo):,} remaining of {len(seeds):,}", flush=True)
    if todo:
        workers = n_jobs()
        batch = max(100, 8 * workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for b in range(0, len(todo), batch):
                rows = list(pool.map(simulate, todo[b:b + batch]))
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done = done.drop_duplicates("seed", keep="last")
                tmp = path.with_suffix(".tmp")
                done.to_csv(tmp, index=False)
                os.replace(tmp, path)
                print(f"  saved {len(done):,}", flush=True)
    done = done.loc[done.seed.astype(int).isin(set(seeds))].sort_values("seed")
    if len(done) != len(seeds):
        raise RuntimeError(f"Incomplete {path}: {len(done)} / {len(seeds)}")
    return done.reset_index(drop=True)


# =============================================================================
# PRODUCTION PERIODS (disease-free probe of when birds are on the farm)
# =============================================================================

def compute_periods() -> list[list[int]]:
    """Find the weeks in which a visit would find birds on the farm.

    Probes a disease-free year once and caches the result, splitting the
    occupied weeks into production periods.

    Returns: list of week lists, one per production period
    """
    path = OUT / "production_periods.json"
    if path.is_file():
        return json.loads(path.read_text())["periods"]
    tvm, _ = _model()
    params = tvm.TurkeyFarmParameters(culling_strategy=CULLING,
                                      **{**BASE_MODEL, "wild_bird_contact_rate": 0.0})
    farm = tvm.build_farm(params=params, initial_ages_weeks=INITIAL_AGES,
                          vaccinate_on_creation=False)
    out = tvm.simulate_farm(farm=farm, n_days=N_DAYS, start_day=0, dt_days=1.0,
                            vaccinate=False, period_length_days=PERIOD_DAYS,
                            apply_culling=True, apply_harvest=True, ode_method=rs.ODE_METHOD,
                            record=True, stochastic_wild_bird_introductions=False,
                            rng=np.random.default_rng(0), euler_max_substep_days=rs.EULER_MAX_SUBSTEP_DAYS)
    active = out.groupby("day")["n_active_cohorts"].max()
    # A visit on day 7k acts on cohorts alive at the end of day 7k-1.
    occupied = [k for k in range(N_WEEKS)
                if (k == 0 and len(INITIAL_AGES) > 0) or active.get(7 * k - 1, 0) > 0]
    periods, current = [], []
    for k in range(N_WEEKS):
        if k in occupied:
            current.append(k)
        elif current:
            periods.append(current)
            current = []
    if current:
        periods.append(current)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"periods": periods,
                                "empty_weeks": [k for k in range(N_WEEKS) if k not in occupied]},
                               indent=1))
    return periods


# =============================================================================
# TASK TABLES
# =============================================================================

def stage1_tasks() -> list[dict]:
    """The baseline and screening arms, one per array index."""
    tasks = []
    for slots in [()] + [(w,) for w in range(N_WEEKS)]:
        tasks.append(dict(scenario="baseline", slots=slots, n=N_SEEDS))
    for sc in scenarios():
        for slots in [()] + [(w,) for w in range(N_WEEKS)]:
            tasks.append(dict(scenario=sc["name"], slots=slots, n=SCREEN_SEEDS))
    return tasks


def multivisit_tasks() -> list[dict]:
    """Every visit-count and production-period combination."""
    periods = compute_periods()
    return [dict(visits=v, periods=list(c))
            for v in MULTI_VISITS for c in itertools.combinations(range(len(periods)), v)]


def confirm_tasks() -> list[dict]:
    """The control and TOP_K screened weeks for every scenario."""
    return [dict(scenario=sc["name"], rank=r) for sc in scenarios() for r in range(TOP_K + 1)]


def screened_weeks(scenario: str) -> pd.DataFrame:
    """Rank the weeks by screened mean profit.

    Weeks in which no birds are vaccinated are not options.

    Inputs:  scenario
    Returns: DataFrame of week and screened mean profit, best first
    """
    seeds = train_seeds(SCREEN_SEEDS)
    rows = []
    for w in range(N_WEEKS):
        d = pd.read_csv(arm_path(scenario, (w,)))
        d = d.loc[d.seed.isin(set(seeds))]
        if len(d) != len(seeds):
            raise RuntimeError(f"Screen incomplete for {scenario} week {w}")
        if d.birds_vaccinated.max() <= 0:
            continue   # no birds on the farm that week: not a real vaccination option
        rows.append(dict(week=w, screen_profit_mean=float(d.profit.mean())))
    return pd.DataFrame(rows).sort_values(["screen_profit_mean", "week"],
                                          ascending=[False, True]).reset_index(drop=True)


# =============================================================================
# MULTI-VISIT COORDINATE SEARCH
# =============================================================================

def single_visit_profit() -> pd.Series:
    """Mean profit by week from the main single-visit run."""
    s = pd.read_csv(MAIN_DIR / "all_week_summary.csv")
    s = s.loc[s.culling_strategy.eq(CULLING) & (s.vaccination_week_slot >= 0)]
    return s.set_index("vaccination_week_slot")["profit_mean"]


def run_multivisit(task: dict) -> None:
    """Coordinate search for the best schedule in one set of production periods.

        Starts from the best single week in each period and moves one visit at a
        time until no move improves mean profit.

        Inputs:  task with visits and periods
        Modifies: writes the search log and the best schedule for that combination
    """
    periods = compute_periods()
    weeks = [periods[p] for p in task["periods"]]
    single = single_visit_profit()
    current = [max(ws, key=lambda w: single.get(w, -np.inf)) for ws in weeks]
    seeds = train_seeds()
    cache: dict[tuple, float] = {}
    log = []

    def value(slots):
        """Mean profit of a schedule, simulated once and cached."""
        key = tuple(sorted(slots))
        if key not in cache:
            cache[key] = float(run_arm("multivisit", key, seeds).profit.mean())
            log.append(dict(schedule_label=label_for(key), profit_mean=cache[key]))
            print(f"  {label_for(key)}: mean profit {cache[key]:,.2f}", flush=True)
        return cache[key]

    print(f"{task['visits']} visits, periods {task['periods']}, start {current}", flush=True)
    value(current)
    for rnd in range(MAX_ROUNDS):
        changed = False
        for i in range(len(current)):
            start = current[i]
            best_w, best_v = start, value(current)
            for step in (-1, 1):
                w, worse = start + step, 0
                while w in weeks[i] and worse < PATIENCE:
                    cand = current.copy()
                    cand[i] = w
                    v = value(cand)
                    if v > best_v:
                        best_w, best_v, worse = w, v, 0
                    else:
                        worse += 1
                    w += step
            if best_w != current[i]:
                current[i], changed = best_w, True
        print(f"Round {rnd + 1}: {label_for(current)} = {value(current):,.2f}", flush=True)
        if not changed:
            break
    out = OUT / "multivisit"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{task['visits']}v_periods_" + "_".join(map(str, task["periods"]))
    pd.DataFrame(log).to_csv(out / f"search_{tag}.csv", index=False)
    (out / f"best_{tag}.json").write_text(json.dumps(
        dict(visits=task["visits"], periods=task["periods"], slots=sorted(current),
             schedule_label=label_for(current), profit_mean=value(current),
             n_schedules_evaluated=len(cache)), indent=1))


# =============================================================================
# FINALISE
# =============================================================================

def mean_ci(x):
    """Mean and 95% t confidence interval of a sample.

        Inputs:  x
        Returns: (mean, lower, upper)
    """
    from scipy.stats import t as student_t
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    m = float(a.mean())
    if len(a) < 2:
        return m, np.nan, np.nan
    h = float(student_t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return m, m - h, m + h


def paired(test: pd.DataFrame, control: pd.DataFrame, prefix: str = "delta") -> dict:
    """Seed-paired differences between two arms.

        Inputs:  test, control, prefix for the column names
        Returns: dict of mean and confidence interval for each difference
    """
    x = test.merge(control, on="seed", suffixes=("_t", "_c"), validate="one_to_one")
    if len(x) != len(test) or len(x) != len(control):
        raise RuntimeError("Seed sets differ")
    row = {}
    for f in ("profit", "birds_culled", "had_outbreak", "birds_vaccinated"):
        m, lo, hi = mean_ci(x[f"{f}_t"] - x[f"{f}_c"])
        row.update({f"{prefix}_{f}_mean": m, f"{prefix}_{f}_ci95_lower": lo,
                    f"{prefix}_{f}_ci95_upper": hi})
    return row


def level(d: pd.DataFrame) -> dict:
    """Mean and confidence interval of each outcome for one arm.

        Inputs:  d
        Returns: dict of summary statistics
    """
    row = {"n_seeds": len(d)}
    for f in ("profit", "birds_culled", "had_outbreak", "birds_vaccinated"):
        m, lo, hi = mean_ci(d[f])
        row.update({f"{f}_mean": m, f"{f}_ci95_lower": lo, f"{f}_ci95_upper": hi})
    return row


def load_main(label: str, validation: bool = False) -> pd.DataFrame:
    """Load one arm of the main run, sorted by seed."""
    prefix = "validation_raw" if validation else "raw"
    d = pd.read_csv(MAIN_DIR / f"{prefix}_{CULLING}_{label}.csv")
    return d.sort_values("seed").reset_index(drop=True)


def finalise() -> None:
    """Summarise every scenario and validate the best multi-visit schedules.

        Checks first that the baseline rerun reproduces the main run and that the
        price statistics reproduce harvest revenue.

        Modifies: writes the scenario and multi-visit summary CSVs
    """
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = train_seeds()

    # ---- consistency: baseline rerun must reproduce the main run exactly
    base_ctrl = run_arm("baseline", (), seeds)
    main_ctrl = load_main("no_vaccination")
    gap = (base_ctrl.set_index("seed").profit - main_ctrl.set_index("seed").profit).abs().max()
    print(f"CHECK baseline control vs main control: max |profit diff| = {gap:.6g}"
          + ("  (OK)" if gap < 1e-6 else "  <-- does NOT match main run"), flush=True)
    rev_gap = 0.0
    _, tpo = _model()
    econ = tpo.EconomicParameters()
    for w in range(N_WEEKS):
        d = run_arm("baseline", (w,), seeds)
        rec = econ.base_meat_price_per_kg * d.price_A + econ.christmas_peak_price_per_bird * d.price_B
        rev_gap = max(rev_gap, float((rec - d.harvest_revenue).abs().max()))
    print(f"CHECK price statistics reproduce harvest revenue: max |diff| = {rev_gap:.6g}", flush=True)

    # ---- region / demographic scenarios
    best_rows, screen_rows = [], []
    for sc in scenarios():
        screen = screened_weeks(sc["name"])
        ctrl_screen = run_arm(sc["name"], (), train_seeds(SCREEN_SEEDS))
        for w in range(N_WEEKS):
            d = run_arm(sc["name"], (w,), train_seeds(SCREEN_SEEDS))
            screen_rows.append(dict(scenario=sc["name"], group=sc["group"], label=sc["label"],
                                    parameter=sc["parameter"], value=sc["value"], week=w,
                                    **level(d), **paired(d, ctrl_screen)))
        ctrl = run_arm(sc["name"], (), seeds)
        confirmed = []
        for w in screen.week.head(TOP_K):
            d = run_arm(sc["name"], (int(w),), seeds)
            confirmed.append((float(d.profit.mean()), int(w), d))
        confirmed.sort(key=lambda t: (-t[0], t[1]))
        _, best_w, best_d = confirmed[0]
        best_rows.append(dict(scenario=sc["name"], group=sc["group"], label=sc["label"],
                              parameter=sc["parameter"], value=sc["value"],
                              best_week=best_w, confirmed_weeks=";".join(str(c[1]) for c in confirmed),
                              control_profit_mean=float(ctrl.profit.mean()),
                              control_outbreak_probability=float(ctrl.had_outbreak.mean()),
                              **level(best_d), **paired(best_d, ctrl)))
    pd.DataFrame(screen_rows).to_csv(OUT / "scenario_screen_all_weeks.csv", index=False)
    pd.DataFrame(best_rows).to_csv(OUT / "scenario_best_week.csv", index=False)
    print("Saved", OUT / "scenario_best_week.csv", flush=True)

    # ---- multi-visit: best schedule per number of visits, plus validation
    mv = []
    for f in sorted((OUT / "multivisit").glob("best_*.json")):
        mv.append(json.loads(f.read_text()))
    if not mv:
        return
    mv = pd.DataFrame(mv)
    mv.to_csv(OUT / "multivisit_all_combinations.csv", index=False)
    rows = []
    best1 = pd.read_csv(MAIN_DIR / "best_week_by_culling.csv")
    w1 = int(best1.loc[best1.culling_strategy.eq(CULLING)].iloc[0].vaccination_week_slot)
    candidates = [(1, [w1], load_main(f"weekslot_{w1:02d}"),
                   load_main(f"weekslot_{w1:02d}", validation=True)
                   if (MAIN_DIR / f"validation_raw_{CULLING}_weekslot_{w1:02d}.csv").is_file() else None)]
    for v, g in mv.groupby("visits"):
        b = g.sort_values("profit_mean", ascending=False).iloc[0]
        slots = list(b.slots)
        train = run_arm("multivisit", slots, seeds)
        val = run_arm("multivisit", slots, validation_seeds(), validation=True)
        candidates.append((int(v), slots, train, val))
    v_ctrl = load_main("no_vaccination", validation=True)
    for v, slots, train, val in candidates:
        row = dict(visits=v, schedule_label=label_for(slots), slots=";".join(map(str, slots)),
                   **level(train), **paired(train, main_ctrl))
        if val is not None:
            row.update(paired(val, v_ctrl, prefix="validation_delta"))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "multivisit_best_by_visits.csv", index=False)
    print("Saved", OUT / "multivisit_best_by_visits.csv", flush=True)


# =============================================================================
# CLI
# =============================================================================

TABLES = {"stage1": stage1_tasks, "multivisit": multivisit_tasks, "confirm": confirm_tasks}


def run_task(kind: str, index: int) -> None:
    """Run one array task of the named table."""
    tasks = TABLES[kind]()
    if not 0 <= index < len(tasks):
        raise SystemExit(f"{kind} index {index} out of range 0..{len(tasks) - 1}")
    t = tasks[index]
    print(f"{kind} task {index}: {t}, {n_jobs()} workers", flush=True)
    if kind == "stage1":
        run_arm(t["scenario"], t["slots"], train_seeds(t["n"]))
    elif kind == "multivisit":
        run_multivisit(t)
    else:
        if t["rank"] == 0:
            run_arm(t["scenario"], (), train_seeds())
        else:
            w = int(screened_weeks(t["scenario"]).week.iloc[t["rank"] - 1])
            run_arm(t["scenario"], (w,), train_seeds())


def main() -> None:
    """Dispatch the periods, count, list, run and finalise commands."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["periods", "count", "list", "run", "finalise"])
    p.add_argument("kind", nargs="?", choices=list(TABLES))
    p.add_argument("index", nargs="?", type=int)
    a = p.parse_args()
    if a.cmd in ("periods", "run", "finalise"):
        rs.guard(OUT)
    if a.cmd == "finalise" or (a.cmd == "run" and a.kind == "multivisit"):
        rs.guard(MAIN_DIR)      # uses the main run's results
    if a.cmd == "periods":
        periods = compute_periods()
        for i, ws in enumerate(periods):
            print(f"period {i}: weeks {ws[0]}-{ws[-1]}")
    elif a.cmd == "count":
        print(len(TABLES[a.kind]()))
    elif a.cmd == "list":
        for i, t in enumerate(TABLES[a.kind]()):
            print(i, json.dumps(t))
    elif a.cmd == "run":
        run_task(a.kind, a.index)
    else:
        finalise()


if __name__ == "__main__":
    main()
