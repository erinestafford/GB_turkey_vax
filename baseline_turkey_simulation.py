#!/usr/bin/env python3

"""Baseline turkey-farm simulation: whole-farm culling and no vaccination.

Uses the same seeds and counterfactual coupling as the main vaccination-timing
run, so the two are directly comparable.

Writes replicate-level outcomes, quarterly profit with a 95% simulation
interval, annual profit split by whether an outbreak occurred, and the annual
outbreak probability with a Wilson interval.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import turkey_vaccination_model_v2 as tvm
import turkey_profit_optimization_v2 as tpo


# =============================================================================
# SETTINGS
# =============================================================================

OUTPUT_DIR = Path("baseline_model_validation_new")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_DAYS = 365
N_REPS = 10_000

import run_settings as rs   # shared with the cluster runs
INITIAL_AGES_WEEKS = rs.INITIAL_AGES_WEEKS

WILD_BIRD_CONTACT_RATE = rs.MODEL_PARAMETER_OVERRIDES["wild_bird_contact_rate"]

ODE_METHOD = rs.ODE_METHOD
EULER_MAX_SUBSTEP_DAYS = rs.EULER_MAX_SUBSTEP_DAYS
DT_DAYS = 1.0

INFECTION_THRESHOLD = 1.0

# Same seeds as the main optimisation run (10,000,000 onwards)
BASE_SEED = 10_000_000

# Bump this whenever the per-replicate calculations change, so old
# checkpoints are not reused.
CALC_VERSION = 3

# -1 = all available CPUs
N_JOBS = -1

MODEL_PARAMETER_OVERRIDES = {
    "culling_strategy": "farm",
    **rs.MODEL_PARAMETER_OVERRIDES,
}

ECONOMIC_PARAMETER_OVERRIDES: dict[str, Any] = {}


# =============================================================================
# HELPERS
# =============================================================================

def resolve_n_jobs() -> int:
    """Number of worker processes to use.

        Returns: the SLURM allocation if set, otherwise the CPU count
    """
    if N_JOBS == -1:
        # On the cluster use only the CPUs SLURM gave this job.
        if os.environ.get("SLURM_CPUS_PER_TASK"):
            return max(1, int(os.environ["SLURM_CPUS_PER_TASK"]))
        return max(1, os.cpu_count() or 1)

    if N_JOBS < 1:
        raise ValueError("N_JOBS must be -1 or a positive integer.")

    return N_JOBS


def make_parameters() -> tvm.TurkeyFarmParameters:
    """Model parameters with this run's overrides applied."""
    return tvm.TurkeyFarmParameters(**MODEL_PARAMETER_OVERRIDES)


def make_economics() -> tpo.EconomicParameters:

    """Economic parameters with this run's overrides applied."""
    econ = tpo.EconomicParameters()

    for name, value in ECONOMIC_PARAMETER_OVERRIDES.items():

        if not hasattr(econ, name):
            raise AttributeError(
                f"EconomicParameters has no attribute {name!r}"
            )

        setattr(econ, name, value)

    return econ


def settings_signature() -> str:
    """Short hash of every setting that changes the results.

    Stored with each replicate so a checkpoint made under other settings is
    recalculated rather than reused.
    """
    econ = make_economics()
    payload = {
        "model": MODEL_PARAMETER_OVERRIDES,
        "ages": [float(a) for a in INITIAL_AGES_WEEKS],
        "econ": {k: getattr(econ, k) for k in vars(econ)},
        "n_days": N_DAYS, "base_seed": BASE_SEED, "dt": DT_DAYS,
        "ode": ODE_METHOD, "substep": EULER_MAX_SUBSTEP_DAYS,
        "threshold": INFECTION_THRESHOLD, "calc_version": CALC_VERSION,
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def living_birds_from_output(out: pd.DataFrame) -> pd.Series:
    """Living birds in each cohort-day row.

        Inputs:  out
        Returns: Series aligned with out
    """
    return out[tvm.LIVING_STATE_NAMES].sum(axis=1)


def build_daily_summary(out: pd.DataFrame) -> pd.DataFrame:

    """Collapse cohort-level output to one row per day.

        Inputs:  out
        Returns: daily DataFrame with an outbreak_active flag
    """
    work = out.copy()

    work["living_birds_cohort"] = living_birds_from_output(work)

    work["latent_birds_cohort"] = (
        work["E_s"] + work["E_c"]
    )

    work["infectious_birds_cohort"] = (
        work["Is"] + work["Ic"]
    )

    work["infected_birds_cohort"] = (
        work["latent_birds_cohort"]
        + work["infectious_birds_cohort"]
    )

    daily = (
        work.groupby("day", sort=True)
        .agg(
            living_birds=("living_birds_cohort", "sum"),
            latent_birds=("latent_birds_cohort", "sum"),
            infectious_birds=("infectious_birds_cohort", "sum"),
            infected_birds=("infected_birds_cohort", "sum"),
            daily_culled=("daily_culled", "max"),
            daily_harvested=("daily_harvested", "max"),
            wild_bird_introductions=(
                "daily_wild_bird_introductions",
                "max",
            ),
        )
        .reindex(range(N_DAYS), fill_value=0.0)
        .rename_axis("day")
        .reset_index()
    )

    daily["outbreak_active"] = (
        daily["infectious_birds"] >= INFECTION_THRESHOLD
    ).astype(int)

    return daily


# =============================================================================
# EXTRA BASELINE METRICS
# =============================================================================

COST_COMPONENTS = ("hatchling_cost", "culling_cost", "maintenance_cost", "vaccination_cost")


def final_state_total(out: pd.DataFrame, state: str) -> float:
    """Final value of a cumulative state, summed over cohorts.

    Inputs:  out, state (such as DN or DI)
    Returns: the total
    """
    return float(out.sort_values("day").groupby("cohort_id")[state].last().sum())


def birds_placed(out: pd.DataFrame, params: tvm.TurkeyFarmParameters,
                 opening_cohort_ids: set[int]) -> float:
    """Birds placed during the year.

    Inputs:  out, params, opening_cohort_ids
    Returns: number of birds in cohorts created after the start
    """
    new_cohorts = set(out["cohort_id"].astype(int)) - set(opening_cohort_ids)
    return float(len(new_cohorts) * params.initial_cohort_size)


def initial_birds(out: pd.DataFrame) -> float:
    """Living birds on the first recorded day.

    Inputs:  out
    Returns: the total
    """
    day0 = out.loc[out["day"] == out["day"].min()]
    return float(living_birds_from_output(day0).sum())


# =============================================================================
# QUARTERLY ECONOMICS
# =============================================================================

QUARTERS = [(0, 90), (91, 181), (182, 272), (273, 364)]


def quarter_of(day: int) -> int:
    """Index of the quarter containing a day.

        Inputs:  day
        Returns: 0 to 3
    """
    for i, (a, b) in enumerate(QUARTERS):
        if a <= day <= b:
            return i
    return len(QUARTERS) - 1


def calculate_quarterly_profit(
    out: pd.DataFrame,
    params: tvm.TurkeyFarmParameters,
    econ: tpo.EconomicParameters,
    opening_cohort_ids: set[int],
) -> np.ndarray:
    """Assign every cash flow to the quarter in which it happens.

    H and C are cumulative and persist after a cohort ends, so the annual
    profit function cannot be applied to a quarterly slice without
    re-counting earlier sales, poults and culls. Each flow is therefore dated:
    poults on the placement day, revenue on the harvest day at that day's
    price, culling on the cull day, upkeep daily, doses on the day given. The
    four quarters sum exactly to the annual profit.

    Inputs:  out, params, econ, opening_cohort_ids
    Returns: array of four quarterly profits
    """
    q = np.zeros(len(QUARTERS))

    for cohort_id, dc in out.groupby("cohort_id", sort=False):
        dc = dc.sort_values("day")

        if int(cohort_id) not in opening_cohort_ids:
            q[quarter_of(int(dc["day"].iloc[0]))] -= (
                econ.sigma_h * params.initial_cohort_size
            )

        harvested = dc.loc[dc["H"] > 0]
        if not harvested.empty:
            row = harvested.iloc[0]
            day = int(row["day"])
            q[quarter_of(day)] += tpo.revenue_per_bird(
                age_weeks=float(row["age_weeks"]),
                econ=econ,
                day_of_year=(day % 365) + 1,
            ) * float(row["H"])

        culled = dc.loc[dc["C"] > 0]
        if not culled.empty:
            q[quarter_of(int(culled["day"].iloc[0]))] -= (
                econ.sigma_c * float(dc["C"].iloc[-1])
            )

    living = living_birds_from_output(out).to_numpy(dtype=float)
    quarter_index = np.array([quarter_of(int(d)) for d in out["day"]])
    for i in range(len(QUARTERS)):
        q[i] -= econ.sigma_m * DT_DAYS * living[quarter_index == i].sum()

    doses = out.groupby("day")[["daily_vaccinated", "daily_boosted"]].max()
    for day, row in doses.iterrows():
        q[quarter_of(int(day))] -= econ.sigma_v * (
            row["daily_vaccinated"] + row["daily_boosted"]
        )

    return q


# =============================================================================
# ONE REPLICATE
# =============================================================================

def simulate_one(replicate: int, seed: int) -> dict[str, Any]:

    """Run one replicate and summarise it.

        Inputs:  replicate, seed
        Returns: dict of annual and quarterly outcomes for that replicate
    """
    params = make_parameters()
    econ = make_economics()

    farm = tvm.build_farm(
        params=params,
        initial_ages_weeks=INITIAL_AGES_WEEKS,
        vaccinate_on_creation=False,
    )

    # Whole-farm culling (set in MODEL_PARAMETER_OVERRIDES).

    cost_exempt_opening_ids = {
        int(cohort.cohort_id)
        for cohort in farm.active_cohorts()
        if float(cohort.age_weeks) > 1e-8
    }

    rng = np.random.default_rng(seed)

    out = tvm.simulate_farm(
        farm=farm,
        n_days=N_DAYS,
        start_day=0,
        dt_days=DT_DAYS,

        # No vaccination
        vaccinate=False,
        vaccination_schedule=None,
        boosting=False,
        min_weeks_between_vaccinations=None,

        # Culling as set in MODEL_PARAMETER_OVERRIDES (whole farm)
        apply_culling=True,
        apply_harvest=True,

        ode_method=ODE_METHOD,
        record=True,

        stochastic_wild_bird_introductions=True,
        rng=rng,
        counterfactual_seed=seed,

        euler_max_substep_days=EULER_MAX_SUBSTEP_DAYS,
    )

    if out is None or out.empty:
        raise RuntimeError(
            f"No output for replicate {replicate}"
        )

    daily = build_daily_summary(out)

    # -------------------------------------------------------------------------
    # Annual economics
    # -------------------------------------------------------------------------

    annual_economics = tpo.evaluate_profit_from_output(
        out=out,
        params=params,
        econ=econ,
        dt_days=DT_DAYS,
        return_components=True,
        opening_cohort_ids=cost_exempt_opening_ids,
    )

    # -------------------------------------------------------------------------
    # Quarterly economics
    # -------------------------------------------------------------------------

    quarterly_profit = calculate_quarterly_profit(
        out=out,
        params=params,
        econ=econ,
        opening_cohort_ids=cost_exempt_opening_ids,
    )

    annual_profit = float(annual_economics["profit"])
    if not np.isclose(quarterly_profit.sum(), annual_profit,
                      rtol=1e-9, atol=1e-6):
        raise RuntimeError(
            f"Quarterly profits ({quarterly_profit.sum():,.2f}) do not sum to "
            f"annual profit ({annual_profit:,.2f}) for replicate {replicate}"
        )

    active = daily.loc[daily["outbreak_active"] == 1, "day"]
    first_outbreak_day = float(active.iloc[0]) if not active.empty else float("nan")

    row = {
        "replicate": int(replicate),
        "seed": int(seed),

        "first_outbreak_day": first_outbreak_day,
        "birds_present_initial": initial_birds(out),
        "farm_capacity": 26584.0,  # Fixed nominal capacity supplied for this baseline
        "birds_placed": birds_placed(out, params, cost_exempt_opening_ids),
        "natural_deaths": final_state_total(out, "DN"),
        "infection_deaths": final_state_total(out, "DI"),
        "revenue": float(annual_economics["harvest_revenue"]),
        "costs": float(sum(annual_economics[k] for k in COST_COMPONENTS)),
        **{k: float(annual_economics[k]) for k in COST_COMPONENTS},
        "settings": settings_signature(),

        "had_outbreak": int(
            daily["outbreak_active"].any()
        ),

        "profit": float(
            annual_economics["profit"]
        ),

        "Q1_profit": quarterly_profit[0],
        "Q2_profit": quarterly_profit[1],
        "Q3_profit": quarterly_profit[2],
        "Q4_profit": quarterly_profit[3],

        "birds_culled": float(
            daily["daily_culled"].sum()
        ),

        "birds_harvested": float(
            daily["daily_harvested"].sum()
        ),

        "peak_infected_birds": float(
            daily["infected_birds"].max()
        ),

        "infected_bird_days": float(
            daily["infected_birds"].sum()
        ),

        "wild_bird_introductions": float(
            daily["wild_bird_introductions"].sum()
        ),
    }

    return row


# =============================================================================
# RUN SIMULATIONS
# =============================================================================

def run_simulations() -> pd.DataFrame:

    """Run every replicate in parallel, resuming from any checkpoint.

        Returns: DataFrame with one row per replicate
        Modifies: writes the checkpoint and the replicate results CSV
    """
    checkpoint_file = (
        OUTPUT_DIR / "baseline_replicates_checkpoint.csv"
    )

    if checkpoint_file.exists():

        existing = pd.read_csv(checkpoint_file)

        signature = settings_signature()
        if ("settings" not in existing.columns
                or not existing["settings"].astype(str).eq(signature).all()):
            print("Checkpoint was made with different settings; recalculating all replicates.")
            existing = pd.DataFrame()
            completed = set()
        else:
            valid = existing["had_outbreak"].eq(0) | existing["first_outbreak_day"].notna()
            completed = set(existing.loc[valid, "replicate"].astype(int))
            existing = existing.loc[valid].copy()

        print(
            f"Found {len(existing):,} completed simulations."
        )

    else:

        existing = pd.DataFrame()
        completed = set()

    tasks = [
        (replicate, BASE_SEED + replicate)
        for replicate in range(N_REPS)
        if replicate not in completed
    ]

    print(
        f"Remaining simulations: {len(tasks):,}/{N_REPS:,}"
    )

    if not tasks:
        return existing

    rows = []

    n_jobs = resolve_n_jobs()

    with ProcessPoolExecutor(
        max_workers=n_jobs
    ) as executor:

        futures = {
            executor.submit(
                simulate_one,
                replicate,
                seed,
            ): replicate
            for replicate, seed in tasks
        }

        for i, future in enumerate(
            as_completed(futures),
            start=1,
        ):

            rows.append(future.result())

            if i % 100 == 0:

                print(
                    f"Completed {i:,}/{len(tasks):,}",
                    flush=True,
                )

            # Regular checkpoint
            if i % 500 == 0:

                new = pd.DataFrame(rows)

                combined = pd.concat(
                    [existing, new],
                    ignore_index=True,
                )

                combined = combined.drop_duplicates(
                    subset="replicate",
                    keep="last",
                )

                combined.to_csv(
                    checkpoint_file,
                    index=False,
                )

    new = pd.DataFrame(rows)

    results = pd.concat(
        [existing, new],
        ignore_index=True,
    )

    results = (
        results
        .drop_duplicates(
            subset="replicate",
            keep="last",
        )
        .sort_values("replicate")
        .reset_index(drop=True)
    )

    results.to_csv(
        checkpoint_file,
        index=False,
    )

    results.to_csv(
        OUTPUT_DIR / "baseline_replicate_results.csv",
        index=False,
    )

    return results


# =============================================================================
# OUTBREAK PROBABILITY
# =============================================================================

def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:

    """Wilson score interval for a proportion.

        Inputs:  successes, total, z
        Returns: (lower, upper)
    """
    p = successes / total

    denominator = 1.0 + z**2 / total

    centre = (
        p + z**2 / (2.0 * total)
    ) / denominator

    half_width = (
        z
        * math.sqrt(
            p * (1.0 - p) / total
            + z**2 / (4.0 * total**2)
        )
        / denominator
    )

    return (
        max(0.0, centre - half_width),
        min(1.0, centre + half_width),
    )


# =============================================================================
# FIGURE 1 — QUARTERLY PROFIT
# =============================================================================

def plot_quarterly_profit(results: pd.DataFrame) -> None:

    """Plot mean quarterly profit with a 95% simulation interval.

        Inputs:  results
        Modifies: writes quarterly_profit.png and .pdf
    """
    quarter_columns = [
        "Q1_profit",
        "Q2_profit",
        "Q3_profit",
        "Q4_profit",
    ]

    labels = ["Q1", "Q2", "Q3", "Q4"]

    values = results[quarter_columns].to_numpy(dtype=float)

    mean = np.mean(values, axis=0)
    lower = np.percentile(values, 2.5, axis=0)
    upper = np.percentile(values, 97.5, axis=0)

    x = np.arange(4)

    fig, ax = plt.subplots(
        figsize=(7.0, 4.5)
    )

    # 95% simulation interval
    ax.fill_between(
        x,
        lower,
        upper,
        alpha=0.20,
        linewidth=0,
        label="95% simulation interval",
    )

    # Mean
    ax.plot(
        x,
        mean,
        marker="o",
        linewidth=1.8,
        markersize=5,
        label="Mean",
    )

    ax.axhline(
        0,
        linewidth=0.8,
        alpha=0.7,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel("Quarter")
    ax.set_ylabel("Net profit/loss (£)")

    ax.set_title(
        "Quarterly farm profit/loss"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        alpha=0.18,
        linewidth=0.7,
    )

    ax.legend(
        frameon=False,
        loc="best",
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "quarterly_profit.png",
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / "quarterly_profit.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


# =============================================================================
# FIGURE 2 — PROFIT CONDITIONAL ON OUTBREAK
# =============================================================================


def plot_profit_by_outbreak(results: pd.DataFrame) -> None:

    """Plot annual profit split by whether an outbreak occurred.

        Inputs:  results
        Modifies: writes annual_profit_by_outbreak.png and .pdf
    """
    no_outbreak = (
        results.loc[results["had_outbreak"] == 0, "profit"]
        .dropna()
        .to_numpy(dtype=float) / 1e6
    )

    outbreak = (
        results.loc[results["had_outbreak"] == 1, "profit"]
        .dropna()
        .to_numpy(dtype=float) / 1e6
    )

    n_total = len(results)
    n_outbreak = len(outbreak)

    p_outbreak = n_outbreak / n_total
    p_no_outbreak = 1.0 - p_outbreak

    ci_lower, ci_upper = wilson_interval(n_outbreak, n_total)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    bp = ax.boxplot(
        [no_outbreak, outbreak],
        positions=[1, 2],
        widths=0.45,
        whis=(2.5, 97.5),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#F3B61F", "linewidth": 1.5},
        boxprops={"color": "black", "linewidth": 1.2},
        whiskerprops={"color": "black", "linewidth": 1.1},
        capprops={"color": "black", "linewidth": 1.1},
    )

    # Box fill
    for box in bp["boxes"]:
        box.set_facecolor("#D9DBF1")
        box.set_alpha(1.0)

    # Means
    means = [np.mean(no_outbreak), np.mean(outbreak)]
    ax.scatter(
        [1, 2],
        means,
        marker="o",
        s=35,
        color="black",
        zorder=4,
        label="Mean",
    )

    ax.axhline(0, color="grey", linewidth=0.8, alpha=0.7)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([
        f"No outbreak\n{p_no_outbreak:.1%} of simulations",
        f"Outbreak\n{p_outbreak:.1%} of simulations",
    ])

    ax.set_ylabel("Annual profit/loss (£ millions)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="y", alpha=0.18, linewidth=0.7)
    ax.set_axisbelow(True)

    ax.legend(frameon=False, loc="best")

    # Outbreak probability annotation: bottom-left
    ax.text(
        0.02,
        0.02,
        (
            f"Annual outbreak probability: {p_outbreak:.1%}\n"
            f"95% CI: {ci_lower:.1%}–{ci_upper:.1%}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            OUTPUT_DIR / f"annual_profit_by_outbreak.{ext}",
            dpi=600,
            bbox_inches="tight",
        )

    plt.close(fig)



# =============================================================================
# SUMMARY
# =============================================================================

def check_outbreak_free_years(results: pd.DataFrame) -> None:
    """Warn if outbreak-free years differ in profit.

    With no outbreak the year is deterministic, so every such replicate
    should give the same profit.

    Inputs:  results
    """
    values = results.loc[results["had_outbreak"] == 0, "profit"].round(-2).value_counts()
    if len(values) > 1:
        print("\nWARNING: outbreak-free years have different profits. Counts by profit:")
        print(values.to_string())


def save_summary(results: pd.DataFrame) -> None:

    """Write and print the headline baseline statistics.

        Inputs:  results
        Modifies: writes baseline_summary.csv
    """
    n = len(results)

    outbreak = results["had_outbreak"].astype(bool)

    n_outbreak = int(outbreak.sum())

    p = n_outbreak / n

    lower, upper = wilson_interval(
        n_outbreak,
        n,
    )

    summary = pd.DataFrame(
        {
            "metric": [
                "number_simulations",
                "outbreak_probability",
                "outbreak_probability_ci95_lower",
                "outbreak_probability_ci95_upper",
                "mean_annual_profit_all",
                "mean_annual_profit_no_outbreak",
                "mean_annual_profit_outbreak",
                "median_annual_profit_no_outbreak",
                "median_annual_profit_outbreak",
            ],
            "value": [
                n,
                p,
                lower,
                upper,
                results["profit"].mean(),
                results.loc[~outbreak, "profit"].mean(),
                results.loc[outbreak, "profit"].mean(),
                results.loc[~outbreak, "profit"].median(),
                results.loc[outbreak, "profit"].median(),
            ],
        }
    )

    summary.to_csv(
        OUTPUT_DIR / "baseline_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("BASELINE RESULTS")
    print("=" * 70)

    print(f"Simulations: {n:,}")

    print(
        f"Outbreak probability: "
        f"{p:.2%} "
        f"(95% CI {lower:.2%}–{upper:.2%})"
    )

    print(
        f"Mean annual profit | no outbreak: "
        f"£{results.loc[~outbreak, 'profit'].mean():,.0f}"
    )

    if n_outbreak:
        outbreak_profit = results.loc[outbreak, 'profit']
        m, se = outbreak_profit.mean(), outbreak_profit.sem()
        print(
            f"Mean annual profit | outbreak: "
            f"£{m:,.0f} (95% CI £{m - 1.96 * se:,.0f} to £{m + 1.96 * se:,.0f})"
        )


# =============================================================================
# OUTBREAK TIMING AND CONFIDENCE INTERVALS
# =============================================================================


def plot_outbreak_timing(results: pd.DataFrame) -> None:
    """Plot the distribution of first-outbreak days.

        Inputs:  results
        Modifies: writes outbreak_onset_distribution.png and .pdf
    """
    if "first_outbreak_day" not in results:
        print("Outbreak timing unavailable in legacy CSV; rerun simulations to collect it.")
        return
    starts = results.loc[results["had_outbreak"].eq(1), "first_outbreak_day"].dropna().to_numpy(float)
    if not len(starts):
        print("No recorded outbreak onset days to plot.")
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    edges = np.arange(0, N_DAYS + 7, 7)
    ax.hist(starts, bins=edges, color="#4477AA", alpha=0.85, edgecolor="white")
    ax.set_xlim(0, N_DAYS)
    ax.set_xlabel("Day of year at first outbreak (day 0 = simulation start)")
    ax.set_ylabel("Number of simulations with first outbreak")
    ax.set_title("Timing of first HPAI outbreaks across simulations")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT_DIR / f"outbreak_onset_distribution.{extension}",
                    dpi=600, bbox_inches="tight")
    plt.close(fig)


def bootstrap_median_ci(values: np.ndarray, rng: np.random.Generator,
                        resamples: int = 2000) -> tuple[float, float]:
    """Bootstrap confidence interval for a median.

        Inputs:  values, rng, resamples
        Returns: (lower, upper)
    """
    medians = np.empty(resamples)
    for i in range(resamples):
        medians[i] = np.median(rng.choice(values, size=len(values), replace=True))
    return tuple(np.percentile(medians, [2.5, 97.5]))


def print_baseline_metric_cis(results: pd.DataFrame) -> None:
    """Print each baseline production and economic metric with an interval.

        Inputs:  results
    """
    rng = np.random.default_rng(20261015)
    print("\nBASELINE PRODUCTION / ECONOMICS (95% CIs for ensemble estimates)")
    metrics = [
        ("Birds present at evaluation start", "birds_present_initial", "mean", "n"),
        ("Nominal farm capacity", "farm_capacity", "fixed", "n"),
        ("Annual birds placed", "birds_placed", "mean", "n"),
        ("Annual birds harvested", "birds_harvested", "mean", "n"),
        ("Annual birds culled", "birds_culled", "mean", "n"),
        ("Annual natural deaths", "natural_deaths", "mean", "n"),
        ("Annual infection-associated deaths", "infection_deaths", "mean", "n"),
        ("Annual revenue", "revenue", "mean", "money"),
        ("Annual costs", "costs", "mean", "money"),
        ("Annual profit", "profit", "mean", "money"),
        ("Annual profit (median)", "profit", "median", "money"),
    ]
    for label, column, kind, unit in metrics:
        if column not in results or results[column].isna().all():
            print(f"{label:<43} unavailable (not in model output)")
            continue
        x = results[column].dropna().to_numpy(float)
        if kind == "fixed":
            estimate = x[0]
            low = high = estimate
        elif kind == "median":
            estimate = np.median(x)
            low, high = bootstrap_median_ci(x, rng)
        else:
            estimate = np.mean(x)
            se = np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
            low, high = estimate - 1.96 * se, estimate + 1.96 * se
        fmt = (lambda y: f"£{y:,.0f}") if unit == "money" else (lambda y: f"{y:,.1f}")
        print(f"{label:<43} {fmt(estimate)} (95% CI {fmt(low)}–{fmt(high)})")
    n = len(results)
    k = int(results["had_outbreak"].sum())
    lo, hi = wilson_interval(k, n)
    print(f"Annual outbreak probability: {k/n:.3%} (95% CI {lo:.3%}–{hi:.3%})")
    if "first_outbreak_day" in results:
        timing = results.loc[results["had_outbreak"].eq(1), "first_outbreak_day"].dropna()
        print(f"Onset day recorded for {len(timing):,} of {k:,} outbreak simulations")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    """Run the replicates, then write the summaries and figures."""
    print("=" * 70)
    print("BASELINE TURKEY FARM SIMULATION")
    print("=" * 70)

    rs.guard(OUTPUT_DIR)
    print("Scenario: whole-farm culling, no vaccination")
    print(f"Replicates: {N_REPS:,}")
    print(f"Initial ages: {INITIAL_AGES_WEEKS}")
    print(
        f"Wild-bird contact rate: "
        f"{WILD_BIRD_CONTACT_RATE:.3e}"
    )
    print(f"Seeds: {BASE_SEED:,} to {BASE_SEED + N_REPS - 1:,} (counterfactual coupling on)")
    print(f"Parallel workers: {resolve_n_jobs()}")
    print(f"Settings signature: {settings_signature()}")

    results = run_simulations()

    check_outbreak_free_years(results)
    save_summary(results)
    print_baseline_metric_cis(results)
    plot_outbreak_timing(results)

    plot_quarterly_profit(results)
    plot_profit_by_outbreak(results)

    print(
        f"\nResults written to: "
        f"{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()