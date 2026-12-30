"""Economics and schedule optimisation for the turkey vaccination model.

The objective is

    J = sum_c [ r(a_c^H) H_c(T) - sigma_h N_c^new - sigma_c C_c(T)
                - integral_0^T sigma_m N_c^alive(t) dt
                - integral_0^T sigma_v nu(t) N_c^eligible(t) dt ]

The vaccination term is evaluated from the doses the simulation records.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import comb
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from statistics import NormalDist

import turkey_vaccination_model_v2 as tvm


# ============================================================
# Economic parameters
# ============================================================

@dataclass
class EconomicParameters:
    """Prices, costs and growth-curve parameters."""

    # Poult cost per bird.
    sigma_h: float = 6.44

    sigma_c: float = 3.48
    # Culling and disposal cost per culled bird.

    sigma_v: float = 0.35
    # Vaccine cost per dose.

    base_meat_price_per_kg: float = 2.00
    # Off-peak price per kg of saleable meat.

    saleable_fraction: float = 0.80
    # Saleable meat as a fraction of live weight.

    sigma_m: float = 0.25
    # Feed, housing and labour cost per bird per day.

    # Christmas price pulse: height per bird, peak day and width in days.
    christmas_peak_price_per_bird: float = 53.65
    price_peak_day: int = 320
    price_peak_width_days: float = 20.0

    # Diphasic Gompertz growth-curve parameters.

    gompertz_g1: float = 34.22
    gompertz_b1: float = 0.13
    gompertz_I1: float = 13.11

    gompertz_g2: float = 2.05
    gompertz_b2: float = 0.96
    gompertz_I2: float = 16.89


# ============================================================
# Economic helper functions
# ============================================================

def live_weight_kg(age_weeks, econ):
    """Live body weight from the diphasic Gompertz growth curve.

    Inputs:  age_weeks, econ
    Returns: live weight in kg
    """
    t = np.asarray(age_weeks)

    return (
        econ.gompertz_g1
        * np.exp(-np.exp(-econ.gompertz_b1 * (t - econ.gompertz_I1)))
        +
        econ.gompertz_g2
        * np.exp(-np.exp(-econ.gompertz_b2 * (t - econ.gompertz_I2)))
    )


def saleable_meat_kg(
    age_weeks,
    econ: EconomicParameters,
):
    """Saleable meat per bird at a given age.

    Inputs:  age_weeks, econ
    Returns: saleable weight in kg
    """

    return econ.saleable_fraction * live_weight_kg(age_weeks, econ)


def revenue_per_bird(
    age_weeks: float,
    econ: EconomicParameters,
    day_of_year: int,
) -> float:
    """Revenue from one harvested bird.

    Inputs:  age_weeks, econ, day_of_year
    Returns: revenue in pounds
    """
    return float(
        saleable_meat_kg(age_weeks, econ)
        * seasonal_turkey_price(
            day_of_year,
            econ,
            age_weeks,
        )
    )

def seasonal_turkey_price(day_of_year: int, econ, harvest_age_weeks: float) -> float:
    """Sale price per kg on a day of the year.

        The Christmas pulse is a Gaussian on the wrapped distance from the peak day.

        Inputs:  day_of_year, econ, harvest_age_weeks
        Returns: price per kg
    """
    base_price = econ.base_meat_price_per_kg

    peak_price_per_kg = (
        econ.christmas_peak_price_per_bird
        / saleable_meat_kg(harvest_age_weeks, econ)
    )

    wrapped_distance = min(
        abs(day_of_year - econ.price_peak_day),
        365 - abs(day_of_year - econ.price_peak_day),
    )

    pulse = np.exp(
        -0.5 * (wrapped_distance / econ.price_peak_width_days) ** 2
    )

    return base_price + (peak_price_per_kg - base_price) * pulse

def living_birds_from_output(out: pd.DataFrame) -> pd.Series:
    """Living birds in each cohort-day row.

    Inputs:  out
    Returns: Series aligned with out
    """
    return out[tvm.LIVING_STATE_NAMES].sum(axis=1)


def initial_birds_introduced(
    out: pd.DataFrame,
    params: tvm.TurkeyFarmParameters,
    opening_cohort_ids: Optional[set[int]] = None,
) -> float:
    """Birds placed during the recorded period.

    Cohorts already present when recording begins are excluded, because they
    were bought during the warm-up.

    Inputs:  out, params, opening_cohort_ids
    Returns: number of birds placed
    """

    cohort_ids_in_output = {
        int(cohort_id)
        for cohort_id in out["cohort_id"].unique()
    }

    if opening_cohort_ids is not None:
        cohort_ids_in_output = (
            cohort_ids_in_output - set(opening_cohort_ids)
        )

    n_new_cohorts = len(cohort_ids_in_output)

    return float(
        n_new_cohorts * params.initial_cohort_size
    )


def harvested_revenue(
    out: pd.DataFrame,
    econ: EconomicParameters,
) -> float:
    """Total revenue from harvested cohorts.

    Revenue depends on the number harvested, the weight at harvest and the
    seasonal price on the harvest date.

    Inputs:  out, econ
    Returns: revenue in pounds
    """

    revenue = 0.0

    for _, df_c in out.groupby("cohort_id", sort=False):
        df_c = df_c.sort_values("day")

        # H is cumulative within a cohort and inactive cohorts continue to be
        # recorded after harvest. Therefore, the last row is not the harvest
        # date. Use the first row where H becomes positive.
        harvested_rows = df_c.loc[df_c["H"] > 0]
        if harvested_rows.empty:
            continue

        harvest_row = harvested_rows.iloc[0]
        n_harvested = float(harvest_row["H"])
        age_weeks = float(harvest_row["age_weeks"])
        harvest_day = int(harvest_row["day"])
        day_of_year = (harvest_day % 365) + 1

        revenue += (
            revenue_per_bird(
                age_weeks=age_weeks,
                econ=econ,
                day_of_year=day_of_year,
            )
            * n_harvested
        )

    return float(revenue)


def maintenance_cost(
    out: pd.DataFrame,
    econ: EconomicParameters,
    dt_days: float = 1.0,
) -> float:
    """Upkeep cost, integral of sigma_m over living birds.

    Inputs:  out, econ, dt_days
    Returns: cost in pounds
    """

    living = living_birds_from_output(out).to_numpy(dtype=float)

    age_weeks = out["age_weeks"].to_numpy(dtype=float)

    costs = (
        econ.sigma_m
        *
        living
        *
        dt_days
    )

    return float(np.sum(costs))


def vaccination_cost(
    out: pd.DataFrame,
    econ: EconomicParameters,
) -> float:
    """Vaccination cost from the doses given.

    Daily totals are farm-level and repeated in every cohort row, so the rows
    are collapsed to one per day before summing.

    Inputs:  out, econ
    Returns: cost in pounds
    """

    daily = (
        out
        .groupby("day")
        .agg(
            daily_vaccinated=("daily_vaccinated", "max"),
            daily_boosted=("daily_boosted", "max"),
        )
        .reset_index()
    )

    total_doses = (
        daily["daily_vaccinated"].sum()
        +
        daily["daily_boosted"].sum()
    )

    return float(econ.sigma_v * total_doses)


def culling_cost(
    out: pd.DataFrame,
    econ: EconomicParameters,
) -> float:
    """Culling and disposal cost.

    Inputs:  out, econ
    Returns: cost in pounds
    """

    final_by_cohort = (
        out
        .sort_values("day")
        .groupby("cohort_id")
        .tail(1)
    )

    total_culled = final_by_cohort["C"].sum()

    return float(econ.sigma_c * total_culled)


def hatchling_cost(
    out: pd.DataFrame,
    params: tvm.TurkeyFarmParameters,
    econ: EconomicParameters,
    opening_cohort_ids: Optional[set[int]] = None,
) -> float:
    """Poult cost for cohorts placed during the recorded period.

    Inputs:  out, params, econ, opening_cohort_ids
    Returns: cost in pounds
    """

    return float(
        econ.sigma_h
        * initial_birds_introduced(
            out=out,
            params=params,
            opening_cohort_ids=opening_cohort_ids,
        )
    )


def evaluate_profit_from_output(
    out: pd.DataFrame,
    params: tvm.TurkeyFarmParameters,
    econ: EconomicParameters,
    dt_days: float = 1.0,
    return_components: bool = False,
    opening_cohort_ids: Optional[set[int]] = None,
):
    """Evaluate annual profit from a recorded simulation output.

    Inputs:  out, params, econ, dt_days, return_components, opening_cohort_ids
    Returns: profit, or a dict of profit and each component
    """

    revenue = harvested_revenue(out, econ)

    h_cost = hatchling_cost(
        out=out,
        params=params,
        econ=econ,
        opening_cohort_ids=opening_cohort_ids,
    )
    c_cost = culling_cost(out, econ)
    m_cost = maintenance_cost(out, econ, dt_days=dt_days)
    v_cost = vaccination_cost(out, econ)

    profit = (
        revenue
        -
        h_cost
        -
        c_cost
        -
        m_cost
        -
        v_cost
    )

    components = {
        "profit": float(profit),
        "harvest_revenue": float(revenue),
        "hatchling_cost": float(h_cost),
        "culling_cost": float(c_cost),
        "maintenance_cost": float(m_cost),
        "vaccination_cost": float(v_cost),
    }

    if return_components:
        return components

    return float(profit)


# ============================================================
# Fast streaming economic evaluation
# ============================================================

class _StreamingProfitAccumulator:
    """Accumulate economic components day by day, storing no cohort-day rows."""

    def __init__(self, econ: EconomicParameters, params: tvm.TurkeyFarmParameters):
        """Start every component at zero."""
        self.econ = econ
        self.params = params
        self.harvest_revenue = 0.0
        self.hatchling_cost = 0.0
        self.culling_cost = 0.0
        self.maintenance_cost = 0.0
        self.vaccination_cost = 0.0

    def __call__(self, event: dict) -> None:
        """Add one day of cash flows.

                Inputs:  event dict from simulate_farm's daily_callback
        """
        day = int(event["day"])
        farm = event["farm"]

        living = float(sum(cohort.population_size for cohort in farm.active_cohorts()))
        self.maintenance_cost += self.econ.sigma_m * living

        self.vaccination_cost += self.econ.sigma_v * (
            float(event["daily_vaccinated"]) + float(event["daily_boosted"])
        )
        self.culling_cost += self.econ.sigma_c * float(event["daily_culled"])
        self.hatchling_cost += (
            self.econ.sigma_h
            * self.params.initial_cohort_size
            * int(event["n_replacements_added"])
        )

        day_of_year = (day % 365) + 1
        for harvest in event["harvest_events"]:
            self.harvest_revenue += (
                revenue_per_bird(
                    age_weeks=float(harvest["age_weeks"]),
                    econ=self.econ,
                    day_of_year=day_of_year,
                )
                * float(harvest["n_harvested"])
            )

    def components(self) -> dict[str, float]:
        """Profit and each component accumulated so far."""
        profit = (
            self.harvest_revenue
            - self.hatchling_cost
            - self.culling_cost
            - self.maintenance_cost
            - self.vaccination_cost
        )
        return {
            "profit": float(profit),
            "harvest_revenue": float(self.harvest_revenue),
            "hatchling_cost": float(self.hatchling_cost),
            "culling_cost": float(self.culling_cost),
            "maintenance_cost": float(self.maintenance_cost),
            "vaccination_cost": float(self.vaccination_cost),
        }


def _replicate_worker(payload):
    """Picklable wrapper so replicates can run in worker processes."""
    return evaluate_schedule_profit(**payload)

# ============================================================
# Schedule evaluation
# ============================================================

def evaluate_schedule_profit(
    schedule: Sequence[int],
    initial_farm: tvm.TurkeyFarm,
    econ: EconomicParameters,
    n_days: int = 365,
    start_day: int = 0,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
    random_seed: Optional[int] = None,
    return_output: bool = False,
    streaming: bool = True,
    euler_max_substep_days: float = 0.1,
):
    """Evaluate one vaccination schedule from a prepared farm state.

    streaming avoids building a cohort-by-day DataFrame and is the default.
    return_output reruns with full output for plotting and forces the
    recorded pathway.

    Inputs:  schedule, initial_farm, econ and the model settings
    Returns: dict of profit and components, with the output if return_output
    """
    import copy

    rng = np.random.default_rng(random_seed)
    farm = copy.deepcopy(initial_farm)

    if vaccinate_new_cohorts is None:
        vaccinate_new_cohorts = farm.params.vaccinate_new_cohorts
    farm.params.vaccinate_new_cohorts = bool(vaccinate_new_cohorts)

    for cohort in farm.active_cohorts():
        cohort.recent_daily_mortality = []
        cohort.mortality_trigger_count = 0
    farm.day = float(start_day)

    opening_cohort_ids = {int(c.cohort_id) for c in farm.active_cohorts()}

    if streaming and not return_output:
        accumulator = _StreamingProfitAccumulator(econ=econ, params=farm.params)
        tvm.simulate_farm(
            farm=farm,
            n_days=n_days,
            start_day=start_day,
            vaccinate=True,
            vaccination_schedule=schedule,
            period_length_days=period_length_days,
            boosting=boosting,
            min_weeks_between_vaccinations=min_weeks_between_vaccinations,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            record=False,
            stochastic_wild_bird_introductions=True,
            rng=rng,
            daily_callback=accumulator,
            euler_max_substep_days=euler_max_substep_days,
        )
        components = accumulator.components()
        return {
            "schedule": tuple(int(x) for x in schedule),
            "start_day": int(start_day),
            **components,
        }

    out = tvm.simulate_farm(
        farm=farm,
        n_days=n_days,
        start_day=start_day,
        vaccinate=True,
        vaccination_schedule=schedule,
        period_length_days=period_length_days,
        boosting=boosting,
        min_weeks_between_vaccinations=min_weeks_between_vaccinations,
        apply_culling=apply_culling,
        apply_harvest=apply_harvest,
        ode_method=ode_method,
        record=True,
        stochastic_wild_bird_introductions=True,
        rng=rng,
        euler_max_substep_days=euler_max_substep_days,
    )

    components = evaluate_profit_from_output(
        out=out,
        params=farm.params,
        econ=econ,
        dt_days=1.0,
        return_components=True,
        opening_cohort_ids=opening_cohort_ids,
    )
    result = {
        "schedule": tuple(int(x) for x in schedule),
        "start_day": int(start_day),
        **components,
    }
    if return_output:
        return result, out
    return result


def evaluate_schedule_profit_replicates(
    schedule: Sequence[int],
    initial_farm: tvm.TurkeyFarm,
    econ: EconomicParameters,
    n_days: int = 365,
    start_day: int = 0,
    n_reps: int = 1,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
    random_seed: Optional[int] = None,
    n_jobs: int = 1,
    streaming: bool = True,
    euler_max_substep_days: float = 0.1,
):
    """Evaluate one schedule over independent replicates.

    Inputs:  schedule, initial_farm, econ, n_reps, n_jobs and model settings
    Returns: dict of mean profit, its sd and mean components
    """
    if n_reps <= 0:
        raise ValueError("n_reps must be positive.")
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")
    if n_jobs < 0:
        n_jobs = os.cpu_count() or 1
    n_jobs = min(int(n_jobs), int(n_reps))

    payloads = []
    for rep in range(n_reps):
        seed = None if random_seed is None else random_seed + rep
        payloads.append({
            "schedule": tuple(int(x) for x in schedule),
            "initial_farm": initial_farm,
            "econ": econ,
            "n_days": n_days,
            "start_day": start_day,
            "apply_culling": apply_culling,
            "apply_harvest": apply_harvest,
            "ode_method": ode_method,
            "period_length_days": period_length_days,
            "boosting": boosting,
            "min_weeks_between_vaccinations": min_weeks_between_vaccinations,
            "vaccinate_new_cohorts": vaccinate_new_cohorts,
            "random_seed": seed,
            "return_output": False,
            "streaming": streaming,
            "euler_max_substep_days": euler_max_substep_days,
        })

    if n_jobs == 1:
        rows = [_replicate_worker(payload) for payload in payloads]
    else:
        chunksize = max(1, n_reps // (n_jobs * 4))
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            rows = list(executor.map(_replicate_worker, payloads, chunksize=chunksize))

    df = pd.DataFrame(rows)
    return {
        "schedule": tuple(int(x) for x in schedule),
        "mean_profit": float(df["profit"].mean()),
        "sd_profit": float(df["profit"].std(ddof=0)),
        "mean_harvest_revenue": float(df["harvest_revenue"].mean()),
        "mean_hatchling_cost": float(df["hatchling_cost"].mean()),
        "mean_culling_cost": float(df["culling_cost"].mean()),
        "mean_maintenance_cost": float(df["maintenance_cost"].mean()),
        "mean_vaccination_cost": float(df["vaccination_cost"].mean()),
        "n_reps": int(n_reps),
    }


# ============================================================
# Optimization
# ============================================================
def schedule_is_feasible(
    schedule,
    period_length_days,
    min_weeks_between_vaccination_events,
):
    """Whether a schedule respects the minimum gap between visits.

        Inputs:  schedule, period_length_days, min_weeks_between_vaccination_events
        Returns: True if feasible
    """
    if min_weeks_between_vaccination_events is None:
        return True

    slots = np.flatnonzero(np.asarray(schedule, dtype=int) == 1)

    if len(slots) < 2:
        return True

    min_period_gap = int(
        np.ceil(
            min_weeks_between_vaccination_events * 7
            / period_length_days
        )
    )

    return np.all(np.diff(slots) >= min_period_gap)

def generate_constrained_schedules(
    schedule_length,
    n_vaccination_slots,
    period_length_days,
    min_weeks_between_vaccination_events,
):
    """Yield every feasible schedule with exactly n_vaccination_slots ones.

    Inputs:  schedule_length, n_vaccination_slots, period_length_days,
             min_weeks_between_vaccination_events
    Returns: an iterator of binary arrays
    """

    for slots in itertools.combinations(
        range(schedule_length),
        n_vaccination_slots,
    ):
        schedule = np.zeros(schedule_length, dtype=int)
        schedule[list(slots)] = 1
        if schedule_is_feasible(
                schedule,
                period_length_days,
                min_weeks_between_vaccination_events,
        ):
            yield schedule


def count_constrained_schedules(
        schedule_length,
        n_vaccination_slots,
        period_length_days,
        min_weeks_between_vaccination_events,
) -> int:
    """Count the feasible exact-slot schedules.

    Inputs:  as generate_constrained_schedules
    Returns: the number of schedules
    """

    return sum(
        1
        for _ in generate_constrained_schedules(
            schedule_length,
            n_vaccination_slots,
            period_length_days,
            min_weeks_between_vaccination_events,
        )
    )


def optimize_profit_bruteforce(
    initial_farm: tvm.TurkeyFarm,
    econ: EconomicParameters,
    schedule_length: int,
    n_vaccination_slots: int,
    n_days: int = 365,
    start_day: int = 0,
    n_reps: int = 1,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    min_weeks_between_vaccination_events: Optional[float] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
    random_seed: Optional[int] = 0,
    verbose: bool = True,
    n_jobs: int = 1,
    streaming: bool = True,
    euler_max_substep_days: float = 0.1,
) -> pd.DataFrame:
    """Evaluate every feasible exact-slot schedule.

    Inputs:  initial_farm, econ, schedule_length, n_vaccination_slots and the
             model settings
    Returns: DataFrame of results, best mean profit first
    """

    n_total = count_constrained_schedules(
        schedule_length=schedule_length,
        n_vaccination_slots=n_vaccination_slots,
        period_length_days=period_length_days,
        min_weeks_between_vaccination_events=(
            min_weeks_between_vaccination_events
        ),
    )

    results = []

    schedules = generate_constrained_schedules(
        schedule_length=schedule_length,
        n_vaccination_slots=n_vaccination_slots,
        period_length_days=period_length_days,
        min_weeks_between_vaccination_events=(
            min_weeks_between_vaccination_events
        ),
    )

    for i, schedule in enumerate(schedules, start=1):
        if verbose:
            print(
                f"Evaluating {i} of {n_total}: "
                f"{schedule}"
            )

        row = evaluate_schedule_profit_replicates(
            schedule=schedule,
            initial_farm=initial_farm,
            econ=econ,
            n_days=n_days,
            start_day=start_day,
            n_reps=n_reps,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            period_length_days=period_length_days,
            boosting=boosting,
            min_weeks_between_vaccinations=(
                min_weeks_between_vaccinations
            ),
            vaccinate_new_cohorts=vaccinate_new_cohorts,
            random_seed=random_seed,
            n_jobs=n_jobs,
            streaming=streaming,
            euler_max_substep_days=euler_max_substep_days,
        )

        results.append(row)

    if not results:
        raise ValueError(
            "No feasible vaccination schedules were generated."
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            "mean_profit",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def random_vaccination_schedule(
    schedule_length: int,
    n_vaccination_slots: int,
) -> np.ndarray:
    """Draw one random schedule with exactly n_vaccination_slots ones.

    Inputs:  schedule_length, n_vaccination_slots
    Returns: a binary array
    """

    schedule = np.zeros(schedule_length, dtype=int)

    slots = np.random.choice(
        schedule_length,
        size=n_vaccination_slots,
        replace=False,
    )

    schedule[slots] = 1

    return schedule


def optimize_profit_random(
    initial_farm: tvm.TurkeyFarm,
    econ: EconomicParameters,
    schedule_length: int,
    n_vaccination_slots: int,
    n_candidates: int = 500,
    n_days: int = 365,
    start_day: int = 0,
    n_reps: int = 1,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    min_weeks_between_vaccination_events: Optional[float] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
    random_seed: Optional[int] = 123,
    verbose: bool = True,
    n_jobs: int = 1,
    streaming: bool = True,
    euler_max_substep_days: float = 0.1,
) -> pd.DataFrame:
    """Evaluate n_candidates distinct random exact-slot schedules.

    Inputs:  initial_farm, econ, schedule_length, n_vaccination_slots,
             n_candidates and the model settings
    Returns: DataFrame of results, best mean profit first
    """

    if n_candidates <= 0:
        raise ValueError("n_candidates must be positive.")

    if n_vaccination_slots < 0:
        raise ValueError(
            "n_vaccination_slots cannot be negative."
        )

    if n_vaccination_slots > schedule_length:
        raise ValueError(
            "n_vaccination_slots cannot exceed schedule_length."
        )

    candidate_rng = np.random.default_rng(random_seed)

    results = []
    seen = set()
    attempts = 0
    max_attempts = max(n_candidates * 20, 100)

    while (
        len(results) < n_candidates
        and attempts < max_attempts
    ):
        attempts += 1

        schedule = np.zeros(
            schedule_length,
            dtype=int,
        )

        if n_vaccination_slots > 0:
            slots = candidate_rng.choice(
                schedule_length,
                size=n_vaccination_slots,
                replace=False,
            )
            schedule[slots] = 1

        if not schedule_is_feasible(
            schedule=schedule,
            period_length_days=period_length_days,
            min_weeks_between_vaccination_events=(
                min_weeks_between_vaccination_events
            ),
        ):
            continue

        key = tuple(int(x) for x in schedule)

        if key in seen:
            continue

        seen.add(key)

        if verbose:
            print(
                f"Evaluating {len(results) + 1} of "
                f"{n_candidates}: {schedule}"
            )

        row = evaluate_schedule_profit_replicates(
            schedule=schedule,
            initial_farm=initial_farm,
            econ=econ,
            n_days=n_days,
            start_day=start_day,
            n_reps=n_reps,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            period_length_days=period_length_days,
            boosting=boosting,
            min_weeks_between_vaccinations=(
                min_weeks_between_vaccinations
            ),
            vaccinate_new_cohorts=vaccinate_new_cohorts,
            random_seed=random_seed,
            n_jobs=n_jobs,
            streaming=streaming,
            euler_max_substep_days=euler_max_substep_days,
        )

        results.append(row)

    if not results:
        raise ValueError(
            "No feasible vaccination schedules were generated."
        )

    if len(results) < n_candidates and verbose:
        print(
            f"Generated {len(results)} unique feasible schedules "
            f"after {attempts} attempts; requested {n_candidates}."
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            "mean_profit",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# Backward-compatible short alias.
optimize_profit = optimize_profit_bruteforce


def optimize_profit_staged(
    initial_farm: tvm.TurkeyFarm,
    econ: EconomicParameters,
    schedule_length: int,
    n_vaccination_slots: int,
    n_days: int = 365,
    start_day: int = 0,
    n_reps: Optional[int] = None,
    stage1_reps: int = 25,
    stage2_reps: int = 150,
    stage3_reps: int = 1000,
    stage2_top_n: int = 12,
    stage3_top_n: int = 4,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    min_weeks_between_vaccination_events: Optional[float] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
    random_seed: Optional[int] = 0,
    verbose: bool = True,
    n_jobs: int = 1,
    streaming: bool = True,
    euler_max_substep_days: float = 0.1,
) -> pd.DataFrame:
    """Brute-force search in three stages of increasing replication.

    Each stage keeps the best schedules of the one before.

    Inputs:  initial_farm, econ, schedule_length, n_vaccination_slots, the
             per-stage replicate counts and top-n cut-offs
    Returns: DataFrame of the final-stage results
    """
    del n_reps
    schedules = list(generate_constrained_schedules(
        schedule_length=schedule_length,
        n_vaccination_slots=n_vaccination_slots,
        period_length_days=period_length_days,
        min_weeks_between_vaccination_events=min_weeks_between_vaccination_events,
    ))
    if not schedules:
        raise ValueError("No feasible vaccination schedules were generated.")

    common = dict(
        initial_farm=initial_farm,
        econ=econ,
        n_days=n_days,
        start_day=start_day,
        apply_culling=apply_culling,
        apply_harvest=apply_harvest,
        ode_method=ode_method,
        period_length_days=period_length_days,
        boosting=boosting,
        min_weeks_between_vaccinations=min_weeks_between_vaccinations,
        vaccinate_new_cohorts=vaccinate_new_cohorts,
        random_seed=random_seed,
        n_jobs=n_jobs,
        streaming=streaming,
        euler_max_substep_days=euler_max_substep_days,
    )

    def run_stage(stage_schedules, reps, label):
        """Evaluate one stage and return its results, best profit first."""
        rows = []
        for i, schedule in enumerate(stage_schedules, start=1):
            if verbose:
                print(f"{label}: {i}/{len(stage_schedules)} ({reps} reps)")
            rows.append(evaluate_schedule_profit_replicates(
                schedule=schedule,
                n_reps=reps,
                **common,
            ))
        return (
            pd.DataFrame(rows)
            .sort_values("mean_profit", ascending=False)
            .reset_index(drop=True)
        )

    stage1 = run_stage(schedules, stage1_reps, "Stage 1")
    stage2_keys = set(stage1.head(stage2_top_n)["schedule"])
    stage2_schedules = [s for s in schedules if tuple(int(x) for x in s) in stage2_keys]
    stage2 = run_stage(stage2_schedules, stage2_reps, "Stage 2")
    stage3_keys = set(stage2.head(stage3_top_n)["schedule"])
    stage3_schedules = [s for s in schedules if tuple(int(x) for x in s) in stage3_keys]
    stage3 = run_stage(stage3_schedules, stage3_reps, "Stage 3")
    stage3["search_stage"] = 3
    return stage3

# ============================================================
# Robust uncertainty intervals and explicit seed-set evaluation
# ============================================================

def wilson_interval(
    successes: int,
    total: int,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Wilson score interval for a proportion.

    Inputs:  successes, total, confidence_level
    Returns: (lower, upper)
    """
    if total <= 0:
        return np.nan, np.nan
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    p = float(successes) / float(total)
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = (
        z
        * np.sqrt(
            p * (1.0 - p) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def bca_mean_ci(
    values,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    random_seed: int = 12345,
) -> tuple[float, float]:
    """BCa bootstrap confidence interval for a mean.

    Falls back to a percentile bootstrap where BCa is undefined.

    Inputs:  values, confidence_level, n_resamples, random_seed
    Returns: (lower, upper)
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1 or np.allclose(x, x[0]):
        value = float(np.mean(x))
        return value, value

    rng = np.random.default_rng(random_seed)

    try:
        result = bootstrap(
            (x,),
            np.mean,
            vectorized=False,
            paired=False,
            confidence_level=confidence_level,
            n_resamples=int(n_resamples),
            method="BCa",
            random_state=rng,
            batch=min(1000, int(n_resamples)),
        )
        return (
            float(result.confidence_interval.low),
            float(result.confidence_interval.high),
        )
    except Exception:
        draws = rng.choice(
            x,
            size=(int(n_resamples), x.size),
            replace=True,
        ).mean(axis=1)
        alpha = (1.0 - confidence_level) / 2.0
        return (
            float(np.quantile(draws, alpha)),
            float(np.quantile(draws, 1.0 - alpha)),
        )


def bca_paired_mean_difference_ci(
    treatment,
    control,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    random_seed: int = 12345,
) -> tuple[float, float]:
    """BCa bootstrap interval for the paired mean difference.

    Inputs:  treatment, control, confidence_level, n_resamples, random_seed
    Returns: (lower, upper)
    """
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)

    if treatment.shape != control.shape:
        raise ValueError("treatment and control must have identical shapes.")

    valid = np.isfinite(treatment) & np.isfinite(control)
    differences = treatment[valid] - control[valid]

    return bca_mean_ci(
        differences,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        random_seed=random_seed,
    )


def evaluate_schedule_profit_for_seeds(
    schedule: Sequence[int],
    initial_farm: tvm.TurkeyFarm,
    econ: EconomicParameters,
    seeds: Sequence[int],
    n_days: int = 365,
    start_day: int = 0,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
    n_jobs: int = 1,
    streaming: bool = True,
    euler_max_substep_days: float = 0.1,
) -> pd.DataFrame:
    """Evaluate one schedule on an explicit set of seeds.

    Inputs:  schedule, initial_farm, econ, seeds, n_jobs and model settings
    Returns: DataFrame with one row per seed
    """
    seeds = [int(seed) for seed in seeds]
    if not seeds:
        return pd.DataFrame()

    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")
    if n_jobs < 0:
        n_jobs = os.cpu_count() or 1
    n_jobs = min(int(n_jobs), len(seeds))

    payloads = []
    for seed in seeds:
        payloads.append({
            "schedule": tuple(int(x) for x in schedule),
            "initial_farm": initial_farm,
            "econ": econ,
            "n_days": n_days,
            "start_day": start_day,
            "apply_culling": apply_culling,
            "apply_harvest": apply_harvest,
            "ode_method": ode_method,
            "period_length_days": period_length_days,
            "boosting": boosting,
            "min_weeks_between_vaccinations": min_weeks_between_vaccinations,
            "vaccinate_new_cohorts": vaccinate_new_cohorts,
            "random_seed": seed,
            "return_output": False,
            "streaming": streaming,
            "euler_max_substep_days": euler_max_substep_days,
        })

    if n_jobs == 1:
        rows = [_replicate_worker(payload) for payload in payloads]
    else:
        chunksize = max(1, len(payloads) // (n_jobs * 4))
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            rows = list(
                executor.map(
                    _replicate_worker,
                    payloads,
                    chunksize=chunksize,
                )
            )

    df = pd.DataFrame(rows)
    df.insert(0, "seed", seeds)
    return df

