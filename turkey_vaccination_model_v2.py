"""Stochastic cohort-based model of HPAI transmission, vaccination and turkey production.

Cohorts are agents and within-cohort dynamics are ODEs. Vaccination, culling,
harvesting, restocking and infection introductions are discrete events.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from math import comb
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


# ============================================================
# State ordering
# ============================================================

STATE_NAMES = [
    "S",     # susceptible / no current vaccine protection
    "E_s",   # latent infection destined for subclinical infection
    "E_c",   # latent infection destined for clinical infection
    "W",     # vaccinated, waiting for one-dose immunity
    "V",     # one-dose vaccine protection
    "WB",    # boosted, waiting for boosted immunity
    "B",     # boosted vaccine protection
    "Is",    # subclinical infectious
    "Ic",    # clinical infectious
    "R",     # recovered
    "DN",     # dead / removed by natural mortality
    "DI",     # dead / removed by infection mortality
    "C",     # culled
    "H",     # harvested
]

STATE_INDEX = {name: i for i, name in enumerate(STATE_NAMES)}

AGE_GROUPS = {
    1: (0, 3),
    2: (3, 6),
    3: (6, 9),
    4: (9, 12),
    5: (12, np.inf),
}

LIVING_STATE_NAMES = ["S", "E_s", "E_c", "W", "V", "WB", "B", "Is", "Ic", "R"]
LIVING_INDICES = [STATE_INDEX[name] for name in LIVING_STATE_NAMES]


# ============================================================
# Model parameters
# ============================================================

@dataclass
class TurkeyFarmParameters:
    """Farm, infection, vaccination and culling parameters."""

    # --------------------------------------------------------
    # Wild-bird seasonal forcing
    # --------------------------------------------------------

    wild_bird_contact_rate: float = 1.4e-2
    # Scales the seasonal curve into a daily introduction hazard per cohort.

    # Retained for backward compatibility, but the stochastic version does not
    # use wild-bird forcing as a continuous ODE force of infection.

    wild_bird_introduction_size: float = 1.0
    # Number of birds moved into infection when a wild-bird introduction event
    # occurs. May be fractional.

    wild_bird_introduction_to_clinical_probability: Optional[float] = None
    # If None, introductions use prop_clinical. Otherwise this sets the
    # probability that introduced infections enter Ic instead of Is.

    # Double-Gaussian parameters, with day 0 = 1 January.
    h: float = 1.6042646724677119
    p: float = 0.3902131421651225
    m1: float = 1.0000000000000002
    s1: float = 102.89959500077657
    m2: float = 297.3664496625113
    s2: float = 43.25437343274094

    # --------------------------------------------------------
    # Natural rates
    # --------------------------------------------------------
    natural_mortality: float = 0.001
    # Background daily mortality rate, per bird.

    # --------------------------------------------------------
    # Transmission
    # --------------------------------------------------------

    latent_rate: float = 1.0/0.72
    # Rate of leaving the latent class, per day.

    beta_within: float = 3.2
    # Within-cohort transmission rate.

    beta_between: float = 0.001 # not in use
    # Retained for backward compatibility. If use_dose_based_between_transmission
    # is False, this is used as a simple between-cohort transmission coefficient.

    use_dose_based_between_transmission: bool = True
    # If True, between-cohort infection pressure is calculated from a
    # biosecurity-breach and dose-response formulation:
    # lambda_between,j = movements_per_day * breach_probability *
    #                    sum_{k != j} p_event,k

    movements_per_day: float = 10.0
    # Mean number of relevant inter-house/inter-cohort movements per day.

    breach_probability: float = 0.66
    # Probability of at least one relevant biosecurity breach per movement.

    infectious_dose_50: float = 1e2
    # D50 in EID50 for the exponential single-hit dose-response model.

    max_contamination_dose: float = 1e4
    # Dose transferred per contamination event when the source cohort is fully
    # infectious. With 1 g transferred and 10^4 EID50/g, this is 10^4 EID50.

    transfer_efficiency: float = 0.46
    # Effective fraction of contamination transferred during a breach.

    # --------------------------------------------------------
    # Infection progression
    # --------------------------------------------------------

    prop_clinical: float = 1.0
    # Assumes unvaccinated birds.
    # Fraction of new infections entering the clinical infectious class Ic.

    # Clinical fraction of new infections by vaccination state.
    prop_clinical_vax: float = 0.05
    prop_clinical_boost: float = 0.01
    prop_clinical_W = 0.2  # vaccinated, immunity not yet developed
    prop_clinical_WB = 0.05  # boosted, full protection not yet developed

    # Susceptibility relative to an unvaccinated bird, by vaccination state.
    vaccine_susceptibility_multiplier_V: float = 0.01
    vaccine_susceptibility_multiplier_W: float = 1.0
    vaccine_susceptibility_multiplier_B: float = 0.01

    recovery_rate_s: float = 1.0/14.0
    recovery_rate_c: float = 0.0  # clinical cases are assumed not to recover
    # Recovery rates for subclinical and clinical infection.

    mortality_rate_s: float = 0.0
    mortality_rate_c: float = 0.33
    # Mortality/removal rates for subclinical and clinical infection.

    # --------------------------------------------------------
    # Vaccine protection and waning
    # --------------------------------------------------------

    b_to_v_rate: float = 0.0016
    # Waning rate of boosted protection: B -> V.

    v_to_s_rate: float = 0.0016
    # Waning rate of one-dose protection: V -> S.

    immunity_rate: float = 1.0 / 21.0
    # Rate of developing one-dose protection after first vaccination: W -> V.
    # Units: per day.

    booster_immunity_rate: float = 1.0 / 21.0
    # Rate of developing boosted protection after booster vaccination: WB -> B.
    # Units: per day.

    vaccination_period_days: int = 7
    # Length of one decision period for vaccination schedules.
    # Use 7 for weekly decisions, 21 for the previous 3-week decisions.

    min_weeks_between_vaccinations: float = 3.0
    # Eligibility rule: a cohort can only receive another dose if at least this
    # many weeks have passed since its previous vaccination. Cohorts that have
    # never been vaccinated are eligible.

    vaccinate_new_cohorts: bool = False
    # Separate management parameter: if True, cohorts receive a first dose when
    # they are created/restocked.

    boosting: bool = True
    # If True, schedule events move eligible V birds to B as boosters. S birds
    # move to V regardless.

    # --------------------------------------------------------
    # Culling trigger
    # --------------------------------------------------------
    mortality_trigger_multiplier: float = 2.9
    # Culling/notification trigger: daily mortality must exceed 2.9 times
    # the mean daily mortality of the previous 7 days.

    mortality_trigger_window_days: int = 7
    # Number of previous days used to calculate baseline mortality.

    mortality_trigger_min_baseline: float = 1e-9
    # Prevents division by zero when recent baseline mortality is zero.

    # Consecutive days above the trigger required before culling.
    mortality_trigger_consecutive_days: int = 1

    culling_strategy: str = "farm"
    # "cohort": cull only cohorts that independently cross the mortality trigger.
    # "farm": if any active cohort crosses the trigger, cull all active cohorts.

    # --------------------------------------------------------
    # Cohort management
    # --------------------------------------------------------

    max_cohorts: int = 4
    # Maximum number of active cohorts allowed on the farm.

    restock_delay_weeks: float = 3.0
    # Delay between harvest/culling and introduction of the replacement cohort.

    restock_delay_weeks_outbreak: float = 12.0
    # Longer delay applied after culling rather than harvest.

    initial_cohort_size: float = 6646.0
    # Number of birds in a newly introduced cohort.

    harvest_age_weeks: float = 16.0
    # Age at which cohorts are harvested. This replaces the previous fixed
    # 12-week cutoff and allows cohorts to grow longer.

    def __post_init__(self) -> None:
        """Check that every parameter is within its allowed range."""
        for name in ["prop_clinical", "prop_clinical_vax", "prop_clinical_boost"]:
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.vaccine_susceptibility_multiplier_V < 0:
            raise ValueError("vaccine_susceptibility_multiplier_V must be non-negative.")
        if self.vaccine_susceptibility_multiplier_W < 0:
            raise ValueError("vaccine_susceptibility_multiplier_W must be non-negative.")
        if self.vaccine_susceptibility_multiplier_B < 0:
            raise ValueError("vaccine_susceptibility_multiplier_B must be non-negative.")
        if self.vaccination_period_days <= 0:
            raise ValueError("vaccination_period_days must be positive.")
        if self.harvest_age_weeks <= 0:
            raise ValueError("harvest_age_weeks must be positive.")
        if self.movements_per_day < 0:
            raise ValueError("movements_per_day must be non-negative.")
        if not 0 <= self.breach_probability <= 1:
            raise ValueError("breach_probability must be between 0 and 1.")
        if self.infectious_dose_50 <= 0:
            raise ValueError("infectious_dose_50 must be positive.")
        if self.max_contamination_dose < 0:
            raise ValueError("max_contamination_dose must be non-negative.")
        if self.immunity_rate <= 0:
            raise ValueError("immunity_rate must be positive.")
        if self.booster_immunity_rate <= 0:
            raise ValueError("booster_immunity_rate must be positive.")
        if self.latent_rate <= 0:
            raise ValueError("latent_rate must be positive.")
        for name in [
            "prop_clinical",
            "prop_clinical_W",
            "prop_clinical_vax",
            "prop_clinical_WB",
            "prop_clinical_boost",
        ]:
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

        if not 0 <= self.transfer_efficiency <= 1:
            raise ValueError("transfer_efficiency must be between 0 and 1.")
        if self.culling_strategy not in {"cohort", "farm"}:
            raise ValueError("culling_strategy must be 'cohort' or 'farm'.")

    @property
    def prop_subclinical_unvaccinated(self) -> float:
        """Fraction of unvaccinated infections that are subclinical."""
        return 1.0 - self.prop_clinical


# ============================================================
# Cohort / house agent
# ============================================================

@dataclass
class CohortAgent:
    """One cohort of birds occupying one house."""

    cohort_id: int
    age_weeks: float
    state: np.ndarray
    alive: bool = True
    culled: bool = False
    harvested: bool = False
    vaccinated: bool = False
    boosted: bool = False
    recent_daily_mortality: list[float] = field(default_factory=list)
    mortality_trigger_count: int = 0
    last_vaccination_day: Optional[float] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce the state to a float array of the right length and set the age group."""
        self.state = np.asarray(self.state, dtype=float)

        if self.state.shape != (len(STATE_NAMES),):
            raise ValueError(
                f"state must have length {len(STATE_NAMES)} with ordering {STATE_NAMES}"
            )

        self.update_age_group()

    def update_age_group(self) -> None:
        """Set age_group from age_weeks."""

        if self.age_weeks < 3:
            self.age_group = 1
        elif self.age_weeks < 6:
            self.age_group = 2
        elif self.age_weeks < 9:
            self.age_group = 3
        elif self.age_weeks < 12:
            self.age_group = 4
        else:
            self.age_group = 5

    @property
    def population_size(self) -> float:
        """Total living birds in the cohort."""

        return float(np.sum(self.state[LIVING_INDICES]))

    @property
    def clinically_infected(self) -> float:
        """Clinically infectious birds in the cohort."""
        return float(self.state[STATE_INDEX["Ic"]])

    @property
    def infectious(self) -> float:
        """Subclinically and clinically infectious birds in the cohort."""
        return float(self.state[STATE_INDEX["Is"]] + self.state[STATE_INDEX["Ic"]])

    def age_one_step(self, dt_weeks: float) -> None:
        """Advance the cohort age by dt_weeks."""

        self.age_weeks += dt_weeks
        self.update_age_group()

    def eligible_for_vaccination(
        self,
        day: float,
        min_weeks_between_vaccinations: float,
    ) -> bool:
        """Eligibility for a scheduled dose.

        Inputs:  day, min_weeks_between_vaccinations
        Returns: True if never vaccinated, or if the interval since the last
                 dose is at least min_weeks_between_vaccinations
        """

        if not self.alive:
            return False

        if self.last_vaccination_day is None:
            return True

        elapsed_weeks = (day - self.last_vaccination_day) / 7.0
        return elapsed_weeks >= min_weeks_between_vaccinations

    def apply_vaccination_event(
        self,
        day: float,
        boosting: bool = True,
        min_weeks_between_vaccinations: float = 3.0,
        force: bool = False,
    ) -> tuple[float, float]:
        """Apply one vaccination event. S -> W, and if boosting, V -> WB.

        W -> V and WB -> B are handled by the ODE.

        Inputs:  day, boosting, min_weeks_between_vaccinations, force
        Returns: (n_vaccinated, n_boosted)
        """

        if not self.alive:
            return 0.0, 0.0

        if (not force) and (not self.eligible_for_vaccination(day, min_weeks_between_vaccinations)):
            return 0.0, 0.0

        n_boosted = 0.0

        if boosting:
            n_boosted = float(self.state[STATE_INDEX["V"]])
            self.state[STATE_INDEX["V"]] -= n_boosted
            self.state[STATE_INDEX["WB"]] += n_boosted

        n_vaccinated = float(self.state[STATE_INDEX["S"]])
        self.state[STATE_INDEX["S"]] -= n_vaccinated
        self.state[STATE_INDEX["W"]] += n_vaccinated

        if n_vaccinated > 0 or n_boosted > 0:
            self.last_vaccination_day = float(day)

        self.vaccinated = (
            self.state[STATE_INDEX["W"]] > 0
            or self.state[STATE_INDEX["V"]] > 0
            or self.state[STATE_INDEX["WB"]] > 0
            or self.state[STATE_INDEX["B"]] > 0
        )
        self.boosted = (
            self.state[STATE_INDEX["WB"]] > 0
            or self.state[STATE_INDEX["B"]] > 0
        )

        return n_vaccinated, n_boosted

    def apply_culling_event(self) -> float:
        """Move all living birds to C and deactivate the cohort.

        Returns: number culled
        """

        if not self.alive:
            return 0.0

        n_culled = float(np.sum(self.state[LIVING_INDICES]))
        self.state[LIVING_INDICES] = 0.0
        self.state[STATE_INDEX["C"]] += n_culled

        self.alive = False
        self.culled = True
        return n_culled

    def apply_harvest_event(self) -> float:
        """Move all living birds to H and deactivate the cohort.

        Returns: number harvested
        """

        if not self.alive:
            return 0.0

        n_harvested = float(np.sum(self.state[LIVING_INDICES]))
        self.state[LIVING_INDICES] = 0.0
        self.state[STATE_INDEX["H"]] += n_harvested

        self.alive = False
        self.harvested = True
        return n_harvested


# ============================================================
# Seasonal forcing and stochastic wild-bird introductions
# ============================================================

def season_day_to_calendar_day(season_day, season_start_calendar_day: int = 273):
    """Convert a season-relative day to calendar time, with day 0 = 1 January.

    Inputs:  season_day, season_start_calendar_day (273 is about 1 October)
    Returns: calendar day in 0-364
    """

    return (np.asarray(season_day) + season_start_calendar_day) % 365


def convert_season_fit_to_calendar_params(params, season_start_calendar_day: int = 273):
    """Copy params with m1 and m2 shifted from season time to calendar time.

    Inputs:  params, season_start_calendar_day
    Returns: a new TurkeyFarmParameters
    """

    import copy

    out = copy.deepcopy(params)
    out.m1 = float(season_day_to_calendar_day(params.m1, season_start_calendar_day))
    out.m2 = float(season_day_to_calendar_day(params.m2, season_start_calendar_day))
    return out


def double_gaussian_wild_bird_pressure(day, params):
    """Double-Gaussian wild-bird seasonal curve, each component normalised by its width.

    Time convention: day 0 = 1 January, matching m1 and m2.

    Inputs:  day, params (h, p, m1, s1, m2, s2)
    Returns: seasonal forcing value(s)
    """

    season_day = np.asarray(day)%365

    g1 = (
        params.h
        * params.p
        / np.sqrt(2 * np.pi * params.s1**2)
    ) * np.exp(
        -0.5 * ((season_day - params.m1) ** 2) / params.s1**2
    )

    g2 = (
        params.h
        * (1 - params.p)
        / np.sqrt(2 * np.pi * params.s2**2)
    ) * np.exp(
        -0.5 * ((season_day - params.m2) ** 2) / params.s2**2
    )

    return g1 + g2


def wild_bird_introduction_weights(params, n_days: int = 365):
    """Normalise the seasonal curve over a horizon.

    Inputs:  params, n_days
    Returns: array of length n_days summing to 1, or zeros if the curve is zero
    """

    days = np.arange(n_days)
    raw = np.asarray(double_gaussian_wild_bird_pressure(days, params), dtype=float)
    raw = np.maximum(raw, 0.0)

    total = raw.sum()

    if total <= 0 or not np.isfinite(total):
        return np.zeros(n_days, dtype=float)

    return raw / total


def daily_wild_bird_introduction_probability(day, params, dt_days: float = 1.0):
    """Daily probability of at least one wild-bird introduction.

    hazard = wild_bird_contact_rate * double_gaussian(day)
    p = 1 - exp(-hazard * dt_days)

    Inputs:  day, params, dt_days
    Returns: probability in [0, 1]
    """

    hazard = (
        params.wild_bird_contact_rate
        *
        np.asarray(double_gaussian_wild_bird_pressure(day, params), dtype=float)
    )

    hazard = np.maximum(hazard, 0.0)

    probability = 1.0 - np.exp(-hazard * dt_days)

    return float(np.clip(probability, 0.0, 1.0))


def _choose_weighted_index(weights, rng):
    """Draw one index with probability proportional to weights.

    Inputs:  weights, rng
    Returns: an index, or None if the weights sum to zero
    """

    weights = np.asarray(weights, dtype=float)
    total = weights.sum()

    if total <= 0 or not np.isfinite(total):
        return None

    return int(rng.choice(len(weights), p=weights / total))


def _fixed_weighted_index(weights, u):
    """Draw one index from weights using a pre-drawn uniform.

    Inputs:  weights, u in [0, 1)
    Returns: an index, or None if the weights sum to zero
    """
    weights = np.asarray(weights, dtype=float)
    total = float(np.sum(weights))
    if total <= 0:
        return None
    return min(int(np.searchsorted(np.cumsum(weights) / total, u, side='right')),
               len(weights)-1)


def _fixed_binomial(n, p, u):
    """Binomial draw from a pre-drawn uniform, through the inverse CDF.

    Inputs:  n, p, u in [0, 1)
    Returns: the number of successes
    """
    from scipy.stats import binom
    return int(binom.ppf(u, n, p))


def apply_stochastic_wild_bird_introduction(
    farm,
    day: int,
    rng=None,
    n_days: int = 365,
    counterfactual_uniforms=None,
):
    """Apply stochastic wild-bird introductions to each active cohort.

    The farm hazard is scaled by each cohort's effective susceptibility, so
    vaccination reduces both the probability that exposure establishes
    infection and the chance that a protected bird is the one infected.

    Inputs:  farm, day, rng, n_days, counterfactual_uniforms
    Returns: total birds introduced into infection
    Modifies: cohort states in place
    """

    if rng is None:
        rng = np.random.default_rng()

    # ---------------------------------------------------------
    # Baseline wild-bird infection hazard for a fully
    # susceptible cohort
    # ---------------------------------------------------------

    base_hazard = (
        farm.params.wild_bird_contact_rate
        * float(
            double_gaussian_wild_bird_pressure(
                day,
                farm.params,
            )
        )
    )

    base_hazard = max(
        base_hazard,
        0.0,
    )

    total_introduced = 0.0

    for cohort in farm.active_cohorts():
        event_u = (None if counterfactual_uniforms is None else
                   counterfactual_uniforms[int(cohort.metadata['house_id'])])

        # -----------------------------------------------------
        # Susceptible population by vaccination state
        # -----------------------------------------------------

        S = float(
            cohort.state[
                STATE_INDEX["S"]
            ]
        )

        W = float(
            cohort.state[
                STATE_INDEX["W"]
            ]
        )

        V = float(
            cohort.state[
                STATE_INDEX["V"]
            ]
        )

        WB = float(
            cohort.state[
                STATE_INDEX["WB"]
            ]
        )

        B = float(
            cohort.state[
                STATE_INDEX["B"]
            ]
        )

        susceptible_total = (
            S + W + V + WB + B
        )

        if susceptible_total <= 0:
            continue

        # -----------------------------------------------------
        # Effective susceptibility of this cohort
        # -----------------------------------------------------

        susceptibility_weights = np.array(
            [
                1.0,  # S
                farm.params.vaccine_susceptibility_multiplier_W,  # W: immunity not developed yet
                farm.params.vaccine_susceptibility_multiplier_V,
                farm.params.vaccine_susceptibility_multiplier_V,
                farm.params.vaccine_susceptibility_multiplier_B,
            ],
            dtype=float,
        )

        class_counts = np.array(
            [
                S,
                W,
                V,
                WB,
                B,
            ],
            dtype=float,
        )

        weighted_susceptible = float(
            np.sum(
                susceptibility_weights
                * class_counts
            )
        )

        effective_susceptibility = (
            weighted_susceptible
            / susceptible_total
        )

        effective_susceptibility = float(
            np.clip(
                effective_susceptibility,
                0.0,
                1.0,
            )
        )

        # -----------------------------------------------------
        # Cohort-specific probability that wild-bird exposure
        # successfully establishes infection
        #
        # IMPORTANT:
        # multiply the HAZARD by susceptibility before
        # converting hazard -> probability.
        # -----------------------------------------------------

        cohort_hazard = (
            base_hazard
            * effective_susceptibility
        )

        cohort_p_intro = (
            1.0
            - np.exp(
                -cohort_hazard
            )
        )

        cohort_p_intro = float(
            np.clip(
                cohort_p_intro,
                0.0,
                1.0,
            )
        )

        # No successful introduction in this cohort today
        if (float(event_u[0]) if event_u is not None else rng.random()) >= cohort_p_intro:
            continue

        # -----------------------------------------------------
        # If infection occurs, choose which vaccination
        # compartment supplies the infected bird.
        #
        # The same susceptibility weights are required here:
        # protected birds should both be less likely to produce
        # an infection event AND less likely to be the infected
        # bird conditional on that event.
        # -----------------------------------------------------

        class_names = [
            "S",
            "W",
            "V",
            "WB",
            "B",
        ]

        class_weights = (
            susceptibility_weights
            * class_counts
        )

        class_idx = (
            _fixed_weighted_index(class_weights, float(event_u[1]))
            if event_u is not None else _choose_weighted_index(class_weights, rng)
        )

        if class_idx is None:
            continue

        source_name = class_names[
            class_idx
        ]

        source_index = STATE_INDEX[
            source_name
        ]

        n_intro = min(
            float(
                farm.params.wild_bird_introduction_size
            ),
            float(
                cohort.state[
                    source_index
                ]
            ),
        )

        if n_intro <= 0:
            continue

        # Remove newly infected birds from their
        # previous vaccination/susceptibility state.
        cohort.state[
            source_index
        ] -= n_intro

        # -----------------------------------------------------
        # Clinical probability depends on vaccination state
        # -----------------------------------------------------

        if source_name == "S":

            p_clinical = (
                farm.params.prop_clinical
            )

        elif source_name == "W":

            p_clinical = (
                farm.params.prop_clinical_W
            )

        elif source_name == "V":

            p_clinical = (
                farm.params.prop_clinical_vax
            )

        elif source_name == "WB":

            p_clinical = (
                farm.params.prop_clinical_WB
            )

        elif source_name == "B":

            p_clinical = (
                farm.params.prop_clinical_boost
            )

        else:

            raise ValueError(
                f"Unexpected source class: "
                f"{source_name}"
            )

        if (
            farm.params
            .wild_bird_introduction_to_clinical_probability
            is not None
        ):

            p_clinical = (
                farm.params
                .wild_bird_introduction_to_clinical_probability
            )

        p_clinical = float(
            np.clip(
                p_clinical,
                0.0,
                1.0,
            )
        )

        # -----------------------------------------------------
        # Split introduced infections into clinical /
        # subclinical infections
        # -----------------------------------------------------

        if float(
            n_intro
        ).is_integer():

            n_clinical = (
                _fixed_binomial(int(round(n_intro)), p_clinical, float(event_u[2]))
                if event_u is not None else rng.binomial(
                    n=int(round(n_intro)), p=p_clinical)
            )

        else:

            n_clinical = (
                p_clinical
                * n_intro
            )

        n_subclinical = (
            n_intro
            - n_clinical
        )

        cohort.state[
            STATE_INDEX["E_c"]
        ] += n_clinical

        cohort.state[
            STATE_INDEX["E_s"]
        ] += n_subclinical

        total_introduced += n_intro

    return float(
        total_introduced
    )


# ============================================================
# Farm shell
# ============================================================

@dataclass
class TurkeyFarm:
    """Farm-level container holding multiple cohort/house agents."""

    params: TurkeyFarmParameters
    cohorts: list[CohortAgent] = field(default_factory=list)
    pending_replacements: list[tuple[float, int]] = field(default_factory=list)
    day: float = 0.0
    next_cohort_id: int = 0
    pending_culling_ids: set[int] = field(default_factory=set)

    def add_cohort(
        self,
        age_weeks: float = 0.0,
        size: Optional[float] = None,
        vaccinate_on_creation: Optional[bool] = None,
        house_id: Optional[int] = None,
    ) -> CohortAgent:
        """Place a new cohort in a free house.

        Inputs:  age_weeks, size, vaccinate_on_creation, house_id
        Returns: the new CohortAgent
        """

        if size is None:
            size = self.params.initial_cohort_size

        if vaccinate_on_creation is None:
            vaccinate_on_creation = self.params.vaccinate_new_cohorts

        state = np.zeros(len(STATE_NAMES), dtype=float)
        state[STATE_INDEX["S"]] = size

        cohort = CohortAgent(
            cohort_id=self.next_cohort_id,
            age_weeks=age_weeks,
            state=state,
        )

        if vaccinate_on_creation:
            cohort.apply_vaccination_event(
                day=self.day,
                boosting=False,
                min_weeks_between_vaccinations=0.0,
                force=True,
            )

        if house_id is None:
            occupied = {int(c.metadata['house_id']) for c in self.active_cohorts()}
            reserved = {int(house) for _, house in self.pending_replacements
                        if isinstance(house, (int, np.integer))}
            available = set(range(self.params.max_cohorts)) - occupied - reserved
            if not available:
                raise RuntimeError('No available house for new cohort')
            house_id = min(available)
        cohort.metadata['house_id'] = int(house_id)
        self.cohorts.append(cohort)
        self.next_cohort_id += 1
        return cohort

    def active_cohorts(self) -> list[CohortAgent]:
        """Cohorts that are still alive."""

        return [cohort for cohort in self.cohorts if cohort.alive]

    def total_infectious_pressure(self) -> float:
        """Infectious birds summed over active cohorts."""

        return float(sum(cohort.infectious for cohort in self.active_cohorts()))

    def schedule_replacement(self, house_id: int) -> None:
        """Schedule one replacement cohort after the restocking delay."""

        replacement_day = self.day + 7.0 * self.params.restock_delay_weeks
        self.pending_replacements.append((replacement_day, int(house_id)))

    def schedule_replacement_outbreak(self, house_id: int) -> None:
        """Schedule one replacement cohort after the restocking delay."""

        replacement_day = self.day + 7.0 * self.params.restock_delay_weeks_outbreak
        self.pending_replacements.append((replacement_day, int(house_id)))


    def detect_mortality_trigger(
        self,
        dt_days: float,
        daily_mortality_by_id: dict[int, float],
    ) -> None:
        """Flag cohorts whose daily mortality crosses the trigger.

        Under culling_strategy "farm" a single trigger flags every active
        cohort. Flagged cohorts are culled at the next time step.

        Inputs:  dt_days, daily_mortality_by_id
        Modifies: pending_culling_ids
        """
        active = list(self.active_cohorts())

        if not active:
            return

        triggered_ids: list[int] = []

        for cohort in active:
            mortality_today = float(
                daily_mortality_by_id.get(cohort.cohort_id, 0.0)
            )

            history = cohort.recent_daily_mortality
            window = int(self.params.mortality_trigger_window_days)

            if len(history) >= window:
                baseline = float(np.mean(history[-window:]))
                baseline = max(
                    baseline,
                    float(self.params.mortality_trigger_min_baseline),
                )

                triggered_today = (
                    mortality_today
                    > float(self.params.mortality_trigger_multiplier)
                    * baseline
                )

                if triggered_today:
                    cohort.mortality_trigger_count += 1
                else:
                    cohort.mortality_trigger_count = 0

                if (
                    cohort.mortality_trigger_count
                    >= int(self.params.mortality_trigger_consecutive_days)
                ):
                    triggered_ids.append(int(cohort.cohort_id))

            history.append(mortality_today)

        if not triggered_ids:
            return

        if self.params.culling_strategy == "farm":
            # Schedule all currently active cohorts.
            self.pending_culling_ids.update(
                int(cohort.cohort_id) for cohort in active
            )
        else:
            # Schedule only cohorts crossing the threshold.
            self.pending_culling_ids.update(triggered_ids)

    def apply_pending_culling(self) -> float:
        """Cull cohorts flagged in the previous time step and schedule restocking.

        Returns: total birds culled
        """
        if not self.pending_culling_ids:
            return 0.0

        total_culled = 0.0

        for cohort in list(self.active_cohorts()):
            if cohort.cohort_id not in self.pending_culling_ids:
                continue

            n_culled = float(cohort.apply_culling_event())

            if n_culled > 0:
                total_culled += n_culled

                self.schedule_replacement_outbreak(
                    int(cohort.metadata["house_id"])
                )

        self.pending_culling_ids.clear()

        return float(total_culled)

    def maybe_apply_harvest(
        self,
        return_events: bool = False,
    ):
        """Harvest due cohorts and optionally return compact harvest events."""
        total_harvested = 0.0
        events: list[dict[str, float]] = []

        for cohort in list(self.active_cohorts()):
            if (
                    cohort.age_weeks >= self.params.harvest_age_weeks
                    and cohort.cohort_id not in self.pending_culling_ids
            ):
                age_weeks = float(cohort.age_weeks)
                cohort_id = int(cohort.cohort_id)
                n_harvested = float(cohort.apply_harvest_event())
                if n_harvested > 0:
                    total_harvested += n_harvested
                    events.append({
                        "cohort_id": cohort_id,
                        "age_weeks": age_weeks,
                        "n_harvested": n_harvested,
                    })
                    self.schedule_replacement(int(cohort.metadata["house_id"]))

        if return_events:
            return float(total_harvested), events
        return float(total_harvested)

    def maybe_add_replacement_cohorts(self) -> int:
        """Add cohorts whose restocking delay has passed.

        Returns: number of replacement cohorts added
        """

        if len(self.pending_replacements) == 0:
            return 0

        remaining_replacements = []
        n_added = 0

        for replacement_day, house_id in self.pending_replacements:
            if self.day >= replacement_day and len(self.active_cohorts()) < self.params.max_cohorts:
                self.add_cohort(age_weeks=0.0, size=self.params.initial_cohort_size,
                                house_id=house_id)
                n_added += 1
            else:
                remaining_replacements.append((replacement_day, house_id))

        self.pending_replacements = remaining_replacements
        return n_added


# ============================================================
# Between-cohort transmission
# ============================================================
def apply_stochastic_between_cohort_transmission(
    farm: TurkeyFarm,
    rng=None,
    counterfactual_uniforms=None,
) -> float:
    """Apply stochastic between-cohort transmission for one day.

    For each of movements_per_day movements, pick a source and a distinct
    target, test for a biosecurity breach, compute the transferred dose from
    source prevalence, and apply the dose-response probability scaled by the
    target's effective susceptibility.

    Inputs:  farm, rng, counterfactual_uniforms
    Returns: total birds newly infected between cohorts
    Modifies: cohort states in place
    """

    if rng is None:
        rng = np.random.default_rng()

    active = list(farm.active_cohorts())
    if counterfactual_uniforms is not None:
        # A stable ordering of physical houses prevents replacement-cohort
        # creation order from changing the source/target mapping.
        active.sort(key=lambda c: int(c.metadata['house_id']))

    if len(active) < 2:
        return 0.0

    # Number of movements across the WHOLE FARM today
    n_movements = int(
        farm.params.movements_per_day
    )

    total_introduced = 0.0

    for movement_idx in range(n_movements):
        movement_u = (None if counterfactual_uniforms is None else
                      counterfactual_uniforms[movement_idx])

        # -----------------------------------------------------
        # Choose a source and a different target cohort
        # -----------------------------------------------------

        if movement_u is None:
            source_idx, target_idx = rng.choice(len(active), size=2, replace=False)
        else:
            source_idx = min(int(movement_u[0] * len(active)), len(active)-1)
            target_idx = min(int(movement_u[1] * (len(active)-1)), len(active)-2)
            if target_idx >= source_idx:
                target_idx += 1

        source = active[source_idx]
        target = active[target_idx]

        # -----------------------------------------------------
        # Stochastic biosecurity breach
        # -----------------------------------------------------

        if (float(movement_u[2]) if movement_u is not None else rng.random()) >= farm.params.breach_probability:
            continue

        # -----------------------------------------------------
        # Source must contain infectious birds
        # -----------------------------------------------------

        source_N = max(
            source.population_size,
            1.0,
        )

        source_prevalence = (
            source.infectious
            / source_N
        )

        source_prevalence = float(
            np.clip(
                source_prevalence,
                0.0,
                1.0,
            )
        )

        if source_prevalence <= 0:
            continue

        # -----------------------------------------------------
        # Dose transferred during this breach
        # -----------------------------------------------------

        dose = (
            farm.params.transfer_efficiency
            * farm.params.max_contamination_dose
            * source_prevalence
        )


        # -----------------------------------------------------
        # Susceptible birds in target by vaccination state
        # -----------------------------------------------------

        class_names = [
            "S",
            "W",
            "V",
            "WB",
            "B",
        ]

        class_counts = np.array(
            [
                target.state[STATE_INDEX["S"]],
                target.state[STATE_INDEX["W"]],
                target.state[STATE_INDEX["V"]],
                target.state[STATE_INDEX["WB"]],
                target.state[STATE_INDEX["B"]],
            ],
            dtype=float,
        )

        susceptibility_weights = np.array(
            [
                1.0,  # S
                farm.params.vaccine_susceptibility_multiplier_W,  # W
                farm.params.vaccine_susceptibility_multiplier_V,
                farm.params.vaccine_susceptibility_multiplier_V,
                farm.params.vaccine_susceptibility_multiplier_B,
            ],
            dtype=float,
        )

        susceptible_total = float(
            np.sum(class_counts)
        )

        if susceptible_total <= 0:
            continue

        weighted_susceptible = float(
            np.sum(
                susceptibility_weights
                * class_counts
            )
        )

        effective_susceptibility = (
            weighted_susceptible
            / susceptible_total
        )

        # -----------------------------------------------------
        # Probability this breach establishes infection
        # -----------------------------------------------------

        p_infection = 1.0 - np.exp(
            -np.log(2.0)
            * dose
            * effective_susceptibility
            / farm.params.infectious_dose_50
        )

        p_infection = float(
            np.clip(
                p_infection,
                0.0,
                1.0,
            )
        )

        if (float(movement_u[3]) if movement_u is not None else rng.random()) >= p_infection:
            continue

        # -----------------------------------------------------
        # Choose which target vaccination class is infected
        # -----------------------------------------------------

        class_weights = (
            susceptibility_weights
            * class_counts
        )

        class_idx = (
            _fixed_weighted_index(class_weights, float(movement_u[4]))
            if movement_u is not None else _choose_weighted_index(class_weights, rng)
        )

        if class_idx is None:
            continue

        source_name = class_names[
            class_idx
        ]

        source_state_idx = STATE_INDEX[
            source_name
        ]

        # One bird establishes infection
        n_intro = min(
            1.0,
            float(
                target.state[
                    source_state_idx
                ]
            ),
        )

        if n_intro <= 0:
            continue

        target.state[
            source_state_idx
        ] -= n_intro

        # -----------------------------------------------------
        # Clinical/subclinical outcome depends on vaccination
        # -----------------------------------------------------

        if source_name == "S":
            p_clinical = (
                farm.params.prop_clinical
            )

        elif source_name == "W":
            p_clinical = (
                farm.params.prop_clinical_W
            )

        elif source_name == "V":
            p_clinical = (
                farm.params.prop_clinical_vax
            )

        elif source_name == "WB":
            p_clinical = (
                farm.params.prop_clinical_WB
            )

        elif source_name == "B":
            p_clinical = (
                farm.params.prop_clinical_boost
            )

        else:
            raise ValueError(
                f"Unexpected target class: "
                f"{source_name}"
            )

        p_clinical = float(
            np.clip(
                p_clinical,
                0.0,
                1.0,
            )
        )

        if (float(movement_u[5]) if movement_u is not None else rng.random()) < p_clinical:
            target.state[
                STATE_INDEX["E_c"]
            ] += n_intro
        else:
            target.state[
                STATE_INDEX["E_s"]
            ] += n_intro

        total_introduced += n_intro

    return float(
        total_introduced
    )
def dose_based_between_lambda(
    target_cohort: CohortAgent,
    source_cohorts: Sequence[CohortAgent],
    params: TurkeyFarmParameters,
) -> float:
    """Deterministic between-cohort infection pressure. Not used in the runs.

    lambda = m * p_breach * sum_{k != j} [1 - exp(-(ln2/D50) * Cmax * I_k/N_k)]

    Inputs:  target_cohort, source_cohorts, params
    Returns: infection pressure on the target cohort
    """

    total_event_probability = 0.0

    for source in source_cohorts:
        if (not source.alive) or source.cohort_id == target_cohort.cohort_id:
            continue

        Nk = max(source.population_size, 1.0)
        source_infectious_prevalence = source.infectious / Nk
        source_infectious_prevalence = float(np.clip(source_infectious_prevalence, 0.0, 1.0))

        dose_event = (
                params.transfer_efficiency
                * params.max_contamination_dose
                * source_infectious_prevalence
        )

        p_event = 1.0 - np.exp(
            -np.log(2.0) * dose_event / params.infectious_dose_50
        )

        total_event_probability += float(np.clip(p_event, 0.0, 1.0))

    return (
        params.movements_per_day
        * params.breach_probability
        * total_event_probability
    )


# ============================================================
# ODE for one cohort
# ============================================================

def cohort_rhs(
    t: float,
    y: np.ndarray,
    cohort: CohortAgent,
    farm: TurkeyFarm,
    params: TurkeyFarmParameters,
    other_infectious_fixed: Optional[float] = None,
    between_lambda_fixed: Optional[float] = None,
) -> np.ndarray:
    """ODE right-hand side for one cohort.

    Only within-cohort transmission enters here. Wild-bird and between-cohort
    introductions, vaccination, culling, harvest and restocking are discrete
    events applied outside the ODE step.

    Inputs:  t, y (state in STATE_NAMES order), cohort, farm, params
    Returns: derivative array in the same order
    """

    S, E_s, E_c, W, V, WB, B, Is, Ic, R, DN, DI, C, H = y

    N_active = max(S + E_s + E_c + W + V + WB + B + Is + Ic + R, 1.0)
    day = farm.day + t

    # Wild-bird infection is handled as a stochastic introduction event outside
    # the ODE. The ODE only propagates infection already present on the farm.

    lambda_within = (
            params.beta_within
            * (Is + Ic)
            / N_active
    )

    # Wild-bird and between-cohort transmission are handled
    # as stochastic events outside the ODE.
    lambda_wild = 0.0
    lambda_between = 0.0

    lambda_total = (
            lambda_wild
            + lambda_within
            + lambda_between
    )


    lambda_S = lambda_total
    lambda_W = params.vaccine_susceptibility_multiplier_W *lambda_total
    lambda_V = params.vaccine_susceptibility_multiplier_V * lambda_total
    lambda_WB = params.vaccine_susceptibility_multiplier_V * lambda_total
    lambda_B = params.vaccine_susceptibility_multiplier_B * lambda_total

    new_infections_S = lambda_S * S
    new_infections_W = lambda_W * W
    new_infections_V = lambda_V * V
    new_infections_WB = lambda_WB * WB
    new_infections_B = lambda_B * B

    new_infections = (
        new_infections_S
        + new_infections_W
        + new_infections_V
        + new_infections_WB
        + new_infections_B
    )

    immunity_rate = params.immunity_rate
    booster_immunity_rate = params.booster_immunity_rate

    dS = (
        -new_infections_S
        + params.v_to_s_rate * V
        - params.natural_mortality * S
    )

    dW = (
        -new_infections_W
        - immunity_rate * W
        - params.natural_mortality * W
    )

    dV = (
        immunity_rate * W
        - new_infections_V
        - params.v_to_s_rate * V
        + params.b_to_v_rate * B
        - params.natural_mortality * V
    )

    dWB = (
        -new_infections_WB
        - booster_immunity_rate * WB
        - params.natural_mortality * WB
    )

    dB = (
        booster_immunity_rate * WB
        - new_infections_B
        - params.b_to_v_rate * B
        - params.natural_mortality * B
    )

    new_clinical = (
            params.prop_clinical * new_infections_S
            + params.prop_clinical_W * new_infections_W
            + params.prop_clinical_vax * new_infections_V
            + params.prop_clinical_WB * new_infections_WB
            + params.prop_clinical_boost * new_infections_B
    )

    new_subclinical = new_infections - new_clinical
    dE_s = (
            new_subclinical
            - params.latent_rate * E_s
            - params.natural_mortality * E_s
    )

    dE_c = (
            new_clinical
            - params.latent_rate * E_c
            - params.natural_mortality * E_c
    )

    dIs = (
            params.latent_rate * E_s
            - params.recovery_rate_s * Is
            - (
                    params.mortality_rate_s
                    + params.natural_mortality
            ) * Is
    )

    dIc = (
            params.latent_rate * E_c
            - params.recovery_rate_c * Ic
            - (
                    params.mortality_rate_c
                    + params.natural_mortality
            ) * Ic
    )

    dR = (
        params.recovery_rate_s * Is
        + params.recovery_rate_c * Ic
        - params.natural_mortality * R
    )

    dDN = (params.natural_mortality* (S + E_s + E_c + W + V + WB + B + Is + Ic+ R))

    dDI = (
        params.mortality_rate_s * Is
        + params.mortality_rate_c * Ic
    )
    dC = 0.0
    dH = 0.0

    return np.array([dS, dE_s, dE_c, dW, dV, dWB, dB, dIs, dIc, dR, dDN, dDI, dC, dH])


# ============================================================
# Vaccination schedule utilities
# ============================================================

def schedule_period_index(day: int, period_length_days: int) -> int:
    """Index of the decision period containing a day.

    Inputs:  day, period_length_days
    Returns: the period index
    """

    return int(day // period_length_days)


def is_start_of_schedule_period(day: int, period_length_days: int) -> bool:
    """Whether a day starts a decision period.

    Inputs:  day, period_length_days
    Returns: True at the start of a period
    """

    return day % period_length_days == 0


def apply_farm_vaccination_schedule(
    farm: TurkeyFarm,
    day: int,
    vaccination_schedule: Sequence[int],
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    schedule_day: Optional[int] = None,
) -> tuple[float, float]:
    """Apply a binary farm-level vaccination schedule.

    Entry k fires at schedule_day = k * period_length_days.

    Inputs:  farm, day (absolute, used for dose timing), vaccination_schedule,
             period_length_days, boosting, min_weeks_between_vaccinations,
             schedule_day (relative to the start of the decision window)
    Returns: (total_vaccinated, total_boosted)
    """

    if period_length_days is None:
        period_length_days = farm.params.vaccination_period_days

    if boosting is None:
        boosting = farm.params.boosting

    if min_weeks_between_vaccinations is None:
        min_weeks_between_vaccinations = (
            farm.params.min_weeks_between_vaccinations
        )

    if schedule_day is None:
        schedule_day = day

    if not is_start_of_schedule_period(
        schedule_day,
        period_length_days,
    ):
        return 0.0, 0.0

    period_idx = schedule_period_index(
        schedule_day,
        period_length_days,
    )

    if period_idx >= len(vaccination_schedule):
        return 0.0, 0.0

    if int(vaccination_schedule[period_idx]) != 1:
        return 0.0, 0.0

    total_vaccinated = 0.0
    total_boosted = 0.0

    for cohort in farm.active_cohorts():
        n_vaccinated, n_boosted = cohort.apply_vaccination_event(
            day=day,
            boosting=boosting,
            min_weeks_between_vaccinations=(
                min_weeks_between_vaccinations
            ),
        )

        total_vaccinated += n_vaccinated
        total_boosted += n_boosted

    return total_vaccinated, total_boosted


# ============================================================
# Simulation
# ============================================================

def _euler_step(
    cohort: CohortAgent,
    farm: TurkeyFarm,
    params: TurkeyFarmParameters,
    dt_days: float,
    other_infectious_fixed: float,
    between_lambda_fixed: Optional[float] = None,
    max_substep_days: float = 0.1,
    safety: float = 0.9,
    min_substep_days: float = 1e-6,
) -> None:
    """Integrate one cohort over dt_days with adaptive, positivity-preserving Euler steps.

    Substeps shrink so no compartment goes negative, and total population is
    checked for conservation.

    Inputs:  cohort, farm, params, dt_days, other_infectious_fixed,
             between_lambda_fixed, max_substep_days, safety, min_substep_days
    Modifies: cohort.state in place
    """
    if dt_days <= 0:
        return
    if max_substep_days <= 0:
        raise ValueError("max_substep_days must be positive.")
    if not 0 < safety < 1:
        raise ValueError("safety must lie strictly between 0 and 1.")

    remaining = float(dt_days)
    while remaining > 1e-12:
        dy = cohort_rhs(
            t=0.0,
            y=cohort.state,
            cohort=cohort,
            farm=farm,
            params=params,
            other_infectious_fixed=other_infectious_fixed,
            between_lambda_fixed=between_lambda_fixed,
        )
        step = min(float(max_substep_days), remaining)

        constrained = (dy < 0.0) & (cohort.state > 0.0)
        if np.any(constrained):
            safe_limits = safety * cohort.state[constrained] / (-dy[constrained])
            step = min(step, float(np.min(safe_limits)))

        if step < min_substep_days:
            tiny = (cohort.state < 1e-10) & (dy < 0.0)
            if np.any(tiny):
                cohort.state[tiny] = 0.0
                continue
            raise RuntimeError(
                "Adaptive Euler required an impractically small step "
                f"({step:.3e} days) for cohort {cohort.cohort_id}."
            )

        state_before = cohort.state.copy()
        total_before = float(np.sum(state_before))
        proposed_state = state_before + step * dy
        proposed_state[np.abs(proposed_state) < 1e-10] = 0.0

        if np.any(proposed_state < -1e-7):
            max_substep_days = max(step * 0.5, min_substep_days)
            continue

        proposed_state = np.maximum(proposed_state, 0.0)
        total_after = float(np.sum(proposed_state))
        tolerance = max(1e-6, 1e-8 * max(total_before, 1.0))
        if abs(total_after - total_before) > tolerance:
            raise RuntimeError(
                "Cohort population was not conserved during adaptive Euler integration.\n"
                f"Cohort: {cohort.cohort_id}\n"
                f"Before: {total_before}\n"
                f"After: {total_after}\n"
                f"Difference: {total_after - total_before}"
            )

        cohort.state = proposed_state
        remaining -= step


def _solve_ivp_step(
    cohort: CohortAgent,
    farm: TurkeyFarm,
    params: TurkeyFarmParameters,
    dt_days: float,
    other_infectious_fixed: float,
    between_lambda_fixed: Optional[float] = None,
    max_step: float = 0.25,
) -> None:
    """Integrate one cohort over dt_days with solve_ivp (RK45).

    Inputs:  cohort, farm, params, dt_days, other_infectious_fixed,
             between_lambda_fixed, max_step
    Modifies: cohort.state in place
    """

    sol = solve_ivp(
        fun=lambda t, y: cohort_rhs(
            t=t,
            y=y,
            cohort=cohort,
            farm=farm,
            params=params,
            other_infectious_fixed=other_infectious_fixed,
            between_lambda_fixed=between_lambda_fixed,
        ),
        t_span=(0.0, dt_days),
        y0=cohort.state,
        method="RK45",
        max_step=max_step,
    )
    cohort.state = np.maximum(sol.y[:, -1], 0.0)


def farm_totals(farm: TurkeyFarm) -> dict[str, float]:
    """Sum every state over all cohorts.

    Inputs:  farm
    Returns: dict of state name to total
    """

    totals = {name: 0.0 for name in STATE_NAMES}
    for cohort in farm.cohorts:
        for name in STATE_NAMES:
            totals[name] += float(cohort.state[STATE_INDEX[name]])
    return totals


def simulate_farm(
    farm: TurkeyFarm,
    n_days: int = 120,
    start_day: int = 0,
    dt_days: float = 1.0,
    vaccinate: bool = True,
    vaccination_schedule: Optional[Sequence[int]] = None,
    period_length_days: Optional[int] = None,
    boosting: Optional[bool] = None,
    min_weeks_between_vaccinations: Optional[float] = None,
    apply_culling: bool = False,
    apply_harvest: bool = True,
    ode_method: str = "RK45",
    record: bool = True,
    stochastic_wild_bird_introductions: bool = True,
    rng=None,
    daily_callback=None,
    euler_max_substep_days: float = 0.1,
    counterfactual_seed: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """Run the farm model forward.

    Inputs:  farm, n_days, start_day, dt_days, vaccination settings,
             apply_culling, apply_harvest,
             ode_method ("RK45" uses solve_ivp, "euler" uses adaptive Euler),
             record, stochastic_wild_bird_introductions, rng, daily_callback,
             euler_max_substep_days,
             counterfactual_seed (shares pre-drawn event uniforms across runs)
    Returns: cohort-level DataFrame if record, else None
    Modifies: farm in place
    """

    if rng is None:
        rng = np.random.default_rng()

    if period_length_days is None:
        period_length_days = farm.params.vaccination_period_days

    if boosting is None:
        boosting = farm.params.boosting

    if min_weeks_between_vaccinations is None:
        min_weeks_between_vaccinations = farm.params.min_weeks_between_vaccinations

    if vaccination_schedule is None:
        vaccination_schedule = np.zeros(int(np.ceil(n_days / period_length_days)), dtype=int)
    else:
        vaccination_schedule = np.asarray(vaccination_schedule, dtype=int)

    # Potential-event uniforms are pre-drawn independently of simulated states.
    # Sharing a counterfactual_seed shares every indexed potential event,
    # even after vaccination prevents a previously possible infection.
    if counterfactual_seed is not None:
        stream_rng = np.random.default_rng(
            np.random.SeedSequence([int(counterfactual_seed), 0xC0FFEE]))
        wild_uniforms = stream_rng.random((n_days, farm.params.max_cohorts, 3))
        movement_uniforms = stream_rng.random(
            (n_days, int(farm.params.movements_per_day), 6))
    else:
        wild_uniforms = None
        movement_uniforms = None

    records: list[dict] = []

    cumulative_vaccinated = 0.0
    cumulative_boosted = 0.0
    cumulative_wild_bird_introductions = 0.0
    cumulative_culled = float(sum(cohort.state[STATE_INDEX["C"]] for cohort in farm.cohorts))
    cumulative_harvested = float(sum(cohort.state[STATE_INDEX["H"]] for cohort in farm.cohorts))

    for relative_day in range(n_days):
        day = start_day + relative_day
        farm.day = float(day)

        daily_wild_bird_introductions = 0.0
        daily_wild_bird_introduction_probability_value = (
            daily_wild_bird_introduction_probability(day, farm.params, dt_days=dt_days)
            if stochastic_wild_bird_introductions
            else 0.0
        )

        if stochastic_wild_bird_introductions:
            daily_wild_bird_introductions = apply_stochastic_wild_bird_introduction(
                farm=farm,
                day=day,
                rng=rng,
                n_days=n_days,
                counterfactual_uniforms=(None if wild_uniforms is None
                                         else wild_uniforms[relative_day]),
            )


        cumulative_wild_bird_introductions += daily_wild_bird_introductions

        # ---------------------------------------------------------
        # Stochastic between-cohort transmission
        # ---------------------------------------------------------

        daily_between_cohort_introductions = (
            apply_stochastic_between_cohort_transmission(
                farm=farm,
                rng=rng,
                counterfactual_uniforms=(None if movement_uniforms is None
                                         else movement_uniforms[relative_day]),
            )
        )


        active_at_start = list(farm.active_cohorts())
        total_infectious_start = sum(cohort.infectious for cohort in active_at_start)
        other_infectious_by_id = {
            cohort.cohort_id: max(total_infectious_start - cohort.infectious, 0.0)
            for cohort in active_at_start
        }


        dead_before_by_id = {
            cohort.cohort_id: float(
                cohort.state[STATE_INDEX["DN"]] + cohort.state[STATE_INDEX["DI"]]
            )
            for cohort in active_at_start
        }

        for cohort in active_at_start:
            if ode_method.lower() == "euler":
                _euler_step(
                    cohort=cohort,
                    farm=farm,
                    params=farm.params,
                    dt_days=dt_days,
                    other_infectious_fixed=other_infectious_by_id[cohort.cohort_id],
                    between_lambda_fixed=0.0,
                    max_substep_days=euler_max_substep_days,
                )
            else:
                _solve_ivp_step(
                    cohort=cohort,
                    farm=farm,
                    params=farm.params,
                    dt_days=dt_days,
                    other_infectious_fixed=other_infectious_by_id[cohort.cohort_id],
                    between_lambda_fixed=0.0,
                )

        daily_mortality_by_id = {}

        for cohort in active_at_start:
            dead_after = float(
                cohort.state[STATE_INDEX["DN"]] + cohort.state[STATE_INDEX["DI"]]
            )
            dead_before = dead_before_by_id.get(cohort.cohort_id, dead_after)
            daily_mortality_by_id[cohort.cohort_id] = max(dead_after - dead_before, 0.0)

        for cohort in list(farm.active_cohorts()):
            cohort.age_one_step(dt_weeks=dt_days / 7.0)

        daily_vaccinated = 0.0
        daily_boosted = 0.0

        if vaccinate:
            daily_vaccinated, daily_boosted = apply_farm_vaccination_schedule(
                farm=farm,
                day=day,
                schedule_day=relative_day,
                vaccination_schedule=vaccination_schedule,
                period_length_days=period_length_days,
                boosting=boosting,
                min_weeks_between_vaccinations=min_weeks_between_vaccinations,
            )

        cumulative_vaccinated += daily_vaccinated
        cumulative_boosted += daily_boosted

        # ---------------------------------------------------------
        # Apply culling triggered in the previous time step
        # ---------------------------------------------------------
        daily_culled = (
            farm.apply_pending_culling()
            if apply_culling
            else 0.0
        )
        # ---------------------------------------------------------
        # Detect mortality triggers, but do not cull today
        # ---------------------------------------------------------
        if apply_culling:
            farm.detect_mortality_trigger(
                dt_days=dt_days,
                daily_mortality_by_id=daily_mortality_by_id,
            )
        if apply_harvest:
            daily_harvested, harvest_events = farm.maybe_apply_harvest(return_events=True)
        else:
            daily_harvested, harvest_events = 0.0, []
        n_replacements_added = farm.maybe_add_replacement_cohorts()

        cumulative_culled += float(daily_culled)
        cumulative_harvested += float(daily_harvested)

        if daily_callback is not None:
            daily_callback({
                "day": int(day),
                "relative_day": int(relative_day),
                "farm": farm,
                "daily_vaccinated": float(daily_vaccinated),
                "daily_boosted": float(daily_boosted),
                "daily_culled": float(daily_culled),
                "daily_harvested": float(daily_harvested),
                "harvest_events": harvest_events,
                "n_replacements_added": int(n_replacements_added),
                "daily_wild_bird_introductions": float(daily_wild_bird_introductions),
                "daily_between_cohort_introductions": float(daily_between_cohort_introductions),
                "daily_wild_bird_introduction_probability": float(daily_wild_bird_introduction_probability_value),
            })

        if record:
            n_active_cohorts = len(farm.active_cohorts())
            pending_replacements = len(farm.pending_replacements)

            for cohort in farm.cohorts:
                row = {
                    "day": day,
                    "cohort_id": cohort.cohort_id,
                    "age_weeks": cohort.age_weeks,
                    "age_group": cohort.age_group,
                    "alive": cohort.alive,
                    "culled": cohort.culled,
                    "harvested": cohort.harvested,
                    "n_active_cohorts": n_active_cohorts,
                    "daily_vaccinated": daily_vaccinated,
                    "daily_boosted": daily_boosted,
                    "cumulative_vaccinated": cumulative_vaccinated,
                    "cumulative_boosted": cumulative_boosted,
                    "daily_culled": daily_culled,
                    "daily_harvested": daily_harvested,
                    "cumulative_culled": cumulative_culled,
                    "cumulative_harvested": cumulative_harvested,
                    "pending_replacements": pending_replacements,
                    "n_replacements_added": n_replacements_added,
                    "daily_wild_bird_introduction_probability": daily_wild_bird_introduction_probability_value,
                    "daily_wild_bird_introductions": daily_wild_bird_introductions,
                    "daily_between_cohort_introductions": daily_between_cohort_introductions,
                    "cumulative_wild_bird_introductions": cumulative_wild_bird_introductions,
                    "daily_mortality": daily_mortality_by_id.get(cohort.cohort_id, 0.0),
                    "mortality_trigger_count": cohort.mortality_trigger_count,
                }

                for state_name in STATE_NAMES:
                    row[state_name] = cohort.state[STATE_INDEX[state_name]]

                records.append(row)

    if not record:
        return None

    return pd.DataFrame(records)


# ============================================================
# Building and summarizing farms
# ============================================================

def build_farm(
    params: TurkeyFarmParameters,
    initial_ages_weeks: Sequence[float] = (0, 3, 6, 9),
    initial_cohort_size: Optional[float] = None,
    vaccinate_on_creation: Optional[bool] = None,
) -> TurkeyFarm:
    """Create a farm with one cohort per starting age.

    Inputs:  params, initial_ages_weeks, initial_cohort_size, vaccinate_on_creation
    Returns: a TurkeyFarm
    """

    farm = TurkeyFarm(params=params)

    for age in initial_ages_weeks:
        farm.add_cohort(
            age_weeks=age,
            size=params.initial_cohort_size if initial_cohort_size is None else initial_cohort_size,
            vaccinate_on_creation=vaccinate_on_creation,
        )

    return farm


def daily_summary(out: pd.DataFrame) -> pd.DataFrame:
    """Collapse cohort-level output to one row per day.

    Inputs:  out (cohort-level DataFrame from simulate_farm)
    Returns: daily DataFrame with states summed and farm-level columns kept
    """

    agg = {
        "n_active_cohorts": ("n_active_cohorts", "max"),
        "daily_vaccinated": ("daily_vaccinated", "max"),
        "daily_boosted": ("daily_boosted", "max"),
        "cumulative_vaccinated": ("cumulative_vaccinated", "max"),
        "cumulative_boosted": ("cumulative_boosted", "max"),
        "daily_culled": ("daily_culled", "max"),
        "daily_harvested": ("daily_harvested", "max"),
        "cumulative_culled": ("cumulative_culled", "max"),
        "cumulative_harvested": ("cumulative_harvested", "max"),
        "pending_replacements": ("pending_replacements", "max"),
        "n_replacements_added": ("n_replacements_added", "max"),
    }

    if "daily_wild_bird_introduction_probability" in out.columns:
        agg["daily_wild_bird_introduction_probability"] = ("daily_wild_bird_introduction_probability", "max")

    if "daily_wild_bird_introductions" in out.columns:
        agg["daily_wild_bird_introductions"] = ("daily_wild_bird_introductions", "max")

    if "cumulative_wild_bird_introductions" in out.columns:
        agg["cumulative_wild_bird_introductions"] = ("cumulative_wild_bird_introductions", "max")

    for state_name in STATE_NAMES:
        agg[state_name] = (state_name, "sum")

    return out.groupby("day").agg(**agg).reset_index()


def summarize_farm(farm: TurkeyFarm) -> dict[str, float]:
    """Final totals for a simulated farm.

    Inputs:  farm
    Returns: dict of state totals plus active cohorts and pending replacements
    """

    totals = farm_totals(farm)
    totals.update({
        "n_active_cohorts": len(farm.active_cohorts()),
        "pending_replacements": len(farm.pending_replacements),
    })
    return totals


# ============================================================
# Optimization
# ============================================================

def generate_constrained_schedules(schedule_length: int, n_vaccination_slots: int) -> list[np.ndarray]:
    """Enumerate every binary schedule with exactly n_vaccination_slots ones.

    Inputs:  schedule_length, n_vaccination_slots
    Returns: list of binary arrays
    """

    schedules = []
    for slots in itertools.combinations(range(schedule_length), n_vaccination_slots):
        schedule = np.zeros(schedule_length, dtype=int)
        schedule[list(slots)] = 1
        schedules.append(schedule)
    return schedules


def count_constrained_schedules(schedule_length: int, n_vaccination_slots: int) -> int:
    """Count the schedules with exactly n_vaccination_slots ones.

    Inputs:  schedule_length, n_vaccination_slots
    Returns: the number of schedules
    """

    return comb(schedule_length, n_vaccination_slots)


def random_vaccination_schedule(schedule_length: int, n_vaccination_slots: int) -> np.ndarray:
    """Draw one random schedule with exactly n_vaccination_slots ones.

    Inputs:  schedule_length, n_vaccination_slots
    Returns: a binary array
    """

    schedule = np.zeros(schedule_length, dtype=int)
    slots = np.random.choice(schedule_length, size=n_vaccination_slots, replace=False)
    schedule[slots] = 1
    return schedule


def evaluate_vaccination_schedule(
    schedule: Sequence[int],
    params: TurkeyFarmParameters,
    n_days: int = 365,
    n_reps: int = 1,
    initial_ages_weeks: Sequence[float] = (0, 3, 6, 9),
    boosting: Optional[bool] = None,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
) -> dict:
    """Evaluate one vaccination schedule over n_reps replicates.

    Inputs:  schedule, params, n_days, n_reps and model settings
    Returns: dict of mean and sd of harvested, culled, vaccinated and boosted
    """

    if boosting is None:
        boosting = params.boosting

    harvested_values = []
    culled_values = []
    vaccinated_values = []
    boosted_values = []

    for rep in range(n_reps):
        farm = build_farm(
            params=params,
            initial_ages_weeks=initial_ages_weeks,
            vaccinate_on_creation=vaccinate_new_cohorts,
        )

        out = simulate_farm(
            farm=farm,
            n_days=n_days,
            vaccinate=True,
            vaccination_schedule=schedule,
            period_length_days=period_length_days,
            boosting=boosting,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            record=True,
            stochastic_wild_bird_introductions=True,
        )

        summary = daily_summary(out)
        harvested_values.append(summary["cumulative_harvested"].iloc[-1])
        culled_values.append(summary["cumulative_culled"].iloc[-1])
        vaccinated_values.append(summary["cumulative_vaccinated"].iloc[-1])
        boosted_values.append(summary["cumulative_boosted"].iloc[-1])

    return {
        "schedule": tuple(int(x) for x in schedule),
        "mean_harvested": float(np.mean(harvested_values)),
        "sd_harvested": float(np.std(harvested_values)),
        "mean_culled": float(np.mean(culled_values)),
        "sd_culled": float(np.std(culled_values)),
        "mean_vaccinated": float(np.mean(vaccinated_values)),
        "mean_boosted": float(np.mean(boosted_values)),
        "n_reps": n_reps,
    }


def evaluate_vaccination_schedule_fast(
    schedule: Sequence[int],
    params: TurkeyFarmParameters,
    n_days: int = 365,
    n_reps: int = 1,
    initial_ages_weeks: Sequence[float] = (0, 3, 6, 9),
    boosting: Optional[bool] = None,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    vaccinate_new_cohorts: Optional[bool] = None,
) -> dict:
    """Evaluate one schedule without storing the cohort-level DataFrame.

    Inputs:  schedule, params, n_days, n_reps and model settings
    Returns: dict of mean and sd of harvested and culled
    """

    if boosting is None:
        boosting = params.boosting

    harvested_values = []
    culled_values = []

    for rep in range(n_reps):
        farm = build_farm(
            params=params,
            initial_ages_weeks=initial_ages_weeks,
            vaccinate_on_creation=vaccinate_new_cohorts,
        )

        simulate_farm(
            farm=farm,
            n_days=n_days,
            vaccinate=True,
            vaccination_schedule=schedule,
            period_length_days=period_length_days,
            boosting=boosting,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            record=False,
            stochastic_wild_bird_introductions=True,
        )

        totals = summarize_farm(farm)
        harvested_values.append(totals["H"])
        culled_values.append(totals["C"])

    return {
        "schedule": tuple(int(x) for x in schedule),
        "mean_harvested": float(np.mean(harvested_values)),
        "sd_harvested": float(np.std(harvested_values)),
        "mean_culled": float(np.mean(culled_values)),
        "sd_culled": float(np.std(culled_values)),
        "n_reps": n_reps,
    }


def optimize_vaccination_schedule_bruteforce(
    params: TurkeyFarmParameters,
    schedule_length: int,
    n_vaccination_slots: int,
    n_days: int = 365,
    n_reps: int = 1,
    initial_ages_weeks: Sequence[float] = (0, 3, 6, 9),
    boosting: Optional[bool] = None,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate every exact-slot schedule in turn.

    Inputs:  params, schedule_length, n_vaccination_slots and model settings
    Returns: DataFrame of results, best mean harvest first
    """

    schedules = generate_constrained_schedules(schedule_length, n_vaccination_slots)
    results = []

    for i, schedule in enumerate(schedules):
        if verbose:
            print(f"Evaluating {i + 1} of {len(schedules)}: {schedule}")

        result = evaluate_vaccination_schedule_fast(
            schedule=schedule,
            params=params,
            n_days=n_days,
            n_reps=n_reps,
            initial_ages_weeks=initial_ages_weeks,
            boosting=boosting,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            period_length_days=period_length_days,
        )
        results.append(result)

    return pd.DataFrame(results).sort_values("mean_harvested", ascending=False).reset_index(drop=True)


def optimize_vaccination_schedule_random(
    params: TurkeyFarmParameters,
    schedule_length: int,
    n_vaccination_slots: int,
    n_candidates: int = 500,
    n_days: int = 365,
    n_reps: int = 1,
    initial_ages_weeks: Sequence[float] = (0, 3, 6, 9),
    boosting: Optional[bool] = None,
    apply_culling: bool = True,
    apply_harvest: bool = True,
    ode_method: str = "euler",
    period_length_days: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate n_candidates distinct random exact-slot schedules.

    Inputs:  params, schedule_length, n_vaccination_slots, n_candidates
    Returns: DataFrame of results, best mean harvest first
    """

    results = []
    seen = set()

    attempts = 0
    while len(results) < n_candidates and attempts < n_candidates * 10:
        attempts += 1
        schedule = random_vaccination_schedule(schedule_length, n_vaccination_slots)
        key = tuple(int(x) for x in schedule)
        if key in seen:
            continue
        seen.add(key)

        if verbose:
            print(f"Evaluating {len(results) + 1}: {schedule}")

        result = evaluate_vaccination_schedule_fast(
            schedule=schedule,
            params=params,
            n_days=n_days,
            n_reps=n_reps,
            initial_ages_weeks=initial_ages_weeks,
            boosting=boosting,
            apply_culling=apply_culling,
            apply_harvest=apply_harvest,
            ode_method=ode_method,
            period_length_days=period_length_days,
        )
        results.append(result)

    return pd.DataFrame(results).sort_values("mean_harvested", ascending=False).reset_index(drop=True)


# Backward-compatible alias.
optimize_vaccination_schedule = optimize_vaccination_schedule_bruteforce


# ============================================================
# Plotting helpers
# ============================================================

def plot_farm_compartments(out: pd.DataFrame, state_names: Optional[Sequence[str]] = None, figsize=(10, 6)):
    """Plot farm-level state totals against time.

    Inputs:  out, state_names, figsize
    Returns: (fig, ax)
    """

    if state_names is None:
        state_names = STATE_NAMES

    total_by_day = out.groupby("day")[list(state_names)].sum().reset_index()

    fig, ax = plt.subplots(figsize=figsize)
    x = total_by_day["day"].to_numpy()

    for state_name in state_names:
        ax.plot(x, total_by_day[state_name].to_numpy(), label=state_name)

    ax.set_xlabel("Day")
    ax.set_ylabel("Number of birds")
    ax.set_title("Farm-level turkey dynamics")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_infections_by_cohort(out: pd.DataFrame, figsize=(10, 6), show_legend: bool = False):
    """Plot infectious birds for each cohort.

    Inputs:  out, figsize, show_legend
    Returns: (fig, ax)
    """

    fig, ax = plt.subplots(figsize=figsize)

    for cohort_id, df_c in out.groupby("cohort_id"):
        infected = (df_c["Is"] + df_c["Ic"]).to_numpy()
        ax.plot(df_c["day"].to_numpy(), infected, label=f"Cohort {cohort_id}")

    ax.set_xlabel("Day")
    ax.set_ylabel("Infectious birds")
    ax.set_title("Infectious birds by cohort")
    if show_legend:
        ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_active_cohorts(out: pd.DataFrame, figsize=(10, 4)):
    """Plot the number of active cohorts against time.

    Inputs:  out, figsize
    Returns: (fig, ax)
    """

    summary = daily_summary(out)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(summary["day"].to_numpy(), summary["n_active_cohorts"].to_numpy())
    ax.set_xlabel("Day")
    ax.set_ylabel("Number of active cohorts")
    ax.set_title("Active cohorts over time")
    fig.tight_layout()
    return fig, ax


def plot_wild_bird_foi_with_schedule(
    params: TurkeyFarmParameters,
    schedule: Sequence[int],
    n_days: int = 365,
    period_length_days: Optional[int] = None,
    figsize=(12, 5),
):
    """Plot the daily introduction probability with the scheduled visits marked.

    Inputs:  params, schedule, n_days, period_length_days, figsize
    Returns: (fig, ax)
    """

    if period_length_days is None:
        period_length_days = params.vaccination_period_days

    schedule = np.asarray(schedule, dtype=int)
    days = np.arange(n_days)
    foi = np.array([
        daily_wild_bird_introduction_probability(day, params, dt_days=1.0)
        for day in days
    ])

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(days, foi, linewidth=3, label="Daily wild-bird introduction probability")

    active_periods = np.where(schedule == 1)[0]
    for j, period_idx in enumerate(active_periods):
        vaccine_day = int(period_idx * period_length_days)
        if vaccine_day < n_days:
            ax.axvline(
                vaccine_day,
                linestyle="--",
                linewidth=2,
                alpha=0.8,
                label="Vaccination" if j == 0 else None,
            )
            ax.text(
                vaccine_day,
                foi.max() * 1.03 if foi.max() > 0 else 0.0,
                f"V{period_idx + 1}",
                rotation=90,
                ha="center",
                va="bottom",
            )

    ax.set_xlabel("Day since Jan 1")
    ax.set_ylabel("Daily wild-bird introduction probability")
    ax.set_title(f"Vaccination schedule over wild-bird introduction weights: {schedule.tolist()}")
    if foi.max() > 0:
        ax.set_ylim(0, foi.max() * 1.15)
    ax.legend()
    fig.tight_layout()
    return fig, ax

