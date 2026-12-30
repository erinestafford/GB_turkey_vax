#!/usr/bin/env python3
"""Shared runner, checkpointing and summary statistics for the control scenarios.

counterfactual_seed fixes the indexed potential exposure events, so compared
policies share exposures while their disease paths may still diverge.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import turkey_vaccination_model_v2 as tvm
import turkey_profit_optimization_v2 as tpo

N_DAYS = 365
WEEK_DAYS = 7
START_AGES = (3, 3, 3, 3)
MODEL_OVERRIDES = {'wild_bird_contact_rate': 1.4e-2}
ECON_OVERRIDES = {}
ODE_METHOD = 'euler'
EULER_SUBSTEP = 0.1
N_JOBS = 6
BATCH = 100


def check_model():
    """Raise if the installed model does not support counterfactual_seed."""
    import inspect
    if 'counterfactual_seed' not in inspect.signature(tvm.simulate_farm).parameters:
        raise RuntimeError('This version of turkey_vaccination_model_v2 does not support counterfactual_seed. Do not treat matched RNG seeds as exact coupling.')


def run_one(task: dict) -> dict:
    """Simulate one policy and one seed.

    Inputs:  task with seed, culling, policy, week, permanent and an optional
             mortality_trigger_multiplier
    Returns: dict of epidemic and economic outcomes for that run
    """
    params = tvm.TurkeyFarmParameters(culling_strategy=task['culling'], **MODEL_OVERRIDES)
    if 'mortality_trigger_multiplier' in task:
        params.mortality_trigger_multiplier = float(task['mortality_trigger_multiplier'])
    if task.get('permanent', False):
        params.vaccinate_new_cohorts = True
    econ = tpo.EconomicParameters()
    for k, v in ECON_OVERRIDES.items():
        if not hasattr(econ, k):
            raise AttributeError(f'Unknown economic parameter {k}')
        setattr(econ, k, v)
    permanent = bool(task.get('permanent', False))
    farm = tvm.build_farm(params=params, initial_ages_weeks=START_AGES,
                          vaccinate_on_creation=permanent)
    initial_ids = {int(c.cohort_id) for c in farm.active_cohorts()}
    opening_ids = {int(c.cohort_id) for c in farm.active_cohorts() if c.age_weeks > 1e-8}
    schedule = np.zeros(53, dtype=int)
    if 'week' in task and task['week'] is not None and not permanent:
        schedule[int(task['week'])] = 1
    seed = int(task['seed'])
    out = tvm.simulate_farm(
        farm=farm, n_days=N_DAYS, start_day=0, dt_days=1.0,
        vaccinate=bool(schedule.any()), vaccination_schedule=schedule,
        period_length_days=WEEK_DAYS, boosting=False,
        min_weeks_between_vaccinations=None,
        apply_culling=True, apply_harvest=True, ode_method=ODE_METHOD,
        record=True, stochastic_wild_bird_introductions=True,
        rng=np.random.default_rng(seed), counterfactual_seed=seed,
        euler_max_substep_days=EULER_SUBSTEP)
    ec = tpo.evaluate_profit_from_output(
        out=out, params=params, econ=econ, dt_days=1.0,
        return_components=True, opening_cohort_ids=opening_ids)
    # The model gives creation-time vaccinations to W birds but its economics
    # only counts daily schedule events. Explicitly charge ALL placement doses,
    # including initial birds at t=0 and subsequently restocked cohorts.
    extra_doses = 0.0
    if permanent:
        all_ids = set(out['cohort_id'].dropna().astype(int))
        n_created = len(initial_ids | all_ids)
        extra_doses = float(n_created * params.initial_cohort_size)
        ec['vaccination_cost'] += extra_doses * econ.sigma_v
        ec['profit'] -= extra_doses * econ.sigma_v
    work = out.assign(infectious=out['Is'] + out['Ic'],
                      infected=out['E_s'] + out['E_c'] + out['Is'] + out['Ic'])
    daily = work.groupby('day', sort=True).agg(
        infectious=('infectious','sum'), infected=('infected','sum'),
        birds_culled=('daily_culled','max'), birds_harvested=('daily_harvested','max'),
        doses=('daily_vaccinated','max'), boosts=('daily_boosted','max'),
        introductions=('daily_wild_bird_introductions','max'))
    active = daily['infectious'].to_numpy() >= 1.0
    onset = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    n_culled_cohorts = int((work.groupby('cohort_id')['C'].max() > 1e-9).sum())
    result = {
        'seed':seed, 'policy':task['policy'], 'culling_strategy':task['culling'],
        'had_outbreak':int(active.any()), 'n_outbreaks':len(onset),
        'first_outbreak_day':int(onset[0]) if len(onset) else np.nan,
        'outbreak_days':int(active.sum()),
        'birds_culled':float(daily.birds_culled.sum()),
        'birds_harvested':float(daily.birds_harvested.sum()),
        'birds_vaccinated':float(daily.doses.sum() + extra_doses),
        'birds_boosted':float(daily.boosts.sum()),
        'culled_cohorts':n_culled_cohorts,
        'wild_bird_introductions':float(daily.introductions.sum()),
        'peak_infected_birds':float(daily.infected.max()),
        'infected_bird_days':float(daily.infected.sum()),
        'mortality_trigger_multiplier':float(params.mortality_trigger_multiplier),
        **{k:float(v) for k,v in ec.items()},
    }
    return result


def checkpoint_run(tasks: list[dict], path: Path, *, n_jobs: int = N_JOBS, batch: int = BATCH) -> pd.DataFrame:
    """Run a list of tasks in parallel, saving results as they finish.

        Inputs:  tasks, path, n_jobs, batch
        Returns: DataFrame of results for the requested tasks
        Modifies: writes a checkpoint CSV at path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ['seed','policy','culling','mortality_trigger_multiplier','week','permanent']
    signature = json.dumps({'model':MODEL_OVERRIDES,'economic':ECON_OVERRIDES,
                            'ages':START_AGES,'ode':ODE_METHOD,'substep':EULER_SUBSTEP},sort_keys=True)
    def key(t):
        """Identity of one task, including the settings signature."""
        return (signature,) + tuple(str(t.get(k,'')) for k in keys)
    if path.is_file():
        old = pd.read_csv(path)
        if 'task_key' not in old.columns:
            raise RuntimeError(f'Old checkpoint without task_key: {path}. Use a fresh output directory.')
    else:
        old = pd.DataFrame()
    done = set(old.task_key) if len(old) else set()
    todo = [t for t in tasks if json.dumps(key(t)) not in done]
    print(f'{path.name}: {len(todo):,} remaining of {len(tasks):,}', flush=True)
    if not todo:
        return old[old.task_key.isin({json.dumps(key(t)) for t in tasks})].copy()
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        for begin in range(0,len(todo),batch):
            group = todo[begin:begin+batch]
            rows = list(pool.map(run_one,group))
            for t,r in zip(group,rows):
                r['task_key'] = json.dumps(key(t))
            old = pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
            old = old.drop_duplicates('task_key',keep='last')
            tmp = path.with_suffix('.tmp')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                old.to_csv(tmp,index=False)
            os.replace(tmp,path)
            print(f'  saved {len(old):,}/{len(tasks):,}',flush=True)
    return old[old.task_key.isin({json.dumps(key(t)) for t in tasks})].copy()


def mean_ci(x):
    """Mean and 95% t confidence interval of a sample.

        Inputs:  x
        Returns: (mean, lower, upper)
    """
    a = np.asarray(x,dtype=float)
    a = a[np.isfinite(a)]
    if not len(a): return (np.nan,np.nan,np.nan)
    mean = float(np.mean(a))
    if len(a)<2:return(mean,np.nan,np.nan)
    d=student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return (mean,float(mean-d),float(mean+d))


def policy_summary(df):
    """Mean and confidence interval of each outcome for one policy.

        Inputs:  df of per-seed results
        Returns: dict of summary statistics
    """
    fields=['profit','birds_culled','had_outbreak','birds_vaccinated','birds_harvested','vaccination_cost','culling_cost','n_outbreaks','infected_bird_days']
    row={'n':len(df)}
    for field in fields:
        m,lo,hi=mean_ci(df[field]); row.update({f'{field}_mean':m,f'{field}_ci95_lower':lo,f'{field}_ci95_upper':hi})
    row['outbreak_probability'] = row['had_outbreak_mean']
    row['outbreak_probability_mean'] = row['had_outbreak_mean']
    for postfix in ('ci95_lower','ci95_upper'):
        row[f'outbreak_probability_{postfix}']=row[f'had_outbreak_{postfix}']
    return row


def paired_summary(a,b):
    """Seed-paired differences between two policies.

        Inputs:  a (test), b (control)
        Returns: dict of mean and confidence interval for each paired difference
    """
    required=['seed','profit','birds_culled','had_outbreak','birds_vaccinated','vaccination_cost']
    x=a[required].merge(b[required],on='seed',suffixes=('_test','_control'),validate='one_to_one')
    if len(x)!=len(a) or len(x)!=len(b):
        raise ValueError('Paired policies do not contain identical seed sets')
    row={}
    for field in required[1:]:
        gain=x[f'{field}_test']-x[f'{field}_control']
        m,lo,hi=mean_ci(gain)
        row.update({f'delta_{field}_mean':m, f'delta_{field}_ci95_lower':lo,f'delta_{field}_ci95_upper':hi})
    return row


def validate_seed_sets(a,b):
    """Raise unless two result sets cover exactly the same seeds."""
    for d in (a,b):
        if d.seed.isna().any() or d.seed.duplicated().any():
            raise ValueError('Missing or duplicate seed')
    if set(a.seed.astype(int))!=set(b.seed.astype(int)):
        raise ValueError('Different seed sets; paired comparisons require exactly matching seeds')
