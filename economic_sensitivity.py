#!/usr/bin/env python3
"""Economic sensitivity of single-visit vaccination timing, with no new simulations.

Prices and costs do not change the epidemic, so each scenario re-weights the
stored outputs and re-optimises the week. Whole-farm culling, 10,000 seeds.

  relative_price    all sale prices x factor, costs fixed
  vaccination_cost  cost per dose
  base_price        off-peak meat price x factor
  peak_price        Christmas peak price x factor

base_price and peak_price need the stored price statistics in
robustness/scenarios/baseline/ and are skipped if it is absent.

Run:  python economic_sensitivity.py
      python economic_sensitivity.py --main-dir PATH --robustness-dir PATH
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.stats import t as student_t

import turkey_profit_optimization_v2 as tpo

MAIN_DIR = Path('cluster/cluster_results/new_unconditioned_vaccination_optimization_coupled')
ROBUST_DIR = Path('cluster/cluster_results/robustness')
CULLING = 'farm'
N_WEEKS = 52

FACTORS = np.round(np.linspace(0.5, 1.5, 11), 2)
VACCINE_COSTS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]

MAROON, YELLOW, TEAL, GREY, BLACK = '#54121F', '#F3B61F', '#235E5D', '#737373', '#000000'
LAVENDER = '#8E94C9'

ANALYSES = {
    'relative_price': ('Sale price relative to costs (× baseline)', MAROON),
    'vaccination_cost': ('Vaccination cost (£ per dose)', TEAL),
    'base_price': ('Off-peak meat price (× baseline)', LAVENDER),
    'peak_price': ('Christmas peak price (× baseline)', YELLOW),
}


def mean_ci(x):
    """Mean and 95% t confidence interval of a sample.

        Inputs:  x
        Returns: (mean, lower, upper)
    """
    a = np.asarray(x, float)
    m = float(a.mean())
    h = float(student_t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return m, m - h, m + h


def load_arms(folder: Path, pattern) -> dict:
    """Load the control and every weekly arm from one folder.

    Inputs:  folder, pattern(week) giving each file name
    Returns: dict of week (None for the control) to DataFrame sorted by seed
    """
    arms = {}
    for w in [None] + list(range(N_WEEKS)):
        path = folder / pattern(w)
        if not path.is_file():
            raise FileNotFoundError(path)
        arms[w] = pd.read_csv(path).sort_values('seed').reset_index(drop=True)
    seeds = arms[None].seed.to_numpy()
    for w, d in arms.items():
        if not np.array_equal(d.seed.to_numpy(), seeds):
            raise ValueError(f'Seeds differ between control and week {w} in {folder}')
    return arms


def evaluate(arms: dict, adjust, baseline_week: int) -> dict:
    """Re-optimise the week under adjusted profits and compare with the control.

    Inputs:  arms, adjust(df) returning adjusted profit, baseline_week
    Returns: dict with the best week and paired gains at that week and at the
             baseline week
    """
    ctrl = adjust(arms[None])
    # Only weeks in which birds are actually vaccinated are real options.
    means = {w: float(adjust(arms[w]).mean()) for w in range(N_WEEKS)
             if arms[w].birds_vaccinated.max() > 0}
    best = max(means, key=lambda w: (means[w], -w))
    g_best = adjust(arms[best]) - ctrl
    g_base = adjust(arms[baseline_week]) - ctrl
    m, lo, hi = mean_ci(g_best)
    mb, lob, hib = mean_ci(g_base)
    return dict(best_week=best, control_profit_mean=float(ctrl.mean()),
                best_week_profit_mean=means[best],
                gain_mean=m, gain_ci95_lower=lo, gain_ci95_upper=hi,
                gain_at_baseline_week_mean=mb, gain_at_baseline_week_ci95_lower=lob,
                gain_at_baseline_week_ci95_upper=hib,
                vaccination_improves_profit=bool(m > 0))


def run(main_dir: Path, robust_dir: Path) -> pd.DataFrame:
    """Evaluate every economic scenario.

        Inputs:  main_dir, robust_dir
        Returns: DataFrame with one row per analysis and parameter value
    """
    econ = tpo.EconomicParameters()
    rows = []
    main = load_arms(main_dir, lambda w: f'raw_{CULLING}_no_vaccination.csv' if w is None
                     else f'raw_{CULLING}_weekslot_{w:02d}.csv')
    base_means = {w: main[w].profit.mean() for w in range(N_WEEKS)
                  if main[w].birds_vaccinated.max() > 0}
    w0 = max(base_means, key=lambda w: (base_means[w], -w))
    print(f'Baseline best week: {w0}')

    for k in FACTORS:
        rows.append(dict(analysis='relative_price', value=float(k), baseline_week=w0,
                         **evaluate(main, lambda d, k=k: d.profit + (k - 1) * d.harvest_revenue, w0)))
    for c in VACCINE_COSTS:
        rows.append(dict(analysis='vaccination_cost', value=float(c), baseline_week=w0,
                         **evaluate(main, lambda d, c=c: d.profit - (c - econ.sigma_v)
                                    * d.vaccination_cost / econ.sigma_v, w0)))

    stats_dir = robust_dir / 'scenarios' / 'baseline'
    try:
        stats = load_arms(stats_dir, lambda w: 'raw_no_vaccination.csv' if w is None
                          else f'raw_weekslots_{w:02d}.csv')
    except FileNotFoundError as exc:
        print(f'Skipping base/peak price analyses (no price statistics yet): {exc}')
        stats = None
    if stats is not None:
        b0, p0 = econ.base_meat_price_per_kg, econ.christmas_peak_price_per_bird
        for k in FACTORS:
            rows.append(dict(analysis='base_price', value=float(k), baseline_week=w0, **evaluate(
                stats, lambda d, k=k: d.profit - d.harvest_revenue + k * b0 * d.price_A + p0 * d.price_B, w0)))
            rows.append(dict(analysis='peak_price', value=float(k), baseline_week=w0, **evaluate(
                stats, lambda d, k=k: d.profit - d.harvest_revenue + b0 * d.price_A + k * p0 * d.price_B, w0)))
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, out: Path) -> None:
    """Draw the re-optimised week and the paired gain for each analysis.

        Inputs:  df from run, out directory
        Modifies: writes economic_sensitivity.png and .pdf
    """
    analyses = [a for a in ANALYSES if a in set(df.analysis)]
    fig, axes = plt.subplots(2, len(analyses), figsize=(4.3 * len(analyses), 7.2),
                             squeeze=False, sharex='col')
    w0 = int(df.baseline_week.iloc[0])
    for j, a in enumerate(analyses):
        d = df.loc[df.analysis.eq(a)].sort_values('value')
        label, color = ANALYSES[a]
        ax = axes[0, j]
        ax.axhline(w0, color=GREY, ls='--', lw=.9)
        ax.plot(d.value, d.best_week, marker='o', color=color, markeredgecolor=BLACK, lw=1.4)
        ax.set_ylabel('Optimal vaccination week')
        ax.text(-.16, 1.03, 'ABCD'[j], transform=ax.transAxes, fontsize=13, fontweight='bold')
        ax = axes[1, j]
        ax.axhline(0, color=GREY, ls='--', lw=.9)
        ax.fill_between(d.value, d.gain_ci95_lower, d.gain_ci95_upper, color=color, alpha=.25, lw=0)
        ax.plot(d.value, d.gain_mean, marker='o', color=color, markeredgecolor=BLACK, lw=1.4)
        ax.plot(d.value, d.gain_at_baseline_week_mean, color=BLACK, ls=':', lw=1.2)
        ax.set_ylabel('Paired profit gain (£)')
        ax.set_xlabel(label)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
        ax.text(-.16, 1.03, 'EFGH'[j], transform=ax.transAxes, fontsize=13, fontweight='bold')
        for ax in axes[:, j]:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(axis='y', color='#dddddd', lw=.7)
    handles = [Line2D([], [], color=GREY, ls='--', label=f'Baseline optimal week ({w0})'),
               Line2D([], [], color=BLACK, marker='o', label='Re-optimised week (95% CI of mean)'),
               Line2D([], [], color=BLACK, ls=':', label=f'Keeping week {w0}')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, top=.94, bottom=.14, hspace=.25, wspace=.42)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'economic_sensitivity.png', dpi=240, bbox_inches='tight')
    with plt.rc_context({'pdf.compression': 0}):
        fig.savefig(out / 'economic_sensitivity.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    """Parse arguments, run the analyses and write the summary and figures."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--main-dir', type=Path, default=MAIN_DIR)
    p.add_argument('--robustness-dir', type=Path, default=ROBUST_DIR)
    a = p.parse_args()
    df = run(a.main_dir, a.robustness_dir)
    out = a.robustness_dir / 'economic'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'economic_sensitivity_summary.csv', index=False)
    plot(df, out / 'figures')
    print('Saved', out / 'economic_sensitivity_summary.csv', 'and figures')


if __name__ == '__main__':
    main()
