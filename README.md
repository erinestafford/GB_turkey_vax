# When to vaccinate against avian influenza?

Code for *When to vaccinate against avian influenza? Wild-bird migration-informed
modelling of avian influenza to determine profitable vaccination timing in British
turkey farms.*

Stafford E, Thompson RN, Hill EM, Bergström F, Johnson SWS, Tildesley MJ.

The model represents a single commercial turkey farm as an agent-based model, in
which each agent is a production cohort. Within each cohort, transmission, disease
progression and the development and waning of vaccine protection are continuous
processes described by a system of ODEs. Vaccination, culling, harvesting,
restocking and the introduction of infection are discrete events. Infection enters
each cohort stochastically, either from wild birds, with a seasonally varying
hazard fitted to citizen-science observations, or from other infected houses on the
farm through biosecurity failures. The model tracks production costs and revenue,
so vaccination schedules can be compared on annual farm profit.

## Citation

If you use this code, please cite the paper and the archived release:

- Paper: *(DOI once published)*
- Code: *(Zenodo DOI)*

## Requirements

Python 3.11 or later, with:

```
numpy
scipy
pandas
matplotlib
```

Install with `pip install -r requirements.txt`.

The cluster scripts assume SLURM. Everything can also be run locally, though the
full set of analyses takes a long time on a single machine.

## Repository layout

```
model/
    turkey_vaccination_model_v2.py     epidemiological model and farm dynamics
    turkey_profit_optimization_v2.py   economic model and annual profit
    run_settings.py                    parameter values and run settings used throughout

calibration/
    calibrate_cw.py                    calibrates the wild-bird contact rate c_w
    optimise_common_initial_age_disease_free.py
                                       chooses the starting age of the cohorts

analysis/
    baseline_turkey_simulation.py      baseline run without vaccination
    vax_weeks_cluster.py               single visit in every week of the year
    multivisit_period_cluster.py       two and three visits, one per production period
    multivisit_boost_cluster.py        two and three visits, boosting allowed
    regional_cluster.py                single visit under each regional wild-bird curve
    parameter_sweep_cluster.py         one-at-a-time sensitivity analyses
    other_controls_cluster.py          culling trigger, hatchery vaccination, cohort-level culling
    economic_sensitivity.py            sale price and vaccination cost

figures/
    figure_style.py                    shared style
    plot_*.py                          one script per figure

slurm/
    submit_*.sh                        job scripts
    submit_all.sh                      runs the full set in order
```

## Data

Two external data sources are used.

**Wild-bird observations.** eBird Observation Dataset and Birda Global Observation
Dataset records for the United Kingdom from 2015 onwards, obtained through GBIF
(https://doi.org/10.15468/dl.3dezax). These are openly available and can be
re-downloaded from that DOI.

**Infected-premises data.** Provided by the Animal and Plant Health Agency under
licence and **not included in this repository**. They are used to calibrate the
wild-bird contact rate and to fit the regional wild-bird curves. Requests for
access should be made to APHA.

The fitted wild-bird curve parameters are included, so every analysis except the
calibration and curve fitting can be reproduced without the APHA data.

## Reproducing the results

Run in this order. Each step writes to `results/` and later steps read the earlier
outputs.

1. **Calibration.** `calibrate_cw.py` runs 10,000 simulations without vaccination
   for each candidate contact rate and selects the value giving a 6.0% annual
   outbreak probability. `optimise_common_initial_age_disease_free.py` selects the
   starting age of the cohorts under disease-free conditions.
2. **Baseline.** `baseline_turkey_simulation.py` runs the model without
   vaccination and produces the validation results in Section 3.1.
3. **Single visit.** `vax_weeks_cluster.py` evaluates a visit in every week of the
   year on the same 10,000 simulations, with the best week re-evaluated on an
   independent set of 20,000.
4. **Multiple visits.** `multivisit_period_cluster.py` and
   `multivisit_boost_cluster.py` screen every two- and three-visit schedule and
   re-evaluate the best candidates.
5. **Regions.** `regional_cluster.py` repeats the single-visit optimisation with
   each regional wild-bird curve.
6. **Sensitivity.** `parameter_sweep_cluster.py` and `economic_sensitivity.py`
   vary one parameter at a time and re-identify the best week for each value.
7. **Other control decisions.** `other_controls_cluster.py` covers the culling
   trigger, hatchery vaccination of poults and cohort-level culling.
8. **Figures.** The `plot_*.py` scripts read the stored results and write the
   figures and the plotted values.

On a cluster, `submit_all.sh` submits the whole sequence with the dependencies set.

All analyses share random seeds across vaccination schedules, so comparisons are
paired. Results are reported as means of paired differences with 95% confidence
intervals of the mean.

## Licence

MIT. See `LICENSE`.

## Contact

Erin Stafford, Zeeman Institute, University of Warwick.
