# Which Patients Benefit? Bayesian Hierarchical Models for Subgroup Effects in Randomized Trials

When a trial (or an A/B test) shows an overall effect, the next question is **which subgroups benefit**. Analyzing each subgroup separately is noisy and produces false discoveries. Pooling everything hides real differences. A Bayesian hierarchical model sits between the two: each subgroup's estimate is pulled toward the overall effect, and the data decide how strongly.

This repository runs a simulation of that trade-off, motivated by Bayesian subgroup designs for personalized medicine (Zhang, Mayo, Wick & Gajewski, *Pharmaceutical Statistics*, 2021) and by my own experience finding subgroup lift in randomized experiments in industry.

## Setup
- A two-arm randomized trial with **6 subgroups**, 40 patients per arm in each subgroup, and a continuous outcome (SD = 1).
- 400 simulated trials per scenario.
- **Three methods:**
  1. a single pooled effect;
  2. independent subgroup estimates, each with a one-sided 5% test;
  3. a Bayesian hierarchical normal-normal model with a half-normal prior on the between-subgroup SD τ, integrated exactly over a grid (`src/hierarchical.py`, no MCMC). A subgroup is claimed to benefit if P(effect > 0) > 0.95.

## Results
| Scenario | Method | RMSE | 90% coverage | Power | False claims | Any false claim per trial |
|---|---|---|---|---|---|---|
| No effect anywhere | Independent | 0.225 | 0.90 | – | 0.05 | **0.27** |
| | Hierarchical | **0.114** | 0.97 | – | 0.02 | **0.07** |
| Same effect everywhere (0.3) | Independent | 0.231 | 0.89 | 0.38 | – | – |
| | Hierarchical | **0.120** | 0.96 | **0.69** | – | – |
| Graded effects (−0.1 to 0.5) | Independent | 0.225 | 0.89 | 0.33 | 0.02 | 0.02 |
| | Hierarchical | **0.184** | 0.85 | 0.40 | 0.07 | 0.07 |
| One subgroup benefits (0.6) | Independent | 0.221 | 0.91 | **0.84** | 0.04 | 0.19 |
| | Hierarchical | **0.188** | 0.88 | 0.56 | 0.05 | 0.16 |

(The full table, including the pooled estimator, is in `results/simulation_results.txt`.)

## What this shows
- **Lower error everywhere.** The hierarchical model had the lowest RMSE in every scenario.
- **Fewer false discoveries when nothing works.** In the null scenario, at least one subgroup was falsely claimed in 27% of independently analyzed trials, against 7% under the hierarchical model.
- **Much more power when the effect is shared.** With the same effect in every subgroup, power rose from 0.38 to 0.69.
- **An honest cost.** When only one subgroup truly benefits, shrinkage pulls that subgroup toward zero and power falls from 0.84 to 0.56. Its coverage also drops a little under graded effects. The prior on τ is therefore a real design decision, not a detail. This is why Bayesian adaptive designs study the choice of prior and of borrowing rule by simulation before a trial starts.

![example](figures/example_trial.png)

## Next steps
- Make the design **adaptive**: at an interim look, enrich enrollment toward subgroups with a high posterior probability of benefit, and compare operating characteristics (power, type I error, sample size).
- Compare borrowing rules: hierarchical, commensurate priors, and mixture priors that allow one subgroup to "opt out" of borrowing.
- Use binary and time-to-event outcomes.

## Reproduce
```bash
pip install numpy matplotlib
python scripts/01_simulate.py
```

## Reference
Zhang C, Mayo MS, Wick JA, Gajewski BJ (2021). Designing and analyzing clinical trials for personalized medicine via Bayesian models. *Pharmaceutical Statistics* 20(3):573–596. They compare pairwise-independent, hierarchical and cluster-hierarchical (Dirichlet process) models; this repo reproduces only the simplest independent-vs-hierarchical contrast.

Author: Rahul Reddy Putta. MIT License.
