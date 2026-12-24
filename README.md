# Learning to Categorize Sounds

Analysis code for the undergraduate thesis *Learning to Categorize Sounds: Static, Dynamic, and Reinforcement-Learning Models of Choice in Mouse Auditory Category Learning* (Kangze (Steven) Peng, Swarthmore College, 2026; advisor: Professor Joshua Goldwyn).

The thesis reanalyzes the 19 mice of [Collina et al. (2025)](https://doi.org/10.1038/s41598-024-82219-8) with three classes of models that share one logit (bias, stimulus, choice history, win-stay/lose-shift) and asks what the drifting choice bias is and what drives it.

## Notebooks

One notebook per part of the Results. Each one states the model, contains the fitting code, and reproduces the numbers and figures of the thesis. The notebooks are saved with their outputs, so they can be read on GitHub without running anything.

| notebook | thesis | question | finding |
|---|---|---|---|
| [1_static_glm](notebooks/1_static_glm.ipynb) | 3.2, 4.1 | What drives choices after learning? | Mostly the stimulus. One-trial-back history adds little, and what it adds looks like lose-stay. |
| [2_dynamic_glm_psytrack](notebooks/2_dynamic_glm_psytrack.ipynb) | 3.3, 4.2 | Does the bias drift in all mice? | Yes, during and after learning. With a drifting bias the one-trial-back history terms add nothing. |
| [3_rl_models](notebooks/3_rl_models.ipynb) | 3.4, 4.3 | Which kind of history improves prediction? | Only a slow, reward-independent choice kernel. Models with it cannot reproduce the learning when simulated. |
| [4_choice_kernel_vs_bias](notebooks/4_choice_kernel_vs_bias.ipynb) | 4.4 | Does the choice kernel explain the drift or follow it? | It follows the drift: it moves with the PsyTrack bias in 18 of 19 mice. |

## Layout

| path | contents |
|---|---|
| `notebooks/` | the four notebooks and `common.py` (data loading, statistics, plotting) |
| `results/` | per-mouse result tables read and written by the notebooks |
| `figures/` | the figures of the thesis, written by the notebooks |
| `rl_ladder/` | the package that fits, cross-validates and simulates the eighteen reinforcement-learning models (see its [README](rl_ladder/README.md)) |
| `docs/`, `audit/` | an [interactive article](https://danceofthepkz.github.io/behavioral-modeling-thesis/auditory_categorization_learning/) on the same data and the scripts that check it |

## Data and original code

The data were collected by the Geffen laboratory at the University of Pennsylvania and are available at <https://doi.org/10.5061/dryad.73n5tb359>. The original analysis code is at <https://github.com/geffenlab/CategorizationStrategies>. The preprocessing (`helperFns.getD`) and the saved PsyTrack fits used here come from that code.

No trial data are stored in this repository. `results/` holds only summaries per mouse and model for the 19 published mice.

## Running

```bash
pip install -r requirements.txt
jupyter lab notebooks
```

Without the trial data, the notebooks load the tables in `results/` and redo the statistics and figures. To refit, point two environment variables at your copy of the data before starting Jupyter:

| variable | folder | used by |
|---|---|---|
| `CATEGORIZATION_DATA` | the `data/` folder of the original code, with `Trajectories/with_bias_learning/<mouse>_trainingDataBias.pkl` and `Trajectories/with_bias_testing/<mouse>_biasTestingData.pkl` | notebooks 1, 2, 4 |
| `RL_LADDER_DATA` | one `<mouse>.npz` per mouse with the fields `choice`, `answer`, `reward`, `session` | notebook 4, `rl_ladder` |

Notebook 1 refits in a few seconds. Notebook 2 refits its two example mice; the cross-validation for all mice takes hours and is off by default (`RERUN = False`). The reinforcement-learning models were fit on Swarthmore's Firebird cluster with `rl_ladder`; notebook 3 lists the commands and reads the saved results.

## Result tables

| file | one row per | contents |
|---|---|---|
| `data_overview.csv` | mouse | sessions, trials and accuracy in training and testing |
| `static_glm/{testing,training}.csv` | mouse and model | held-out log loss and fitted weights |
| `psytrack/cv.csv` | mouse and stage | held-out log loss of the static GLM and PsyTrack, with and without history terms |
| `rl/cv_scores.csv` | mouse, model, kernel setting | held-out negative log-likelihood per trial (five-fold) |
| `rl/fits.csv` | mouse, model, kernel setting | full-data fit: likelihood, BIC, parameters |
| `rl/replication.csv` | mouse and model | A0 and B0 against the published fits |
| `rl/recovery_datasets.csv` | simulated data set | generating model, winning model, true parameters |
| `rl/simulation_error.csv` | mouse, model, kernel setting | error of the simulated learning curve |
| `rl/chronological_cv_contrasts.csv` | contrast | gains under the earlier chronological split |
| `compare/bias_tracking.csv` | mouse | correlations of the choice-kernel term with the PsyTrack bias |

Scores are in nats per trial; gains are reported as % per trial, $100\,(e^{\text{gain}} - 1)$. "Kernel setting" is whether the choice kernel is carried over between days (`carried`, reported in the thesis) or reset each day (`reset`).
