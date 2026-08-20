# ml-phase-ladder

A small, fully runnable demonstration of a four-phase discipline for building
ML systems, on a synthetic movie-recommendation task. The core rule -- the
**baseline ladder** -- is simple:

> At every phase, the best model so far is the baseline. A new phase is only
> **JUSTIFIED** if it strictly beats that baseline on the shared held-out
> metric. If it does not, it is reported as **NOT JUSTIFIED** and the previous
> champion remains the model of record.

Everything is offline, deterministic given a seed, and needs only numpy and
scikit-learn. One command runs the whole ladder in well under a minute on a
laptop CPU.

## The four phases

1. **Before ML -- a heuristic.** Recommend the top-10 most popular movies to
   every user. No model, no features, no training. This is the floor: if a
   complex model later cannot beat "suggest whatever is popular", either ML is
   adding no value on this problem or the pipeline has a bug. Both are much
   cheaper to discover before any modeling effort is spent.
2. **The simplest ML model.** Logistic regression on three obvious features
   (item popularity, a coarse user-genre match, user activity). Its real job
   is to validate the end-to-end pipeline -- ingestion, feature extraction,
   negative sampling, training, evaluation, and serving a score for every
   (user, movie) pair. It must beat phase 1.
3. **Optimize the simple model.** Same model family, but with engineered
   features (per-genre lift, recency-weighted genre share, a
   popularity-affinity cross, popularity buckets), a hyperparameter grid over
   regularization selected on the validation ranking metric, and more training
   data (more sampled negatives). This is typically the highest-ROI phase in
   applied ML, and many production systems rightly stop here. It must beat
   phase 2.
4. **A complex model -- only when evidence justifies it.** A numpy matrix
   factorization (item biases + latent factors, minibatch SGD, early stopping
   on validation). It can capture latent user/item taste structure that no
   hand-made feature encodes -- which is precisely the kind of evidence that
   justifies its extra opacity and training cost. It must beat phase 3.

The point of the ladder is not that complex models are bad. It is that every
step up in complexity has to pay rent, and the only way to collect rent is to
keep a strong, honestly evaluated baseline from the previous phase.

## Code map

| File | Responsibility | How it fits |
|---|---|---|
| `data.py` | Seeded synthetic implicit-feedback generator: 2000 users, 500 movies with genres, power-law popularity, user genre affinities, latent factors, noise; temporal per-user train/val/test split; shared feature builder and negative sampler | Single source of data and features for every phase; all statistics are train-only (no leakage) |
| `evaluate.py` | Ranking evaluation: mask seen items, take each user's top-10, compute HitRate@10, Precision@10, Coverage@10; defines `PhaseOutcome` | One shared function used by all four phases, so comparisons are apples-to-apples |
| `phase1_heuristic.py` | Top-10 most-popular recommender (train counts only) | Establishes the non-ML floor |
| `phase2_simple.py` | Logistic regression on 3 basic features, default hyperparameters | Validates the pipeline; must beat phase 1 |
| `phase3_tuned.py` | Same family, optimized: 12 engineered features, penalty/C grid selected on validation HitRate@10, 6 negatives per positive | The optimization phase; must beat phase 2 |
| `phase4_complex.py` | Numpy logistic matrix factorization: item bias + 16 latent factors, minibatch SGD, sampled negatives, early stopping on validation | The complexity phase; must beat phase 3 |
| `ladder.py` | CLI orchestrator: runs phases in order, applies the baseline-ladder rule, prints verdicts and the summary table, writes `results/ladder_report.json` and `results/ladder_report.md` | The referee |
| `requirements.txt` | numpy, scikit-learn | Only dependencies |

## The ladder

```mermaid
flowchart LR
    D[("data.py<br/>synthetic interactions<br/>+ temporal split")] --> P1
    P1["Phase 1<br/>popularity heuristic<br/>(no ML)"] -->|must beat| P2
    P2["Phase 2<br/>logistic regression<br/>(basic features)"] -->|must beat| P3
    P3["Phase 3<br/>tuned LR<br/>(engineered features)"] -->|must beat| P4
    P4["Phase 4<br/>matrix factorization<br/>(latent factors)"]
```

## Task and metrics

Implicit feedback: we observe which movies each user interacted with, never
explicit ratings. Each user's chronologically last two interactions are the
test set, the one before those is validation (used only for model selection
and early stopping), and the rest are training data. For every user, each
recommender scores all movies the user has not seen, and the top 10 are the
recommendations.

* **HitRate@10** -- share of users with at least one held-out movie in their
  top-10. This is the ladder metric; verdicts compare it on the test split.
* **Precision@10** -- average fraction of the top-10 that are held-out movies
  (with 2 test items per user, 0.2 is the ceiling).
* **Coverage@10** -- fraction of the catalogue that appears in anyone's
  top-10. Not a verdict metric, but it shows how personalization widens
  recommendations: pure popularity covers ~7% of the catalogue, matrix
  factorization over 90%.

## Run it

```bash
pip install -r requirements.txt
python ladder.py --seed 0            # full ladder, default seed
python ladder.py --seed 7            # any other seed
python ladder.py --phases 1,3        # any subset, in order; ladder rule still applies
```

Sample output (seed 0, abridged to the summary; full logs also show the
phase-3 grid search and phase-4 training curve):

```
====================================================================================================
LADDER SUMMARY (test split)
====================================================================================================
Phase Model                                      HR@10    P@10  Cov@10  vs baseline         Verdict
----------------------------------------------------------------------------------------------------------
1     Popularity top-10 (no ML)                 0.4055  0.0474   0.068  (floor)             BASELINE
2     Logistic regression (basic features)      0.4420  0.0505   0.258  +0.0365 (+9.0%)     JUSTIFIED
3     Tuned LR (engineered features)            0.6375  0.0788   0.602  +0.1955 (+44.2%)    JUSTIFIED
4     Matrix factorization (SGD)                0.7330  0.0960   0.926  +0.0955 (+15.0%)    JUSTIFIED
----------------------------------------------------------------------------------------------------------
champion: phase 4 - Matrix factorization (SGD) (test HitRate@10=0.7330)
ladder intact (every phase after the first beat its baseline): True
```

Machine-readable and Markdown reports land in `results/ladder_report.json`
and `results/ladder_report.md` after every run.

## What each win demonstrates -- and an honest note

The data is synthetic, and that is the point: the generator plants exactly
the kinds of signal each phase is designed to capture, so each rung of the
ladder demonstrates one idea cleanly.

* Phase 1 wins over random because interactions have a power-law popularity
  head -- the reason "most popular" is such a strong recommender baseline.
* Phase 2 wins over phase 1 because users have genre affinities that a single
  coarse genre-match feature can partially exploit.
* Phase 3 wins over phase 2 because sharper features recover more of that
  structure -- notably per-user popularity sensitivity, which no single global
  popularity weight can express, plus smoothed per-genre lifts.
* Phase 4 wins over phase 3 because interactions are also driven by latent
  user/item factors that none of the hand-made features encode; matrix
  factorization learns them directly from the interaction matrix.

On real data none of these wins is guaranteed -- which is exactly why the
ladder exists. A NOT JUSTIFIED verdict is a legitimate outcome, not a
failure: it tells you to stop climbing (or to go debug your pipeline).

Determinism: given `--seed`, data generation, negative sampling, and SGD are
all seeded; repeated runs produce identical numbers. The ladder is intact
(strictly increasing HitRate@10 with all phases JUSTIFIED) on seeds 0-3 as
shipped. On other seeds a phase can land within noise of its baseline and be
declared NOT JUSTIFIED; the report files record whichever verdicts occurred.

Scope caveats, honestly stated: validation is a single held-out event per
user, verdicts compare point estimates without significance testing, and
preferences in the generator are static over time (the recency feature exists
for pipeline realism, not because the synthetic data drifts). Each file stays
small and readable in the spirit of a demonstration, not a production system.
