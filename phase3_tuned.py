"""Phase 3 - optimize the simple model: features, tuning, and more data.

Same model family as phase 2 (logistic regression), so every gain here is
attributable to feature engineering, hyperparameter tuning, and a larger
training set -- typically the highest-ROI work in applied ML, and the point
where many production systems rightly stop. Additions over phase 2:

* engineered features: per-genre lift, recency-weighted genre share,
  popularity-affinity cross, genre x popularity cross, popularity buckets
* a small grid over regularization (penalty, C) selected on validation
  HitRate@10 -- the metric that matters, not a proxy loss
* more training data: 6 sampled negatives per positive instead of 4
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from data import Dataset, build_features, build_training_pairs
from evaluate import PhaseOutcome, evaluate_topk

NEG_PER_POS = 6  # more data than phase 2's 4 negatives per positive
GRID: tuple[dict[str, Any], ...] = tuple(
    {"penalty": penalty, "C": c} for penalty in ("l2", "l1") for c in (0.001, 0.05, 5.0)
)


def _fit_and_score(ds: Dataset, tensor: np.ndarray, x_train: np.ndarray,
                   labels: np.ndarray, penalty: str, C: float) -> tuple[Pipeline, np.ndarray]:
    """Fit one grid configuration and score every (user, item) pair."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty=penalty, C=C, solver="liblinear",
                           max_iter=2000, random_state=0),
    )
    model.fit(x_train, labels)
    n_feat = tensor.shape[-1]
    scores = model.decision_function(tensor.reshape(-1, n_feat)).reshape(ds.n_users, ds.n_items)
    return model, scores


def run(ds: Dataset, seed: int = 0, verbose: bool = True, k: int = 10) -> PhaseOutcome:
    """Grid-search LR on engineered features; select on validation HitRate."""
    rng = np.random.default_rng(seed + 300)  # phase-local stream
    tensor, names = build_features(ds, extended=True)
    users, items, labels = build_training_pairs(ds, neg_per_pos=NEG_PER_POS, rng=rng)
    x_train = tensor[users, items]

    if verbose:
        print(f"  engineered features ({len(names)}): {', '.join(names)}")
        print(f"  training pairs: {len(labels)} ({NEG_PER_POS} negatives per positive; "
              f"phase 2 used {4})")
        print("  hyperparameter grid, selected on validation HitRate@10:")
        print("    penalty  C      val HR@10")

    trials: list[tuple[dict[str, Any], Any, np.ndarray]] = []
    for cfg in GRID:
        _, scores = _fit_and_score(ds, tensor, x_train, labels, **cfg)
        val_res = evaluate_topk(scores, ds, "val", k)
        trials.append((cfg, val_res, scores))
        if verbose:
            print(f"    {cfg['penalty']:<7}  {cfg['C']:<5g}  {val_res.hit_rate:.4f}")

    best_idx = max(range(len(trials)), key=lambda i: trials[i][1].hit_rate)
    cfg, val, scores = trials[best_idx]
    test = evaluate_topk(scores, ds, "test", k)

    if verbose:
        print(f"  selected: penalty={cfg['penalty']}, C={cfg['C']:g} "
              f"(best validation HitRate@{k})")
        print(f"  val : {val.line()}")
        print(f"  test: {test.line()}")

    return PhaseOutcome(
        phase=3,
        name="Tuned LR (engineered features)",
        approach=(f"logistic regression on {len(names)} engineered features, "
                  f"{NEG_PER_POS} negatives/positive, grid over penalty x C "
                  f"selected on validation HitRate@{k}; "
                  f"chosen: penalty={cfg['penalty']}, C={cfg['C']:g}"),
        val=val,
        test=test,
        details={
            "features": names,
            "n_training_pairs": int(len(labels)),
            "grid": [{"penalty": c["penalty"], "C": float(c["C"]),
                      "val_hit_rate": float(v.hit_rate)} for c, v, _ in trials],
            "selected": {"penalty": cfg["penalty"], "C": float(cfg["C"])},
        },
    )
