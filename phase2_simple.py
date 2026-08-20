"""Phase 2 - simplest ML model: logistic regression on three obvious features.

The goal is not sophistication. It is validating the end-to-end pipeline --
ingestion, feature building, negative sampling, training, and serving a score
for every (user, movie) pair -- while clearing the phase-1 bar. If a model
this simple cannot beat raw popularity, the features carry no signal or the
pipeline leaks or breaks somewhere, and that must be fixed before investing
in anything fancier.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import Dataset, build_features, build_training_pairs
from evaluate import PhaseOutcome, evaluate_topk

NEG_PER_POS = 4  # sampled unseen-item negatives per observed positive


def run(ds: Dataset, seed: int = 0, verbose: bool = True, k: int = 10) -> PhaseOutcome:
    """Fit LogisticRegression(C=1) on basic features; rank by its score."""
    rng = np.random.default_rng(seed + 200)  # phase-local stream
    tensor, names = build_features(ds, extended=False)
    users, items, labels = build_training_pairs(ds, neg_per_pos=NEG_PER_POS, rng=rng)
    x_train = tensor[users, items]

    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    model.fit(x_train, labels)

    n_feat = tensor.shape[-1]
    scores = model.decision_function(tensor.reshape(-1, n_feat)).reshape(ds.n_users, ds.n_items)
    val = evaluate_topk(scores, ds, "val", k)
    test = evaluate_topk(scores, ds, "test", k)
    coefs = model[-1].coef_[0]

    if verbose:
        print(f"  features: {', '.join(names)}")
        print(f"  training pairs: {len(labels)} "
              f"({int(labels.sum())} positives, {NEG_PER_POS} sampled negatives per positive)")
        print("  learned weights (standardized): "
              + ", ".join(f"{n}={c:+.2f}" for n, c in zip(names, coefs)))
        print(f"  val : {val.line()}")
        print(f"  test: {test.line()}")

    return PhaseOutcome(
        phase=2,
        name="Logistic regression (basic features)",
        approach=(f"LR with default C=1.0 on [{', '.join(names)}]; "
                  "rank each user's movies by predicted score"),
        val=val,
        test=test,
        details={"features": names,
                 "coefficients": {n: float(c) for n, c in zip(names, coefs)},
                 "n_training_pairs": int(len(labels))},
    )
