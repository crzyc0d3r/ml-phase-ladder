"""Phase 1 - before ML: recommend the top-10 most popular movies to everyone.

This is the floor every model must clear. If a trained model cannot beat
"suggest whatever is popular", then either ML is adding no value on this
problem or the pipeline has a bug -- and both are worth discovering before
any modeling effort is spent. Popularity is counted on the train split only,
so the heuristic is graded on exactly the same held-out data as every model.
"""
from __future__ import annotations

import numpy as np

from data import Dataset
from evaluate import PhaseOutcome, evaluate_topk


def run(ds: Dataset, seed: int = 0, verbose: bool = True, k: int = 10) -> PhaseOutcome:
    """Score every (user, item) pair with the item's train popularity.

    The score matrix is identical for every user; personalization only enters
    through the shared evaluator, which drops each user's already-seen items.
    ``seed`` is accepted for interface symmetry -- nothing here is random.
    """
    scores = np.broadcast_to(ds.train_pop.astype(np.float32)[None, :],
                             (ds.n_users, ds.n_items))
    val = evaluate_topk(scores, ds, "val", k)
    test = evaluate_topk(scores, ds, "test", k)
    top10 = np.argsort(-ds.train_pop)[:k]

    if verbose:
        print(f"  global top-{k} movie ids by train popularity: {top10.tolist()}")
        print(f"  val : {val.line()}")
        print(f"  test: {test.line()}")

    return PhaseOutcome(
        phase=1,
        name="Popularity top-10 (no ML)",
        approach=("rank every movie by its train-set interaction count; serve the same "
                  "list to all users minus each user's already-seen movies"),
        val=val,
        test=test,
        details={"top10_item_ids": [int(i) for i in top10]},
    )
