"""Shared ranking evaluation: one scorer-agnostic function for every phase.

Every recommender in this project reduces to "produce a score for every
(user, item) pair". Evaluation then means: per user, hide the items seen
during training, rank the rest, take the top-k, and check the held-out
interactions. Because all four phases flow through this exact function,
their metrics are directly comparable -- which is the whole point of a
baseline ladder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from data import Dataset


@dataclass
class RankingResult:
    """Top-k ranking metrics aggregated over all evaluated users."""

    k: int
    n_users: int
    hit_rate: float   # share of users with >= 1 held-out item in their top-k
    precision: float  # mean over users of |top-k intersect held-out| / k
    coverage: float   # distinct items recommended to anyone / catalogue size

    def line(self) -> str:
        """Compact single-line rendering for phase logs."""
        return (f"HitRate@{self.k}={self.hit_rate:.4f}  "
                f"Precision@{self.k}={self.precision:.4f}  "
                f"Coverage@{self.k}={self.coverage:.3f}")


@dataclass
class PhaseOutcome:
    """What a phase hands back to the ladder orchestrator."""

    phase: int
    name: str
    approach: str
    val: RankingResult
    test: RankingResult
    details: dict[str, Any] = field(default_factory=dict)


def evaluate_topk(scores: np.ndarray, ds: Dataset, split: str = "test", k: int = 10) -> RankingResult:
    """Mask already-seen items, take each user's top-k, score the ranking.

    * ``split="val"``: candidates exclude train items; relevance is the one
      held-out validation event per user (used for model selection).
    * ``split="test"``: candidates exclude train and validation items;
      relevance is the two held-out test events per user (used for verdicts).
    """
    if split == "val":
        seen, relevant = ds.train_bool, ds.val_bool
    elif split == "test":
        seen, relevant = ds.train_bool | ds.val_bool, ds.test_bool
    else:
        raise ValueError(f"unknown split: {split!r}")

    s = np.array(scores, dtype=np.float32, copy=True)
    if s.shape != (ds.n_users, ds.n_items):
        raise ValueError(f"scores must have shape (n_users, n_items); got {s.shape}")
    s[seen] = -np.inf

    top = np.argpartition(-s, k, axis=1)[:, :k]
    hits = relevant[np.arange(ds.n_users)[:, None], top]
    hits_per_user = hits.sum(axis=1)
    return RankingResult(
        k=k,
        n_users=ds.n_users,
        hit_rate=float((hits_per_user > 0).mean()),
        precision=float(hits_per_user.mean() / k),
        coverage=float(np.unique(top).size / ds.n_items),
    )
