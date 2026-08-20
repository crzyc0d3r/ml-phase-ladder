"""Phase 4 - a complex model, adopted only if it pays: matrix factorization.

Logistic regression can only weigh hand-made features; it cannot represent
"users who like THIS particular cluster of movies also like THAT one".
Matrix factorization learns a latent vector per user and per movie (plus an
item bias) directly from the interaction matrix, so it can recover taste
structure no engineered feature encodes. That expressiveness costs opacity,
tuning surface, and training time -- which is exactly why it must earn its
place by beating the tuned phase-3 model, not by being fashionable.

Implementation: numpy only. Logistic matrix factorization trained with
minibatch SGD on sampled negatives, early-stopped on validation HitRate@10.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from data import Dataset, sample_unseen_items
from evaluate import PhaseOutcome, evaluate_topk


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class MatrixFactorization:
    """Logistic MF: score(u, i) = item_bias[i] + user_vec[u] . item_vec[i]."""

    def __init__(self, n_users: int, n_items: int, n_factors: int = 16,
                 lr: float = 0.08, reg: float = 3e-4, neg_per_pos: int = 4,
                 max_epochs: int = 80, patience: int = 8, batch_size: int = 8192,
                 seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed + 400)  # phase-local stream
        self.n_factors = n_factors
        self.lr0, self.reg = lr, reg
        self.neg_per_pos, self.max_epochs = neg_per_pos, max_epochs
        self.patience, self.batch_size = patience, batch_size
        self.P = 0.1 * self.rng.standard_normal((n_users, n_factors))
        self.Q = 0.1 * self.rng.standard_normal((n_items, n_factors))
        self.bi = np.zeros(n_items)

    def score_all(self) -> np.ndarray:
        """(n_users, n_items) predicted preference scores."""
        return (self.bi[None, :] + self.P @ self.Q.T).astype(np.float32)

    def _run_epoch(self, ds: Dataset, lr: float) -> None:
        """One pass of minibatch SGD over positives + freshly sampled negatives."""
        pos_u, pos_i = ds.train.users, ds.train.items
        neg_u = np.repeat(pos_u, self.neg_per_pos)
        neg_i = sample_unseen_items(ds, neg_u, self.rng)
        u = np.concatenate([pos_u, neg_u])
        i = np.concatenate([pos_i, neg_i])
        y = np.concatenate([np.ones(len(pos_u)), np.zeros(len(neg_u))])
        perm = self.rng.permutation(len(u))
        u, i, y = u[perm], i[perm], y[perm]

        for start in range(0, len(u), self.batch_size):
            ub = u[start:start + self.batch_size]
            ib = i[start:start + self.batch_size]
            yb = y[start:start + self.batch_size]
            pu, qi = self.P[ub], self.Q[ib]
            err = _sigmoid(self.bi[ib] + np.einsum("bf,bf->b", pu, qi)) - yb
            np.add.at(self.P, ub, -lr * (err[:, None] * qi + self.reg * pu))
            np.add.at(self.Q, ib, -lr * (err[:, None] * pu + self.reg * qi))
            np.add.at(self.bi, ib, -lr * (err + self.reg * self.bi[ib]))

    def fit(self, ds: Dataset, verbose: bool = True, k: int = 10) -> dict[str, Any]:
        """Train with early stopping on validation HitRate@k; keep best state."""
        best_hr, best_epoch, bad_epochs = -1.0, 0, 0
        best_state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        lr = self.lr0
        epochs_run = 0
        for epoch in range(1, self.max_epochs + 1):
            epochs_run = epoch
            self._run_epoch(ds, lr)
            hr = evaluate_topk(self.score_all(), ds, "val", k).hit_rate
            if hr > best_hr + 1e-4:
                best_hr, best_epoch, bad_epochs = hr, epoch, 0
                best_state = (self.P.copy(), self.Q.copy(), self.bi.copy())
            else:
                bad_epochs += 1
            if verbose and (epoch == 1 or epoch % 5 == 0):
                print(f"    epoch {epoch:>3}  val HitRate@{k}={hr:.4f}"
                      + ("  (best)" if epoch == best_epoch else ""))
            if bad_epochs >= self.patience:
                if verbose:
                    print(f"    early stop at epoch {epoch}: no validation improvement "
                          f"for {self.patience} epochs")
                break
            lr *= 0.985

        assert best_state is not None
        self.P, self.Q, self.bi = best_state  # restore the best snapshot
        if verbose:
            print(f"    best epoch: {best_epoch} (val HitRate@{k}={best_hr:.4f}); "
                  "parameters restored")
        return {"best_epoch": best_epoch, "epochs_run": epochs_run,
                "best_val_hit_rate": float(best_hr)}


def run(ds: Dataset, seed: int = 0, verbose: bool = True, k: int = 10) -> PhaseOutcome:
    """Train the MF model and evaluate it with the shared ranking evaluator."""
    mf = MatrixFactorization(ds.n_users, ds.n_items, seed=seed)
    if verbose:
        print(f"  matrix factorization: {mf.n_factors} factors + item bias, "
              f"lr={mf.lr0}, reg={mf.reg}, {mf.neg_per_pos} negatives/positive, "
              f"early stopping (patience={mf.patience})")
    info = mf.fit(ds, verbose=verbose, k=k)

    scores = mf.score_all()
    val = evaluate_topk(scores, ds, "val", k)
    test = evaluate_topk(scores, ds, "test", k)
    if verbose:
        print(f"  val : {val.line()}")
        print(f"  test: {test.line()}")

    return PhaseOutcome(
        phase=4,
        name="Matrix factorization (SGD)",
        approach=(f"numpy logistic MF, {mf.n_factors} latent factors + item bias, "
                  f"minibatch SGD with {mf.neg_per_pos} sampled negatives/positive, "
                  f"early-stopped on validation HitRate@{k} "
                  f"(best epoch {info['best_epoch']})"),
        val=val,
        test=test,
        details={"n_factors": mf.n_factors, "lr": mf.lr0, "reg": mf.reg,
                 "neg_per_pos": mf.neg_per_pos, **info},
    )
