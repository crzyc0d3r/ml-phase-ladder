"""Synthetic implicit-feedback movie data for the ML phase ladder.

Interactions are driven by separable signal sources plus noise, so each phase
of the ladder has genuine headroom over the previous one:

* item popularity (power-law head)  -> exploitable by the no-ML heuristic
* user x genre affinity             -> exploitable by simple content features
* per-user popularity sensitivity   -> exploitable by engineered interaction
  features (phase 3), invisible to one global popularity weight (phase 2)
* latent user/item factors          -> exploitable only by factorization

The split is temporal per user: every interaction carries a timestamp; the
last two events per user are test, the one before those is validation, and
the rest are train. All feature statistics are computed on train only.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

N_GENRES = 8
GENRE_NAMES = ("action", "comedy", "drama", "scifi", "horror", "romance", "docu", "animation")

BASIC_FEATURES = ("item_log_pop", "genre_share", "user_activity")
EXTENDED_FEATURES = BASIC_FEATURES + (
    "genre_lift", "recent_genre_share", "pop_affinity", "genre_x_pop",
    "item_genre_count", "pop_q1", "pop_q2", "pop_q3", "pop_q4",
)


def _z(x: np.ndarray) -> np.ndarray:
    """Standardize an array to zero mean and unit variance."""
    return (x - x.mean()) / (x.std() + 1e-12)


@dataclass
class Interactions:
    """Flat (user, item, timestamp) implicit-feedback events."""

    users: np.ndarray  # (n,) int64
    items: np.ndarray  # (n,) int64
    times: np.ndarray  # (n,) float32 in [0, 1]

    def __len__(self) -> int:
        return int(self.users.shape[0])


@dataclass
class Dataset:
    """Generated universe plus temporal train/validation/test split."""

    seed: int
    n_users: int
    n_items: int
    item_genres: np.ndarray  # (n_items, N_GENRES) 0/1 float32
    train: Interactions
    val: Interactions   # exactly 1 held-out event per user
    test: Interactions  # exactly 2 held-out events per user

    def _bool_matrix(self, inter: Interactions) -> np.ndarray:
        m = np.zeros((self.n_users, self.n_items), dtype=bool)
        m[inter.users, inter.items] = True
        return m

    @cached_property
    def train_bool(self) -> np.ndarray:
        """(n_users, n_items) True where the pair occurs in train."""
        return self._bool_matrix(self.train)

    @cached_property
    def val_bool(self) -> np.ndarray:
        """(n_users, n_items) True where the pair occurs in validation."""
        return self._bool_matrix(self.val)

    @cached_property
    def test_bool(self) -> np.ndarray:
        """(n_users, n_items) True where the pair occurs in test."""
        return self._bool_matrix(self.test)

    @cached_property
    def train_pop(self) -> np.ndarray:
        """(n_items,) train-only interaction count per item (no leakage)."""
        return np.bincount(self.train.items, minlength=self.n_items).astype(np.float64)

    @cached_property
    def train_user_count(self) -> np.ndarray:
        """(n_users,) train-only interaction count per user."""
        return np.bincount(self.train.users, minlength=self.n_users).astype(np.float64)

    def summary(self) -> str:
        """One-line description used in reports."""
        return (f"{self.n_users} users, {self.n_items} movies, {N_GENRES} genres | "
                f"interactions: train={len(self.train)}, val={len(self.val)}, test={len(self.test)}")


def generate(
    seed: int = 0,
    n_users: int = 2000,
    n_items: int = 500,
    n_latent: int = 8,
    w_pop: float = 1.0,
    w_genre: float = 1.25,
    w_latent: float = 1.4,
    w_noise: float = 0.25,
    gumbel_temp: float = 0.8,
    pop_sens_spread: float = 0.5,
) -> Dataset:
    """Generate a seeded dataset. The weights control how much interaction
    signal each ladder phase can capture; defaults are tuned so the ladder
    climbs on the default seed."""
    rng = np.random.default_rng(seed)

    # Movies: 1-3 genres each; exp-utility sampling turns z_pop into a power-law head.
    item_genres = np.zeros((n_items, N_GENRES), dtype=np.float32)
    genres_per_item = rng.integers(1, 4, size=n_items)
    for i in range(n_items):
        item_genres[i, rng.choice(N_GENRES, size=genres_per_item[i], replace=False)] = 1.0
    pop_rank = rng.permutation(n_items).astype(np.float64) + 1.0
    z_pop = _z(-np.log(pop_rank))

    # Users: two favourite genres on top of a flat base rate.
    aff = np.full((n_users, N_GENRES), 0.12)
    fav = rng.random((n_users, N_GENRES)).argsort(axis=1)[:, :2]
    aff[np.arange(n_users), fav[:, 0]] += 1.0
    aff[np.arange(n_users), fav[:, 1]] += 0.6
    aff += 0.05 * rng.random((n_users, N_GENRES))
    aff /= aff.sum(axis=1, keepdims=True)
    genre_norm = item_genres / item_genres.sum(axis=1, keepdims=True)
    z_genre = _z(aff @ genre_norm.T)

    # Latent taste structure that no hand-made feature encodes.
    user_factors = rng.standard_normal((n_users, n_latent))
    item_factors = rng.standard_normal((n_items, n_latent))
    z_lat = _z(user_factors @ item_factors.T)

    # Heterogeneous popularity sensitivity (headroom for phase-3 features).
    pop_sens = rng.uniform(1.0 - pop_sens_spread, 1.0 + pop_sens_spread, size=n_users)

    utility = (
        w_pop * pop_sens[:, None] * z_pop[None, :]
        + w_genre * z_genre
        + w_latent * z_lat
        + w_noise * rng.standard_normal((n_users, n_items))
    )

    # Gumbel top-k == sampling without replacement with P(i) ~ exp(utility/T).
    n_inter = np.clip(rng.lognormal(np.log(22.0), 0.45, size=n_users), 10, 70).astype(int)
    keys = utility + gumbel_temp * rng.gumbel(size=(n_users, n_items))
    order = np.argsort(-keys, axis=1)

    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"train": [], "val": [], "test": []}
    for u in range(n_users):
        n_u = int(n_inter[u])
        items_u = order[u, :n_u].astype(np.int64)
        t_u = rng.random(n_u).astype(np.float32)
        by_time = np.argsort(t_u)  # temporal order; last events become val/test
        items_u, t_u = items_u[by_time], t_u[by_time]
        parts["train"].append((items_u[:-3], t_u[:-3]))
        parts["val"].append((items_u[-3:-2], t_u[-3:-2]))
        parts["test"].append((items_u[-2:], t_u[-2:]))

    def _pack(chunks: list[tuple[np.ndarray, np.ndarray]]) -> Interactions:
        return Interactions(
            users=np.concatenate([np.full(len(i), u, dtype=np.int64) for u, (i, _) in enumerate(chunks)]),
            items=np.concatenate([i for i, _ in chunks]),
            times=np.concatenate([t for _, t in chunks]))

    return Dataset(seed=seed, n_users=n_users, n_items=n_items, item_genres=item_genres,
                   train=_pack(parts["train"]), val=_pack(parts["val"]), test=_pack(parts["test"]))


def build_features(ds: Dataset, extended: bool = False) -> tuple[np.ndarray, list[str]]:
    """Dense (n_users, n_items, n_features) float32 tensor for every pair.

    The same tensor is indexed for training pairs and scored for all pairs at
    serving time (train/serve consistency). Basic features are deliberately
    coarse; ``extended=True`` adds the engineered phase-3 set. Every statistic
    derives from the train split only.
    """
    n_users, n_items = ds.n_users, ds.n_items
    g = ds.item_genres
    lp = np.log1p(ds.train_pop)
    z_lp = _z(lp)
    total = np.maximum(ds.train_user_count, 1.0)

    cnt_ug = np.zeros((n_users, N_GENRES))
    np.add.at(cnt_ug, ds.train.users, g[ds.train.items])
    share = (cnt_ug / total[:, None]) @ g.T  # coarse: multi-genre items inflate it

    feats: list[np.ndarray] = [
        np.broadcast_to(z_lp[None, :], (n_users, n_items)),
        share,
        np.broadcast_to(_z(np.log1p(ds.train_user_count))[:, None], (n_users, n_items)),
    ]
    names = list(BASIC_FEATURES)

    if extended:
        # Smoothed per-genre lift vs the global base rate: sharper than raw share.
        glob_share = cnt_ug.sum(axis=0) / cnt_ug.sum()
        smoothed = (cnt_ug + 5.0 * glob_share[None, :]) / (total[:, None] + 5.0)
        lift = np.log(smoothed) - np.log(glob_share[None, :])
        genre_norm = g / g.sum(axis=1, keepdims=True)
        feats.append(lift @ genre_norm.T)

        # Recency-weighted genre share: recent train events count more.
        t_max = np.zeros(n_users)
        np.maximum.at(t_max, ds.train.users, ds.train.times.astype(np.float64))
        w = np.exp((ds.train.times.astype(np.float64) - t_max[ds.train.users]) / 0.25)
        wcnt = np.zeros((n_users, N_GENRES))
        np.add.at(wcnt, ds.train.users, w[:, None] * g[ds.train.items])
        feats.append((wcnt / np.maximum(wcnt.sum(axis=1, keepdims=True), 1e-9)) @ g.T)

        # Popularity affinity: (user's taste for popular items) x (item popularity);
        # captures per-user popularity sensitivity no single global weight can.
        upop = np.zeros(n_users)
        np.add.at(upop, ds.train.users, lp[ds.train.items])
        feats.append(np.outer(_z(upop / total), z_lp))

        feats.append(share * z_lp[None, :])  # genre-match x popularity cross
        feats.append(np.broadcast_to(_z(g.sum(axis=1))[None, :], (n_users, n_items)))

        qs = np.quantile(lp, [0.25, 0.5, 0.75])
        bucket = np.searchsorted(qs, lp)
        for b in range(4):  # popularity quartile one-hots
            feats.append(np.broadcast_to((bucket == b).astype(np.float64)[None, :], (n_users, n_items)))
        names = list(EXTENDED_FEATURES)

    tensor = np.stack([np.ascontiguousarray(f, dtype=np.float32) for f in feats], axis=-1)
    return tensor, names


def sample_unseen_items(ds: Dataset, users: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each user in ``users``, draw one item outside their train set."""
    items = rng.integers(0, ds.n_items, size=users.shape[0])
    for _ in range(25):  # vectorized rejection resampling
        clash = ds.train_bool[users, items]
        n_bad = int(clash.sum())
        if n_bad == 0:
            break
        items[clash] = rng.integers(0, ds.n_items, size=n_bad)
    return items


def build_training_pairs(ds: Dataset, neg_per_pos: int,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train positives plus sampled unseen-item negatives as (users, items, labels)."""
    pos_u, pos_i = ds.train.users, ds.train.items
    neg_u = np.repeat(pos_u, neg_per_pos)
    neg_i = sample_unseen_items(ds, neg_u, rng)
    users = np.concatenate([pos_u, neg_u]).astype(np.int64)
    items = np.concatenate([pos_i, neg_i]).astype(np.int64)
    labels = np.concatenate([np.ones(len(pos_u), dtype=np.float32),
                             np.zeros(len(neg_u), dtype=np.float32)])
    return users, items, labels
