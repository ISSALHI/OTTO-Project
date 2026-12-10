"""Recommendation models compared in the project.

==============================  ==============================================================
Model                            Principle
==============================  ==============================================================
PopularityRecommender            same list for every session (global / per type / recent week)
SessionRecommender               re-recommend the products of the session, ordered by recency
                                 and interaction type, completed with popular products
CoVisitationHeuristic            session history first, then products co-visited with it
                                 (hand-made scoring of the co-visitation candidates)
LGBMRankerModel                  learning-to-rank (LambdaRank) on the candidate set, one model
                                 per objective
GRU4RecClicks (optional)         GRU sequence model predicting the next click (Hidasi et al.)
==============================  ==============================================================

Every model returns predictions as ``{"clicks": df, "carts": df, "orders": df}``
with ``df = DataFrame(session, aid, rank)``, which is the input of
``evaluation.evaluate`` and ``evaluation.make_submission``.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LGBM_PARAMS, NEG_PER_SESSION, SEED, TARGETS, TOP_K
from .evaluation import fill_with_fallback, topk_from_scores
from .preprocessing import session_boundaries

NON_FEATURES = {"session", "aid", "y_clicks", "y_carts", "y_orders", "s_end_ts", "score"}


# ---------------------------------------------------------------------------
# Model 1 - popularity
# ---------------------------------------------------------------------------
class PopularityRecommender:
    """Non-personalised baseline.

    variant="global"  : most interacted products over the long-term window (any type)
    variant="by_type" : most clicked / carted / ordered products (one list per objective)
    variant="recent"  : most clicked / carted / ordered during the current week
                        (observed session histories) - captures trends and seasonality
    """

    def __init__(self, variant: str = "by_type", n: int = 2 * TOP_K):
        if variant not in {"global", "by_type", "recent"}:
            raise ValueError(variant)
        self.variant, self.n = variant, n
        self.top: dict[str, np.ndarray] = {}

    def fit(self, item_long: pd.DataFrame, item_week: pd.DataFrame) -> "PopularityRecommender":
        for target in TARGETS:
            if self.variant == "global":
                score = item_long["it_clicks"] + item_long["it_carts"] + item_long["it_orders"]
                ids = item_long["aid"]
            elif self.variant == "by_type":
                score, ids = item_long[f"it_{target}"], item_long["aid"]
            else:
                score, ids = item_week[f"itw_{target}"], item_week["aid"]
            order = np.argsort(-score.to_numpy(), kind="stable")[: self.n]
            self.top[target] = ids.to_numpy()[order].astype(np.int32)
        return self

    def predict(self, sessions: np.ndarray) -> dict:
        empty = pd.DataFrame({"session": pd.Series(dtype=np.int32), "aid": pd.Series(dtype=np.int32),
                              "rank": pd.Series(dtype=np.int16)})
        return {t: fill_with_fallback(empty, sessions, self.top[t]) for t in TARGETS}


# ---------------------------------------------------------------------------
# Model 2 - session-based (history re-recommendation)
# ---------------------------------------------------------------------------
class SessionRecommender:
    """Recommend the products already viewed in the session.

    clicks : ordered by pure recency weight (users go back to recently seen products)
    carts / orders : ordered by recency x type weight (a carted product is likely ordered)
    Sessions with fewer than 20 distinct products are completed with ``fallback``.
    """

    def predict(self, si_f: pd.DataFrame, sessions: np.ndarray, fallback: dict) -> dict:
        out = {}
        for target in TARGETS:
            col = "si_recency_w" if target == "clicks" else "si_type_recency_w"
            p = topk_from_scores(si_f, col)
            out[target] = fill_with_fallback(p, sessions, fallback[target])
        return out


# ---------------------------------------------------------------------------
# Model 3 - co-visitation heuristic re-ranking
# ---------------------------------------------------------------------------
def heuristic_scores(df: pd.DataFrame, target: str) -> np.ndarray:
    """Hand-crafted score in the spirit of the public 'candidate re-rank' baseline.

    History products always come first (ordered by recency x type weight); the
    remaining slots are filled with co-visited products ordered by the number of
    history products that 'vote' for them, then by their normalised weight.
    """
    hist = df["si_in_history"].to_numpy() * 1e6 + df["si_type_recency_w"].to_numpy() * 1e4
    if target == "clicks":
        cv = (df["cv_clicks_cnt"].to_numpy() * 100 + df["cv_clicks_rw"].to_numpy()
              + df["cv_last_w"].to_numpy() * 10)
    else:
        cv = ((df["cv_co_cnt"].to_numpy() + df["cv_b2b_cnt"].to_numpy()) * 100
              + df["cv_co_rw"].to_numpy() + df["cv_b2b_w"].to_numpy())
    return hist + cv


class CoVisitationHeuristic:
    def predict(self, cands: pd.DataFrame, sessions: np.ndarray, fallback: dict) -> dict:
        out = {}
        for target in TARGETS:
            tmp = cands[["session", "aid"]].copy()
            tmp["score"] = heuristic_scores(cands, target)
            out[target] = fill_with_fallback(topk_from_scores(tmp, "score"), sessions, fallback[target])
        return out


# ---------------------------------------------------------------------------
# Model 4 - learning to rank
# ---------------------------------------------------------------------------
def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]


def sample_training_rows(df: pd.DataFrame, target: str, neg_per_session: int = NEG_PER_SESSION,
                         seed: int = SEED) -> pd.DataFrame:
    """Negative sampling for one objective.

    Only sessions with at least one positive candidate carry a ranking signal.
    For those, all positives are kept and at most ``neg_per_session`` random
    negatives, which balances the classes and divides the training size.
    """
    y = f"y_{target}"
    pos_sessions = df.loc[df[y] == 1, "session"].unique()
    d = df[df["session"].isin(pos_sessions)]
    rng = np.random.default_rng(seed)
    rnd = rng.random(len(d))
    tmp = pd.DataFrame({"session": d["session"].to_numpy(), "neg": d[y].to_numpy() == 0, "r": rnd})
    tmp["neg_rank"] = tmp.sort_values("r").groupby(["session", "neg"]).cumcount().sort_index()
    keep = (~tmp["neg"]) | (tmp["neg_rank"] < neg_per_session)
    return d[keep.to_numpy()].sort_values("session", kind="stable").reset_index(drop=True)


class LGBMRankerModel:
    """LambdaRank model (LightGBM) for one objective.

    LambdaRank optimises a smooth approximation of NDCG@20 over the candidates
    of each session (one *query group* = one session), which is closely related
    to Recall@20 because only the order of the top-20 matters.
    If LightGBM is not installed, a pointwise scikit-learn gradient boosting
    classifier is used instead.
    """

    def __init__(self, target: str, features: list[str], params: dict | None = None):
        self.target, self.features = target, list(features)
        self.params = dict(LGBM_PARAMS if params is None else params)
        self.model = None
        self.backend = None
        self.best_iteration = None

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None) -> "LGBMRankerModel":
        y = f"y_{self.target}"
        train = train.sort_values("session", kind="stable")
        try:
            import lightgbm as lgb

            self.backend = "lightgbm"
            params = dict(self.params)
            params.setdefault("random_state", SEED)
            params.setdefault("n_jobs", os.cpu_count())
            model = lgb.LGBMRanker(**params)
            fit_kw = {"group": train.groupby("session", sort=False).size().to_numpy()}
            if valid is not None and len(valid):
                valid = valid.sort_values("session", kind="stable")
                fit_kw.update(eval_at=[20], eval_set=[(valid[self.features], valid[y])],
                              eval_group=[valid.groupby("session", sort=False).size().to_numpy()],
                              callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])
            model.fit(train[self.features], train[y], **fit_kw)
            self.model = model.booster_
            self.best_iteration = model.best_iteration_ or model.n_estimators
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.backend = "sklearn"
            self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED)
            self.model.fit(train[self.features], train[y])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.backend == "sklearn":
            return self.model.predict_proba(df[self.features])[:, 1]
        return self.model.predict(df[self.features], num_iteration=self.best_iteration)

    def feature_importance(self) -> pd.DataFrame:
        if self.backend != "lightgbm":
            return pd.DataFrame({"feature": self.features, "gain": np.nan})
        gain = self.model.feature_importance(importance_type="gain", iteration=self.best_iteration)
        return (pd.DataFrame({"feature": self.features, "gain": gain})
                .sort_values("gain", ascending=False).reset_index(drop=True))

    def save(self, path: str | Path) -> None:
        if self.backend != "lightgbm":
            import pickle

            with open(path, "wb") as f:
                pickle.dump(self, f)
            return
        self.model.save_model(str(path), num_iteration=self.best_iteration)

    @classmethod
    def load(cls, path: str | Path, target: str, features: list[str]) -> "LGBMRankerModel":
        import lightgbm as lgb

        obj = cls(target, features)
        obj.model = lgb.Booster(model_file=str(path))
        obj.backend = "lightgbm"
        obj.best_iteration = None  # the file already contains the best iterations only
        return obj


# ---------------------------------------------------------------------------
# Optional - GRU4Rec for the next click
# ---------------------------------------------------------------------------
class GRU4RecClicks:
    """Compact GRU4Rec-style next-item model (Hidasi et al., 2016), optional.

    * vocabulary restricted to the ``vocab_size`` most clicked products
      (the full softmax over 1.8 M products would not fit Kaggle CPU limits);
    * input  : the last ``max_len`` products of the session (unknown -> token 1);
    * output : softmax over the vocabulary, trained with cross-entropy on the
      next product of training sessions.
    Used only for the clicks objective; it illustrates a neural approach and is
    compared to the other models on the same evaluation sessions.
    """

    def __init__(self, vocab_size: int = 20_000, max_len: int = 20, emb_dim: int = 64,
                 hidden: int = 128, epochs: int = 2, batch_size: int = 512, lr: float = 2e-3,
                 max_examples: int = 1_000_000, time_budget_s: int = 1200, seed: int = SEED):
        self.__dict__.update(locals())
        del self.__dict__["self"]
        self.history: list[float] = []

    def _encode(self, aids: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.vocab, aids)
        idx = np.clip(idx, 0, len(self.vocab) - 1)
        known = self.vocab[idx] == aids
        return np.where(known, self.vocab_index[idx], 1).astype(np.int64)  # 0 = padding, 1 = unknown

    def _windows(self, sessions: np.ndarray, tokens: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Sequences of the ``max_len`` tokens preceding each row in ``rows``."""
        starts, lengths = session_boundaries(sessions)
        start_rep = np.repeat(starts, lengths)
        idx = rows[:, None] - np.arange(self.max_len, 0, -1)[None, :]
        valid = idx >= start_rep[np.minimum(rows, len(sessions) - 1)][:, None]
        return np.where(valid, tokens[np.clip(idx, 0, None)], 0)

    def fit(self, events: pd.DataFrame, item_long: pd.DataFrame) -> "GRU4RecClicks":
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(os.cpu_count() or 1)
        top = item_long.sort_values("it_clicks", ascending=False)["aid"].to_numpy()[: self.vocab_size]
        order = np.argsort(top)
        self.vocab = top[order].astype(np.int64)
        self.vocab_index = (order + 2).astype(np.int64)  # tokens 2..V+1 ; class = token - 2
        n_tok = self.vocab_size + 2

        s = events["session"].to_numpy()
        tok = self._encode(events["aid"].to_numpy().astype(np.int64))
        starts, lengths = session_boundaries(s)
        pos = np.arange(len(s)) - np.repeat(starts, lengths)
        target_rows = np.flatnonzero((pos > 0) & (events["type"].to_numpy() == 0) & (tok >= 2))
        rng = np.random.default_rng(self.seed)
        if len(target_rows) > self.max_examples:
            target_rows = np.sort(rng.choice(target_rows, self.max_examples, replace=False))
        X = self._windows(s, tok, target_rows)
        Y = tok[target_rows] - 2

        class Net(nn.Module):
            def __init__(self, n_tok, emb, hid, n_out):
                super().__init__()
                self.emb = nn.Embedding(n_tok, emb, padding_idx=0)
                self.gru = nn.GRU(emb, hid, batch_first=True)
                self.out = nn.Linear(hid, n_out)

            def forward(self, x):
                h, _ = self.gru(self.emb(x))
                return self.out(h[:, -1, :])

        self.net = Net(n_tok, self.emb_dim, self.hidden, self.vocab_size)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
        t0 = time.time()
        for epoch in range(self.epochs):
            perm = torch.randperm(len(Xt))
            tot, nb = 0.0, 0
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[b]), Yt[b])
                loss.backward()
                opt.step()
                tot += loss.item(); nb += 1
                if time.time() - t0 > self.time_budget_s:
                    break
            self.history.append(tot / max(nb, 1))
            print(f"  GRU epoch {epoch + 1}: train loss {self.history[-1]:.4f} ({time.time() - t0:.0f}s, "
                  f"{len(Xt):,} examples)")
            if time.time() - t0 > self.time_budget_s:
                print("  time budget reached, stopping")
                break
        return self

    def predict(self, hist: pd.DataFrame, k: int = TOP_K, batch: int = 4096) -> pd.DataFrame:
        import torch

        s = hist["session"].to_numpy()
        tok = self._encode(hist["aid"].to_numpy().astype(np.int64))
        starts, lengths = session_boundaries(s)
        ends = starts + lengths  # virtual "next" row of each session
        # windows over rows [end - max_len, end)
        idx = ends[:, None] - np.arange(self.max_len, 0, -1)[None, :]
        X = np.where(idx >= starts[:, None], tok[np.clip(idx, 0, len(tok) - 1)], 0)
        self.net.eval()
        tops = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                logits = self.net(torch.from_numpy(X[i:i + batch]))
                tops.append(torch.topk(logits, k, dim=1).indices.numpy())
        top = np.concatenate(tops)  # class ids
        cls_to_aid = np.empty(self.vocab_size, dtype=np.int64)
        cls_to_aid[self.vocab_index - 2] = self.vocab
        return pd.DataFrame({"session": np.repeat(s[starts], k).astype(np.int32),
                             "aid": cls_to_aid[top.ravel()].astype(np.int32),
                             "rank": np.tile(np.arange(k), len(starts)).astype(np.int16)})
