"""Co-visitation matrices and candidate generation.

Co-visitation
-------------
Two products are *co-visited* when they appear in the same session close in
time. For each ordered pair (x, y) we accumulate a weight

    W(x, y) = sum over sessions s, over pairs (x, y) in s with |t_x - t_y| < T  of  w(x, y)

and keep, for every product x, the ``topk`` products y with the largest W(x, y).
Three variants are built (see ``config.COVIS_CONFIG``):

* ``clicks``       w = 1 + 3 (t_x - t_min) / (t_max - t_min)   (recent behaviour matters more)
* ``carts_orders`` w = TYPE_WEIGHTS[type_y]                   (y was carted/ordered -> stronger)
* ``buy2buy``      only cart/order events, T = 14 days, w = 1  (complementary purchases)

Memory-efficient implementation
-------------------------------
* each session is reduced to its last ``COVIS_MAX_TAIL`` distinct products
  (de-duplication also guarantees that a pair is counted once per session);
* pairs are generated with vectorised NumPy "shift" operations (offset d = 1..29)
  instead of a self-join;
* a pair is encoded in a single int64 key ``x << 21 | y``;
* the product space is split in ``n_parts`` (x mod n_parts) so that only a
  fraction of all pairs is aggregated at a time;
* partial aggregates are reduced with pandas hash group-by;
* the final top-k lists are stored in CSR format (indptr / indices / weights),
  i.e. a sparse matrix with ``topk`` non-zeros per row (scipy-compatible).
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AID_BITS, CANDIDATES_PER_SOURCE, COVIS_CONFIG, COVIS_MAX_TAIL, MAX_HISTORY_ITEMS, TYPE_WEIGHTS
from .feature_engineering import attach_features
from .preprocessing import session_boundaries

AID_MASK = (1 << AID_BITS) - 1


# ---------------------------------------------------------------------------
# CSR container
# ---------------------------------------------------------------------------
@dataclass
class CoVisitationMatrix:
    name: str
    indptr: np.ndarray   # int64, shape (n_items + 1,)
    indices: np.ndarray  # int32, neighbour product ids (sorted by decreasing weight per row)
    weights: np.ndarray  # float32

    @property
    def n_items(self) -> int:
        return len(self.indptr) - 1

    @property
    def nnz(self) -> int:
        return len(self.indices)

    def neighbors(self, aid: int, k: int | None = None) -> pd.DataFrame:
        if aid >= self.n_items:
            return pd.DataFrame({"aid": [], "weight": []})
        a, b = self.indptr[aid], self.indptr[aid + 1]
        if k is not None:
            b = min(b, a + k)
        return pd.DataFrame({"aid": self.indices[a:b], "weight": self.weights[a:b]})

    def explode(self, seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised lookup of the neighbours of many seed products.

        Returns ``(seed_index, neighbour, weight, normalised_weight)`` where
        ``normalised_weight = weight / weight of the best neighbour of that seed``
        (in [0, 1], comparable between matrices built on different data sizes).
        """
        seeds = np.asarray(seeds, dtype=np.int64)
        valid = (seeds >= 0) & (seeds < self.n_items)
        s = np.where(valid, seeds, 0)
        start = self.indptr[s]
        counts = np.where(valid, self.indptr[s + 1] - start, 0)
        total = int(counts.sum())
        seed_idx = np.repeat(np.arange(len(seeds)), counts)
        if total == 0:
            empty_f = np.array([], dtype=np.float32)
            return seed_idx, np.array([], dtype=np.int32), empty_f, empty_f
        offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        pos = np.repeat(start, counts) + offsets
        w = self.weights[pos]
        top_w = self.weights[np.repeat(start, counts)]
        return seed_idx, self.indices[pos], w, (w / np.maximum(top_w, 1e-12)).astype(np.float32)

    def to_scipy(self):
        from scipy.sparse import csr_matrix

        return csr_matrix((self.weights, self.indices, self.indptr), shape=(self.n_items, self.n_items))

    def save(self, path: str | Path) -> None:
        np.savez(path, indptr=self.indptr, indices=self.indices, weights=self.weights, name=self.name)

    @classmethod
    def load(cls, path: str | Path) -> "CoVisitationMatrix":
        z = np.load(path, allow_pickle=False)
        return cls(str(z["name"]), z["indptr"], z["indices"], z["weights"])


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------
def prepare_covis_events(events: pd.DataFrame, only_buys: bool, max_tail: int = COVIS_MAX_TAIL,
                         need_type_weight: bool = True) -> dict:
    """Reduce events to the last ``max_tail`` distinct products of each session.

    For every (session, aid) we keep the timestamp of the LAST interaction and the
    strongest interaction type (largest TYPE_WEIGHTS). ``events`` must be sorted
    by (session, ts).
    """
    df = events[["session", "aid", "ts", "type"]]
    if only_buys:
        df = df[df["type"] > 0]
    s = df["session"].to_numpy()
    a = df["aid"].to_numpy()
    if len(a) and int(a.max()) > AID_MASK:
        raise ValueError("aid larger than 2**21: increase config.AID_BITS")
    key = (s.astype(np.int64) << AID_BITS) | a.astype(np.int64)
    if need_type_weight:
        tw_lut = np.array([TYPE_WEIGHTS[k] for k in range(3)], dtype=np.float32)
        w = tw_lut[df["type"].to_numpy()]
        max_w = pd.Series(w).groupby(key, sort=False).transform("max").to_numpy()
    else:
        max_w = np.ones(len(key), dtype=np.float32)
    keep_last = ~pd.Series(key).duplicated(keep="last").to_numpy()
    s, a = s[keep_last], a[keep_last]
    t = df["ts"].to_numpy()[keep_last]
    w = max_w[keep_last].astype(np.float32)
    del key, max_w, keep_last
    # keep the last `max_tail` distinct products of each session
    starts, lengths = session_boundaries(s)
    pfe = np.repeat(starts + lengths, lengths) - 1 - np.arange(len(s))
    tail = pfe < max_tail
    s, a, t, w, pfe = s[tail], a[tail], t[tail], w[tail], pfe[tail]
    return {"session": s, "aid": a, "ts": t, "type_w": w, "pfe": pfe.astype(np.int16)}


def _pairs_for_rows(prep: dict, lo: int, hi: int, kind: str, time_window: int,
                    ts_min: int, ts_max: int, part: int, n_parts: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate all (x -> y) pair keys and weights for rows [lo, hi) (session aligned)."""
    s = prep["session"][lo:hi]
    a = prep["aid"][lo:hi].astype(np.int64)
    t = prep["ts"][lo:hi].astype(np.int64)
    tw = prep["type_w"][lo:hi]
    pfe = prep["pfe"][lo:hi]
    keys, wts = [], []
    idx = np.flatnonzero(pfe >= 1)  # rows that have at least one later row in their session
    d = 1
    while len(idx):
        j = idx + d
        close = np.abs(t[j] - t[idx]) < time_window
        i_ok, j_ok = idx[close], j[close]
        for x, y in ((i_ok, j_ok), (j_ok, i_ok)):  # both directions
            if n_parts > 1:
                sel = (a[x] % n_parts) == part
                x, y = x[sel], y[sel]
            if kind == "clicks":
                w = 1.0 + 3.0 * (t[x] - ts_min) / max(ts_max - ts_min, 1)
            elif kind == "carts_orders":
                w = tw[y]
            else:
                w = np.ones(len(x))
            keys.append((a[x] << AID_BITS) | a[y])
            wts.append(w.astype(np.float32))
        d += 1
        idx = idx[pfe[idx] >= d]
    if not keys:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    return np.concatenate(keys), np.concatenate(wts)


def _reduce(series_list: list[pd.Series]) -> pd.Series:
    if len(series_list) == 1:
        return series_list[0]
    s = pd.concat(series_list)
    return s.groupby(level=0, sort=False).sum()


def build_covisitation(events: pd.DataFrame, kind: str, n_parts: int = 1, chunk_rows: int = 5_000_000,
                       reduce_rows: int = 80_000_000, verbose: bool = True) -> CoVisitationMatrix:
    """Build one co-visitation matrix (``kind`` in ``COVIS_CONFIG``) from sorted events."""
    cfg = COVIS_CONFIG[kind]
    t0 = time.time()
    n_items = int(events["aid"].max()) + 1
    ts_min, ts_max = int(events["ts"].min()), int(events["ts"].max())
    prep = prepare_covis_events(events, only_buys=cfg["only_buys"], need_type_weight=(kind == "carts_orders"))
    n = len(prep["session"])
    # session-aligned chunk boundaries
    starts, _ = session_boundaries(prep["session"])
    bounds = [0]
    for b in np.searchsorted(starts, np.arange(chunk_rows, n, chunk_rows)):
        if b < len(starts) and starts[b] > bounds[-1]:
            bounds.append(int(starts[b]))
    bounds.append(n)
    if verbose:
        print(f"[covis:{kind}] {n:,} prepared rows, {len(bounds) - 1} chunks, {n_parts} part(s)")

    xs, ys, ws = [], [], []
    for part in range(n_parts):
        acc: list[pd.Series] = []
        acc_rows = 0
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            k, w = _pairs_for_rows(prep, lo, hi, kind, cfg["time_window_s"], ts_min, ts_max, part, n_parts)
            if len(k) == 0:
                continue
            agg = pd.Series(w).groupby(k, sort=False).sum()
            acc.append(agg)
            acc_rows += len(agg)
            del k, w
            if acc_rows > reduce_rows:
                acc = [_reduce(acc)]
                acc_rows = len(acc[0])
        if not acc:
            continue
        total = _reduce(acc)
        del acc
        keys = total.index.to_numpy().astype(np.int64)
        vals = total.to_numpy().astype(np.float32)
        del total
        ax = (keys >> AID_BITS).astype(np.int32)
        ay = (keys & AID_MASK).astype(np.int32)
        del keys
        order = np.lexsort((-vals, ax))
        ax, ay, vals = ax[order], ay[order], vals[order]
        st, ln = session_boundaries(ax)
        rank = np.arange(len(ax)) - np.repeat(st, ln)
        keep = rank < cfg["topk"]
        xs.append(ax[keep]); ys.append(ay[keep]); ws.append(vals[keep])
        del ax, ay, vals, order, rank, keep
        gc.collect()
        if verbose:
            print(f"[covis:{kind}] part {part + 1}/{n_parts} done ({time.time() - t0:,.0f}s)")

    ax = np.concatenate(xs) if xs else np.array([], dtype=np.int32)
    ay = np.concatenate(ys) if ys else np.array([], dtype=np.int32)
    vw = np.concatenate(ws) if ws else np.array([], dtype=np.float32)
    order = np.lexsort((-vw, ax))
    ax, ay, vw = ax[order], ay[order], vw[order]
    indptr = np.zeros(n_items + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(ax, minlength=n_items))
    m = CoVisitationMatrix(kind, indptr, ay.astype(np.int32), vw.astype(np.float32))
    if verbose:
        print(f"[covis:{kind}] {m.nnz:,} non-zeros for {int((np.diff(indptr) > 0).sum()):,} products "
              f"in {time.time() - t0:,.0f}s")
    return m


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------
def _covis_source(seeds: pd.DataFrame, matrix: CoVisitationMatrix, name: str, per_source: int) -> pd.DataFrame:
    """Aggregate the neighbours of all seeds of each session for one matrix."""
    idx, nb, w, wn = matrix.explode(seeds["aid"].to_numpy())
    if len(nb) == 0:
        return pd.DataFrame(columns=["session", "aid"])
    df = pd.DataFrame({
        "session": seeds["session"].to_numpy()[idx],
        "aid": nb,
        "wn": wn,
        "rw": wn * seeds["si_recency_w"].to_numpy()[idx],
    })
    g = df.groupby(["session", "aid"], sort=False)
    out = g.agg(**{f"cv_{name}_cnt": ("wn", "size"), f"cv_{name}_w": ("wn", "sum"),
                   f"cv_{name}_rw": ("rw", "sum")}).reset_index()
    out = out.sort_values(["session", f"cv_{name}_rw", f"cv_{name}_cnt"], ascending=[True, False, False])
    out[f"cv_{name}_rank"] = out.groupby("session").cumcount().astype(np.int32)
    out = out[out[f"cv_{name}_rank"] < per_source]
    out[f"cv_{name}_cnt"] = out[f"cv_{name}_cnt"].astype(np.int32)
    for c in (f"cv_{name}_w", f"cv_{name}_rw"):
        out[c] = out[c].astype(np.float32)
    return out


def generate_candidates(si_f: pd.DataFrame, matrices: dict[str, CoVisitationMatrix],
                        max_history: int = MAX_HISTORY_ITEMS, per_source: int = CANDIDATES_PER_SOURCE,
                        max_history_candidates: int = 50) -> pd.DataFrame:
    """Candidate set of a group of sessions with co-visitation scores.

    Sources
    -------
    1. history  : products already seen in the session (up to 50 most recent);
    2. clicks / carts_orders co-visitation of the ``max_history`` most recent products;
    3. buy2buy co-visitation of the products carted / ordered in the session;
    4. ``last``  : clicks co-visitation of the very last product only.

    ``si_f`` is the session-item feature table of the sessions (see
    feature_engineering.session_item_features). Returns one row per
    (session, candidate) with ``cv_*`` features (0 when the source did not propose it).
    """
    hist = si_f.loc[si_f["si_recency_rank"] < max_history_candidates, ["session", "aid"]]
    seeds = si_f.loc[si_f["si_recency_rank"] < max_history, ["session", "aid", "si_recency_w"]]
    buy_seeds = si_f.loc[(si_f["si_carts"] + si_f["si_orders"]) > 0, ["session", "aid", "si_recency_w"]]
    last_seed = si_f.loc[si_f["si_recency_rank"] == 0, ["session", "aid", "si_recency_w"]]

    parts = [hist]
    if "clicks" in matrices:
        parts.append(_covis_source(seeds, matrices["clicks"], "clicks", per_source))
        parts.append(_covis_source(last_seed, matrices["clicks"], "last", per_source)
                     .drop(columns=["cv_last_cnt", "cv_last_rw"]))
    if "carts_orders" in matrices:
        parts.append(_covis_source(seeds, matrices["carts_orders"], "co", per_source))
    if "buy2buy" in matrices:
        parts.append(_covis_source(buy_seeds, matrices["buy2buy"], "b2b", per_source))

    cands = parts[0]
    for p in parts[1:]:
        cands = cands.merge(p, on=["session", "aid"], how="outer")
    for c in cands.columns:
        if c.startswith("cv_"):
            fill = 999 if c.endswith("_rank") else 0
            cands[c] = cands[c].fillna(fill).astype(np.float32)
    cands["session"] = cands["session"].astype(np.int32)
    cands["aid"] = cands["aid"].astype(np.int32)
    return cands.sort_values(["session", "aid"]).reset_index(drop=True)


def iter_session_chunks(sessions: np.ndarray, chunk_sessions: int):
    """Yield arrays of session ids of size ``chunk_sessions``."""
    sessions = np.sort(np.asarray(sessions))
    for i in range(0, len(sessions), chunk_sessions):
        yield sessions[i:i + chunk_sessions]


def add_labels(cands: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Add binary targets ``y_clicks``, ``y_carts``, ``y_orders`` from long labels."""
    out = cands
    for k, name in enumerate(["clicks", "carts", "orders"]):
        lab = labels.loc[labels["type"] == k, ["session", "aid"]].drop_duplicates()
        lab = lab.assign(**{f"y_{name}": np.int8(1)})
        out = out.merge(lab, on=["session", "aid"], how="left")
        out[f"y_{name}"] = out[f"y_{name}"].fillna(0).astype(np.int8)
    return out


def build_ranking_table(sessions: np.ndarray, feats: dict[str, pd.DataFrame],
                        matrices: dict[str, CoVisitationMatrix], labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Candidates + all features (+ labels if given) for a group of sessions.

    ``feats`` holds the tables produced by Notebook 02: ``session``, ``session_item``,
    ``item_long`` and ``item_week``.
    """
    si = feats["session_item"]
    si = si[si["session"].isin(sessions)]
    sf = feats["session"]
    sf = sf[sf["session"].isin(sessions)]
    cands = generate_candidates(si, matrices)
    table = attach_features(cands, sf, si, feats["item_long"], feats["item_week"])
    if labels is not None:
        table = add_labels(table, labels[labels["session"].isin(sessions)])
    return table
