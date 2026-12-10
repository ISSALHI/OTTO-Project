"""Feature engineering for the learning-to-rank stage.

Three families of features are produced. They are all computed from
*observed* data only (train part + session histories), never from the
future part of a truncated session, which prevents label leakage.

Session features  (prefix ``s_``)  - describe the current session as a whole.
Item features     (prefix ``it_`` = long-term window, ``itw_`` = current week
                   histories)       - describe the global popularity of a product.
Session-item      (prefix ``si_``) - describe the relation between the session and
                   one product it has already interacted with.

All aggregations are vectorised (NumPy / pandas group-by); float features are
stored as float32 and counts as int32 to limit memory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TYPE_WEIGHTS
from .preprocessing import add_positions, session_boundaries

DAY = 24 * 3600


# ---------------------------------------------------------------------------
# Time features
# ---------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame, tz: str = "Europe/Berlin") -> pd.DataFrame:
    """Add calendar features. OTTO is a German shop, so local time is Berlin time."""
    dt = pd.to_datetime(df["ts"].astype("int64"), unit="s", utc=True).dt.tz_convert(tz)
    out = df.copy()
    out["date"] = dt.dt.date
    out["hour"] = dt.dt.hour.astype("int8")
    out["dayofweek"] = dt.dt.dayofweek.astype("int8")
    return out


def recency_weights(pos: np.ndarray, session_len: np.ndarray) -> np.ndarray:
    """Logarithmically increasing weight of an event inside its session.

    ``w = 2 ** (0.1 + 0.9 * pos / (n - 1)) - 1``  goes from ~0.07 (first event)
    to 1.0 (last event); a session with one event gets weight 1.
    Recent events are much more informative of the next action.
    """
    n = session_len.astype(np.float32)
    frac = np.where(n > 1, pos.astype(np.float32) / np.maximum(n - 1, 1), 1.0)
    return (np.power(2.0, 0.1 + 0.9 * frac) - 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Session features
# ---------------------------------------------------------------------------
def session_features(hist: pd.DataFrame) -> pd.DataFrame:
    """One row per session (history must be sorted by session, ts).

    s_n_events        number of observed events (session activity)
    s_n_clicks/carts/orders  composition of the session (buying intent)
    s_n_unique_aids   breadth of exploration
    s_duration        time between first and last event (seconds)
    s_last_gap        time between the last two events: "time since previous event"
                      at the moment of prediction (0 for one-event sessions)
    s_mean_gap        average time between consecutive events
    s_last_type       type of the last observed event
    s_last_hour       local hour of the last event
    s_repeat_ratio    1 - unique/events: how much the user re-visits products
    """
    s = hist["session"].to_numpy()
    t = hist["ts"].to_numpy().astype(np.int64)
    typ = hist["type"].to_numpy()
    starts, lengths = session_boundaries(s)
    ends = starts + lengths - 1

    counts = np.zeros((len(starts), 3), dtype=np.int32)
    sess_idx = np.repeat(np.arange(len(starts)), lengths)
    for k in range(3):
        counts[:, k] = np.bincount(sess_idx[typ == k], minlength=len(starts))

    n_unique = hist.groupby("session", sort=True)["aid"].nunique().to_numpy()
    prev_ts = np.where(lengths > 1, t[np.maximum(ends - 1, 0)], t[ends])
    duration = t[ends] - t[starts]
    last_hour = pd.to_datetime(t[ends], unit="s", utc=True).tz_convert("Europe/Berlin").hour

    out = pd.DataFrame({
        "session": s[starts].astype(np.int32),
        "s_n_events": lengths.astype(np.int32),
        "s_n_clicks": counts[:, 0],
        "s_n_carts": counts[:, 1],
        "s_n_orders": counts[:, 2],
        "s_n_unique_aids": n_unique.astype(np.int32),
        "s_duration": duration.astype(np.float32),
        "s_last_gap": (t[ends] - prev_ts).astype(np.float32),
        "s_mean_gap": (duration / np.maximum(lengths - 1, 1)).astype(np.float32),
        "s_last_type": typ[ends].astype(np.int8),
        "s_last_hour": np.asarray(last_hour, dtype=np.int8),
        "s_end_ts": t[ends].astype(np.int32),  # reference time, not used as a model feature
    })
    out["s_repeat_ratio"] = (1 - out["s_n_unique_aids"] / out["s_n_events"]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Item features
# ---------------------------------------------------------------------------
def item_features(events: pd.DataFrame, prefix: str = "it_", ref_ts: int | None = None,
                  window_days: float | None = None) -> pd.DataFrame:
    """One row per product seen in ``events``.

    {p}clicks / carts / orders   interaction frequencies (popularity per objective),
                                 expressed PER DAY when ``window_days`` is given so that
                                 windows of different lengths (3 weeks for validation,
                                 4 weeks for the submission) produce comparable features
    {p}n_sessions                number of distinct sessions (reach, per day if window_days)
    {p}cart_rate, {p}order_rate  smoothed conversion rates  (carts+1)/(clicks+20) ...
    {p}recency_days              days between the last interaction and ``ref_ts``
    {p}pop_rank_<type>           popularity rank (0 = most popular)
    """
    aid = events["aid"].to_numpy()
    typ = events["type"].to_numpy()
    n_items = int(aid.max()) + 1 if len(aid) else 1
    cnt = np.zeros((n_items, 3), dtype=np.int64)
    for k in range(3):
        cnt[:, k] = np.bincount(aid[typ == k], minlength=n_items)

    key = events["session"].to_numpy().astype(np.int64) * n_items + aid
    uniq_aid = (pd.unique(key) % n_items).astype(np.int64)
    n_sess = np.bincount(uniq_aid, minlength=n_items)
    del key, uniq_aid

    last_ts = pd.Series(events["ts"].to_numpy()).groupby(aid).max()
    present = np.flatnonzero(cnt.sum(1) > 0)
    ref_ts = int(events["ts"].max()) if ref_ts is None else ref_ts

    out = pd.DataFrame({"aid": present.astype(np.int32)})
    for k, name in enumerate(["clicks", "carts", "orders"]):
        out[f"{prefix}{name}"] = cnt[present, k].astype(np.int32)
    out[f"{prefix}n_sessions"] = n_sess[present].astype(np.int32)
    out[f"{prefix}cart_rate"] = ((out[f"{prefix}carts"] + 1) / (out[f"{prefix}clicks"] + 20)).astype(np.float32)
    out[f"{prefix}order_rate"] = ((out[f"{prefix}orders"] + 1) / (out[f"{prefix}clicks"] + 20)).astype(np.float32)
    out[f"{prefix}recency_days"] = ((ref_ts - last_ts.reindex(present).to_numpy()) / DAY).astype(np.float32)
    for name in ["clicks", "carts", "orders"]:
        out[f"{prefix}pop_rank_{name}"] = out[f"{prefix}{name}"].rank(ascending=False, method="first").astype(np.int32) - 1
    if window_days:
        for name in ["clicks", "carts", "orders", "n_sessions"]:
            out[f"{prefix}{name}"] = (out[f"{prefix}{name}"] / window_days).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Session-item features
# ---------------------------------------------------------------------------
def session_item_features(hist: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, product) pair present in the history.

    si_clicks / si_carts / si_orders   how often the user interacted with the product
    si_n                                total interactions (repeated interest)
    si_recency_w                        sum of recency weights (recent & repeated -> high)
    si_type_recency_w                   sum of recency * type weight (carts count 6x)
    si_last_pos_from_end                0 if the product is the very last event
    si_first_pos                        position of the first interaction
    si_time_since_last                  seconds between last interaction and session end
    si_recency_rank                     rank of the product by recency inside the session
    """
    h = add_positions(hist)
    w = recency_weights(h["pos"].to_numpy(), h["session_len"].to_numpy())
    tw = np.array([TYPE_WEIGHTS[k] for k in range(3)], dtype=np.float32)
    typ = h["type"].to_numpy()
    starts, lengths = session_boundaries(h["session"].to_numpy())
    end_ts = np.repeat(h["ts"].to_numpy()[starts + lengths - 1], lengths)

    tmp = pd.DataFrame({
        "session": h["session"].to_numpy(),
        "aid": h["aid"].to_numpy(),
        "c": (typ == 0).astype(np.int16),
        "ca": (typ == 1).astype(np.int16),
        "o": (typ == 2).astype(np.int16),
        "w": w,
        "tw": w * tw[typ],
        "pfe": h["pos_from_end"].to_numpy(),
        "pos": h["pos"].to_numpy(),
        "tsl": (end_ts - h["ts"].to_numpy()).astype(np.int32),
    })
    g = tmp.groupby(["session", "aid"], sort=False)
    out = g.agg(si_clicks=("c", "sum"), si_carts=("ca", "sum"), si_orders=("o", "sum"),
                si_recency_w=("w", "sum"), si_type_recency_w=("tw", "sum"),
                si_last_pos_from_end=("pfe", "min"), si_first_pos=("pos", "min"),
                si_time_since_last=("tsl", "min")).reset_index()
    out["si_n"] = (out["si_clicks"] + out["si_carts"] + out["si_orders"]).astype(np.int32)
    out["si_recency_rank"] = out.groupby("session")["si_last_pos_from_end"].rank(method="first").astype(np.int32) - 1
    for c in ["si_clicks", "si_carts", "si_orders"]:
        out[c] = out[c].astype(np.int32)
    for c in ["si_recency_w", "si_type_recency_w", "si_time_since_last"]:
        out[c] = out[c].astype(np.float32)
    out["session"] = out["session"].astype(np.int32)
    out["aid"] = out["aid"].astype(np.int32)
    return out


# ---------------------------------------------------------------------------
# Assembling the ranking matrix
# ---------------------------------------------------------------------------
SI_FILL = {"si_last_pos_from_end": 999, "si_first_pos": 999, "si_time_since_last": 1e7, "si_recency_rank": 999}


def attach_features(cands: pd.DataFrame, sess_f: pd.DataFrame, si_f: pd.DataFrame,
                    item_long: pd.DataFrame, item_week: pd.DataFrame) -> pd.DataFrame:
    """Left-join every feature family onto the candidate table ``(session, aid, ...)``.

    Missing values receive a neutral value: 0 for counts/scores, a large value
    for "distance" features (product never seen in the session / never seen).
    """
    df = cands.merge(si_f, on=["session", "aid"], how="left")
    df["si_in_history"] = df["si_n"].notna().astype(np.int8)
    for c in si_f.columns:
        if c in ("session", "aid"):
            continue
        df[c] = df[c].fillna(SI_FILL.get(c, 0)).astype(np.float32)
    df = df.merge(sess_f.drop(columns=["s_end_ts"], errors="ignore"), on="session", how="left")
    for item_f in (item_long, item_week):
        df = df.merge(item_f, on="aid", how="left")
        for c in item_f.columns:
            if c == "aid":
                continue
            fill = 999.0 if ("recency" in c) else (1e7 if "pop_rank" in c else 0.0)
            df[c] = df[c].fillna(fill).astype(np.float32)
    return df
