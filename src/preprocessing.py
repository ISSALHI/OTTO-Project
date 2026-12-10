"""Pre-processing: ordering, session positions and the validation protocol.

Validation protocol (re-implementation of the official OTTO test-set creation)
-----------------------------------------------------------------------------
The official test set contains sessions of the week *following* the training
period, truncated at a random position. We reproduce this inside train.jsonl:

1. ``split_ts = max(ts) - 7 days``.
2. *Train part*: sessions that started before ``split_ts``, trimmed to their
   events before ``split_ts`` (no event of the validation week is visible).
3. *Validation sessions*: sessions that started after ``split_ts`` and contain
   at least 2 events (otherwise nothing can be predicted).
4. Each validation session of length ``n`` is cut at a random position
   ``c ~ U{1, ..., n-1}``: events ``[0, c)`` are the observed *history*,
   events ``[c, n)`` are the *future*.
5. Ground truth from the future (official definition):
   * clicks : the **first** click after the cut (one item),
   * carts  : the **set** of items added to the cart after the cut,
   * orders : the **set** of items ordered after the cut.

Leakage guarantees: features and co-visitation statistics are computed only
from the train part and from the *history* parts; the future part is used only
to build labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SEED, VALID_DAYS

DAY = 24 * 3600


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def is_sorted(df: pd.DataFrame) -> bool:
    """True if events are sorted by (session, ts)."""
    s = df["session"].to_numpy()
    t = df["ts"].to_numpy()
    if len(s) < 2:
        return True
    ds = np.diff(s.astype(np.int64))
    if (ds < 0).any():
        return False
    same = ds == 0
    return bool((np.diff(t.astype(np.int64))[same] >= 0).all())


def sort_events(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by session then timestamp (stable: keeps the file order for ties)."""
    if is_sorted(df):
        return df.reset_index(drop=True)
    return df.sort_values(["session", "ts"], kind="stable").reset_index(drop=True)


def session_boundaries(sessions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of each session in a session-sorted array."""
    n = len(sessions)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    change = np.flatnonzero(sessions[1:] != sessions[:-1]) + 1
    starts = np.concatenate([[0], change]).astype(np.int64)
    lengths = np.diff(np.concatenate([starts, [n]])).astype(np.int64)
    return starts, lengths


def add_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``pos`` (0-based position), ``pos_from_end`` (0 = last event) and ``session_len``."""
    starts, lengths = session_boundaries(df["session"].to_numpy())
    idx = np.arange(len(df), dtype=np.int64)
    rep_start = np.repeat(starts, lengths)
    rep_len = np.repeat(lengths, lengths)
    df = df.copy()
    df["pos"] = (idx - rep_start).astype(np.int32)
    df["session_len"] = rep_len.astype(np.int32)
    df["pos_from_end"] = (rep_len - 1 - (idx - rep_start)).astype(np.int32)
    return df


def duplicate_report(df: pd.DataFrame) -> dict:
    """Number of exact duplicate events (same session, aid, ts and type)."""
    n_dup = int(df.duplicated(["session", "aid", "ts", "type"]).sum())
    return {"exact_duplicates": n_dup, "share": n_dup / max(len(df), 1)}


# ---------------------------------------------------------------------------
# Validation split
# ---------------------------------------------------------------------------
def train_part_mask(df: pd.DataFrame, split_ts: int) -> np.ndarray:
    """Events kept in the *train part*: sessions started before ``split_ts``, events before it."""
    s = df["session"].to_numpy()
    t = df["ts"].to_numpy()
    starts, lengths = session_boundaries(s)
    first_ts = np.repeat(t[starts], lengths)
    return (first_ts < split_ts) & (t < split_ts)


def truncate_sessions(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly truncate each session (length >= 2) into history and future.

    Returns ``(history, future)``. Sessions of length 1 are dropped.
    """
    df = df.reset_index(drop=True)
    s = df["session"].to_numpy()
    starts, lengths = session_boundaries(s)
    keep_sess = lengths >= 2
    rng = np.random.default_rng(seed)
    # cut in [1, n-1]  (history has >= 1 event, future has >= 1 event)
    cut = np.zeros(len(lengths), dtype=np.int64)
    cut[keep_sess] = rng.integers(1, lengths[keep_sess])
    pos = np.arange(len(df), dtype=np.int64) - np.repeat(starts, lengths)
    cut_rep = np.repeat(cut, lengths)
    valid_rep = np.repeat(keep_sess, lengths)
    hist = df[valid_rep & (pos < cut_rep)].reset_index(drop=True)
    future = df[valid_rep & (pos >= cut_rep)].reset_index(drop=True)
    return hist, future


def labels_from_future(future: pd.DataFrame) -> pd.DataFrame:
    """Official ground truth from the future part of truncated sessions.

    Returns a long DataFrame ``(session, type, aid)``:
    one row for the next click, and one row per distinct carted / ordered item.
    """
    clicks = future[future["type"] == 0].drop_duplicates("session", keep="first")
    carts = future[future["type"] == 1].drop_duplicates(["session", "aid"])
    orders = future[future["type"] == 2].drop_duplicates(["session", "aid"])
    labels = pd.concat([clicks, carts, orders], ignore_index=True)[["session", "type", "aid"]]
    return labels.sort_values(["session", "type"], kind="stable").reset_index(drop=True)


def make_validation_split(train_df: pd.DataFrame, valid_days: int = VALID_DAYS,
                          valid_session_fraction: float = 0.2, seed: int = SEED) -> dict:
    """Create the local validation set from ``train_df`` (sorted by session, ts).

    Returns a dict with:
        split_ts         : int, first timestamp of the validation week
        train_mask       : boolean mask of the train part (avoid copying 170 M rows)
        valid_hist_all   : histories of ALL truncated validation-week sessions
                           (observed data, used for co-visitation / recent popularity,
                           exactly like test histories are used at submission time)
        valid_sessions   : sampled sessions used for evaluation / ranker training
        valid_labels     : ground truth (session, type, aid) of the sampled sessions
        info             : summary statistics
    """
    max_ts = int(train_df["ts"].max())
    split_ts = max_ts - valid_days * DAY
    s = train_df["session"].to_numpy()
    t = train_df["ts"].to_numpy()
    starts, lengths = session_boundaries(s)
    first_ts_rep = np.repeat(t[starts], lengths)

    train_mask = (first_ts_rep < split_ts) & (t < split_ts)
    week_mask = first_ts_rep >= split_ts
    week_events = train_df[week_mask]

    hist_all, future_all = truncate_sessions(week_events, seed=seed)

    candidate_sessions = np.unique(hist_all["session"].to_numpy())
    rng = np.random.default_rng(seed + 1)
    n_keep = int(round(len(candidate_sessions) * valid_session_fraction))
    valid_sessions = np.sort(rng.choice(candidate_sessions, size=n_keep, replace=False)).astype(np.int32)

    future = future_all[future_all["session"].isin(valid_sessions)]
    labels = labels_from_future(future)

    info = {
        "max_ts": max_ts,
        "split_ts": split_ts,
        "train_part_events": int(train_mask.sum()),
        "train_part_sessions": int(train_df.loc[train_mask, "session"].nunique()),
        "validation_week_sessions": int(len(np.unique(week_events["session"].to_numpy()))),
        "truncated_sessions (len>=2)": int(len(candidate_sessions)),
        "evaluation_sessions": int(len(valid_sessions)),
        "label_rows": {k: int((labels["type"] == i).sum()) for i, k in enumerate(["clicks", "carts", "orders"])},
    }
    return {"split_ts": split_ts, "train_mask": train_mask, "valid_hist_all": hist_all,
            "valid_sessions": valid_sessions, "valid_labels": labels, "info": info}


def split_sessions(sessions: np.ndarray, fraction: float = 0.5, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Random reproducible split of session ids into two disjoint groups.

    Used to separate validation sessions into *ranker-training* sessions and
    *evaluation* sessions, so that every model is compared on sessions that
    were never used for training.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.asarray(sessions))
    n_first = int(len(perm) * fraction)
    return np.sort(perm[:n_first]), np.sort(perm[n_first:])
