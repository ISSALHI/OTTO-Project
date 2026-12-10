r"""Official OTTO metric, top-k extraction and submission utilities.

Metric
------
For every objective t in {clicks, carts, orders} and every session s with a
non-empty ground truth G_t(s), let P_t(s) be the list of (at most) 20 predicted
products. The official Recall@20 is a *micro* average:

.. math::

    R_t = \frac{\sum_s |P_t(s) \cap G_t(s)|}{\sum_s \min(20, |G_t(s)|)}

* clicks : G is a single product (the next click), so R_clicks is the share
  of sessions whose next click is in the 20 predictions (hit rate);
* carts / orders : G is a set; the denominator is capped at 20 so that a
  perfect list of 20 products always obtains recall 1.

Sessions without ground truth for a type do not enter that type's average.
The final score is the weighted average

.. math::

    \text{score} = 0.10\,R_{clicks} + 0.30\,R_{carts} + 0.60\,R_{orders}
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import METRIC_WEIGHTS, TOP_K, TYPE_MAP

PredDict = dict  # {"clicks": DataFrame(session, aid, rank), "carts": ..., "orders": ...}


# ---------------------------------------------------------------------------
# Top-k extraction
# ---------------------------------------------------------------------------
def topk_from_scores(df: pd.DataFrame, score_col: str, k: int = TOP_K) -> pd.DataFrame:
    """Keep the ``k`` highest-scored candidates of each session -> (session, aid, rank)."""
    out = df[["session", "aid", score_col]].sort_values(["session", score_col], ascending=[True, False])
    out = out.drop_duplicates(["session", "aid"])
    out["rank"] = out.groupby("session").cumcount().astype(np.int16)
    return out.loc[out["rank"] < k, ["session", "aid", "rank"]].reset_index(drop=True)


def fill_with_fallback(preds: pd.DataFrame, sessions: np.ndarray, fallback: np.ndarray,
                       k: int = TOP_K) -> pd.DataFrame:
    """Complete every session up to ``k`` products with a fallback list.

    Sessions without any candidate (or with fewer than ``k``) receive the most
    popular products that are not already recommended. Sessions missing from
    ``preds`` are added. ``fallback`` should contain at least ``2k`` products.
    """
    sessions = np.asarray(sessions)
    counts = preds.groupby("session").size()
    n_have = counts.reindex(sessions, fill_value=0).to_numpy()
    need = sessions[n_have < k]
    if len(need) == 0:
        return preds.sort_values(["session", "rank"]).reset_index(drop=True)
    fb = np.asarray(fallback)[: 2 * k]
    fill = pd.DataFrame({
        "session": np.repeat(need, len(fb)).astype(np.int32),
        "aid": np.tile(fb, len(need)).astype(np.int32),
        "rank": np.tile(np.arange(len(fb)) + 1000, len(need)).astype(np.int16),
    })
    part = preds[preds["session"].isin(need)]
    merged = pd.concat([part, fill], ignore_index=True).sort_values(["session", "rank"], kind="stable")
    merged = merged.drop_duplicates(["session", "aid"])
    merged["rank"] = merged.groupby("session").cumcount().astype(np.int16)
    merged = merged[merged["rank"] < k]
    rest = preds[~preds["session"].isin(need)]
    return pd.concat([rest, merged], ignore_index=True).sort_values(["session", "rank"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------
def recall_at_k(preds: pd.DataFrame, labels: pd.DataFrame, target: str, k: int = TOP_K) -> dict:
    """Official Recall@k for one objective.

    preds  : DataFrame(session, aid, rank) for that objective.
    labels : long ground truth DataFrame(session, type, aid) (all objectives).
    """
    gt = labels.loc[labels["type"] == TYPE_MAP[target], ["session", "aid"]].drop_duplicates()
    if len(gt) == 0:
        return {"target": target, "recall": float("nan"), "hits": 0, "denominator": 0, "sessions": 0}
    denom = gt.groupby("session").size().clip(upper=k)
    p = preds.loc[preds["rank"] < k, ["session", "aid"]].drop_duplicates()
    hits = p.merge(gt, on=["session", "aid"], how="inner").groupby("session").size()
    hits = hits.reindex(denom.index, fill_value=0).clip(upper=denom)
    return {"target": target, "recall": float(hits.sum() / denom.sum()), "hits": int(hits.sum()),
            "denominator": int(denom.sum()), "sessions": int(len(denom))}


def evaluate(preds: PredDict, labels: pd.DataFrame, k: int = TOP_K) -> dict:
    """Recall@k for every objective and the official weighted score."""
    out = {}
    score = 0.0
    for target, w in METRIC_WEIGHTS.items():
        r = recall_at_k(preds[target], labels, target, k)
        out[f"recall_{target}"] = r["recall"]
        out[f"sessions_{target}"] = r["sessions"]
        score += w * r["recall"]
    out["weighted_recall@20"] = score
    return out


def candidate_recall(cands: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Upper bound of each Recall@20 reachable by re-ranking the candidate set.

    A ground-truth product absent from the candidates can never be recommended
    by the ranker; this measures the quality of the candidate generation step.
    """
    out = {}
    pairs = cands[["session", "aid"]].drop_duplicates()
    for target in METRIC_WEIGHTS:
        gt = labels.loc[labels["type"] == TYPE_MAP[target], ["session", "aid"]].drop_duplicates()
        gt = gt[gt["session"].isin(pairs["session"].unique())]
        denom = gt.groupby("session").size().clip(upper=TOP_K)
        hits = pairs.merge(gt, on=["session", "aid"]).groupby("session").size()
        hits = hits.reindex(denom.index, fill_value=0).clip(upper=denom)
        out[f"max_recall_{target}"] = float(hits.sum() / max(denom.sum(), 1))
    out["max_weighted_recall@20"] = sum(METRIC_WEIGHTS[t] * out[f"max_recall_{t}"] for t in METRIC_WEIGHTS)
    return out


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------
def _labels_strings(preds: pd.DataFrame, k: int) -> pd.Series:
    preds = preds.sort_values(["session", "rank"])
    counts = preds.groupby("session").size()
    if len(counts) and (counts == k).all():  # fast path: rectangular array
        arr = preds["aid"].to_numpy().astype(str).reshape(-1, k)
        return pd.Series([" ".join(r) for r in arr], index=counts.index)
    return preds.assign(aid=preds["aid"].astype(str)).groupby("session")["aid"].agg(" ".join)


def make_submission(preds: PredDict, path: str | Path, k: int = TOP_K) -> pd.DataFrame:
    """Write ``session_type,labels`` rows (3 per session) to ``path``."""
    frames = []
    for target in ["clicks", "carts", "orders"]:
        lab = _labels_strings(preds[target], k)
        frames.append(pd.DataFrame({"session_type": lab.index.astype(str) + f"_{target}",
                                    "labels": lab.to_numpy()}))
    sub = pd.concat(frames, ignore_index=True)
    sub.to_csv(path, index=False)
    return sub


def validate_submission(path: str | Path, test_sessions: np.ndarray,
                        sample_submission: str | Path | None = None, k: int = TOP_K) -> dict:
    """Run every format check required by the competition. Raises on failure."""
    sub = pd.read_csv(path, dtype={"session_type": str, "labels": str}, keep_default_na=False)
    checks = {}
    checks["columns == ['session_type', 'labels']"] = list(sub.columns) == ["session_type", "labels"]
    n_sessions = len(np.unique(test_sessions))
    checks[f"rows == 3 x {n_sessions:,} sessions"] = len(sub) == 3 * n_sessions
    pattern = re.compile(r"^\d+_(clicks|carts|orders)$")
    checks["session_type format"] = bool(sub["session_type"].map(lambda x: bool(pattern.match(x))).all())
    checks["no duplicated session_type"] = not sub["session_type"].duplicated().any()
    sess = sub["session_type"].str.rsplit("_", n=1).str[0].astype(np.int64)
    checks["sessions == test sessions"] = set(np.unique(sess)) == set(np.unique(test_sessions).astype(np.int64))
    tokens = sub["labels"].str.split(" ")
    checks["no missing labels"] = bool((sub["labels"].str.len() > 0).all())
    checks[f"at most {k} predictions per row"] = bool((tokens.str.len() <= k).all())
    checks["product ids are integers"] = bool(tokens.map(lambda t: all(x.isdigit() for x in t)).all())
    checks["no duplicate product in a row"] = bool(tokens.map(lambda t: len(t) == len(set(t))).all())
    if sample_submission is not None:
        sample = pd.read_csv(sample_submission, dtype=str, keep_default_na=False)
        checks["same columns as sample_submission"] = list(sample.columns) == list(sub.columns)
        checks["same session_type set as sample_submission"] = set(sample["session_type"]) == set(sub["session_type"])
    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    if failed:
        raise AssertionError(f"Submission checks failed: {failed}")
    return checks


# ---------------------------------------------------------------------------
# Unit test of the metric on a hand-made example
# ---------------------------------------------------------------------------
def self_test() -> None:
    """Check the metric on a small example whose result is computed by hand."""
    labels = pd.DataFrame({
        "session": [1, 1, 1, 2, 2, 2],
        "type":    [0, 1, 2, 0, 1, 1],
        "aid":     [10, 20, 30, 40, 50, 60],
    })
    preds = {
        "clicks": pd.DataFrame({"session": [1, 2], "aid": [10, 99], "rank": [0, 0]}),      # 1 hit / 2
        "carts": pd.DataFrame({"session": [1, 2, 2], "aid": [20, 50, 7], "rank": [0, 0, 1]}),  # (1 + 1) / (1 + 2)
        "orders": pd.DataFrame({"session": [1], "aid": [31], "rank": [0]}),                  # 0 / 1
    }
    res = evaluate(preds, labels)
    assert abs(res["recall_clicks"] - 0.5) < 1e-9
    assert abs(res["recall_carts"] - 2 / 3) < 1e-9
    assert abs(res["recall_orders"] - 0.0) < 1e-9
    assert abs(res["weighted_recall@20"] - (0.1 * 0.5 + 0.3 * 2 / 3)) < 1e-9
    # denominator capped at 20: 25 carted products, 20 correct predictions -> recall 1
    lab2 = pd.DataFrame({"session": 5, "type": 1, "aid": np.arange(25)})
    pr2 = pd.DataFrame({"session": 5, "aid": np.arange(20), "rank": np.arange(20)})
    assert recall_at_k(pr2, lab2, "carts")["recall"] == 1.0
    print("evaluation.self_test: all metric checks passed")
