"""Global configuration for the OTTO multi-objective recommender project.

All notebooks import their constants from here so that the four notebooks stay
consistent (same seed, same type encoding, same hyper-parameters).

Run modes
---------
The run mode is read from the environment variable ``OTTO_RUN_MODE`` or can be
changed in the first cell of each notebook with ``config.set_run_mode(...)``.

* ``"debug"`` : keeps ~5 % of the TRAIN sessions (deterministic hash sampling) and
  a small validation sample. Runs end-to-end in a few minutes on Kaggle CPU and is
  meant to check that the pipeline works before launching the full run.
* ``"full"``  : uses every train session. This is the mode used for the reported
  results and for the final submission. Test sessions are NEVER sampled (the
  submission needs a prediction for every test session).
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Event type encoding (stored as int8 to save memory)
# ---------------------------------------------------------------------------
TYPE_MAP = {"clicks": 0, "carts": 1, "orders": 2}
TYPE_NAMES = ["clicks", "carts", "orders"]
TARGETS = TYPE_NAMES  # the three prediction objectives

# Official competition metric weights
METRIC_WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
TOP_K = 20  # number of recommendations per session and per objective

# Type weights used to score interactions inside a session and in the
# "carts-orders" co-visitation matrix (a cart is a stronger signal than a click).
TYPE_WEIGHTS = {0: 1.0, 1: 6.0, 2: 3.0}

# Largest article id in OTTO is 1 855 602 < 2**21, so a pair (aid_x, aid_y)
# can be packed into one int64 key: key = aid_x << 21 | aid_y
AID_BITS = 21

# ---------------------------------------------------------------------------
# Validation split (simulation of the official truncated test sessions)
# ---------------------------------------------------------------------------
VALID_DAYS = 7  # last week of train is used to create validation sessions

# ---------------------------------------------------------------------------
# Co-visitation matrices
# ---------------------------------------------------------------------------
COVIS_CONFIG = {
    # time-weighted: pairs of any type, within 24h, weight grows linearly with time
    "clicks": {"time_window_s": 24 * 3600, "topk": 20, "only_buys": False},
    # type-weighted: weight = TYPE_WEIGHTS[type of aid_y]
    "carts_orders": {"time_window_s": 24 * 3600, "topk": 20, "only_buys": False},
    # buy-to-buy: only carts/orders events, within 14 days, weight 1
    "buy2buy": {"time_window_s": 14 * 24 * 3600, "topk": 20, "only_buys": True},
}
COVIS_MAX_TAIL = 30  # only the last 30 distinct items of each session form pairs

# ---------------------------------------------------------------------------
# Candidate generation / ranking
# ---------------------------------------------------------------------------
MAX_HISTORY_ITEMS = 30     # most recent distinct history items used as seeds
CANDIDATES_PER_SOURCE = 40  # top-N co-visitation candidates kept per matrix
NEG_PER_SESSION = 20        # negatives sampled per positive session for training

LGBM_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambdarank_truncation_level": 25,
    "n_estimators": 300,
    "verbose": -1,
}

# ---------------------------------------------------------------------------
# Run-mode dependent settings
# ---------------------------------------------------------------------------
RUN_MODES = {
    # fraction of TRAIN sessions kept when converting train.jsonl
    # fraction of last-week sessions used as validation sessions
    # number of product partitions used to build co-visitation matrices (memory control)
    "debug": {"train_session_fraction": 0.05, "valid_session_fraction": 0.5,
              "chunk_sessions": 200_000, "candidate_chunk_sessions": 50_000, "covis_parts": 2},
    "full": {"train_session_fraction": 1.0, "valid_session_fraction": 0.2,
             "chunk_sessions": 500_000, "candidate_chunk_sessions": 100_000, "covis_parts": 8},
}

RUN_MODE = os.environ.get("OTTO_RUN_MODE", "full")


def set_run_mode(mode: str) -> dict:
    """Select ``"debug"`` or ``"full"`` and return the corresponding settings."""
    global RUN_MODE
    if mode not in RUN_MODES:
        raise ValueError(f"Unknown run mode {mode!r}; choose one of {list(RUN_MODES)}")
    RUN_MODE = mode
    return RUN_MODES[mode]


def mode_settings() -> dict:
    return RUN_MODES[RUN_MODE]
