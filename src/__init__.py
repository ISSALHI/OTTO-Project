"""OTTO Multi-Objective Recommender System - reusable project package.

Modules
-------
config               Global constants, run modes and hyper-parameters.
utils                Paths (Kaggle / local), timers, memory monitoring, seeding.
data_loader          Streaming JSONL -> Parquet conversion and memory-efficient loading.
preprocessing        Sorting, de-duplication, truncated-session validation split.
feature_engineering  Session, item and session-item features (leakage-free).
candidate_generation Co-visitation matrices (CSR) and vectorised candidate generation.
recommender_models   Popularity, session-based, co-visitation heuristic, LightGBM ranker, optional GRU.
evaluation           Official Recall@20 / Weighted Recall@20 metric and submission utilities.
"""

__version__ = "1.0.0"
