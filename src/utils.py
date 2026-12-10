"""Utilities: Kaggle/local path resolution, timing, memory monitoring, seeding.

Kaggle execution model
----------------------
Each Kaggle notebook writes to its own ``/kaggle/working`` directory. To chain the
four notebooks, the output of a notebook is attached to the next one with
*Add Input -> Your Work (Notebooks)*. It then appears somewhere below
``/kaggle/input``. :func:`find_artifact` therefore looks first in the current
working directory and then (recursively, limited depth) in ``/kaggle/input``.

Environment variables (only needed outside Kaggle):
    OTTO_DATA_DIR   directory containing train.jsonl / test.jsonl / sample_submission.csv
    OTTO_WORK_DIR   writable working directory (default /kaggle/working or ./working)
    OTTO_INPUT_ROOT read-only input root (default /kaggle/input)
"""
from __future__ import annotations

import gc
import glob
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def input_root() -> Path:
    return Path(os.environ.get("OTTO_INPUT_ROOT", "/kaggle/input"))


def work_dir() -> Path:
    """Writable directory where artifacts and the submission are saved."""
    env = os.environ.get("OTTO_WORK_DIR")
    if env:
        path = Path(env)
    elif Path("/kaggle/working").exists():
        path = Path("/kaggle/working")
    else:
        path = PROJECT_ROOT / "working"
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifacts_dir(*parts: str) -> Path:
    """``<work_dir>/artifacts/<parts>`` (created if needed)."""
    path = work_dir().joinpath("artifacts", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def tmp_dir(*parts: str) -> Path:
    """Scratch space for large intermediate files that must NOT be saved as notebook output."""
    path = Path(os.environ.get("OTTO_TMP_DIR", "/tmp/otto")).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir() -> Path:
    path = work_dir() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _search_input(relative: str, max_depth: int = 5) -> list[Path]:
    root = input_root()
    hits: list[Path] = []
    if not root.exists():
        return hits
    for depth in range(0, max_depth + 1):
        pattern = str(root.joinpath(*(["*"] * depth), relative))
        hits.extend(Path(p) for p in glob.glob(pattern))
        if hits:
            break
    return hits


def find_competition_files() -> dict[str, Path]:
    """Locate ``train.jsonl``, ``test.jsonl`` and ``sample_submission.csv``.

    Raises a FileNotFoundError with instructions if the competition data is not
    attached to the notebook.
    """
    names = ["train.jsonl", "test.jsonl", "sample_submission.csv"]
    env = os.environ.get("OTTO_DATA_DIR")
    found: dict[str, Path] = {}
    for name in names:
        if env and (Path(env) / name).exists():
            found[name] = Path(env) / name
            continue
        hits = _search_input(name, max_depth=3)
        if hits:
            found[name] = sorted(hits)[0]
    missing = [n for n in names if n not in found]
    if missing:
        raise FileNotFoundError(
            f"Competition files not found: {missing}.\n"
            "On Kaggle: click 'Add Input' -> 'Competitions' -> search "
            "'OTTO – Multi-Objective Recommender System' -> Add.\n"
            "Elsewhere: set the environment variable OTTO_DATA_DIR."
        )
    return found


def find_artifact(relative: str, required: bool = True) -> Path | None:
    """Find an artifact produced by a previous notebook.

    Search order: ``<work_dir>/<relative>`` then ``/kaggle/input/**/<relative>``.
    ``relative`` is a path such as ``"artifacts/data/meta.json"``.
    """
    local = work_dir() / relative
    if local.exists():
        return local
    hits = _search_input(relative)
    if hits:
        return sorted(hits)[0]
    if required:
        raise FileNotFoundError(
            f"Artifact '{relative}' not found in {work_dir()} nor under {input_root()}.\n"
            "Run the previous notebook first, save its version ('Save Version' -> "
            "'Save & Run All') and attach its output with 'Add Input' -> 'Your Work'."
        )
    return None


# ---------------------------------------------------------------------------
# Reproducibility, timing and memory
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # optional
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def memory_gb() -> float:
    """Resident memory of the current process in GB (NaN if psutil missing)."""
    if psutil is None:
        return float("nan")
    return psutil.Process(os.getpid()).memory_info().rss / 1024**3


def system_memory_report() -> str:
    if psutil is None:
        return "psutil not installed"
    vm = psutil.virtual_memory()
    return (f"RAM total {vm.total / 1024**3:.1f} GB | available {vm.available / 1024**3:.1f} GB"
            f" | process {memory_gb():.2f} GB")


@contextmanager
def timer(name: str, log: dict | None = None):
    """Context manager printing elapsed time and process memory.

    If ``log`` is given, ``log[name] = {"seconds": ..., "peak_rss_gb": ...}``.
    """
    gc.collect()
    start = time.time()
    mem_start = memory_gb()
    print(f"[{name}] started | process memory {mem_start:.2f} GB")
    try:
        yield
    finally:
        elapsed = time.time() - start
        mem_end = memory_gb()
        print(f"[{name}] done in {elapsed:,.1f}s | process memory {mem_end:.2f} GB")
        if log is not None:
            log[name] = {"seconds": round(elapsed, 2), "rss_gb_end": round(mem_end, 3)}


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def df_memory_mb(df) -> float:
    return float(df.memory_usage(deep=True).sum() / 1024**2)
