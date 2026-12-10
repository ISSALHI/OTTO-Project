"""Memory-efficient loading of the OTTO JSON Lines files.

Raw format (one JSON object per line)::

    {"session": 0, "events": [{"aid": 1517085, "ts": 1659304800025, "type": "clicks"}, ...]}

The nested format is flattened into one row per event with compact dtypes:

=========  ======  ==========================================
column     dtype   meaning
=========  ======  ==========================================
session    int32   session identifier
aid        int32   article (product) identifier
ts         int32   Unix timestamp in **seconds**
type       int8    0 = clicks, 1 = carts, 2 = orders
=========  ======  ==========================================

13 bytes per event instead of several hundred bytes for Python dicts: the
~216 M training events fit in ~2.8 GB of RAM.

The file is streamed line by line and written to Parquet in chunks, so the
whole JSON file is never held in memory.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TYPE_MAP

try:  # orjson is 3-5x faster than json; fall back silently if unavailable
    import orjson

    _loads = orjson.loads
    JSON_BACKEND = "orjson"
except ImportError:  # pragma: no cover
    _loads = json.loads
    JSON_BACKEND = "json"

EVENT_DTYPES = {"session": "int32", "aid": "int32", "ts": "int32", "type": "int8"}
_HASH_MULT = 2654435761  # Knuth multiplicative hash, used for reproducible sampling


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------
def inspect_jsonl(path: str | Path, n_lines: int = 3) -> list[dict]:
    """Return the first ``n_lines`` parsed sessions (for structure inspection)."""
    out = []
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            out.append(_loads(line))
    return out


def count_lines(path: str | Path, buffer_size: int = 1 << 24) -> int:
    """Fast line count (number of sessions) without JSON parsing."""
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(buffer_size)
            if not buf:
                break
            n += buf.count(b"\n")
    return n


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def keep_session_mask(sessions: np.ndarray, fraction: float) -> np.ndarray:
    """Deterministic, reproducible session sampling based on a hash of the id.

    The same session is always kept or always dropped, whatever the order of
    the file, which keeps the four notebooks consistent.
    """
    if fraction >= 1.0:
        return np.ones(len(sessions), dtype=bool)
    h = (sessions.astype(np.uint64) * np.uint64(_HASH_MULT)) & np.uint64(0xFFFFFFFF)
    return (h.astype(np.float64) / 2**32) < fraction


def _keep_session(session: int, fraction: float) -> bool:
    if fraction >= 1.0:
        return True
    return ((session * _HASH_MULT) & 0xFFFFFFFF) / 2**32 < fraction


def _session_id_fast(line: bytes) -> int:
    """Extract the session id without parsing the full JSON line."""
    if line.startswith(b'{"session":'):
        end = line.index(b",", 11)
        return int(line[11:end])
    return int(_loads(line)["session"])


# ---------------------------------------------------------------------------
# Conversion JSONL -> Parquet
# ---------------------------------------------------------------------------
def _flush(out_dir: Path, part: int, sessions, lengths, aids, ts, types, ts_divisor) -> int:
    session_col = np.repeat(np.asarray(sessions, dtype=np.int32), np.asarray(lengths, dtype=np.int64))
    ts_arr = np.asarray(ts, dtype=np.int64) // ts_divisor
    df = pd.DataFrame({
        "session": session_col,
        "aid": np.asarray(aids, dtype=np.int32),
        "ts": ts_arr.astype(np.int32),
        "type": np.asarray(types, dtype=np.int8),
    })
    df.to_parquet(out_dir / f"part-{part:04d}.parquet", index=False)
    return len(df)


def jsonl_to_parquet(path: str | Path, out_dir: str | Path, session_fraction: float = 1.0,
                     chunk_sessions: int = 500_000, max_sessions: int | None = None,
                     verbose: bool = True) -> dict:
    """Stream a JSONL file and write it as Parquet parts with compact dtypes.

    Parameters
    ----------
    path : JSONL file (``train.jsonl`` or ``test.jsonl``).
    out_dir : output directory (existing parts are removed).
    session_fraction : fraction of sessions to keep (hash sampling, 1.0 = all).
    chunk_sessions : number of sessions per Parquet part (controls peak RAM).
    max_sessions : optional hard limit (useful for quick tests).

    Returns
    -------
    dict with statistics (number of sessions, events, timestamp unit, ...).
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    sessions, lengths, aids, ts, types = [], [], [], [], []
    ts_divisor = None
    stats = {"lines_read": 0, "sessions_kept": 0, "events_kept": 0, "parts": 0,
             "json_backend": JSON_BACKEND, "session_fraction": session_fraction}
    type_map = TYPE_MAP

    with open(path, "rb") as f:
        for line in f:
            stats["lines_read"] += 1
            if session_fraction < 1.0 and not _keep_session(_session_id_fast(line), session_fraction):
                continue
            record = _loads(line)
            events = record["events"]
            if ts_divisor is None and events:
                # OTTO timestamps are documented in milliseconds; detect it instead of assuming.
                ts_divisor = 1000 if events[0]["ts"] > 10**11 else 1
                stats["ts_unit_in_file"] = "milliseconds" if ts_divisor == 1000 else "seconds"
            sessions.append(record["session"])
            lengths.append(len(events))
            aids.extend([e["aid"] for e in events])
            ts.extend([e["ts"] for e in events])
            types.extend([type_map[e["type"]] for e in events])

            if len(sessions) >= chunk_sessions:
                stats["events_kept"] += _flush(out_dir, stats["parts"], sessions, lengths, aids, ts, types, ts_divisor)
                stats["sessions_kept"] += len(sessions)
                stats["parts"] += 1
                sessions, lengths, aids, ts, types = [], [], [], [], []
                if verbose:
                    print(f"  {stats['lines_read']:,} lines read | {stats['sessions_kept']:,} sessions | "
                          f"{stats['events_kept']:,} events written")
            if max_sessions is not None and stats["sessions_kept"] + len(sessions) >= max_sessions:
                break

    if sessions:
        stats["events_kept"] += _flush(out_dir, stats["parts"], sessions, lengths, aids, ts, types, ts_divisor or 1)
        stats["sessions_kept"] += len(sessions)
        stats["parts"] += 1
    if verbose:
        print(f"  finished: {stats['sessions_kept']:,} sessions, {stats['events_kept']:,} events, "
              f"{stats['parts']} parquet parts")
    return stats


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_events(parquet_dir: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Load the Parquet parts produced by :func:`jsonl_to_parquet` with compact dtypes."""
    parquet_dir = Path(parquet_dir)
    parts = sorted(parquet_dir.glob("part-*.parquet")) if parquet_dir.is_dir() else [parquet_dir]
    if not parts:
        raise FileNotFoundError(f"No parquet parts found in {parquet_dir}")
    frames = [pd.read_parquet(p, columns=columns) for p in parts]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    del frames
    for col, dtype in EVENT_DTYPES.items():
        if col in df.columns and df[col].dtype != dtype:
            df[col] = df[col].astype(dtype)
    return df


def iter_event_parts(parquet_dir: str | Path, columns: list[str] | None = None):
    """Yield the Parquet parts one by one (for out-of-core aggregations)."""
    for p in sorted(Path(parquet_dir).glob("part-*.parquet")):
        df = pd.read_parquet(p, columns=columns)
        for col, dtype in EVENT_DTYPES.items():
            if col in df.columns:
                df[col] = df[col].astype(dtype)
        yield df
