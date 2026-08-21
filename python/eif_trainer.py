import json
from pathlib import Path
from typing import Tuple, List

import numpy as np
from sklearn.ensemble import IsolationForest


FEATURE_NAMES: List[str] = [
    "cpu_mean", "cpu_max", "cpu_min",
    "mem_mean", "mem_max", "mem_min",
    "net_rx_mean", "net_tx_mean",
    "cpu_change_rate", "mem_change_rate",
    "cpu_mem_ratio",
]


SCHEMA_VERSION = 1
KIND_ALERT = "alert"
KIND_SUMMARY = "summary"


def _load_jsonl(path: str) -> List[dict]:
    records = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"{path}:{lineno}: skipping an unparseable record")
                continue
            if record.get("schema") != SCHEMA_VERSION:
                print(f"{path}:{lineno}: skipping schema {record.get('schema')!r}")
                continue
            if record.get("kind") != KIND_SUMMARY:
                continue
            records.append(record)
    return records


def _extract_features(records: List[dict]) -> np.ndarray:
    rows = []
    prev = None
    for r in records:
        row = [
            r["cpu_mean"], r["cpu_max"], r["cpu_min"],
            r["mem_mean"], r["mem_max"], r["mem_min"],
            r["net_rx_mean"], r["net_tx_mean"],
            r["cpu_mean"] - (prev["cpu_mean"] if prev else r["cpu_mean"]),
            r["mem_mean"] - (prev["mem_mean"] if prev else r["mem_mean"]),
            r["cpu_mean"] / max(r["mem_mean"], 1e-9),
        ]
        rows.append(row)
        prev = r
    return np.array(rows, dtype=np.float32)


def train_eif(
    data_path: str,
    n_estimators: int = 100,
    contamination: float = 0.05,
) -> Tuple[IsolationForest, List[str]]:
    records = _load_jsonl(data_path)
    X = _extract_features(records)
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=42,
    )
    model.fit(X)
    return model, FEATURE_NAMES
