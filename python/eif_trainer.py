import json
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, List, Tuple

import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest


FEATURE_NAMES: List[str] = [
    "cpu_mean", "cpu_max", "cpu_min",
    "mem_mean", "mem_max", "mem_min",
    "net_rx_mean", "net_tx_mean",
    "cpu_change_per_s", "mem_change_per_s",
    "cpu_var", "mem_var",
    "cpu_mem_ratio",
]


RATIO_EPSILON = 1e-9

SCORE_CONVENTION = "sklearn_decision_function_logistic_v1"

SCHEMA_VERSION = 3
KIND_ALERT = "alert"
KIND_SUMMARY = "summary"

SHAPE_FIELD = "aggregation"
SHAPE_WINDOW = "window"
SHAPE_REPORT = "report"

REQUIRED_FIELDS: Tuple[str, ...] = (
    "node_id", "window_end_ms", "child_count", SHAPE_FIELD,
    "cpu_mean", "cpu_max", "cpu_min",
    "mem_mean", "mem_max", "mem_min",
    "net_rx_mean", "net_tx_mean",
    "cpu_var", "mem_var",
)


MIN_USEFUL_FANOUT = 2


class CorpusError(RuntimeError):
    """The corpus cannot be trained on, and the operator has to know why."""


@dataclass
class CorpusReport:
    path: str
    lines: int = 0
    unparseable: int = 0
    other_kind: int = 0
    incomplete: int = 0
    no_children: int = 0
    by_schema: Dict[object, int] = field(default_factory=dict)
    by_shape: Dict[object, int] = field(default_factory=dict)
    used: int = 0

    @property
    def foreign_schemas(self) -> Dict[object, int]:
        return {k: v for k, v in self.by_schema.items() if k != SCHEMA_VERSION}

    def describe(self) -> str:
        parts = [f"{self.lines} line(s)", f"{self.used} usable summary record(s)"]
        if self.unparseable:
            parts.append(f"{self.unparseable} unparseable")
        if self.other_kind:
            parts.append(f"{self.other_kind} of another kind")
        if self.incomplete:
            parts.append(f"{self.incomplete} missing a required field")
        if self.no_children:
            parts.append(f"{self.no_children} with no child in the window")
        for schema, count in sorted(self.foreign_schemas.items(), key=lambda kv: str(kv[0])):
            parts.append(f"{count} at schema {schema!r}")
        for shape, count in sorted(self.by_shape.items(), key=lambda kv: str(kv[0])):
            parts.append(f"{count} of shape {shape!r}")
        return f"{self.path}: " + ", ".join(parts)


def score_from_decision(decision, scale: float):
    if not scale > 0.0:
        raise ValueError(f"the score scale must be positive, got {scale!r}")
    return np.clip(1.0 / (1.0 + np.exp(np.asarray(decision, dtype=np.float64) / scale)), 0.0, 1.0)


def score_scale(decision) -> float:
    return float(np.std(np.asarray(decision, dtype=np.float64)))


def load_corpus(
    path: str,
    allow_mixed_schema: bool = False,
    allow_shape_mismatch: bool = False,
) -> Tuple[List[dict], CorpusReport]:
    report = CorpusReport(path=path)
    records: List[dict] = []

    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            report.lines += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                report.unparseable += 1
                continue
            if not isinstance(record, dict) or record.get("kind") != KIND_SUMMARY:
                report.other_kind += 1
                continue

            schema = record.get("schema")
            report.by_schema[schema] = report.by_schema.get(schema, 0) + 1
            if schema != SCHEMA_VERSION:
                continue
            if any(field_name not in record for field_name in REQUIRED_FIELDS):
                report.incomplete += 1
                continue
            if not int(record["child_count"]) > 0:
                report.no_children += 1
                continue

            shape = record.get(SHAPE_FIELD)
            report.by_shape[shape] = report.by_shape.get(shape, 0) + 1
            records.append(record)

    report.used = len(records)
    print(report.describe())

    foreign = report.foreign_schemas
    if not records:
        if foreign:
            why = (
                f"Found {sum(foreign.values())} summary record(s) at schema(s) "
                f"{sorted(map(str, foreign))}: this corpus was written by a different "
                "build of the root node and its records do not carry the same fields."
            )
        elif report.no_children:
            why = (
                f"All {report.no_children} record(s) describe windows no child "
                "contributed to, which measure the intermediate itself and not its "
                "subtree."
            )
        else:
            why = "The file holds no summary records at all."
        raise CorpusError(f"{path}: no usable record at schema {SCHEMA_VERSION}. " + why)
    if foreign and not allow_mixed_schema:
        raise CorpusError(
            f"{path}: mixes schema {SCHEMA_VERSION} with "
            f"{sorted(map(str, foreign))}. Training on the subset would silently "
            "use part of the corpus. Archive the older run and start a fresh file, "
            "or pass allow_mixed_schema=True to train on the schema "
            f"{SCHEMA_VERSION} records only."
        )
    if foreign:
        print(
            f"WARNING: training on {report.used} record(s) at schema {SCHEMA_VERSION} "
            f"and ignoring {sum(foreign.values())} at {sorted(map(str, foreign))}"
        )
    if report.incomplete:
        print(
            f"WARNING: {report.incomplete} record(s) claim schema {SCHEMA_VERSION} "
            "but are missing a field the feature vector needs"
        )
    if report.no_children:
        print(
            f"WARNING: skipped {report.no_children} window(s) no child contributed to; "
            "the node does not score those either"
        )

    _check_shape(path, report, allow_shape_mismatch)
    return records, report


def _check_shape(path: str, report: CorpusReport, allow_shape_mismatch: bool) -> None:
    shapes = report.by_shape
    if allow_shape_mismatch:
        if len(shapes) > 1 or SHAPE_WINDOW not in shapes:
            print(
                f"WARNING: training on rows of shape {sorted(map(str, shapes))} "
                "because the shape check was waived; the model will only be right "
                "for whichever of them the node scores"
            )
        return

    if len(shapes) > 1:
        raise CorpusError(
            f"{path}: mixes rows of shape {sorted(map(str, shapes))}. A window and a "
            "consolidated report are different populations, so a model fitted on the "
            "mixture is right for neither, and nothing will fail to say so. Archive "
            "this file and collect a fresh corpus, or pass allow_shape_mismatch=True "
            "to train on the mixture knowing what it means."
        )
    if SHAPE_WINDOW not in shapes:
        raise CorpusError(
            f"{path}: every row is of shape {sorted(map(str, shapes))}, but the "
            f"intermediate scores one {SHAPE_WINDOW!r} at a time. This corpus was "
            "written by a node that already had a model, so it consolidates before "
            "reporting. To collect a trainable corpus, take the model away from the "
            "root (move the file model_path points at) and restart the root and the "
            "intermediates: with nothing to serve they stay passive and emit one row "
            "per window. Or pass allow_shape_mismatch=True to train on reports anyway."
        )


def _load_jsonl(path: str) -> List[dict]:
    records, _ = load_corpus(path)
    return records


def extract_features(records: List[dict]) -> np.ndarray:
    rows = []
    previous: Dict[str, dict] = {}
    for r in records:
        node = r.get("node_id")
        prev = previous.get(node)

        elapsed_s = 0.0
        if prev is not None:
            elapsed_s = (r["window_end_ms"] - prev["window_end_ms"]) / 1000.0
        usable = prev is not None and elapsed_s > 0.0

        rows.append([
            r["cpu_mean"], r["cpu_max"], r["cpu_min"],
            r["mem_mean"], r["mem_max"], r["mem_min"],
            r["net_rx_mean"], r["net_tx_mean"],
            (r["cpu_mean"] - prev["cpu_mean"]) / elapsed_s if usable else 0.0,
            (r["mem_mean"] - prev["mem_mean"]) / elapsed_s if usable else 0.0,
            r["cpu_var"], r["mem_var"],
            r["cpu_mean"] / max(r["mem_mean"], RATIO_EPSILON),
        ])
        previous[node] = r
    return np.array(rows, dtype=np.float32)


def _extract_features(records: List[dict]) -> np.ndarray:
    return extract_features(records)


def _warn_on_low_fanout(records: List[dict]) -> None:
    counts = [int(r["child_count"]) for r in records]
    if not counts:
        return
    typical = median(counts)
    if typical >= MIN_USEFUL_FANOUT:
        return
    print(
        f"WARNING: the typical window in this corpus aggregates {typical:g} child(ren). "
        "cpu_var and mem_var are computed over the contributing nodes plus the "
        "intermediate itself, so at this fan-out they are a two-point statistic and "
        "carry little signal. The model will simply not split on them; the other "
        "eleven features still work."
    )


@dataclass
class TrainingResult:
    model: IsolationForest
    feature_names: List[str]
    features: np.ndarray
    report: CorpusReport


def train_eif(
    data_path: str,
    n_estimators: int = 100,
    contamination: float = 0.05,
    allow_mixed_schema: bool = False,
    allow_shape_mismatch: bool = False,
) -> TrainingResult:
    records, report = load_corpus(
        data_path,
        allow_mixed_schema=allow_mixed_schema,
        allow_shape_mismatch=allow_shape_mismatch,
    )
    _warn_on_low_fanout(records)

    X = extract_features(records)
    if X.shape[1] != len(FEATURE_NAMES):
        raise CorpusError(
            f"built {X.shape[1]} columns but FEATURE_NAMES has {len(FEATURE_NAMES)}"
        )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=42,
    )
    model.fit(X)
    print(
        f"fitted an IsolationForest on {X.shape[0]} window(s) x {X.shape[1]} features "
        f"with scikit-learn {sklearn.__version__}"
    )
    return TrainingResult(model=model, feature_names=FEATURE_NAMES, features=X, report=report)
