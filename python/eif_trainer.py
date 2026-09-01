import json
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, List, Tuple

import numpy as np

from vocabulary import Vocabulary
import sklearn
from sklearn.ensemble import IsolationForest



RATIO_EPSILON = Vocabulary.RATIO_EPSILON

VOCABULARY_FIELD = "vocabulary"

SCORE_CONVENTION = "sklearn_decision_function_logistic_v1"

SCHEMA_VERSION = 5
KIND_ALERT = "alert"
KIND_SUMMARY = "summary"

SHAPE_FIELD = "aggregation"
SHAPE_WINDOW = "window"
SHAPE_REPORT = "report"

BASE_FIELDS: Tuple[str, ...] = (
    "node_id", "window_end_ms", "child_count", "population", SHAPE_FIELD,
    VOCABULARY_FIELD,
)


def required_fields(vocab: Vocabulary) -> Tuple[str, ...]:
    return BASE_FIELDS + vocab.record_fields()


MIN_USEFUL_POPULATION = 3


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
    by_vocabulary: Dict[object, int] = field(default_factory=dict)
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
    vocab: Vocabulary,
    allow_mixed_schema: bool = False,
    allow_shape_mismatch: bool = False,
) -> Tuple[List[dict], CorpusReport]:
    report = CorpusReport(path=path)
    records: List[dict] = []
    required = required_fields(vocab)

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

            spoken = record.get(VOCABULARY_FIELD)
            report.by_vocabulary[spoken] = report.by_vocabulary.get(spoken, 0) + 1
            if spoken != vocab.id:
                continue

            if any(field_name not in record for field_name in required):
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

    _check_vocabulary(path, report, vocab)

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


def _check_vocabulary(path: str, report: CorpusReport, vocab: Vocabulary) -> None:

    foreign = {k: v for k, v in report.by_vocabulary.items() if k != vocab.id}
    if not foreign:
        return
    raise CorpusError(
        f"{path}: holds {sum(foreign.values())} record(s) written against metrics "
        f"vocabulary {sorted(map(str, foreign))}, and this run loaded "
        f"'{vocab.id}' ({vocab.name}). Point --metrics at the vocabulary that "
        "produced the corpus, or archive the file and collect a fresh one."
    )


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


def _load_jsonl(path: str, vocab: Vocabulary) -> List[dict]:
    records, _ = load_corpus(path, vocab)
    return records


def extract_features(vocab: Vocabulary, records: List[dict]) -> np.ndarray:

    value_fields = [m.value_field for m in vocab.metrics]
    rows = []
    previous: Dict[str, dict] = {}

    for r in records:
        node = r.get("node_id")
        prev = previous.get(node)

        elapsed_s = 0.0
        if prev is not None:
            elapsed_s = (r["window_end_ms"] - prev["window_end_ms"]) / 1000.0
        usable = prev is not None and elapsed_s > 0.0

        row: List[float] = []
        for i, m in enumerate(vocab.metrics):
            if m.feature_value:
                row.append(r[value_fields[i]])
            if m.feature_max:
                row.append(r[m.name + "_max"])
            if m.feature_min:
                row.append(r[m.name + "_min"])
        for i, m in enumerate(vocab.metrics):
            if not m.change_rate:
                continue
            row.append((r[value_fields[i]] - prev[value_fields[i]]) / elapsed_s
                       if usable else 0.0)
        for m in vocab.metrics:
            if m.variance:
                row.append(r[m.name + "_var"])
        for ratio in vocab.ratios:
            numerator = r[value_fields[ratio.numerator]]
            denominator = r[value_fields[ratio.denominator]]
            row.append(numerator / max(denominator, RATIO_EPSILON))

        rows.append(row)
        previous[node] = r

    return np.array(rows, dtype=np.float32)


def _extract_features(vocab: Vocabulary, records: List[dict]) -> np.ndarray:
    return extract_features(vocab, records)


def population_summary(records: List[dict]) -> Dict[str, int]:
    sizes = sorted(int(r["population"]) for r in records)
    if not sizes:
        return {}
    return {
        "median": int(round(float(np.median(sizes)))),
        "p05": int(round(float(np.percentile(sizes, 5)))),
        "p95": int(round(float(np.percentile(sizes, 95)))),
        "min": sizes[0],
        "max": sizes[-1],
        "n": len(sizes),
    }


def _warn_on_low_fanout(vocab: Vocabulary, records: List[dict]) -> None:

    variance_columns = [m.name + "_var" for m in vocab.metrics if m.variance]
    if not variance_columns:
        return
    sizes = [int(r["population"]) for r in records]
    if not sizes:
        return
    typical = median(sizes)
    if typical >= MIN_USEFUL_POPULATION:
        return
    print(
        f"WARNING: the statistics of the typical window in this corpus were computed "
        f"over {typical:g} node(s). {', '.join(variance_columns)} are the dispersion "
        "between those nodes, so at this size they are a one or two point statistic "
        "and carry little signal. The model will simply not split on them; the other "
        "features still work."
    )


@dataclass
class TrainingResult:
    model: IsolationForest
    feature_names: List[str]
    features: np.ndarray
    report: CorpusReport
    vocabulary: Vocabulary
    population: Dict[str, int] = field(default_factory=dict)


def train_eif(
    data_path: str,
    vocab: Vocabulary,
    n_estimators: int = 100,
    contamination: float = 0.05,
    allow_mixed_schema: bool = False,
    allow_shape_mismatch: bool = False,
) -> TrainingResult:
    records, report = load_corpus(
        data_path,
        vocab,
        allow_mixed_schema=allow_mixed_schema,
        allow_shape_mismatch=allow_shape_mismatch,
    )
    _warn_on_low_fanout(vocab, records)
    population = population_summary(records)

    feature_names = vocab.feature_names()
    X = extract_features(vocab, records)
    if X.shape[1] != len(feature_names):
        raise CorpusError(
            f"built {X.shape[1]} columns but the vocabulary declares {len(feature_names)}"
        )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=42,
    )
    model.fit(X)
    print(
        f"fitted an IsolationForest on {X.shape[0]} window(s) x {X.shape[1]} features "
        f"of vocabulary '{vocab.name}' ({vocab.id}) with scikit-learn {sklearn.__version__}"
    )
    print(
        f"windows were aggregated over {population['median']} node(s) typically "
        f"(p05 {population['p05']}, p95 {population['p95']}, range "
        f"{population['min']}-{population['max']}): this model is only calibrated "
        "for a subtree of that size"
    )
    return TrainingResult(model=model, feature_names=feature_names, features=X,
                          report=report, vocabulary=vocab, population=population)
