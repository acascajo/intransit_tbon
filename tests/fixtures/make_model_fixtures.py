"""Builds the models and the expectations the C++ round-trip test compares against.

Run by the build, never by hand. It writes a synthetic corpus in the exact shape
AlertStore produces, trains and exports through the real python/ code path, and
records what scikit-learn scored so the C++ side can be held to the same numbers.

It does that twice: once for the system vocabulary and once for the plant one,
which has a different number of metrics, foreign names, its own ceilings and its
own ratio. If the second one needed a single line of special handling here, the
generalisation would not be real.

It doubles as the Python-side test: the strictness checks at the bottom fail the
whole fixture run, and with it the C++ test, if the corpus loader, the vocabulary
or the exporter stops refusing what it must refuse.

Exit codes: 0 fine, 77 the Python dependencies are not installed (the C++ test
skips), 1 something is actually wrong.
"""
import json
import math
import os
import random
import sys


def die(message: str, code: int) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


if len(sys.argv) != 4:
    die("usage: %s <python-dir> <out-dir> <repo-root>" % sys.argv[0], 1)

PYTHON_DIR, OUT_DIR, REPO = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, PYTHON_DIR)

try:
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    import vocabulary
    from vocabulary import Vocabulary, VocabularyError
    from eif_trainer import (
        SCHEMA_VERSION,
        SCORE_CONVENTION,
        SHAPE_FIELD,
        SHAPE_WINDOW,
        VOCABULARY_FIELD,
        CorpusError,
        extract_features,
        load_corpus,
        score_from_decision,
        train_eif,
    )
    from onnx_exporter import (
        META_CONVENTION,
        META_FEATURES,
        META_POPULATION,
        META_SCALE,
        META_VOCABULARY,
        TARGET_OPSET,
        ExportError,
        export_to_onnx,
    )
except ImportError as exc:
    die("fixture dependencies missing: %s" % exc, 77)


os.makedirs(OUT_DIR, exist_ok=True)


def path(name: str) -> str:
    return os.path.join(OUT_DIR, name)


SYSTEM = vocabulary.from_file(os.path.join(REPO, "config", "metrics.json"))
PLANT = vocabulary.from_file(os.path.join(REPO, "examples", "plant", "metrics-plant.json"))

START = 1755600000000


# ── A corpus in the shape AlertStore writes, whatever the vocabulary ──────────

def record(vocab: Vocabulary, node: str, end_ms: int, children: int,
           rng: random.Random, anomalous: bool = False) -> dict:
    out = {
        "schema": SCHEMA_VERSION,
        "kind": "summary",
        "recorded_ms": end_ms + 3,
        VOCABULARY_FIELD: vocab.id,
        SHAPE_FIELD: SHAPE_WINDOW,
        "node_id": node,
        "timestamp_ms": end_ms,
        "window_start_ms": end_ms - 2000,
        "window_end_ms": end_ms,
        "child_count": children,
        # The synthetic intermediate contributes its own reading, as a real one
        # does, so the statistics were computed over one more node than children.
        "population": children + 1,
        "anomaly_score": -1.0,
        "classification": "NORMAL",
    }
    for m in vocab.metrics:
        centre = rng.uniform(0.62, 0.9) if anomalous else rng.uniform(0.08, 0.45)
        spread = 0.12 if anomalous else 0.05
        low = max(0.0, centre - spread)
        high = min(1.0, centre + spread)
        out[m.value_field] = round(centre, 6)
        out[m.name + "_max"] = round(high, 6)
        out[m.name + "_min"] = round(low, 6)
        if m.variance:
            out[m.name + "_var"] = round(rng.uniform(0.0, 0.05), 6)
    return out


def write_corpus(target: str, records, tail_is_truncated: bool = False) -> None:
    with open(target, "w") as fh:
        for i, entry in enumerate(records):
            line = json.dumps(entry)
            last = i == len(records) - 1
            fh.write(line[: len(line) // 2] if last and tail_is_truncated else line)
            fh.write("\n")


def synth(vocab: Vocabulary, seed: int):
    rng = random.Random(seed)
    rows = []
    for i in range(140):
        for node, jitter in (("node-01", 0), ("node-02", 700)):
            end = START + i * 2000 + jitter + rng.choice((0, -400, -900, 250))
            spike = node == "node-01" and i in (61, 97)
            rows.append(record(vocab, node, end, rng.choice((2, 3, 4)), rng, anomalous=spike))

    alert = record(vocab, "node-01", START + 140 * 2000, 3, rng, anomalous=True)
    alert["kind"] = "alert"
    alert["classification"] = "ALERT"
    rows.append(alert)
    return rows, rng


def build(vocab: Vocabulary, tag: str, seed: int) -> None:
    rows, rng = synth(vocab, seed)
    corpus = path("corpus%s.jsonl" % tag)
    write_corpus(corpus, rows + [record(vocab, "node-02", START + 141 * 2000, 2, rng)],
                 tail_is_truncated=True)

    trained = train_eif(data_path=corpus, vocab=vocab, n_estimators=60, contamination=0.05)
    model, X = trained.model, trained.features

    scale = export_to_onnx(
        model,
        trained.feature_names,
        output_path=path("model%s.onnx" % tag),
        training_features=X,
        vocab=vocab,
        trained_rows=trained.report.used,
        population=trained.population,
    )

    decision = np.asarray(model.decision_function(X), dtype=np.float64).ravel()
    expected = {
        "vocabulary": vocab.id,
        "vocabulary_name": vocab.name,
        "features": [[float(v) for v in row] for row in X],
        "scores": [float(v) for v in score_from_decision(decision, scale)],
        "scale": scale,
        "feature_names": list(trained.feature_names),
        "rows": int(X.shape[0]),
    }
    with open(path("expected%s.json" % tag), "w") as fh:
        json.dump(expected, fh)

    if not all(0.0 <= s <= 1.0 for s in expected["scores"]):
        die("the converted scores left [0, 1]", 1)
    if max(expected["scores"]) <= min(expected["scores"]):
        die("the synthetic corpus produced a constant score, it cannot test anything", 1)
    print("  %s: %d rows x %d features, scale %.6g"
          % (vocab.name, X.shape[0], X.shape[1], scale))


print("building fixtures:")
build(SYSTEM, "", 20260822)
build(PLANT, "_plant", 20260830)


# ── Models the node must refuse ───────────────────────────────────────────────

rows, _ = synth(SYSTEM, 20260822)
X = extract_features(SYSTEM, [r for r in rows if r["kind"] == "summary"])
scale = 0.05


def stamp(onnx_model, convention, feature_names, vocab_id, population=None) -> None:
    pairs = [(META_CONVENTION, convention),
             (META_FEATURES, ",".join(feature_names)),
             (META_VOCABULARY, vocab_id),
             (META_SCALE, repr(scale))]
    if population is not None:
        pairs.append((META_POPULATION, population))
    for key, value in pairs:
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value


def raw_export(target: str, columns: int, convention, feature_names, vocab_id,
               population=None) -> None:
    narrow = IsolationForest(n_estimators=10, random_state=1).fit(X[:, :columns])
    onx = convert_sklearn(
        narrow,
        initial_types=[("float_input", FloatTensorType([None, columns]))],
        target_opset=TARGET_OPSET,
    )
    if convention is not None:
        stamp(onx, convention, feature_names, vocab_id, population)
    with open(target, "wb") as fh:
        fh.write(onx.SerializeToString())


NAMES = SYSTEM.feature_names()
# Intact ONNX, right metadata, five inputs: integrity says nothing about shape.
raw_export(path("model_narrow.onnx"), 5, SCORE_CONVENTION, NAMES, SYSTEM.id)
# Right shape, wrong sign convention: the one failure that inverts detection.
raw_export(path("model_badconvention.onnx"), len(NAMES),
           "sklearn_decision_function_v1", NAMES, SYSTEM.id)
# Right shape, features renamed on one side only.
raw_export(path("model_badfeatures.onnx"), len(NAMES), SCORE_CONVENTION,
           ["f%d" % i for i in range(len(NAMES))], SYSTEM.id)
# Right shape and right names, another vocabulary: a ceiling could have moved and
# every column would mean something else under the same heading.
raw_export(path("model_badvocabulary.onnx"), len(NAMES), SCORE_CONVENTION, NAMES, "deadbeef")
# A model nobody stamped: not ours, so not usable.
raw_export(path("model_nometa.onnx"), len(NAMES), None, NAMES, SYSTEM.id)
# Everything right and no population at all: this is every model exported before
# the topology guard existed, and it has to keep loading, with the guard off.
raw_export(path("model_nopopulation.onnx"), len(NAMES), SCORE_CONVENTION, NAMES, SYSTEM.id)
# Everything right except the population it says it was fitted on. The guard that
# band arms is advisory, but a band that cannot be read is a corrupt contract and
# not an absent one, so it is refused like any other.
raw_export(path("model_badpopulation.onnx"), len(NAMES), SCORE_CONVENTION, NAMES,
           SYSTEM.id, "9:banana:10")


# ── Python-side strictness ────────────────────────────────────────────────────

def must_raise(what: str, error, thunk) -> None:
    try:
        thunk()
    except error as exc:
        print("  refused %s: %s" % (what, str(exc).splitlines()[0]))
        return
    die("%s was accepted, it must not be" % what, 1)


print("checking what the vocabulary refuses:")

must_raise("a metric with no ceiling", VocabularyError, lambda: vocabulary.from_dict(
    {"vocabulary": "x", "metrics": [{"name": "a", "aggregate": "mean"}]}))
must_raise("an unknown aggregate operator", VocabularyError, lambda: vocabulary.from_dict(
    {"vocabulary": "x", "metrics": [{"name": "a", "ceiling": 1, "aggregate": "median"}]}))
must_raise("a ratio naming a metric that does not exist", VocabularyError,
           lambda: vocabulary.from_dict(
               {"vocabulary": "x",
                "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean"}],
                "ratios": [{"name": "r", "numerator": "a", "denominator": "b"}]}))
must_raise("the same metric declared twice", VocabularyError, lambda: vocabulary.from_dict(
    {"vocabulary": "x", "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean"},
                                    {"name": "a", "ceiling": 2, "aggregate": "mean"}]}))

print("checking what the corpus loader refuses:")

old = [dict(r, schema=SCHEMA_VERSION - 1) for r in rows if r["kind"] == "summary"][:20]
write_corpus(path("corpus_schema_old.jsonl"), old)
must_raise("a corpus written at an older schema", CorpusError,
           lambda: load_corpus(path("corpus_schema_old.jsonl"), SYSTEM))

mixed = old + [r for r in rows if r["kind"] == "summary"][:40]
write_corpus(path("corpus_mixed.jsonl"), mixed)
must_raise("a corpus mixing two schemas", CorpusError,
           lambda: load_corpus(path("corpus_mixed.jsonl"), SYSTEM))

# The one that could not be caught before: same shape, same schema, other meaning.
plant_rows, _ = synth(PLANT, 1)
write_corpus(path("corpus_foreign.jsonl"),
             [r for r in plant_rows if r["kind"] == "summary"][:30])
must_raise("a corpus written against another vocabulary", CorpusError,
           lambda: load_corpus(path("corpus_foreign.jsonl"), SYSTEM))
must_raise("the system corpus read with the plant vocabulary", CorpusError,
           lambda: load_corpus(path("corpus.jsonl"), PLANT))

reports = [dict(r, **{SHAPE_FIELD: "report"}) for r in rows if r["kind"] == "summary"][:30]
write_corpus(path("corpus_reports.jsonl"), reports)
must_raise("a corpus of consolidated reports", CorpusError,
           lambda: load_corpus(path("corpus_reports.jsonl"), SYSTEM))

must_raise("an export whose feature list is not the vocabulary's", ExportError,
           lambda: export_to_onnx(IsolationForest(n_estimators=5).fit(X),
                                  NAMES[:-1] + ["made_up"], path("never.onnx"), X, SYSTEM))

# The change rate is per second: same jump, twice the gap, half the rate.
base = record(SYSTEM, "solo", START, 2, random.Random(3))
base["cpu_mean"], base["cpu_max"], base["cpu_min"] = 0.20, 0.9, 0.05
near = dict(base, window_end_ms=START + 1000, cpu_mean=0.30)
far = dict(base, window_end_ms=START + 2000, cpu_mean=0.30)
column = SYSTEM.feature_names().index("cpu_change_per_s")
rate_near = extract_features(SYSTEM, [base, near])[1][column]
rate_far = extract_features(SYSTEM, [base, far])[1][column]
if not math.isclose(rate_near, 0.1, rel_tol=1e-5) or not math.isclose(rate_far, 0.05, rel_tol=1e-5):
    die("the change rate is not per second: %s and %s" % (rate_near, rate_far), 1)

print("fixtures written to %s" % OUT_DIR)
