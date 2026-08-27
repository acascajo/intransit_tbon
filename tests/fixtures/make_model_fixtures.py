
import json
import math
import os
import random
import sys


def die(message: str, code: int) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


if len(sys.argv) != 3:
    die(f"usage: {sys.argv[0]} <python-dir> <out-dir>", 1)

PYTHON_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
sys.path.insert(0, PYTHON_DIR)

try:
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    from eif_trainer import (
        FEATURE_NAMES,
        SCHEMA_VERSION,
        SCORE_CONVENTION,
        SHAPE_FIELD,
        SHAPE_REPORT,
        SHAPE_WINDOW,
        CorpusError,
        extract_features,
        load_corpus,
        score_from_decision,
        train_eif,
    )
    from onnx_exporter import (
        META_CONVENTION,
        META_FEATURES,
        META_SCALE,
        TARGET_OPSET,
        ExportError,
        export_to_onnx,
    )
except ImportError as exc:
    die(f"fixture dependencies missing: {exc}", 77)


os.makedirs(OUT_DIR, exist_ok=True)


def path(name: str) -> str:
    return os.path.join(OUT_DIR, name)



def summary_record(node: str, end_ms: int, children: int, rng: random.Random,
                   anomalous: bool = False, shape: str = SHAPE_WINDOW) -> dict:
    cpu = rng.uniform(0.7, 0.95) if anomalous else rng.uniform(0.05, 0.35)
    mem = rng.uniform(0.6, 0.9) if anomalous else rng.uniform(0.30, 0.55)
    spread = 0.12 if anomalous else 0.05
    return {
        "schema": SCHEMA_VERSION,
        "kind": "summary",
        "recorded_ms": end_ms + 3,
        "node_id": node,
        "timestamp_ms": end_ms,
        "window_start_ms": end_ms - 2000,
        "window_end_ms": end_ms,
        "child_count": children,
        "cpu_mean": round(cpu, 6),
        "cpu_max": round(min(1.0, cpu + spread), 6),
        "cpu_min": round(max(0.0, cpu - spread), 6),
        "mem_mean": round(mem, 6),
        "mem_max": round(min(1.0, mem + spread), 6),
        "mem_min": round(max(0.0, mem - spread), 6),
        "net_rx_mean": round(rng.uniform(0.01, 0.2), 6),
        "net_rx_max": round(rng.uniform(0.2, 0.4), 6),
        "net_rx_min": 0.0,
        "net_tx_mean": round(rng.uniform(0.01, 0.2), 6),
        "net_tx_max": round(rng.uniform(0.2, 0.4), 6),
        "net_tx_min": 0.0,
        "cpu_var": round(rng.uniform(0.0, 0.05), 6),
        "mem_var": round(rng.uniform(0.0, 0.05), 6),
        "anomaly_score": -1.0,
        "classification": "NORMAL",
        SHAPE_FIELD: shape,
    }


def write_corpus(target: str, records, tail_is_truncated: bool = False) -> None:
    with open(target, "w") as fh:
        for i, record in enumerate(records):
            line = json.dumps(record)
            last = i == len(records) - 1
            fh.write(line[: len(line) // 2] if last and tail_is_truncated else line)
            fh.write("\n")


rng = random.Random(20260822)
records = []
start = 1755600000000
for i in range(140):
    for node, jitter in (("intermediate-01", 0), ("intermediate-02", 700)):
        end = start + i * 2000 + jitter + rng.choice((0, -400, -900, 250))
        spike = node == "intermediate-01" and i in (61, 97)
        records.append(summary_record(node, end, rng.choice((2, 3, 4)), rng, anomalous=spike))

alert = summary_record("intermediate-01", start + 140 * 2000, 3, rng, anomalous=True)
alert["kind"] = "alert"
alert["classification"] = "ALERT"
records.append(alert)

corpus = path("corpus.jsonl")
write_corpus(corpus, records + [summary_record("intermediate-02", start + 141 * 2000, 2, rng)],
             tail_is_truncated=True)



trained = train_eif(data_path=corpus, n_estimators=60, contamination=0.05)
model, X = trained.model, trained.features

scale = export_to_onnx(
    model,
    trained.feature_names,
    output_path=path("model.onnx"),
    training_features=X,
    trained_rows=trained.report.used,
)

decision = np.asarray(model.decision_function(X), dtype=np.float64).ravel()
expected = {
    "features": [[float(v) for v in row] for row in X],
    "scores": [float(v) for v in score_from_decision(decision, scale)],
    "scale": scale,
    "feature_names": list(FEATURE_NAMES),
    "rows": int(X.shape[0]),
}
with open(path("expected.json"), "w") as fh:
    json.dump(expected, fh)

if not all(0.0 <= s <= 1.0 for s in expected["scores"]):
    die("the converted scores left [0, 1]", 1)
if max(expected["scores"]) <= min(expected["scores"]):
    die("the synthetic corpus produced a constant score, it cannot test anything", 1)



def stamp(onnx_model, convention: str, feature_names) -> None:
    for key, value in ((META_CONVENTION, convention),
                       (META_FEATURES, ",".join(feature_names)),
                       (META_SCALE, repr(scale))):
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value


def raw_export(target: str, columns: int, convention, feature_names) -> None:
    narrow = IsolationForest(n_estimators=10, random_state=1).fit(X[:, :columns])
    onx = convert_sklearn(
        narrow,
        initial_types=[("float_input", FloatTensorType([None, columns]))],
        target_opset=TARGET_OPSET,
    )
    if convention is not None:
        stamp(onx, convention, feature_names)
    with open(target, "wb") as fh:
        fh.write(onx.SerializeToString())


raw_export(path("model_narrow.onnx"), 5, SCORE_CONVENTION, FEATURE_NAMES)
raw_export(path("model_badconvention.onnx"), len(FEATURE_NAMES),
           "sklearn_decision_function_v1", FEATURE_NAMES)
raw_export(path("model_badfeatures.onnx"), len(FEATURE_NAMES), SCORE_CONVENTION,
           ["f%d" % i for i in range(len(FEATURE_NAMES))])
raw_export(path("model_nometa.onnx"), len(FEATURE_NAMES), None, FEATURE_NAMES)



def must_raise(what: str, error, thunk) -> None:
    try:
        thunk()
    except error as exc:
        print(f"  refused {what}: {str(exc).splitlines()[0]}")
        return
    die(f"{what} was accepted, it must not be", 1)


print("checking what the corpus loader refuses:")

old = [dict(r, schema=1) for r in records[:20] if r["kind"] == "summary"]
write_corpus(path("corpus_schema1.jsonl"), old)
must_raise("a corpus written entirely at an old schema", CorpusError,
           lambda: load_corpus(path("corpus_schema1.jsonl")))

write_corpus(path("corpus_mixed.jsonl"), old + records[:40])
must_raise("a corpus mixing an old schema with the current one", CorpusError,
           lambda: load_corpus(path("corpus_mixed.jsonl")))

kept, report = load_corpus(path("corpus_mixed.jsonl"), allow_mixed_schema=True)
if len(kept) != sum(1 for r in records[:40] if r["kind"] == "summary"):
    die("allow_mixed_schema kept the wrong records", 1)
if not report.foreign_schemas:
    die("the report hid the foreign schema it skipped", 1)

write_corpus(path("corpus_nosummary.jsonl"), [alert])
must_raise("a corpus with no summary record", CorpusError,
           lambda: load_corpus(path("corpus_nosummary.jsonl")))

incomplete = [dict(r) for r in records[:30] if r["kind"] == "summary"]
for r in incomplete[:5]:
    del r["cpu_var"]
write_corpus(path("corpus_incomplete.jsonl"), incomplete)
kept, report = load_corpus(path("corpus_incomplete.jsonl"))
if report.incomplete != 5 or len(kept) != len(incomplete) - 5:
    die(f"records missing cpu_var were not counted: {report.describe()}", 1)

must_raise("an export whose feature list is not the contract", ExportError,
           lambda: export_to_onnx(model, FEATURE_NAMES[:-1] + ["cpu_ram_ratio"],
                                  path("never_written.onnx"), X))
print("checking what the shape rule refuses:")

windows = [r for r in records[:40] if r["kind"] == "summary"]
reports = [dict(r, **{SHAPE_FIELD: SHAPE_REPORT}) for r in windows]

write_corpus(path("corpus_reports.jsonl"), reports)
must_raise("a corpus of consolidated reports", CorpusError,
           lambda: load_corpus(path("corpus_reports.jsonl")))

write_corpus(path("corpus_mixedshape.jsonl"), windows + reports)
must_raise("a corpus mixing windows and reports", CorpusError,
           lambda: load_corpus(path("corpus_mixedshape.jsonl")))

kept, report = load_corpus(path("corpus_mixedshape.jsonl"), allow_shape_mismatch=True)
if len(kept) != len(windows) + len(reports):
    die("allow_shape_mismatch dropped rows it should have kept", 1)
if set(report.by_shape) != {SHAPE_WINDOW, SHAPE_REPORT}:
    die(f"the report hid a shape it loaded: {report.by_shape}", 1)


childless = [dict(r, child_count=0) for r in windows[:6]]
write_corpus(path("corpus_childless.jsonl"), windows + childless)
kept, report = load_corpus(path("corpus_childless.jsonl"))
if report.no_children != 6 or len(kept) != len(windows):
    die(f"childless windows were not skipped: {report.describe()}", 1)

write_corpus(path("corpus_allchildless.jsonl"), childless)
must_raise("a corpus of windows with no children", CorpusError,
           lambda: load_corpus(path("corpus_allchildless.jsonl")))

must_raise("an export calibrated on a corpus with no spread", ExportError,
           lambda: export_to_onnx(model, FEATURE_NAMES, path("never_written.onnx"),
                                  np.repeat(X[:1], 8, axis=0)))

# The change rate is per second: same jump, twice the gap, half the rate.
base = summary_record("solo", start, 2, rng)
base.update(cpu_mean=0.20, mem_mean=0.20)
near = dict(base, window_end_ms=start + 1000, cpu_mean=0.30)
far = dict(base, window_end_ms=start + 2000, cpu_mean=0.30)
rate_near = extract_features([base, near])[1][FEATURE_NAMES.index("cpu_change_per_s")]
rate_far = extract_features([base, far])[1][FEATURE_NAMES.index("cpu_change_per_s")]
if not math.isclose(rate_near, 0.1, rel_tol=1e-5) or not math.isclose(rate_far, 0.05, rel_tol=1e-5):
    die(f"the change rate is not per second: {rate_near} and {rate_far}", 1)

print(f"fixtures written to {OUT_DIR}")
