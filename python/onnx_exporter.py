"""Exporta un scikit-learn IsolationForest a ONNX via skl2onnx.

The exported file is the only thing that crosses into C++, so it carries its own
contract: which features it was fitted on, in which order, which sign convention
its score follows and on which scale. The intermediate node refuses a model whose
metadata does not match what that build produces.
"""
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as rt

from eif_trainer import SCORE_CONVENTION, score_from_decision, score_scale
from vocabulary import Vocabulary


TARGET_OPSET = {"": 17, "ai.onnx.ml": 3}

SCORE_OUTPUT = "scores"
INPUT_NAME = "float_input"

META_CONVENTION = "tbon_score_convention"
META_FEATURES = "tbon_feature_names"
META_SCALE = "tbon_score_scale"
META_VOCABULARY = "tbon_vocabulary"
META_ROWS = "tbon_trained_rows"
META_POPULATION = "tbon_population"
META_SKLEARN = "tbon_sklearn_version"

SCORE_TOLERANCE = 1e-5


class ExportError(RuntimeError):
    """The exported model does not behave like the one that was fitted."""


def export_to_onnx(
    model: IsolationForest,
    feature_names: List[str],
    output_path: str,
    training_features: np.ndarray,
    vocab: Vocabulary,
    trained_rows: int = 0,
    population: Optional[Dict[str, int]] = None,
) -> float:
    if list(feature_names) != vocab.feature_names():
        raise ExportError(
            "refusing to export a model fitted on a different feature list:\n"
            f"  given      : {list(feature_names)}\n"
            f"  vocabulary : {vocab.feature_names()}"
        )

    X = np.asarray(training_features, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != len(feature_names):
        raise ExportError(
            f"the training matrix is {X.shape}, expected (rows, {len(feature_names)})"
        )

    scale = score_scale(model.decision_function(X))
    if not scale > 0.0 or not np.isfinite(scale):
        raise ExportError(
            "the training scores have no spread, so no threshold could ever mean "
            "anything: this corpus is degenerate"
        )

    n_features = len(feature_names)
    initial_type = [(INPUT_NAME, FloatTensorType([None, n_features]))]

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        target_opset=TARGET_OPSET,
    )

    _stamp(onnx_model, feature_names, scale, trained_rows, vocab, population)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as fh:
        fh.write(onnx_model.SerializeToString())

    _validate(output_path, model, n_features, X, scale, vocab, population)
    return scale


def population_metadata(population: Optional[Dict[str, int]]) -> str:
    if not population:
        return ""
    return "%d:%d:%d" % (population["median"], population["p05"], population["p95"])


def _stamp(onnx_model, feature_names: List[str], scale: float, trained_rows: int,
           vocab: Vocabulary, population: Optional[Dict[str, int]] = None) -> None:
    stamped = {
        META_CONVENTION: SCORE_CONVENTION,
        META_FEATURES: ",".join(feature_names),
        META_VOCABULARY: vocab.id,
        META_SCALE: repr(scale),
        META_ROWS: str(trained_rows),
        META_SKLEARN: sklearn.__version__,
    }
    sealed = population_metadata(population)
    if sealed:
        stamped[META_POPULATION] = sealed
    for key, value in stamped.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value


def _validate(
    path: str,
    model: IsolationForest,
    n_features: int,
    X: np.ndarray,
    scale: float,
    vocab: Vocabulary,
    population: Optional[Dict[str, int]] = None,
) -> None:
    sess = rt.InferenceSession(path, providers=["CPUExecutionProvider"])

    inputs = sess.get_inputs()
    if len(inputs) != 1 or list(inputs[0].shape[1:]) != [n_features]:
        raise ExportError(
            f"the exported graph takes {[(i.name, i.shape) for i in inputs]}, "
            f"expected a single [None, {n_features}] tensor"
        )

    output_names = [o.name for o in sess.get_outputs()]
    if SCORE_OUTPUT not in output_names:
        raise ExportError(f"the exported graph has no '{SCORE_OUTPUT}' output: {output_names}")

    metadata = sess.get_modelmeta().custom_metadata_map
    if metadata.get(META_CONVENTION) != SCORE_CONVENTION:
        raise ExportError(f"the exported graph lost its score convention: {metadata}")
    if metadata.get(META_FEATURES) != ",".join(vocab.feature_names()):
        raise ExportError(f"the exported graph lost its feature contract: {metadata}")
    if metadata.get(META_VOCABULARY) != vocab.id:
        raise ExportError(f"the exported graph lost its vocabulary: {metadata}")
    if float(metadata.get(META_SCALE, "0")) != scale:
        raise ExportError(f"the exported graph lost its score scale: {metadata}")
    sealed = population_metadata(population)
    if sealed and metadata.get(META_POPULATION) != sealed:
        raise ExportError(f"the exported graph lost its training population: {metadata}")

    exported = np.asarray(
        sess.run([SCORE_OUTPUT], {inputs[0].name: X})[0], dtype=np.float64
    ).ravel()
    fitted = np.asarray(model.decision_function(X), dtype=np.float64).ravel()

    drift = float(np.abs(exported - fitted).max())
    if drift > SCORE_TOLERANCE:
        raise ExportError(
            f"the exported model scores differently from the fitted one: "
            f"max |onnx - sklearn| = {drift:g} over {X.shape[0]} rows"
        )


    anomaly = score_from_decision(exported, scale)
    if not np.all((anomaly >= 0.0) & (anomaly <= 1.0)):
        raise ExportError("the converted anomaly score leaves [0, 1]")
    if int(np.argmax(anomaly)) != int(np.argmin(fitted)):
        raise ExportError(
            "the score conversion is not inverting the sign: the most anomalous row "
            "for scikit-learn is not the highest scoring one"
        )

    print(
        f"validated {path}: max |onnx - sklearn| = {drift:g} over {X.shape[0]} rows, "
        f"score scale {scale:.6g}, anomaly score in "
        f"[{anomaly.min():.4f}, {anomaly.max():.4f}]"
        + (f", trained population {sealed}" if sealed else "")
    )
