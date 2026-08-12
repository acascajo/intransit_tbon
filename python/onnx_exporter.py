"""Exporta un scikit-learn IsolationForest a ONNX via skl2onnx."""
from typing import List
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as rt


def export_to_onnx(
    model: IsolationForest,
    feature_names: List[str],
    output_path: str,
) -> None:
    n_features = len(feature_names)
    initial_type = [("float_input", FloatTensorType([None, n_features]))]

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        target_opset=17,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as fh:
        fh.write(onnx_model.SerializeToString())

    _validate(output_path, n_features)


def _validate(path: str, n_features: int) -> None:
    sess = rt.InferenceSession(path)
    dummy = np.zeros((1, n_features), dtype=np.float32)
    input_name = sess.get_inputs()[0].name
    result = sess.run(None, {input_name: dummy})
    assert result, "ONNX validation: empty output"
