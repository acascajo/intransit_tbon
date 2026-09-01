"""
El nodo raiz acumula los datos de warm-up en un archivo JSON.
El script entrena un Extended Isolation Forest y lo exporta a ONNX.
"""
import argparse
import sys

from eif_trainer import CorpusError, train_eif
from vocabulary import Vocabulary, VocabularyError, from_file
from onnx_exporter import ExportError, export_to_onnx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to warm-up JSONL file")
    parser.add_argument("--out",  required=True, help="Output ONNX model path")
    parser.add_argument("--metrics", default="config/metrics.json",
                        help="The shared metrics vocabulary the corpus was written against")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument(
        "--allow-mixed-schema",
        action="store_true",
        help="Train on the current schema only when the corpus also holds older records",
    )
    parser.add_argument(
        "--allow-shape-mismatch",
        action="store_true",
        help="Train even though the corpus is not made of the window rows the node scores",
    )
    args = parser.parse_args()

    try:
        vocab = from_file(args.metrics)
        print(f"vocabulary '{vocab.name}' ({vocab.id}): {len(vocab.metrics)} metric(s), "
              f"{len(vocab.feature_names())} feature(s)")
        trained = train_eif(
            data_path=args.data,
            vocab=vocab,
            n_estimators=args.n_estimators,
            contamination=args.contamination,
            allow_mixed_schema=args.allow_mixed_schema,
            allow_shape_mismatch=args.allow_shape_mismatch,
        )
        scale = export_to_onnx(
            trained.model,
            trained.feature_names,
            output_path=args.out,
            training_features=trained.features,
            vocab=vocab,
            trained_rows=trained.report.used,
            population=trained.population,
        )
    except (CorpusError, ExportError, VocabularyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Model exported to {args.out} (score scale {scale:.6g})")
    print("Put it where the root node's model_path points and send it a SIGHUP.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
