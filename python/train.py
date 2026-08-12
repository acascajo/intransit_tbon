"""
El nodo raiz acumula los datos de warm-up en un archivo JSON.
El script entrena un Extended Isolation Forest y lo exporta a ONNX.
"""
import argparse
from eif_trainer import train_eif
from onnx_exporter import export_to_onnx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to warm-up JSONL file")
    parser.add_argument("--out",  required=True, help="Output ONNX model path")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--contamination", type=float, default=0.05)
    args = parser.parse_args()

    model, feature_names = train_eif(
        data_path=args.data,
        n_estimators=args.n_estimators,
        contamination=args.contamination,
    )
    export_to_onnx(model, feature_names, output_path=args.out)
    print(f"Model exported to {args.out}")


if __name__ == "__main__":
    main()
