"""Print the latest evaluation artifacts for all available models."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main():
    evaluation = ARTIFACTS / "evaluation.json"
    if not evaluation.exists():
        raise SystemExit("Run python scripts/train.py first.")
    report = {"tabular_baseline": json.loads(evaluation.read_text())}

    try:
        import torch
        temporal = ARTIFACTS / "multitask_temporal.pt"
        if temporal.exists():
            payload = torch.load(temporal, map_location="cpu", weights_only=False)
            report["tft_mtl"] = payload.get("metrics", {})
        graph = ARTIFACTS / "product_gnn.pt"
        if graph.exists():
            payload = torch.load(graph, map_location="cpu", weights_only=False)
            report["product_gnn"] = payload.get("metrics", {})
    except ImportError:
        report["neural_models"] = ("torch not installed; install "
                                   "requirements-optional.txt")
    except Exception as exc:
        report["neural_models"] = (f"could not read neural checkpoints: "
                                   f"{type(exc).__name__}")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
