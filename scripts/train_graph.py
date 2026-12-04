"""Train the inter-product graph attention demand model.

The SKU graph is inferred from the training period only, then a GAT learns
multi-horizon SKU demand using each node's trailing demand/market features.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.agents.product_graph import ProductRelationshipAgent  # noqa: E402
from backend.app.models.gnn import (GraphDemandModel,  # noqa: E402
                                    graph_smoothness_loss, torch)
from backend.app.models.graph_data import (GraphStandardizer,  # noqa: E402
                                           build_graph_panel)

HORIZONS = [7, 14, 28, 56]


def wmape(actual, predicted):
    return float(np.abs(actual - predicted).sum()
                 / max(np.abs(actual).sum(), 1e-8) * 100)


def main():
    if torch is None:
        raise SystemExit("Install PyTorch first: pip install torch")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/demand_history.csv"))
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window", type=int, default=28)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--smoothness", type=float, default=0.02)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    raw = pd.read_csv(args.data, parse_dates=["date"])
    panel = build_graph_panel(raw, window=args.window, horizons=HORIZONS,
                              stride=args.stride)
    anchors = pd.to_datetime(panel.dates)
    unique_anchors = np.sort(np.unique(anchors.values))
    cutoff = unique_anchors[max(0, int(len(unique_anchors) * 0.8) - 1)]
    train_index = np.where(anchors.values <= cutoff)[0]
    val_index = np.where(anchors.values > cutoff)[0]
    graph = ProductRelationshipAgent().fit(raw[raw["date"] <= cutoff])
    graph.save(Path(args.out) / "product_graph.json")
    if len(val_index) < 2:
        split = max(1, int(len(panel) * 0.8))
        train_index = np.arange(split)
        val_index = np.arange(split, len(panel))
    if len(train_index) < 2 or len(val_index) == 0:
        raise SystemExit("Not enough graph samples for a train/validation "
                         "split; generate more history.")
    print(f"nodes={len(panel.skus)} samples={len(panel):,} "
          f"train={len(train_index)} val={len(val_index)} "
          f"edges={len(graph.edges)}")

    standardizer = GraphStandardizer().fit(panel.x[train_index],
                                           panel.y[train_index])
    x_all = standardizer.transform_x(panel.x)
    y_all = standardizer.transform_y(panel.y)
    adjacency = torch.tensor(
        np.asarray(graph.adjacency, dtype=np.float32), dtype=torch.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    adjacency = adjacency.to(device)
    model = GraphDemandModel(
        len(panel.feature_names), hidden=args.hidden, heads=args.heads,
        horizons=len(HORIZONS), dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    huber = torch.nn.HuberLoss(delta=1.0)

    x_train = torch.tensor(x_all[train_index], dtype=torch.float32)
    y_train = torch.tensor(y_all[train_index], dtype=torch.float32)
    x_val = torch.tensor(x_all[val_index], dtype=torch.float32,
                         device=device)
    y_val = torch.tensor(y_all[val_index], dtype=torch.float32,
                         device=device)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=args.batch_size, shuffle=True)

    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            prediction = model(x_val, adjacency)
            losses.append(huber(prediction, y_val).item())
            actual = standardizer.inverse_y(y_val.cpu().numpy())
            forecast = standardizer.inverse_y(prediction.cpu().numpy())
        metrics = {"val_huber": float(np.mean(losses))}
        for index, horizon in enumerate(HORIZONS):
            metrics[f"demand_wmape_{horizon}d"] = round(
                wmape(actual[:, :, index], np.maximum(0, forecast[:, :, index])), 3)
        return metrics

    best = float("inf")
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            prediction = model(xb, adjacency)
            data_loss = huber(prediction, yb)
            loss = data_loss + args.smoothness * graph_smoothness_loss(
                prediction, adjacency)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))
        metrics = evaluate()
        metrics.update({"epoch": epoch, "train_loss": float(np.mean(batch_losses))})
        history.append(metrics)
        print(json.dumps(metrics))
        if metrics["val_huber"] < best - 1e-5:
            best = metrics["val_huber"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "architecture": {"hidden": args.hidden, "heads": args.heads,
                         "dropout": args.dropout},
        "state_dict": model.cpu().state_dict(),
        "skus": panel.skus,
        "feature_names": panel.feature_names,
        "horizons": HORIZONS,
        "window": args.window,
        "adjacency": graph.adjacency.tolist(),
        "graph_edges": graph.edges,
        "standardizer": standardizer.to_dict(),
        "history": history,
        "metrics": final_metrics,
        "model_card": {
            "name": "DemandCast product-graph GAT",
            "type": "two-layer graph attention network",
            "target": "SKU-level demand aggregated across stores",
            "trained_through": str(pd.to_datetime(panel.dates[train_index]).max().date()),
            "training_samples": int(len(train_index)),
            "validation_samples": int(len(val_index)),
            "data_warning": "Synthetic/demo data unless replaced by real data.",
        },
    }
    target = output / "product_gnn.pt"
    torch.save(checkpoint, target)
    print(json.dumps({"saved": str(target), "metrics": final_metrics}, indent=2))


if __name__ == "__main__":
    main()
