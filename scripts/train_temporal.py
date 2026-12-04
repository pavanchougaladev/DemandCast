"""Train the TFT-MTL joint sales/inventory forecaster.

Example
-------
python scripts/train_temporal.py --epochs 12 --batch-size 128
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

from backend.app.models.multitask_tft import (  # noqa: E402
    DemandCastMultiTaskTemporalModel, MultiTaskQuantileLoss, torch)
from backend.app.models.sequence_data import (  # noqa: E402
    CONTINUOUS_FEATURES, TEMPORAL_CARDINALITIES, SequenceStandardizer,
    build_sequences, build_static_vocab, static_cardinalities)

HORIZONS = [7, 14, 28, 56]
QUANTILES = [0.1, 0.5, 0.9]


def _wmape(actual, predicted):
    return float(np.abs(actual - predicted).sum()
                 / max(np.abs(actual).sum(), 1e-8) * 100)


def main():
    if torch is None:
        raise SystemExit("Install PyTorch first: pip install torch")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/demand_history.csv"))
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lookback", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--segment-len", type=int, default=7)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-sequences", type=int, default=None,
                        help="Cap windows for a fast smoke run.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    raw = pd.read_csv(args.data, parse_dates=["date"])
    vocab = build_static_vocab(raw)
    bundle = build_sequences(raw, lookback=args.lookback, horizons=HORIZONS,
                             vocabulary=vocab, max_sequences=args.max_sequences)
    anchors = pd.to_datetime(bundle.anchors)
    unique_anchors = np.sort(np.unique(anchors.values))
    cutoff = unique_anchors[max(0, int(len(unique_anchors) * 0.8) - 1)]
    train_index = np.where(anchors.values <= cutoff)[0]
    val_index = np.where(anchors.values > cutoff)[0]
    if len(val_index) < 20:
        split = max(1, int(len(bundle) * 0.85))
        train_index = np.arange(split)
        val_index = np.arange(split, len(bundle))
    if len(train_index) == 0 or len(val_index) == 0:
        raise SystemExit(
            "Not enough windows for a train/validation split; generate more "
            "history or reduce the lookback/horizons.")
    print(f"windows={len(bundle):,} train={len(train_index):,} "
          f"val={len(val_index):,}")

    standardizer = SequenceStandardizer().fit(
        bundle.x[train_index], bundle.y[train_index])
    x_all = standardizer.transform_x(bundle.x)
    y_all = standardizer.transform_y(bundle.y)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DemandCastMultiTaskTemporalModel(
        len(CONTINUOUS_FEATURES),
        hidden=args.hidden,
        heads=args.heads,
        horizons=len(HORIZONS),
        quantiles=len(QUANTILES),
        dropout=args.dropout,
        lstm_layers=args.lstm_layers,
        segment_len=args.segment_len,
        temporal_cardinalities=TEMPORAL_CARDINALITIES,
        static_cardinalities=static_cardinalities(vocab),
    ).to(device)
    loss_module = MultiTaskQuantileLoss(QUANTILES).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(loss_module.parameters()),
        lr=args.lr, weight_decay=1e-4)

    def tensors(index, x_source, y_source):
        return (
            torch.tensor(x_source[index], dtype=torch.float32, device=device),
            torch.tensor(bundle.temporal[index], dtype=torch.int64, device=device),
            torch.tensor(bundle.static[index], dtype=torch.int64, device=device),
            torch.tensor(y_source[index], dtype=torch.float32, device=device),
        )

    train_tensors = tensors(train_index, x_all, y_all)
    val_tensors = tensors(val_index, x_all, y_all)
    dataset = torch.utils.data.TensorDataset(*train_tensors)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                                         shuffle=True)

    def evaluate():
        model.eval()
        with torch.no_grad():
            vx, vt, vs, vy = val_tensors
            prediction = model(vx, static=vs, temporal=vt)
            loss, parts = loss_module(prediction, vy)
            demand = standardizer.inverse_task(
                prediction["demand_quantiles"][:, :, 1].cpu().numpy(), 0)
            stock = standardizer.inverse_task(
                prediction["inventory_quantiles"][:, :, 1].cpu().numpy(), 1)
            actual = standardizer.inverse_y(vy.cpu().numpy())
        metrics = {
            "val_pinball": float(loss.item()),
            "val_pinball_raw": float(parts["demand_pinball"].item()
                                    + parts["inventory_pinball"].item()),
            "val_demand_pinball": float(parts["demand_pinball"].item()),
            "val_inventory_pinball": float(parts["inventory_pinball"].item()),
        }
        for index, horizon in enumerate(HORIZONS):
            metrics[f"demand_wmape_{horizon}d"] = round(
                _wmape(actual[:, index, 0], demand[:, index]), 3)
            metrics[f"inventory_wmape_{horizon}d"] = round(
                _wmape(actual[:, index, 1], stock[:, index]), 3)
        return metrics

    best = float("inf")
    best_state = None
    history = []
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for xb, tb, sb, yb in loader:
            optimizer.zero_grad()
            prediction = model(xb, static=sb, temporal=tb)
            loss, _ = loss_module(prediction, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))
        metrics = evaluate()
        metrics["epoch"] = epoch
        metrics["train_pinball"] = float(np.mean(batch_losses))
        history.append(metrics)
        print(json.dumps(metrics))
        if metrics["val_pinball_raw"] < best - 1e-5:
            best = metrics["val_pinball_raw"]
            best_state = {
                "model": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
                "loss": {k: v.detach().cpu().clone()
                         for k, v in loss_module.state_dict().items()},
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state["model"])
        loss_module.load_state_dict(best_state["loss"])
    final_metrics = evaluate()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "architecture": {
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lstm_layers": args.lstm_layers,
            "segment_len": args.segment_len,
        },
        "state_dict": model.cpu().state_dict(),
        "features": list(CONTINUOUS_FEATURES),
        "horizons": HORIZONS,
        "quantiles": QUANTILES,
        "lookback": args.lookback,
        "temporal_fields": list(TEMPORAL_CARDINALITIES),
        "temporal_cardinalities": TEMPORAL_CARDINALITIES,
        "static_fields": list(vocab),
        "static_vocab": vocab,
        "static_cardinalities": static_cardinalities(vocab),
        "standardizer": standardizer.to_dict(),
        "history": history,
        "metrics": final_metrics,
        "model_card": {
            "name": "DemandCast TFT-MTL",
            "class": "DemandCastMultiTaskTemporalModel",
            "tasks": ["sales", "inventory"],
            "loss": "uncertainty-weighted multi-task pinball (p10/p50/p90)",
            "trained_through": str(pd.to_datetime(bundle.anchors[train_index]).max().date()),
            "training_windows": int(len(train_index)),
            "validation_windows": int(len(val_index)),
            "data_warning": "Synthetic/demo data unless replaced by real data.",
        },
    }
    target = output / "multitask_temporal.pt"
    torch.save(checkpoint, target)
    print(json.dumps({"saved": str(target), "metrics": final_metrics}, indent=2))


if __name__ == "__main__":
    main()
