"""Hyper-parameter optimisation with Optuna (validation pinball loss)."""
from dataclasses import replace

import optuna

from .train import train_tft


def tune(cfg, n_skus, n_cats, adj, train_w, val_w, n_trials=8, epochs=3, seed=0):
    def objective(trial):
        c = replace(cfg, hidden=trial.suggest_categorical("hidden", [16, 32, 48]),
                    heads=trial.suggest_categorical("heads", [2, 4]),
                    dropout=trial.suggest_float("dropout", 0.05, 0.3),
                    lr=trial.suggest_float("lr", 1e-3, 5e-3, log=True),
                    gnn_layers=trial.suggest_int("gnn_layers", 1, 2), epochs=epochs, patience=epochs)
        _, hist = train_tft(c, n_skus, n_cats, adj, train_w, val_w, verbose=False)
        return min(h["val"] for h in hist)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value
