from dataclasses import dataclass, asdict


@dataclass
class Config:
    seed: int = 42
    # data
    n_skus: int = 12
    n_days: int = 730
    start_date: str = "2024-01-01"
    # windows / splits (day indices)
    encoder_len: int = 56
    horizon: int = 14
    train_end: int = 560
    val_end: int = 630
    stride: int = 2
    # model
    quantiles: tuple = (0.1, 0.5, 0.9)
    hidden: int = 32
    heads: int = 4
    dropout: float = 0.1
    gnn_layers: int = 2
    hier_attn: bool = True      # False = plain local attention only (ablation)
    # training
    lr: float = 2e-3
    epochs: int = 22
    batch_size: int = 128
    patience: int = 4
    # inventory policy
    lead_time: int = 3
    service_z: float = 1.645

    def to_dict(self):
        return asdict(self)
