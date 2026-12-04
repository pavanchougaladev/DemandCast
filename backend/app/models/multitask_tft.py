"""TFT-MTL: Temporal Fusion Transformer for joint sales/inventory forecasting.

This module implements a TFT-*inspired* multi-task architecture that is honest
about its provenance: it follows the main building blocks described in Lim et
al. (2021), "Temporal Fusion Transformers for interpretable multi-horizon time
series forecasting", but it is not a byte-for-byte reproduction of the paper or
of the reference implementation.

Implemented blocks
------------------
* Gated Linear Units (GLU) and Gated Residual Networks (GRN).
* Per-variable GRNs + softmax variable-selection networks (interpretable gates).
* Learned temporal embeddings for day-of-week, day-of-month, month and week.
* LSTM encoder for local temporal context.
* Hierarchical attention: local attention inside temporal segments (e.g. weeks)
  followed by global attention across segment summaries.
* Attention pooling over time and static covariate encoders (SKU/store/category).
* Two quantile output heads trained jointly with an uncertainty-weighted
  multi-task pinball loss.

Install PyTorch to use the model. The rest of DemandCast remains importable and
runnable without torch; the fallback classes raise ImportError on construction.
"""
from __future__ import annotations

try:
    import math
    import torch
    from torch import nn
    import torch.nn.functional as F

    class GatedLinearUnit(nn.Module):
        """GLU: element-wise sigmoid gate used throughout the TFT."""

        def __init__(self, hidden_size: int, dropout: float = 0.0):
            super().__init__()
            self.fc = nn.Linear(hidden_size, hidden_size * 2)
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        def forward(self, x):
            x = self.dropout(self.fc(x))
            value, gate = x.chunk(2, dim=-1)
            return value * torch.sigmoid(gate)

    class GatedResidualNetwork(nn.Module):
        """GRN with optional static context and residual connection."""

        def __init__(self, input_size: int, hidden_size: int,
                     output_size: int | None = None,
                     context_size: int | None = None,
                     dropout: float = 0.1):
            super().__init__()
            self.input_size = input_size
            self.output_size = output_size or input_size
            self.context_size = context_size
            self.fc1 = nn.Linear(input_size + (context_size or 0), hidden_size)
            self.fc2 = nn.Linear(hidden_size, self.output_size)
            self.gate = GatedLinearUnit(self.output_size, dropout)
            self.skip = (nn.Linear(input_size, self.output_size)
                         if input_size != self.output_size else nn.Identity())
            self.norm = nn.LayerNorm(self.output_size)
            self.dropout = nn.Dropout(dropout)
            self.activation = nn.ELU()

        def forward(self, x, context=None):
            residual = x
            if context is not None:
                if self.context_size is None:
                    raise ValueError("GRN was built without context_size")
                x = torch.cat([x, context], dim=-1)
            h = self.fc2(self.dropout(self.activation(self.fc1(x))))
            h = self.gate(h)
            h = self.dropout(h)
            return self.norm(h + self.skip(residual))

    class VariableSelectionNetwork(nn.Module):
        """Soft variable selection with per-variable GRNs.

        Input:  ``[..., n_vars]``
        Output: ``selected [..., hidden]`` and ``weights [..., n_vars]``.
        """

        def __init__(self, n_vars: int, hidden_size: int, dropout: float = 0.1,
                     context_size: int | None = None):
            super().__init__()
            self.n_vars = n_vars
            self.var_grns = nn.ModuleList([
                GatedResidualNetwork(1, hidden_size, hidden_size, dropout=dropout)
                for _ in range(n_vars)
            ])
            self.weight_grn = GatedResidualNetwork(
                n_vars, hidden_size, n_vars, context_size=context_size,
                dropout=dropout)

        def forward(self, x, context=None):
            shape = x.shape
            flat = x.reshape(-1, self.n_vars)
            embedded = torch.stack(
                [grn(flat[:, i:i + 1]) for i, grn in enumerate(self.var_grns)],
                dim=1)
            weights = torch.softmax(self.weight_grn(flat, context), dim=-1)
            selected = (embedded * weights.unsqueeze(-1)).sum(dim=1)
            return (selected.reshape(*shape[:-1], -1),
                    weights.reshape(*shape[:-1], self.n_vars))

    class LearnedTemporalEmbedding(nn.Module):
        """Learned embeddings for calendar fields (dow, dom, month, week)."""

        def __init__(self, cardinalities: dict[str, int], embedding_dim: int = 3):
            super().__init__()
            self.names = list(cardinalities.keys())
            self.embeddings = nn.ModuleDict({
                name: nn.Embedding(cardinality, embedding_dim)
                for name, cardinality in cardinalities.items()
            })
            self.output_dim = embedding_dim * len(self.names)

        def forward(self, indices):
            # indices: [B, T, n_temporal_fields], integer valued.
            if indices is None:
                raise ValueError("Temporal indices are required for learned embeddings")
            parts = [self.embeddings[name](indices[..., i].long())
                     for i, name in enumerate(self.names)]
            return torch.cat(parts, dim=-1)

    class StaticCovariateEncoder(nn.Module):
        """Embeds static identifiers (SKU, store, category) into a context."""

        def __init__(self, cardinalities: dict[str, int], hidden_size: int,
                     embedding_dim: int = 8, dropout: float = 0.1):
            super().__init__()
            self.names = list(cardinalities.keys())
            self.embeddings = nn.ModuleDict({
                name: nn.Embedding(cardinality, min(embedding_dim, 32))
                for name, cardinality in cardinalities.items()
            })
            total = sum(min(embedding_dim, 32) for _ in cardinalities)
            self.proj = nn.Linear(total, hidden_size)
            self.grn = GatedResidualNetwork(hidden_size, hidden_size,
                                            dropout=dropout)

        def forward(self, static):
            parts = [self.embeddings[name](static[:, i].long())
                     for i, name in enumerate(self.names)]
            return self.grn(self.proj(torch.cat(parts, dim=-1)))

    class TemporalHierarchicalAttention(nn.Module):
        """Two-level temporal attention: local segments then global summaries.

        The sequence is split into contiguous segments (e.g. weeks). Attention
        runs *inside* each segment, segment summaries are pooled, and a second
        attention layer exchanges information *across* segments. The resulting
        global context is broadcast back to every timestep.
        """

        def __init__(self, hidden_size: int, heads: int = 4,
                     segment_len: int = 7, dropout: float = 0.1):
            super().__init__()
            self.segment_len = max(2, int(segment_len))
            self.local = nn.MultiheadAttention(hidden_size, heads,
                                               dropout=dropout, batch_first=True)
            self.global_attn = nn.MultiheadAttention(hidden_size, heads,
                                                     dropout=dropout,
                                                     batch_first=True)
            self.local_norm = nn.LayerNorm(hidden_size)
            self.global_norm = nn.LayerNorm(hidden_size)
            self.fuse = GatedResidualNetwork(hidden_size, hidden_size,
                                             dropout=dropout)

        def forward(self, z):
            batch, length, hidden = z.shape
            segment = min(self.segment_len, length)
            pad = (segment - length % segment) % segment
            zp = F.pad(z, (0, 0, 0, pad)) if pad else z
            n_segments = zp.shape[1] // segment
            local_in = zp.reshape(batch * n_segments, segment, hidden)
            local_out, local_weights = self.local(
                local_in, local_in, local_in, need_weights=True,
                average_attn_weights=True)
            local_out = self.local_norm(local_in + local_out)
            local_out = local_out.reshape(batch, n_segments, segment, hidden)
            summaries = local_out.mean(dim=2)
            global_out, global_weights = self.global_attn(
                summaries, summaries, summaries, need_weights=True,
                average_attn_weights=True)
            global_out = self.global_norm(summaries + global_out)
            context = global_out.unsqueeze(2).expand(
                -1, -1, segment, -1).reshape(batch, n_segments * segment, hidden)
            if pad:
                context = context[:, :length]
            return self.fuse(z + context), local_weights, global_weights

    class AttentionPooling(nn.Module):
        """Learned query attention pool over timesteps (temporal importance)."""

        def __init__(self, hidden_size: int):
            super().__init__()
            self.query = nn.Parameter(torch.randn(1, 1, hidden_size))
            self.key = nn.Linear(hidden_size, hidden_size, bias=False)
            self.scale = 1.0 / math.sqrt(hidden_size)

        def forward(self, z):
            scores = torch.matmul(self.key(z), self.query.transpose(1, 2))
            weights = torch.softmax(scores.squeeze(-1) * self.scale, dim=-1)
            return (z * weights.unsqueeze(-1)).sum(dim=1), weights

    class DemandCastMultiTaskTemporalModel(nn.Module):
        """Joint multi-horizon quantile forecaster for demand and inventory.

        Parameters
        ----------
        n_features:
            Number of continuous input features per timestep.
        hidden, heads, horizons, quantiles:
            Standard architecture sizes.
        temporal_cardinalities:
            Mapping such as ``{"dow": 7, "dom": 32, "month": 13, "woy": 54}``.
            When supplied, learned embeddings are concatenated to the inputs.
        static_cardinalities:
            Mapping such as ``{"sku": 40, "store": 3, "category": 4}`` for
            static covariate embeddings.
        """

        def __init__(self, n_features: int, hidden: int = 64, heads: int = 4,
                     horizons: int = 4, quantiles: int = 3,
                     dropout: float = 0.1, lstm_layers: int = 2,
                     segment_len: int = 7,
                     temporal_cardinalities: dict[str, int] | None = None,
                     static_cardinalities: dict[str, int] | None = None,
                     temporal_embedding_dim: int = 3,
                     static_embedding_dim: int = 8):
            super().__init__()
            if heads > 0 and hidden % heads != 0:
                hidden = heads * max(1, hidden // heads)
            self.horizons = int(horizons)
            self.quantiles = int(quantiles)
            self.n_features = int(n_features)
            self.temporal_embedding = (
                LearnedTemporalEmbedding(temporal_cardinalities,
                                         temporal_embedding_dim)
                if temporal_cardinalities else None)
            embed_dim = (self.temporal_embedding.output_dim
                         if self.temporal_embedding is not None else 0)

            self.variable_selection = VariableSelectionNetwork(
                n_features + embed_dim, hidden, dropout=dropout)
            self.lstm = nn.LSTM(hidden, hidden, num_layers=lstm_layers,
                                batch_first=True, dropout=dropout
                                if lstm_layers > 1 else 0.0)
            self.hierarchical_attention = TemporalHierarchicalAttention(
                hidden, heads=heads, segment_len=segment_len, dropout=dropout)
            self.pooling = AttentionPooling(hidden)

            self.static_encoder = (
                StaticCovariateEncoder(static_cardinalities, hidden,
                                       static_embedding_dim, dropout)
                if static_cardinalities else None)
            self.static_fusion = (GatedResidualNetwork(hidden, hidden,
                                                       dropout=dropout)
                                 if static_cardinalities else None)

            def make_head():
                return nn.Sequential(
                    nn.Linear(hidden, hidden // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 2, self.horizons * self.quantiles))

            self.demand_head = make_head()
            self.inventory_head = make_head()
            self._init_weights()

        def _init_weights(self):
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        def forward(self, x, static=None, temporal=None):
            """Forward pass.

            x:        ``[batch, lookback, n_features]``
            static:   optional ``[batch, n_static_fields]`` integer indices
            temporal: optional ``[batch, lookback, n_temporal_fields]`` indices

            Returns a dict with demand/inventory quantiles and interpretability
            tensors (variable and temporal attention weights).
            """
            if x.dim() != 3:
                raise ValueError("Expected x shaped [batch, lookback, features]")
            if self.temporal_embedding is not None:
                if temporal is None:
                    raise ValueError("temporal indices required by this model")
                embeddings = self.temporal_embedding(temporal)
                x = torch.cat([x, embeddings], dim=-1)
            z, variable_weights = self.variable_selection(x)
            z, _ = self.lstm(z)
            z, local_attention, global_attention = self.hierarchical_attention(z)
            pooled, temporal_weights = self.pooling(z)
            if self.static_encoder is not None and static is not None:
                static_context = self.static_encoder(static)
                pooled = self.static_fusion(pooled + static_context)
            demand = self.demand_head(pooled).view(
                -1, self.horizons, self.quantiles)
            inventory = self.inventory_head(pooled).view(
                -1, self.horizons, self.quantiles)
            return {
                "demand_quantiles": demand,
                "inventory_quantiles": inventory,
                "temporal_attention": temporal_weights,
                "variable_attention": variable_weights,
                "hierarchical_local_attention": local_attention,
                "hierarchical_global_attention": global_attention,
            }

    class MultiTaskQuantileLoss(nn.Module):
        """Uncertainty-weighted multi-task pinball loss.

        Instead of hand-tuning the demand/inventory task balance, the model
        learns two log-variance terms following Kendall et al. (2018):
        ``sum(exp(-s_i) * L_i + s_i)``.
        """

        def __init__(self, quantiles=(0.1, 0.5, 0.9), learn_uncertainty=True):
            super().__init__()
            self.register_buffer("quantiles", torch.tensor(quantiles,
                                                           dtype=torch.float32))
            self.learn_uncertainty = learn_uncertainty
            if learn_uncertainty:
                self.log_vars = nn.Parameter(torch.zeros(2))

        def _pinball(self, prediction, target):
            # prediction: [B, H, Q], target: [B, H, 1]
            error = target - prediction
            q = self.quantiles.view(1, 1, -1)
            return torch.maximum(q * error, (q - 1.0) * error).mean()

        def forward(self, prediction, target):
            """target: ``[B, horizons, 2]`` with (sales, inventory) at the end."""
            demand = self._pinball(prediction["demand_quantiles"],
                                   target[..., 0].unsqueeze(-1))
            inventory = self._pinball(prediction["inventory_quantiles"],
                                      target[..., 1].unsqueeze(-1))
            losses = torch.stack([demand, inventory])
            if self.learn_uncertainty:
                log_vars = torch.clamp(self.log_vars, -6.0, 6.0)
                total = (torch.exp(-log_vars) * losses + log_vars).sum()
            else:
                total = losses.sum()
            return total, {"demand_pinball": demand.detach(),
                           "inventory_pinball": inventory.detach()}

except ImportError:  # pragma: no cover - exercised only without torch
    torch = None

    class _TorchRequired:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Install PyTorch to use DemandCast's TFT-MTL model: "
                "pip install torch")

    GatedLinearUnit = _TorchRequired
    GatedResidualNetwork = _TorchRequired
    VariableSelectionNetwork = _TorchRequired
    LearnedTemporalEmbedding = _TorchRequired
    StaticCovariateEncoder = _TorchRequired
    TemporalHierarchicalAttention = _TorchRequired
    AttentionPooling = _TorchRequired
    DemandCastMultiTaskTemporalModel = _TorchRequired
    MultiTaskQuantileLoss = _TorchRequired
