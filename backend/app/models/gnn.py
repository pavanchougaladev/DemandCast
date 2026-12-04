"""Optional graph attention network for inter-product demand forecasting.

The GAT consumes a fixed SKU graph (from ``ProductRelationshipAgent``) and node
features built from trailing windows. It is deliberately small: the graph is an
auxiliary signal that is blended with the tabular and TFT forecasts rather than
replacing them. A NumPy message-passing fallback lives in the graph agent, so
DemandCast still works when torch is unavailable.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn
    import torch.nn.functional as F

    class GraphAttentionLayer(nn.Module):
        """Multi-head graph attention with weighted adjacency masking."""

        def __init__(self, in_dim: int, out_dim: int, heads: int = 4,
                     dropout: float = 0.1):
            super().__init__()
            self.heads = heads
            self.out_dim = out_dim
            self.proj = nn.Linear(in_dim, out_dim * heads, bias=False)
            self.att_src = nn.Parameter(torch.randn(heads, out_dim) * 0.1)
            self.att_dst = nn.Parameter(torch.randn(heads, out_dim) * 0.1)
            self.bias = nn.Parameter(torch.zeros(out_dim * heads))
            self.dropout = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(out_dim * heads)
            self.register_buffer("last_attention", torch.zeros(0),
                                 persistent=False)

        def forward(self, x, adjacency):
            batch, nodes, _ = x.shape
            h = self.proj(x).view(batch, nodes, self.heads, self.out_dim)
            src = (h * self.att_src).sum(dim=-1)
            dst = (h * self.att_dst).sum(dim=-1)
            scores = F.leaky_relu(
                src.unsqueeze(2) + dst.unsqueeze(1), negative_slope=0.2)
            mask = adjacency > 0
            scores = scores.masked_fill(~mask.unsqueeze(-1), -1e9)
            weights = torch.softmax(scores, dim=2)
            weights = self.dropout(weights)
            self.last_attention = weights.detach().mean(dim=(0, 3))
            output = torch.einsum("bnmh,bmho->bnho", weights, h)
            output = output.reshape(batch, nodes, self.heads * self.out_dim)
            output = output + self.bias
            if x.shape[-1] == output.shape[-1]:
                output = output + x
            return self.norm(F.elu(output))

    class GraphDemandModel(nn.Module):
        """Two-layer GAT producing per-SKU multi-horizon demand."""

        def __init__(self, n_features: int, hidden: int = 64, heads: int = 4,
                     horizons: int = 4, dropout: float = 0.15):
            super().__init__()
            if hidden % heads != 0:
                hidden = heads * max(1, hidden // heads)
            self.horizons = horizons
            self.input = nn.Linear(n_features, hidden)
            out_dim = hidden // heads
            self.layers = nn.ModuleList([
                GraphAttentionLayer(hidden, out_dim, heads, dropout),
                GraphAttentionLayer(hidden, out_dim, heads, dropout),
            ])
            self.head = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, horizons),
            )

        def forward(self, x, adjacency):
            # x: [batch, nodes, features], adjacency: [nodes, nodes]
            h = F.elu(self.input(x))
            for layer in self.layers:
                h = layer(h, adjacency)
            return self.head(h)

    def graph_smoothness_loss(predictions, adjacency):
        """Encourage connected SKUs to receive similar forecasts (L2 edge prior)."""
        if adjacency.numel() == 0:
            return predictions.new_tensor(0.0)
        difference = predictions.unsqueeze(2) - predictions.unsqueeze(1)
        weights = adjacency.unsqueeze(0).unsqueeze(-1)
        return (difference.pow(2) * weights).sum() / (
            weights.sum().clamp(min=1e-6) * predictions.shape[-1])

except ImportError:  # pragma: no cover
    torch = None

    class _TorchRequired:
        def __init__(self, *args, **kwargs):
            raise ImportError("Install PyTorch to use the graph attention "
                              "network: pip install torch")

    GraphAttentionLayer = _TorchRequired
    GraphDemandModel = _TorchRequired

    def graph_smoothness_loss(*args, **kwargs):
        raise ImportError("Install PyTorch to use the graph attention network")
