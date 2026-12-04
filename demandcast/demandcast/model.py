"""TFT-MTL: Temporal Fusion Transformer, multi-task (sales + inventory), with
  * a graph-attention layer over the product graph (inter-product relationships)
  * hierarchical attention (local daily window + global weekly) on learned temporal embeddings
  * quantile outputs per task and learned (uncertainty-weighted) task balancing
Pure PyTorch; follows Lim et al. 2021 (GRN / VSN / interpretable multi-head attention).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import KNOWN_CAT_CARD, KNOWN_REAL, KNOWN_CAT, OBS_REAL


class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        return F.glu(self.fc(x), -1)


class GRN(nn.Module):
    def __init__(self, d_in, d_hid, d_out, d_ctx=None, drop=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ctx = nn.Linear(d_ctx, d_hid, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.glu = GLU(d_hid, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(drop)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x, c=None):
        h = self.fc1(x)
        if c is not None and self.ctx is not None:
            c = self.ctx(c)
            if c.dim() == 2 and h.dim() == 3:
                c = c.unsqueeze(1)
            h = h + c
        h = self.drop(self.fc2(F.elu(h)))
        return self.norm(self.skip(x) + self.glu(h))


class VSN(nn.Module):
    """Variable selection: softmax weights over n input variables, each processed by its own GRN."""

    def __init__(self, n, d, d_ctx=None, drop=0.1):
        super().__init__()
        self.flat = GRN(n * d, d, n, d_ctx, drop)
        self.var = nn.ModuleList([GRN(d, d, d, None, drop) for _ in range(n)])

    def forward(self, x, c=None):                   # x [B,(T),n,d]
        w = F.softmax(self.flat(x.flatten(-2), c), -1)
        proc = torch.stack([g(x[..., i, :]) for i, g in enumerate(self.var)], -2)
        return (w.unsqueeze(-1) * proc).sum(-2), w


class InputEmbed(nn.Module):
    def __init__(self, n_real, cat_cards, d):
        super().__init__()
        self.real = nn.ModuleList([nn.Linear(1, d) for _ in range(n_real)])
        self.cat = nn.ModuleList([nn.Embedding(c, d) for c in cat_cards])

    def forward(self, real, cat=None):
        outs = [l(real[..., i:i + 1]) for i, l in enumerate(self.real)]
        if cat is not None:
            outs += [e(cat[..., i]) for i, e in enumerate(self.cat)]
        return torch.stack(outs, -2)


class InterpMHA(nn.Module):
    """TFT interpretable multi-head attention: per-head Q/K, one shared V, heads averaged."""

    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.dk = h, d // h
        self.q = nn.Linear(d, h * self.dk)
        self.k = nn.Linear(d, h * self.dk)
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):                     # mask [T,T] bool, True = may attend
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)
        k = self.k(x).view(B, T, self.h, self.dk).transpose(1, 2)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        a = self.drop(F.softmax(sc.masked_fill(~mask, -1e9), -1))
        o = (a @ self.v(x).unsqueeze(1)).mean(1)
        return self.out(o), a.mean(1)


class DenseGAT(nn.Module):
    """Single-head graph attention over the (small, dense) product graph."""

    def __init__(self, d):
        super().__init__()
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(d) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(d) * 0.1)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, adj):
        z = self.W(self.norm(h))
        e = F.leaky_relu((z @ self.a_src)[:, None] + (z @ self.a_dst)[None, :], 0.2)
        a = F.softmax(e.masked_fill(adj <= 0, -1e9), -1)
        return h + F.elu(a @ z)


class TFTMTL(nn.Module):
    N_TASKS = 2

    def __init__(self, cfg, n_skus, n_cats, adj):
        super().__init__()
        d, H, L = cfg.hidden, cfg.horizon, cfg.encoder_len
        self.cfg, self.L, self.H, self.d = cfg, L, H, d
        self.q = torch.tensor(cfg.quantiles, dtype=torch.float32)
        Kr, Kc, Or = len(KNOWN_REAL), len(KNOWN_CAT), len(OBS_REAL)
        self.enc_names = KNOWN_REAL + KNOWN_CAT + OBS_REAL + ["hist_sales", "hist_inventory"]
        self.dec_names = KNOWN_REAL + KNOWN_CAT
        self.static_names = ["sku_graph_embedding", "category", "base_price"]

        # static path (with product graph)
        self.register_buffer("adj", torch.as_tensor(adj))
        self.sku_emb = nn.Embedding(n_skus, d)
        self.gnn = nn.ModuleList([DenseGAT(d) for _ in range(cfg.gnn_layers)])
        self.cat_emb = nn.Embedding(n_cats, d)
        self.static_real = nn.Linear(1, d)
        self.static_vsn = VSN(3, d, None, cfg.dropout)
        self.ctx = nn.ModuleList([GRN(d, d, d, None, cfg.dropout) for _ in range(4)])   # c_s, c_e, c_h, c_c

        # temporal inputs
        self.emb_known = InputEmbed(Kr, KNOWN_CAT_CARD, d)
        self.emb_obs = InputEmbed(Or + self.N_TASKS, [], d)
        self.enc_vsn = VSN(Kr + Kc + Or + self.N_TASKS, d, d, cfg.dropout)
        self.dec_vsn = VSN(Kr + Kc, d, d, cfg.dropout)
        self.lstm_enc = nn.LSTM(d, d, batch_first=True)
        self.lstm_dec = nn.LSTM(d, d, batch_first=True)
        self.glu_lstm, self.norm_lstm = GLU(d, d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, d, cfg.dropout)

        # learned temporal embeddings + hierarchical attention
        T = L + H
        self.pos_emb = nn.Embedding(T, d)
        self.woy_emb = nn.Embedding(54, d)
        idx = torch.arange(T)
        diff = idx[:, None] - idx[None, :]
        self.register_buffer("local_mask", (diff >= 0) & (diff <= 7))
        W = math.ceil(T / 7)
        wi = torch.arange(W)
        self.register_buffer("glob_mask", wi[:, None] >= wi[None, :])
        self.attn_local = InterpMHA(d, cfg.heads, cfg.dropout)
        self.attn_glob = InterpMHA(d, cfg.heads, cfg.dropout)
        self.glu_a1, self.norm_a1 = GLU(d, d), nn.LayerNorm(d)
        self.glu_a2, self.norm_a2 = GLU(d, d), nn.LayerNorm(d)
        self.pw = GRN(d, d, d, None, cfg.dropout)
        self.glu_out, self.norm_out = GLU(d, d), nn.LayerNorm(d)

        # task heads (quantiles per task) + uncertainty-weighted task balancing
        nq = len(cfg.quantiles)
        self.heads = nn.ModuleList([nn.Sequential(GRN(d, d, d, None, cfg.dropout), nn.Linear(d, nq))
                                    for _ in range(self.N_TASKS)])
        self.log_var = nn.Parameter(torch.zeros(self.N_TASKS))

    def sku_table(self):
        h = self.sku_emb.weight
        for layer in self.gnn:
            h = layer(h, self.adj)
        return h

    def forward(self, b, return_info=False):
        sku = b["sku"]
        st = torch.stack([self.sku_table()[sku], self.cat_emb(b["static_cat"][:, 1]),
                          self.static_real(b["static_real"])], 1)
        s, sw = self.static_vsn(st)
        c_s, c_e, c_h, c_c = [g(s) for g in self.ctx]

        enc_known = self.emb_known(b["enc_kr"], b["enc_kc"])
        enc_obs = self.emb_obs(torch.cat([b["enc_obs"], b["enc_y"]], -1))
        enc_x, enc_w = self.enc_vsn(torch.cat([enc_known, enc_obs], -2), c_s)
        dec_x, dec_w = self.dec_vsn(self.emb_known(b["dec_kr"], b["dec_kc"]), c_s)

        eo, (h, c) = self.lstm_enc(enc_x, (c_h.unsqueeze(0).contiguous(), c_c.unsqueeze(0).contiguous()))
        do, _ = self.lstm_dec(dec_x, (h, c))
        phi = self.norm_lstm(self.glu_lstm(torch.cat([eo, do], 1)) + torch.cat([enc_x, dec_x], 1))
        theta = self.enrich(phi, c_e)

        woy = torch.cat([b["enc_kc"][..., 2], b["dec_kc"][..., 2]], 1)
        theta = theta + self.pos_emb(torch.arange(self.L + self.H, device=theta.device))[None] + self.woy_emb(woy)

        loc_o, loc_a = self.attn_local(theta, self.local_mask)                    # daily, +-7 days, causal
        x = self.norm_a1(theta + self.glu_a1(loc_o))
        wk = F.avg_pool1d(x.transpose(1, 2), 7, 7, ceil_mode=True).transpose(1, 2)   # weekly tokens
        glo_o, glo_a = self.attn_glob(wk, self.glob_mask)                         # global, weekly, causal
        if self.cfg.hier_attn:
            x = self.norm_a2(x + self.glu_a2(glo_o.repeat_interleave(7, 1)[:, : self.L + self.H]))
        out = self.norm_out(self.glu_out(self.pw(x)) + phi)[:, self.L:]
        pred = torch.stack([hd(out) for hd in self.heads], 2)                     # [B,H,2,Q]
        if return_info:
            return pred, dict(static_w=sw, enc_w=enc_w, dec_w=dec_w, attn_local=loc_a, attn_global=glo_a)
        return pred

    def loss(self, pred, y):
        q = self.q.to(pred.device)
        e = y.unsqueeze(-1) - pred
        per_task = torch.maximum(q * e, (q - 1) * e).mean((0, 1, 3))              # [2]
        return (torch.exp(-self.log_var) * per_task + self.log_var).sum(), per_task.detach()
