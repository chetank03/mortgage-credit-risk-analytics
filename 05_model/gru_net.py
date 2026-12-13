"""GRU default model, shared by train_local.py and the dashboard."""
import torch
from torch import nn


class GRUNet(nn.Module):
    """12-month history -> GRU, concatenated with static z-scores and category embeddings."""

    def __init__(self, seq_dim, n_stat, sizes):
        super().__init__()
        self.gru = nn.GRU(seq_dim, 64, batch_first=True)
        self.emb = nn.ModuleList(nn.Embedding(n, min(8, n)) for n in sizes)
        d = 64 + n_stat + sum(min(8, n) for n in sizes)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 1))

    def forward(self, s, x, c):
        _, h = self.gru(s)
        e = [m(c[:, i]) for i, m in enumerate(self.emb)]
        return self.head(torch.cat([h[-1], x, *e], 1)).squeeze(1)
