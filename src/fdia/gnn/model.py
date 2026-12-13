"""Approved 2-layer edge-weighted GCN: H1 = ReLU(Â X W1), dropout 0.3, Z = softmax(Â H1 W2), p_k = Z[k, 1].
Â = D^-1/2 (A + I) D^-1/2 with edge weights s_ij and self-loop weight 1 (PyG GCNConv, normalize=True)."""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GCNConv


class ClientGCN(nn.Module):
    def __init__(self, in_features: int = 12, hidden: int = 32, classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.conv1 = GCNConv(in_features, hidden, add_self_loops=True, normalize=True)
        self.conv2 = GCNConv(hidden, classes, add_self_loops=True, normalize=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight) -> torch.Tensor:
        h = torch.relu(self.conv1(x, edge_index, edge_weight))
        h = self.dropout(h)
        return self.conv2(h, edge_index, edge_weight)          # logits; softmax applied by caller

    @torch.no_grad()
    def proba(self, x, edge_index, edge_weight) -> torch.Tensor:
        self.eval()
        return torch.softmax(self.forward(x, edge_index, edge_weight), dim=1)[:, 1]


def build_gcn(seed: int, **kw) -> ClientGCN:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ClientGCN(**kw)
