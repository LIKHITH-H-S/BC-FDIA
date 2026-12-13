"""Approved local FDIA classifier: 15 -> 32 -> ReLU -> 16 -> ReLU -> 1 -> sigmoid.

`forward` returns logits; `predict_proba` applies the sigmoid. Training uses BCEWithLogitsLoss, the
numerically stable form of sigmoid + binary cross-entropy (mathematically identical loss).
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

State = "OrderedDict[str, torch.Tensor]"


class FDIAMLP(nn.Module):
    def __init__(self, n_features: int, hidden: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def build_model(n_features: int, hidden: list[int], init_seed: int) -> FDIAMLP:
    """Initialise under an isolated RNG so the global torch RNG is neither used nor disturbed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        model = FDIAMLP(n_features, hidden)
    return model


class GlobalModel:
    """Holds the server's global parameters. Hands out copies only; never shares tensors."""

    def __init__(self, model: FDIAMLP):
        self._model = model

    @property
    def module(self) -> FDIAMLP:
        return self._model

    def state(self) -> "OrderedDict[str, torch.Tensor]":
        return OrderedDict((k, v.detach().clone()) for k, v in self._model.state_dict().items())

    def load(self, state) -> None:
        self._model.load_state_dict(state)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self._model.parameters())


def flatten(state) -> torch.Tensor:
    return torch.cat([v.detach().reshape(-1).to(torch.float32) for v in state.values()])


def state_sha256(state) -> str:
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def configure_determinism(threads: int) -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
