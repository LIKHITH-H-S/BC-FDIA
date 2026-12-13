"""Client and local trainer.

The trainer consumes a ClientRoundData (X, y, n_samples) and does not know or care whether records
are clean or poisoned. No attack information reaches this module.
"""
from __future__ import annotations

import copy
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from ..attacks.client_data import ClientRoundData
from ..seeding import rng
from .model import FDIAMLP, flatten

ClientDataset = ClientRoundData   # the trainer's input type; produced by the P0 data assembly


@dataclass(frozen=True)
class TrainSettings:
    local_epochs: int
    learning_rate: float
    batch_size: int


@dataclass
class ClientUpdate:
    """What a client sends to the server (spec Area 3) plus training diagnostics."""
    client_id: str
    round: int
    n_samples: int
    state: "OrderedDict[str, torch.Tensor]"   # w_k after local training
    delta: torch.Tensor                       # flattened w_k_after - w_global_before
    local_loss_before: float
    local_loss_after: float
    local_epochs: int
    training_seconds: float


def _bce(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float(nn.functional.binary_cross_entropy_with_logits(model(X), y).item())


class LocalTrainer:
    def __init__(self, settings: TrainSettings):
        self.s = settings

    def train(self, global_state, template: FDIAMLP, data: ClientDataset, train_seed: int,
              client_index: int) -> ClientUpdate:
        t0 = time.perf_counter()
        model = copy.deepcopy(template)
        model.load_state_dict(copy.deepcopy(global_state))          # client works on its own copy
        before_flat = flatten(global_state)
        X = torch.from_numpy(np.ascontiguousarray(data.X, dtype=np.float32))
        y = torch.from_numpy(data.y.astype(np.float32))
        loss_before = _bce(model, X, y)
        opt = torch.optim.Adam(model.parameters(), lr=self.s.learning_rate)
        lossf = nn.BCEWithLogitsLoss()
        model.train()
        for epoch in range(self.s.local_epochs):
            order = rng(train_seed, client_index, data.round, epoch).permutation(len(y))
            for start in range(0, len(order), self.s.batch_size):
                idx = torch.from_numpy(order[start:start + self.s.batch_size])
                opt.zero_grad()
                loss = lossf(model(X[idx]), y[idx])
                loss.backward()
                opt.step()
        model.eval()
        state = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
        return ClientUpdate(data.client_id, data.round, data.n_samples, state, flatten(state) - before_flat,
                            loss_before, _bce(model, X, y), self.s.local_epochs, time.perf_counter() - t0)


class Client:
    """A participant: an id, a data provider for each round, and a local trainer."""

    def __init__(self, client_id: str, index: int, data_provider: Callable[[int], ClientDataset],
                 trainer: LocalTrainer):
        self.client_id = client_id
        self.index = index
        self._data = data_provider
        self._trainer = trainer

    def dataset(self, r: int) -> ClientDataset:
        return self._data(r)

    def local_update(self, global_state, template: FDIAMLP, r: int, train_seed: int) -> ClientUpdate:
        data = self._data(r)
        if data.client_id != self.client_id or data.round != r:
            raise ValueError("data provider returned data for the wrong client or round")
        return self._trainer.train(global_state, template, data, train_seed, self.index)
