"""Training loop for the residual network."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import TrainConfig
from ..data.dataset import ResidualPointDataset


def set_seed(seed: int) -> None:
    """Seed all RNGs for reproducibility (Python, NumPy, Torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    test_loss: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    best_loss: float = float("inf")
    best_epoch: int = 0


class Trainer:
    """Encapsulates model optimisation with a pure data-fitting MSE loss."""

    def __init__(
        self,
        cfg: TrainConfig,
        model: nn.Module,
        train_ds: ResidualPointDataset,
        test_ds: Optional[ResidualPointDataset] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device)
        self.train_ds = train_ds
        self.test_ds = test_ds

        # num_workers=0 is safest on macOS (avoids fork/spawn issues).
        self.loader = DataLoader(
            train_ds,
            batch_size=min(cfg.batch_size, len(train_ds)),
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=cfg.lr_factor,
            patience=cfg.lr_patience,
        )
        self.loss_fn = nn.MSELoss()
        self.history = TrainHistory()

    # ------------------------------------------------------------------
    def _epoch_loss(self, loader: DataLoader) -> float:
        total, count = 0.0, 0
        for features, target, _u_lin in loader:
            features = features.to(self.device)
            target = target.to(self.device)
            pred = self.model(features)
            loss = self.loss_fn(pred, target)
            n = features.shape[0]
            total += loss.item() * n
            count += n
        return total / max(count, 1)

    # ------------------------------------------------------------------
    def train(self, verbose_every: int = 50) -> TrainHistory:
        n = self.cfg.epochs
        for epoch in range(1, n + 1):
            self.model.train()
            for features, target, _u_lin in self.loader:
                features = features.to(self.device)
                target = target.to(self.device)
                self.optimizer.zero_grad()
                # MSE on the residual == MSE on the corrected field, since
                # u_res = u_true - u_lin.
                pred = self.model(features)
                loss = self.loss_fn(pred, target)
                loss.backward()
                self.optimizer.step()

            self.model.eval()
            with torch.no_grad():
                tr = self._epoch_loss(self.loader)
                te = (
                    self._epoch_loss(
                        DataLoader(
                            self.test_ds,
                            batch_size=self.cfg.batch_size,
                            shuffle=False,
                            num_workers=0,
                        )
                    )
                    if self.test_ds is not None
                    else float("nan")
                )

            self.history.train_loss.append(tr)
            self.history.test_loss.append(te)
            self.history.lr.append(self.optimizer.param_groups[0]["lr"])
            self.scheduler.step(tr)

            if tr < self.history.best_loss:
                self.history.best_loss = tr
                self.history.best_epoch = epoch

            if verbose_every and (
                epoch % verbose_every == 0 or epoch == 1 or epoch == n
            ):
                msg = (
                    f"epoch {epoch:4d}/{n} | train MSE {tr:.3e} "
                    f"| lr {self.optimizer.param_groups[0]['lr']:.2e}"
                )
                if not np.isnan(te):
                    msg += f" | test MSE {te:.3e}"
                print(msg, flush=True)

        return self.history

    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "config": self.cfg,
                "history": self.history,
            },
            path,
        )
