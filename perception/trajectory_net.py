"""PERCEPTION — neural representation learning for derivatives.

Approach 2 from the blueprint: represent each trajectory as a smooth
neural function  x(t) ≈ g_theta(t), then obtain derivatives by automatic
differentiation:  dx/dt = dg_theta/dt. This denoises observations and gives
consistent derivative estimates where finite differences amplify noise.

Requires torch (CPU is fine).
"""

from __future__ import annotations

import numpy as np


def _make_net(input_dim: int, output_dim: int, hidden: int, depth: int):
    import torch.nn as nn

    layers = []
    d = input_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    layers.append(nn.Linear(d, output_dim))
    return nn.Sequential(*layers)


class TrajectoryNet:
    """Smooth neural representation of ONE trajectory x(t)."""

    def __init__(self, t: np.ndarray, X: np.ndarray, hidden: int = 64,
                 depth: int = 3, epochs: int = 3000, lr: float = 3e-3,
                 l2: float = 1e-5, seed: int = 0, smooth_weight: float = 0.0):
        import torch

        self.t_min, self.t_max = float(t.min()), float(t.max())
        span = max(self.t_max - self.t_min, 1e-9)
        tn = (np.asarray(t) - self.t_min) / span * 2 - 1   # -> [-1, 1]
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        Yn = (X - self.X_mean) / self.X_std

        torch.manual_seed(seed)
        self.net = _make_net(1, X.shape[1], hidden, depth)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = torch.nn.MSELoss()

        t_t = torch.tensor(tn, dtype=torch.float32).unsqueeze(1)
        y_t = torch.tensor(Yn, dtype=torch.float32)
        n = len(t_t)
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 512):
                idx = perm[i:i + 512]
                opt.zero_grad()
                pred = self.net(t_t[idx])
                loss = loss_fn(pred, y_t[idx])
                # optional smoothness regularizer on second derivative
                # (in normalized time units; keep weight small!)
                if smooth_weight > 0:
                    tt = t_t[idx].clone().requires_grad_(True)
                    d1 = torch.autograd.grad(
                        self.net(tt).sum(), tt, create_graph=True)[0]
                    d2 = torch.autograd.grad(d1.sum(), tt)[0]
                    loss = loss + smooth_weight * (d2 ** 2).mean()
                loss.backward()
                opt.step()
            sched.step()

        self._torch = torch
        self._t_t = t_t.detach()
        self._y_t = y_t.detach()
        self.span = span

    def _normalize_t(self, t):
        return (np.asarray(t) - self.t_min) / self.span * 2 - 1

    def predict(self, t: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            tn = torch.tensor(self._normalize_t(t), dtype=torch.float32
                              ).unsqueeze(1)
            return (self.net(tn).numpy() * self.X_std + self.X_mean)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """Autodiff derivative dx/dt at the given times."""
        torch = self._torch
        tn = torch.tensor(self._normalize_t(t), dtype=torch.float32,
                          requires_grad=True).unsqueeze(1)
        y = self.net(tn)                       # normalized x, (n, d)
        # per-output autodiff: y[:, j] depends only on its own row of tn,
        # so each column's gradient is the correct per-row derivative.
        cols = []
        for j in range(y.shape[1]):
            cols.append(torch.autograd.grad(
                y[:, j].sum(), tn, retain_graph=(j < y.shape[1] - 1))[0])
        dy_dt_norm = torch.cat(cols, dim=1)    # d y_norm / d t_norm
        # chain rule: dx/dt = (dy_norm/dt_norm) * (X_std / span) * 2
        scale = (self.X_std / self.span) * 2.0
        dX = dy_dt_norm.numpy() * scale
        return dX


def neural_derivatives(t: np.ndarray, X: np.ndarray, **kwargs) -> np.ndarray:
    """Fit g_theta(t) and return autodiff derivatives at sample times."""
    return TrajectoryNet(t, X, **kwargs).derivative(t)


def dataset_neural_derivatives(dataset, hidden: int = 64, depth: int = 3,
                               epochs: int = 2000, seed: int = 0):
    """Per-trajectory neural derivative estimation -> (X_all, dX_all)."""
    Xs, dXs = [], []
    for i, tr in enumerate(dataset.trajectories):
        net = TrajectoryNet(tr.t, tr.X, hidden=hidden, depth=depth,
                            epochs=epochs, seed=seed + i)
        Xs.append(tr.X)
        dXs.append(net.derivative(tr.t))
    return np.vstack(Xs), np.vstack(dXs)
