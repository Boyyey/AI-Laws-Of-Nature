"""PERCEPTION — neural dynamics model.

MLP that maps [x, u, t] -> dx/dt. Optional torch dependency: import this
module only when torch is installed.
"""

from __future__ import annotations


def dynamics_network(input_dim: int, output_dim: int, hidden: int = 128):
    """Build the smooth MLP dynamics network (torch required)."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(input_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, output_dim),
    )


def train_dynamics_network(X: "object", dX: "object", epochs: int = 500,
                           lr: float = 1e-3, hidden: int = 128):
    """Train MLP to regress derivatives. X, dX are numpy arrays."""
    import numpy as np
    import torch

    X_t = torch.tensor(np.asarray(X, dtype=np.float32))
    y_t = torch.tensor(np.asarray(dX, dtype=np.float32))
    model = dynamics_network(X.shape[1], dX.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    n = len(X_t)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            opt.zero_grad()
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model
