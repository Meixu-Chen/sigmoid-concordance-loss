"""Minimal example of the IPCW / Uno-weighted concordance loss under heavy, covariate-dependent
censoring. Precomputes the inverse-probability-of-censoring weights once from the training set
and trains a scalar risk model. PyTorch + NumPy only.

Run:
    python examples/train_ipcw_example.py
"""
import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ipcw_concordance_loss import ipcw_concordance_loss, km_censoring_weights


def make_data(n, d, seed):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype("float32")
    w = rng.RandomState(0).randn(d) if False else np.random.RandomState(0).randn(d)
    lin = X @ w
    t = np.exp(-lin + 0.2 * rng.randn(n))
    c = np.exp(-0.3 * lin + 0.5 * rng.randn(n))          # censoring depends on covariates
    obs = np.minimum(t, c).astype("float32")
    event = (t <= c).astype("float32")
    return X, obs, event


def cindex(risk, time, event):
    n = c = 0.0
    for i in range(len(time)):
        if event[i] < 0.5:
            continue
        for j in range(len(time)):
            if time[j] > time[i]:
                n += 1
                c += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
    return c / max(n, 1)


def main():
    torch.manual_seed(0)
    D = 6
    Xtr, ttr, etr = make_data(1500, D, seed=1)
    Xva, tva, eva = make_data(800, D, seed=2)
    print(f"train event rate: {etr.mean():.2f} (heavy, covariate-dependent censoring)")

    # precompute IPCW weights ONCE from the training set (recommended over per-batch)
    w_tr = torch.tensor(km_censoring_weights(ttr, etr), dtype=torch.float32)
    Xtr_t, ttr_t, etr_t = torch.tensor(Xtr), torch.tensor(ttr), torch.tensor(etr)

    model = torch.nn.Sequential(torch.nn.Linear(D, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    print(f"{'epoch':>5} {'train loss':>11} {'val C-index':>12}")
    for epoch in range(150):
        perm = torch.randperm(len(ttr))
        for b in range(0, len(ttr), 256):
            idx = perm[b:b + 256]
            risk = model(Xtr_t[idx]).squeeze(-1)
            loss = ipcw_concordance_loss(risk, ttr_t[idx], etr_t[idx],
                                         ipcw_weight=w_tr[idx], temperature=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 30 == 0 or epoch == 149:
            with torch.no_grad():
                rv = model(torch.tensor(Xva)).squeeze(-1).numpy()
            print(f"{epoch:5d} {loss.item():11.4f} {cindex(rv, tva, eva):12.3f}")


if __name__ == "__main__":
    main()
