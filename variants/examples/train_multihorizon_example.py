"""Minimal, self-contained example of the multi-horizon (MTLR-form) concordance loss.

Trains a small discrete-time model on synthetic survival data and shows that the
validation C-index rises as the loss falls, and that the model yields a full survival
curve S(t | x). PyTorch + NumPy only.

Run:
    python examples/train_multihorizon_example.py
"""
import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multihorizon_concordance_loss import (
    multihorizon_concordance_loss, risk_from_logits, survival_from_logits,
)


_W = np.random.RandomState(0).randn(8)                          # fixed true risk direction


def make_data(n, d, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype("float32")
    linpred = X @ _W[:d]
    time = np.exp(-linpred + 0.1 * rng.randn(n))                # higher risk -> shorter time
    event = (rng.rand(n) < 0.8).astype("float32")              # 20% censored
    return X, time.astype("float32"), event


def harrell_c(risk, time, event):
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
    D, K = 8, 10                                                # 8 features, 10 time bins
    Xtr, ttr, etr = make_data(2000, D, seed=1)
    Xva, tva, eva = make_data(1000, D, seed=2)
    Xtr_t = torch.tensor(Xtr)
    ttr_t, etr_t = torch.tensor(ttr), torch.tensor(etr)

    # a discrete-time head: outputs K hazard logits per patient
    model = torch.nn.Sequential(
        torch.nn.Linear(D, 32), torch.nn.ReLU(),
        torch.nn.Linear(32, K),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-3)

    print(f"{'epoch':>5} {'train loss':>11} {'val C-index':>12}")
    for epoch in range(150):
        model.train()
        perm = torch.randperm(len(ttr))
        for b in range(0, len(ttr), 256):
            idx = perm[b:b + 256]
            logits = model(Xtr_t[idx])
            loss = multihorizon_concordance_loss(logits, ttr_t[idx], etr_t[idx], temperature=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 30 == 0 or epoch == 149:
            model.eval()
            with torch.no_grad():
                risk_va = risk_from_logits(model(torch.tensor(Xva))).numpy()
            print(f"{epoch:5d} {loss.item():11.4f} {harrell_c(risk_va, tva, eva):12.3f}")

    # the model also gives a full survival curve per patient
    with torch.no_grad():
        S = survival_from_logits(model(torch.tensor(Xva[:3]))).numpy()
    print("\nSurvival curves S(t_k | x) for 3 validation patients "
          "(monotone decreasing, in [0, 1]):")
    print(np.round(S, 3))


if __name__ == "__main__":
    main()
