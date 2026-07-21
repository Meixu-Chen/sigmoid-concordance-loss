"""Minimal example of the competing-risks concordance loss on synthetic two-cause data. Each
cause is driven by a different set of features; the model has one risk head per cause and the
loss optimizes the cause-specific concordance for both. PyTorch + NumPy only.

Run:
    python examples/train_competing_risks_example.py
"""
import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from competing_risks_concordance_loss import (
    competing_risks_concordance_loss, cause_specific_cindex,
)


def make_data(n, d, seed):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype("float32")
    w1 = np.random.RandomState(0).randn(d)
    w2 = np.random.RandomState(1).randn(d)
    t1 = np.exp(-(X @ w1) + 0.2 * rng.randn(n))         # time to cause 1
    t2 = np.exp(-(X @ w2) + 0.2 * rng.randn(n))         # time to cause 2
    cens = np.exp(0.5 * rng.randn(n)) * 3
    tmin = np.minimum(np.minimum(t1, t2), cens)
    event = np.where(cens <= tmin, 0, np.where(t1 <= t2, 1, 2)).astype("int64")
    return X, tmin.astype("float32"), event


def main():
    torch.manual_seed(0)
    D, K = 6, 2
    Xtr, ttr, etr = make_data(2000, D, seed=1)
    Xva, tva, eva = make_data(1000, D, seed=2)
    print("train counts  censored/cause1/cause2:",
          int((etr == 0).sum()), int((etr == 1).sum()), int((etr == 2).sum()))
    Xt, tt, et = torch.tensor(Xtr), torch.tensor(ttr), torch.tensor(etr)

    model = torch.nn.Sequential(torch.nn.Linear(D, 32), torch.nn.ReLU(), torch.nn.Linear(32, K))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    print(f"{'epoch':>5} {'train loss':>11} {'cause1 C':>9} {'cause2 C':>9}")
    for epoch in range(150):
        perm = torch.randperm(len(ttr))
        for b in range(0, len(ttr), 256):
            idx = perm[b:b + 256]
            loss = competing_risks_concordance_loss(model(Xt[idx]), tt[idx], et[idx], temperature=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 30 == 0 or epoch == 149:
            with torch.no_grad():
                r = model(torch.tensor(Xva))
            tvat = torch.tensor(tva); evat = torch.tensor(eva)
            c1 = cause_specific_cindex(r[:, 0], tvat, evat, 1)
            c2 = cause_specific_cindex(r[:, 1], tvat, evat, 2)
            print(f"{epoch:5d} {loss.item():11.4f} {c1:9.3f} {c2:9.3f}")


if __name__ == "__main__":
    main()
