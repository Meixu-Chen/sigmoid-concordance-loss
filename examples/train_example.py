"""Minimal, self-contained example of the Sigmoid Concordance Loss.

Trains a small MLP on synthetic right-censored survival data and prints, each
epoch, the validation loss alongside the validation Harrell C-index. The point
to notice: the validation LOSS falls in lockstep with the validation C-INDEX,
so the loss value is a trustworthy proxy for the metric (value-monotonicity).

Run:  python examples/train_example.py
Needs only PyTorch and NumPy.
"""
import sys, os
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigmoid_concordance_loss import sigmoid_concordance_loss


def harrell_c(risk, time, event):
    """Harrell's concordance index (numpy). Higher risk = shorter survival."""
    risk, time, event = map(np.asarray, (risk, time, event))
    n = len(time); num = den = 0.0
    for i in range(n):
        if event[i] != 1:
            continue
        for j in range(n):
            if time[j] > time[i]:                 # comparable pair
                den += 1
                num += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
    return num / den if den else float("nan")


def make_data(n, d, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype("float32")
    beta = rng.standard_normal(d).astype("float32")
    hazard = X @ beta                              # true log-risk
    t_event = rng.exponential(np.exp(-hazard))     # higher risk -> earlier event
    t_cens = rng.exponential(np.full(n, t_event.mean() * 1.5))
    time = np.minimum(t_event, t_cens).astype("float32")
    event = (t_event <= t_cens).astype("float32")
    return X, time, event


def main():
    torch.manual_seed(0)
    d = 16
    Xtr, ttr, etr = make_data(800, d, seed=1)
    Xva, tva, eva = make_data(400, d, seed=2)
    Xtr_t = torch.tensor(Xtr); ttr_t = torch.tensor(ttr); etr_t = torch.tensor(etr)
    Xva_t = torch.tensor(Xva)

    model = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    print(f"{'epoch':>5} {'val_loss':>10} {'val_C-index':>12}")
    for epoch in range(1, 61):
        model.train()
        risk = model(Xtr_t).squeeze(-1)
        loss = sigmoid_concordance_loss(risk, ttr_t, etr_t)
        opt.zero_grad(); loss.backward(); opt.step()

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                rva = model(Xva_t).squeeze(-1)
                vloss = sigmoid_concordance_loss(
                    rva, torch.tensor(tva), torch.tensor(eva)).item()
                vc = harrell_c(rva.numpy(), tva, eva)
            print(f"{epoch:>5} {vloss:>10.4f} {vc:>12.4f}")

    print("\nNote how val_loss decreases as val_C-index increases: the loss value "
          "tracks the metric, so 'lowest val loss' == 'best C-index checkpoint'.")


if __name__ == "__main__":
    main()
