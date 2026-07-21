# Variants of the Sigmoid Concordance Loss

The main loss (`../sigmoid_concordance_loss.py`) ranks patients with a single scalar
risk score and has a training value that tightly tracks the concordance index. These
variants trade some of that value-tracking for a different output or a convex form, so
that the same concordance-based idea covers more use cases.

## Which one should I use?

| You need... | Use | Output | Notes |
|---|---|---|---|
| A scalar risk and a **trustworthy training loss** (loss value tracks the C-index) | **`sigmoid_concordance_loss`** (main) | one risk score | flagship; loss-metric coupling ~0.96-0.99 |
| A **full survival curve** `S(t \| x)` or horizon-specific risks | **`multihorizon_concordance_loss`** | survival curve + scalar risk | matches discrimination; weaker coupling; curve not calibrated |
| **Heavy or covariate-dependent censoring**, and you evaluate with **Uno's** C-index | **`ipcw_concordance_loss`** | one risk score | same discrimination; value tracks Uno's C instead of Harrell's |
| **Competing risks** (several mutually exclusive event types) | **`competing_risks_concordance_loss`** | one risk score per cause | cause-specific ranking; value-monotone counterpart of DeepHit's ranking term |
| A **globally optimal linear** reference | convex ranking SVM (see main paper / `ranksvm_convex.py`) | linear risk score | squared-margin relaxation, convex in the weights |

The rule of thumb: prefer the scalar main loss unless your downstream task genuinely
needs a survival curve, an Uno-weighted objective, or competing-risk causes. Enriching the
loss does not improve discrimination; it only changes the output or the target metric, and in
the multi-horizon case gives back some of the value-tracking property that motivates the method.

## Multi-horizon (MTLR-form) variant

`multihorizon_concordance_loss.py` is a self-contained, PyTorch-only module. The model
emits one discrete-time hazard logit per time bin (the output shape of MTLR,
Nnet-survival, or a logistic-hazard head), and the loss applies the sigmoid concordance
objective at every horizon to the cumulative-incidence risk, averaged over horizons.

```python
import torch
from multihorizon_concordance_loss import (
    multihorizon_concordance_loss, risk_from_logits, survival_from_logits,
)

K = 4                                       # number of discrete time bins (see below)
model = MyDiscreteTimeModel(out_dim=K)      # outputs (B, K) hazard logits

for xb, tb, eb in loader:
    logits = model(xb)                      # (B, K)
    loss = multihorizon_concordance_loss(logits, tb, eb, temperature=0.1)
    opt.zero_grad(); loss.backward(); opt.step()

S    = survival_from_logits(model(xb))      # (B, K) survival curve in [0, 1]
risk = risk_from_logits(model(xb))          # (B,) scalar risk for ranking
```

### How many time bins?

**A small number of bins is best.** The number of bins is simply the output dimension of
the head; it does not need to match any particular time grid for the loss. In a measured
sweep on four tabular datasets (pooled five-fold CV, three seeds), discrimination is
completely flat in the number of bins, while the loss-metric coupling actually *improves*
as the number of bins decreases:

| bins K | Harrell C-index | loss-metric coupling |
|---|---|---|
| 2  | 0.752 | 0.90 |
| 4  | 0.747 | 0.88 |
| 8  | 0.750 | 0.82 |
| 16 | 0.748 | 0.78 |
| 32 | 0.750 | 0.72 |

So **K = 2 to 4 is a good default**: it gives the same discrimination as larger K and the
tightest loss-metric coupling. Use more bins only when you need a finer-resolution survival
curve; too many bins make each bin's events sparse and give back some of the value-tracking
property, without any gain in discrimination.

### Measured behavior (ten public tabular datasets, pooled five-fold CV, three seeds)

| Property | scalar SCL | multi-horizon |
|---|---|---|
| Harrell C-index | 0.785 | 0.780 (tied) |
| Loss-metric coupling | 0.96 (uniform) | ~0.71 (0.45-0.94 by dataset) |
| Curve calibration (integrated Brier) | 0.131 (Breslow) | 0.265 (raw, uncalibrated) |

The multi-horizon variant is for when you need a survival curve, not for higher accuracy.
Because it is a pure ranking objective, the absolute level of the curve is not calibrated;
add an isotonic recalibration of `S(t|x)` or a small likelihood anchor if you need
calibrated probabilities.

A runnable demo is in `examples/train_multihorizon_example.py`.

## IPCW / Uno-weighted variant

`ipcw_concordance_loss.py` weights each comparable pair by an inverse-probability-of-censoring
weight `1/G(t_i)^2`, where `G` is the Kaplan-Meier estimate of the censoring survival function,
so its value tracks **Uno's** C-index rather than Harrell's. Use it when censoring is heavy or
covariate-dependent and you report the Uno (IPCW) C-index or the time-dependent AUC.

```python
import torch
from ipcw_concordance_loss import ipcw_concordance_loss, km_censoring_weights

# precompute IPCW weights once from the training set (recommended over per-batch)
w = torch.tensor(km_censoring_weights(train_time, train_event), dtype=torch.float32)

for xb, tb, eb, wb in loader:          # wb = the precomputed weights for this batch
    risk = model(xb).squeeze(-1)
    loss = ipcw_concordance_loss(risk, tb, eb, ipcw_weight=wb, temperature=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
```

Measured (ten tabular datasets, pooled five-fold CV, three seeds): discrimination is identical
to the plain SCL (Harrell 0.783 vs 0.785, Uno 0.785 vs 0.786), but each loss couples most
tightly to *its own* target metric. The IPCW loss couples to Uno's C better than the plain SCL
does (0.95 vs 0.91 pooled; and much more on individual datasets, for example 0.97 vs 0.83 on
METABRIC and 0.99 vs 0.86 on SUPPORT), while the plain SCL couples slightly better to Harrell's
C. So use the IPCW variant when Uno's C is the metric you will report. Demo:
`examples/train_ipcw_example.py`.

## Competing-risks variant

`competing_risks_concordance_loss.py` is for data with several mutually exclusive event types.
The model emits one risk score per cause, and the loss optimizes the cause-specific concordance
for every cause. `event` is an integer label: `0` = censored, `k in {1..K}` = observed cause k.

```python
import torch
from competing_risks_concordance_loss import (
    competing_risks_concordance_loss, cause_specific_cindex,
)

model = MyModel(out_dim=K)             # (B, K) one risk score per cause
for xb, tb, eb in loader:              # eb in {0..K}
    loss = competing_risks_concordance_loss(model(xb), tb, eb, temperature=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
```

It is the value-monotone counterpart of DeepHit's cause-specific ranking term; its value tracks
the cause-averaged cause-specific concordance. On synthetic two-cause data it drives each
cause-specific C-index to ~0.99. A real competing-risks cohort is needed to benchmark it against
DeepHit; the demo `examples/train_competing_risks_example.py` validates it on synthetic data.
