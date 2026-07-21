# Using the Sigmoid Concordance Loss

A drop-in loss function for deep survival models. It trains a model whose scalar
risk score orders patients by outcome, and, unlike likelihood losses (Cox,
MTLR, DeepHit), **its value tracks the concordance index (C-index) throughout
training**, so the validation loss can be trusted for monitoring, early
stopping, and checkpoint selection without recomputing the C-index every epoch.

The loss is architecture agnostic. Any model that outputs one scalar risk per
patient (a tabular MLP, a 3D CNN on CT/MRI, an MLP on pathology slide features)
can use it by replacing its likelihood loss with this one.

---

## 1. Quick start

Copy this self-contained function into your project. It has no dependencies
beyond PyTorch.

```python
import torch

def sigmoid_concordance_loss(risk, time, event, temperature=0.1):
    """Smooth concordance loss over comparable patient pairs.

    Args:
        risk:  (B,) tensor of predicted risk scores. HIGHER risk = shorter
               survival (same convention as Cox / DeepSurv).
        time:  (B,) tensor of observed times (event or censoring time).
        event: (B,) tensor, 1 if the event was observed, 0 if censored.
        temperature: smoothing of the pairwise comparison; 0.1 is a good default.

    Returns:
        scalar loss. Its value is approximately (1 - C-index), so lower is
        better and it can be read directly as a proxy for the C-index.
    """
    ti = time.unsqueeze(1)      # (B,1)
    tj = time.unsqueeze(0)      # (1,B)
    # a pair (i, j) is comparable if i had the event and j outlived i
    comparable = (event.unsqueeze(1) > 0.5) & (tj > ti)     # (B,B)
    if comparable.sum() == 0:
        return risk.new_zeros(())
    diff = risk.unsqueeze(1) - risk.unsqueeze(0)            # risk_i - risk_j
    per_pair = torch.sigmoid(-diff / temperature)          # 1 when mis-ordered
    return (per_pair * comparable).sum() / comparable.sum()
```

Minimal training loop:

```python
model = MyRiskModel()          # outputs one scalar per patient
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for xb, tb, eb in loader:      # covariates, time, event
    risk = model(xb).squeeze(-1)               # shape (B,)
    loss = sigmoid_concordance_loss(risk, tb, eb)
    opt.zero_grad(); loss.backward(); opt.step()
```

That is the whole change. Keep your existing backbone and training schedule; only
the loss is different.

---

## 2. Using it from this repository

If you install this package, the same loss is available with an extra
squared-hinge option:

```python
from survloss.runners import pairwise_concordance_loss

loss = pairwise_concordance_loss(risk, time, event, kind="sigmoid", s=0.1)
```

Signature: `pairwise_concordance_loss(h, t, d, kind="sigmoid", m=1.0, s=0.1, topk_frac=1.0)`

- `h` : (B,) risk scores (higher = higher risk).
- `t` : (B,) times.
- `d` : (B,) event indicators (1 = event, 0 = censored).
- `kind` : `"sigmoid"` for the concordance loss described here (recommended);
  `"hinge"` for the squared-hinge variant used as an ablation.
- `s` : temperature for the sigmoid (default 0.1).
- `m` : margin, used only by the hinge variant.
- `topk_frac` : set below 1.0 for a partial-AUC variant that focuses on the
  hardest controls; leave at 1.0 for the standard loss.

Note: the repository default is `kind="hinge"`. Pass `kind="sigmoid"` to get the
loss recommended here.

---

## 3. Conventions and requirements

**Risk direction.** The model outputs a single scalar per patient, where a
higher value means higher risk and shorter survival. This is the same convention
as the Cox partial likelihood, so if you are replacing a Cox head you do not need
to change the sign.

**Inputs.** `risk`, `time`, and `event` are one-dimensional tensors of equal
length `B` (the batch). `event` is 1 for an observed event and 0 for a censored
observation. Times may be in any unit as long as they are consistent.

**Censoring.** Censoring is handled by construction. The loss is computed only
over comparable pairs, that is pairs where the earlier subject had an observed
event, so a censored subject is never assumed to have failed.

**Batch size.** The loss needs comparable pairs inside each batch, so use a batch
large enough to contain several events. On heavily censored data prefer larger
batches. If a batch happens to contain no comparable pair the loss returns zero
for that batch, which is safe.

**Temperature.** Smaller `temperature` makes the loss a sharper approximation of
the true concordance and its value closer to `1 - C-index`, at the cost of
sharper gradients. The default 0.1 works well across tabular, CT, MRI, and
pathology data; you usually do not need to tune it.

---

## 4. Monitoring and checkpoint selection

The main practical benefit is that the loss value tracks the C-index, so:

```python
# validation loss is a reliable stand-in for the validation C-index
val_loss = sigmoid_concordance_loss(model(x_val).squeeze(-1), t_val, e_val)
# select the checkpoint with the lowest validation loss; it is essentially the
# same checkpoint you would pick by the highest validation C-index.
```

With likelihood losses this is not safe, because their value keeps changing
(overfitting or refining a distribution) while the C-index has plateaued, so the
minimum-loss checkpoint can be a much worse model. With this loss the two agree,
which removes the need to recompute the C-index on the full validation set every
epoch.

---

## 5. Turning the risk score into a survival curve

The loss produces a well-ordered risk score, not a survival distribution. If you
need absolute survival probabilities (for a Kaplan-Meier split or an Integrated
Brier Score), fit a nonparametric Breslow baseline on the training set and
combine it with the risk score:

```
S(t | x) = exp( -H0(t) * exp(risk(x)) )
```

where `H0(t)` is the Breslow cumulative baseline hazard estimated from the
training risks and times. This is the same post-hoc step used for the Cox model.

---

## 6. Linear special case

For a linear model, the squared-margin relaxation of this loss is convex and can
be solved to global optimality as a survival ranking support vector machine,
which is useful when a globally optimal linear reference is required. See
`experiments/ranksvm_convex.py` in this repository.

---

## 7. Variants (survival curve, convex linear)

The scalar loss above is the recommended default. If you need a **full survival
curve** `S(t | x)` instead of a single risk score, use the multi-horizon (MTLR-form)
variant in `variants/multihorizon_concordance_loss.py`. It matches the scalar loss on
discrimination and additionally returns a survival curve, at the cost of weaker
loss-metric coupling and an uncalibrated curve. See `variants/VARIANTS.md` for a
decision table, the measured comparison, guidance on the number of time bins, and a
runnable example.

---

## 8. Citation

If you use this loss, please cite the accompanying paper (see the repository
README for the current reference).
