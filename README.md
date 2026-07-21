# Sigmoid Concordance Loss (SCL)

A drop-in, architecture-agnostic loss for **deep survival prediction** whose
*value* tracks the concordance index (C-index) throughout training.

Deep survival models are evaluated by the C-index but trained on likelihood
objectives (Cox, MTLR, DeepHit). Those likelihood losses can decrease while the
C-index does not move, so their value is an unreliable signal for monitoring,
early stopping, and checkpoint selection — a real problem when a high-capacity
encoder is trained end to end and the C-index is too expensive to recompute
every epoch. The **Sigmoid Concordance Loss** is *value-monotone*: its value
equals one minus the C-index up to a temperature term, so lower loss corresponds
to higher C-index at every point of training, and the validation loss can be
trusted as a cheap proxy for the metric.

This repository accompanies:

> M. Chen, K. Wang, J. Wang. *Value-Monotonicity Matters: A Concordance Loss for
> Deep Survival Prediction*, 2026. arXiv:2607.16802&nbsp;*(add the arXiv link once the preprint is posted)*

## Install

The loss itself needs only PyTorch. Copy `sigmoid_concordance_loss.py` into your
project, or install the requirements for the example:

```bash
pip install -r requirements.txt
```

## Quick start

```python
import torch
from sigmoid_concordance_loss import sigmoid_concordance_loss

model = MyRiskModel()          # any model that outputs one scalar risk per patient
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for xb, tb, eb in loader:      # covariates, time, event (1=event, 0=censored)
    risk = model(xb).squeeze(-1)               # shape (B,), higher = shorter survival
    loss = sigmoid_concordance_loss(risk, tb, eb, temperature=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
```

That is the whole change: keep your backbone and training schedule, and replace
your likelihood loss with this one. Because the loss value is approximately
`1 - C-index`, you can select the checkpoint with the lowest validation loss and
it will be essentially the checkpoint with the highest validation C-index.

See [`USING_THE_LOSS.md`](USING_THE_LOSS.md) for conventions, tips (comparable
pairs, minibatch size, temperature), a convex linear special case, and how to
read the loss value.

## Example

A minimal, self-contained example on synthetic survival data (PyTorch + NumPy
only) that shows the validation loss falling in lockstep with the validation
C-index:

```bash
python examples/train_example.py
```

## Variants

The scalar loss above is the recommended default. If you need a **full survival
curve** `S(t | x)` instead of a single risk score, use the multi-horizon
(MTLR-form) variant in [`variants/`](variants/), which trains a discrete-time head
with the same concordance idea applied at every time horizon. It matches the scalar
loss on discrimination and returns a survival curve, at the cost of weaker
loss-metric coupling and an uncalibrated curve. See
[`variants/VARIANTS.md`](variants/VARIANTS.md) for a decision table, the measured
comparison, and guidance on the number of time bins.

## Conventions

- **Risk score**: one scalar per patient; higher risk means shorter survival
  (same convention as Cox / DeepSurv).
- **Comparable pair** `(i, j)`: patient `i` had the event and patient `j`
  outlived `i` (`event_i = 1` and `time_j > time_i`).
- **Temperature** `tau`: smooths the pairwise comparison; `0.1` is a good default
  and is not tuned per dataset in the paper.

## Reproducing the paper

The paper evaluates the loss across four modalities (tabular, CT/PET, MRI, and
pathology) and eighteen public datasets under a single five-fold
cross-validation protocol. The datasets are public (METABRIC, SUPPORT, GBSG,
FLCHAIN, WHAS500, PBC, NCCTG lung, SEER, TCGA; HECKTOR, Colorectal-Liver-
Metastases, UCSF-PDGM, UPENN-GBM). Preprocessing and evaluation details are in
the paper's Supplementary Material.

## Citation

```bibtex
@article{chen2026scl,
  title   = {Value-Monotonicity Matters: A Concordance Loss for Deep Survival Prediction},
  author  = {Chen, Meixu and Wang, Kai and Wang, Jing},
  year    = {2026},
  journal = {arXiv preprint arXiv:2607.16802}
}
```



## License

MIT License — see [LICENSE](LICENSE).
