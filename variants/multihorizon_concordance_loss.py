"""Multi-horizon (MTLR-form) Sigmoid Concordance Loss for deep survival prediction.

This is the discrete-time / survival-curve variant of the scalar Sigmoid Concordance
Loss (see ``sigmoid_concordance_loss.py``). Instead of a single scalar risk, the model
emits one discrete-time hazard logit per time bin (exactly the output shape of MTLR,
Nnet-survival, or a logistic-hazard head), so it produces a FULL survival curve
S(t_k | x). The loss applies the sigmoid concordance objective at every time horizon to
the cumulative-incidence risk implied by that curve and averages over horizons, so it
targets the TIME-DEPENDENT concordance rather than a single global ranking.

When to use which loss
----------------------
* Use ``sigmoid_concordance_loss`` (scalar) when you want a single risk score and a
  training loss whose value tightly tracks the C-index (loss-metric rank correlation
  ~0.96-0.99), which is the value-monotonicity property of the paper.
* Use THIS multi-horizon loss when your downstream task needs a full survival curve
  S(t | x) or horizon-specific risks. On ten public tabular datasets it MATCHES the
  scalar loss on discrimination (pooled Harrell C-index 0.780 vs 0.785) but its
  loss-metric coupling is weaker and dataset-dependent (~0.71, range 0.45-0.94), and the
  raw curve is not calibrated in absolute level (a pure ranking objective is invariant to
  the overall scale of the hazards). If you need calibrated survival probabilities, add a
  calibration step or a small likelihood anchor on top of the returned curve.

Conventions
-----------
* ``hazard_logits``: (B, K) real-valued logits, one per discrete time bin. The discrete
  hazard in bin k is ``sigmoid(logit_k)`` and the survival is
  ``S(t_k) = prod_{j<=k} (1 - sigmoid(logit_j))``.
* Bins are shared across the batch and increasing in time; define them once from the
  training event times (e.g. quantiles of the event times).
* ``event = 1`` means the event was observed, ``0`` means censored. A pair (i, j) is
  comparable if i had the event and j outlived i (``event_i = 1`` and ``time_j > time_i``).

Reference:
    M. Chen, K. Wang, J. Wang. "Value-Monotonicity Matters: A Concordance Loss for
    Deep Survival Prediction." 2026.
"""
import torch

__all__ = [
    "multihorizon_concordance_loss",
    "survival_from_logits",
    "risk_from_logits",
]


def _pairwise_sigmoid_concordance(risk, time, event, temperature):
    """Mean sigmoid-smoothed misordering rate over comparable pairs (one horizon)."""
    ti = time.unsqueeze(1)
    tj = time.unsqueeze(0)
    comparable = (event.unsqueeze(1) > 0.5) & (tj > ti)          # (B, B)
    if comparable.sum() == 0:
        return None
    diff = risk.unsqueeze(1) - risk.unsqueeze(0)                 # risk_i - risk_j
    per_pair = torch.sigmoid(-diff / temperature) * comparable
    return per_pair.sum() / comparable.sum()


def survival_from_logits(hazard_logits):
    """(B, K) hazard logits -> (B, K) survival S(t_k) = prod_{j<=k} (1 - sigmoid(logit_j))."""
    h = torch.sigmoid(hazard_logits)
    return torch.cumprod(1.0 - h, dim=1)


def risk_from_logits(hazard_logits):
    """(B, K) hazard logits -> (B,) scalar risk = mean cumulative incidence over horizons.

    Higher = higher risk. Use this to rank patients (e.g. to compute the C-index or to
    stratify) from a model trained with ``multihorizon_concordance_loss``.
    """
    return (1.0 - survival_from_logits(hazard_logits)).mean(dim=1)


def multihorizon_concordance_loss(hazard_logits, time, event, temperature=0.1):
    """Multi-horizon (MTLR-form) sigmoid concordance loss.

    Args:
        hazard_logits: (B, K) discrete-time logistic-hazard logits (one per time bin).
        time:          (B,) observed times (event or censoring time).
        event:         (B,) 1 if the event was observed, 0 if censored.
        temperature:   smoothing of the pairwise comparison; 0.1 is a good default.

    Returns:
        scalar loss = mean over time bins of the sigmoid concordance loss on the
        cumulative-incidence risk r_k = 1 - S(t_k). Its value approximates one minus the
        horizon-averaged time-dependent concordance, so lower is better. Bins with no
        comparable pair in the batch are skipped.
    """
    R = 1.0 - survival_from_logits(hazard_logits)               # (B, K) CIF risk per horizon
    K = R.shape[1]
    total = R.new_zeros(())
    n_used = 0
    for k in range(K):
        term = _pairwise_sigmoid_concordance(R[:, k], time, event, temperature)
        if term is not None:
            total = total + term
            n_used += 1
    if n_used == 0:
        return R.new_zeros(())
    return total / n_used
