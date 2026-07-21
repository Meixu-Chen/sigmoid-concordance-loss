"""Sigmoid Concordance Loss (SCL) for deep survival prediction.

A drop-in, architecture-agnostic loss for any model that outputs one scalar risk
per patient. Unlike likelihood losses (Cox, MTLR, DeepHit), the *value* of this
loss tracks the concordance index (C-index) throughout training, so the
validation loss can be trusted for monitoring, early stopping, and checkpoint
selection without recomputing the C-index every epoch.

Reference:
    M. Chen, K. Wang, J. Wang. "A Value-Monotone Concordance Loss for
    Trustworthy Deep Survival Prediction." 2026.

The loss value is approximately (1 - C-index): lower is better, and it can be
read directly as a proxy for the C-index.
"""
import torch

__all__ = ["sigmoid_concordance_loss"]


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
    per_pair = torch.sigmoid(-diff / temperature)          # ->1 when mis-ordered
    return (per_pair * comparable).sum() / comparable.sum()
