"""Competing-risks Sigmoid Concordance Loss for deep survival prediction.

A variant of the sigmoid concordance loss (`../sigmoid_concordance_loss.py`) for data with
COMPETING RISKS, where each subject may experience one of several mutually exclusive event
types (for example death from cancer versus death from other causes). The model emits one risk
score per cause, and the loss optimizes the cause-specific concordance for every cause, so its
value tracks the (cause-averaged) cause-specific C-index. This is the value-monotone counterpart
of the cause-specific ranking term used by DeepHit.

For cause k, a pair (i, j) is comparable if subject i experienced cause k at time t_i and
subject j was still event-free at t_i (t_j > t_i, whether j is later censored or experiences any
cause). The loss ranks the cause-k risk of i above that of j:
    L = (1/K) sum_{k=1..K}  mean_{(i,j) comparable for k}  sigma( -(f^k_i - f^k_j) / tau ).

When to use
-----------
Use this when outcomes are competing risks and you care about discriminating each cause
separately (a cause-specific cumulative-incidence ranking). For a single event type, use the
plain scalar `sigmoid_concordance_loss` instead.

Conventions
-----------
* `risk`:  (B, K) tensor, one risk score per cause; higher = higher risk of that cause.
* `event`: (B,) integer tensor, 0 = censored, k in {1..K} = observed cause k.
* `time`:  (B,) observed times.

Reference:
    C. Lee et al. DeepHit: a deep learning approach to survival analysis with competing risks.
    AAAI, 2018 (cause-specific ranking).
    M. Chen, K. Wang, J. Wang. "Value-Monotonicity Matters: A Concordance Loss for Deep
    Survival Prediction." 2026.
"""
import torch

__all__ = ["competing_risks_concordance_loss", "cause_specific_cindex"]


def competing_risks_concordance_loss(risk, time, event, temperature=0.1):
    """Cause-specific sigmoid concordance loss for competing risks.

    Args:
        risk:  (B, K) per-cause risk scores.
        time:  (B,) observed times.
        event: (B,) integer cause labels; 0 = censored, k in {1..K} = cause k.
        temperature: sigmoid smoothing; 0.1 is a good default.

    Returns:
        scalar loss = mean over causes of the cause-specific sigmoid concordance loss. Causes
        with no comparable pair in the batch are skipped.
    """
    B, K = risk.shape
    ti = time.unsqueeze(1)
    tj = time.unsqueeze(0)
    later = tj > ti                                             # (B, B) j event-free at t_i
    total = risk.new_zeros(())
    n_used = 0
    for k in range(1, K + 1):
        case_k = (event == k).unsqueeze(1)                     # i experienced cause k
        comparable = case_k & later
        if comparable.sum() == 0:
            continue
        fk = risk[:, k - 1]
        diff = fk.unsqueeze(1) - fk.unsqueeze(0)
        per_pair = torch.sigmoid(-diff / temperature) * comparable
        total = total + per_pair.sum() / comparable.sum()
        n_used += 1
    if n_used == 0:
        return risk.new_zeros(())
    return total / n_used


@torch.no_grad()
def cause_specific_cindex(risk, time, event, cause):
    """Cause-specific concordance index for one cause (evaluation helper, numpy-free).

    risk: (B,) risk score for `cause`; event: integer labels; returns Harrell-style C for the
    given cause using comparable pairs (i experienced `cause`, t_j > t_i).
    """
    ti = time.unsqueeze(1); tj = time.unsqueeze(0)
    comparable = ((event == cause).unsqueeze(1)) & (tj > ti)
    if comparable.sum() == 0:
        return float("nan")
    diff = risk.unsqueeze(1) - risk.unsqueeze(0)
    conc = (diff > 0).float() + 0.5 * (diff == 0).float()
    return float((conc * comparable).sum() / comparable.sum())
