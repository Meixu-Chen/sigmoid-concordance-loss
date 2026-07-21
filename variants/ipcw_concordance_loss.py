"""IPCW / Uno-weighted Sigmoid Concordance Loss for deep survival prediction.

A variant of the scalar sigmoid concordance loss (`../sigmoid_concordance_loss.py`) that
weights each comparable pair by an inverse-probability-of-censoring weight, so that its value
tracks **Uno's** concordance index rather than Harrell's. Uno's C-index is consistent under
covariate-independent censoring and is less biased than Harrell's when censoring is heavy or
concentrated in the tail, which is common in clinical cohorts.

For a comparable pair (i, j) where subject i had the event at time t_i, the weight is
    w_i = 1 / G(t_i)^2
where G(t) = P(C > t) is the Kaplan-Meier estimate of the censoring survival function. This is
the same weighting used by Uno et al. (2011) for the C-index; the loss is the IPCW-weighted mean
of the smoothed misordering indicator over comparable pairs, so its value approximates one minus
Uno's C-index.

When to use
-----------
* Use the plain `sigmoid_concordance_loss` when censoring is light and you target Harrell's C.
* Use this IPCW variant when censoring is heavy or covariate-dependent and you evaluate with
  Uno's (IPCW) C-index or the time-dependent AUC. Discrimination is typically similar; the point
  is to optimize the estimator you will report and to be robust in the censored tail.

Conventions match the main loss: `risk` higher = shorter survival; `event = 1` observed, `0`
censored; a pair (i, j) is comparable if `event_i = 1` and `time_j > time_i`.

Reference:
    H. Uno et al. On the C-statistics for evaluating overall adequacy of risk prediction
    procedures with censored survival data. Statistics in Medicine, 2011.
    M. Chen, K. Wang, J. Wang. "Value-Monotonicity Matters: A Concordance Loss for Deep
    Survival Prediction." 2026.
"""
import numpy as np
import torch

__all__ = ["ipcw_concordance_loss", "km_censoring_weights"]


def km_censoring_weights(time, event, tau=None, eps=1e-3):
    """Per-sample Uno weight w_i = 1 / G(t_i)^2, with G the KM censoring survival function.

    Args:
        time, event: 1D numpy arrays (or tensors) of times and event indicators (1=event).
        tau: optional truncation time; event times beyond tau get zero weight (Uno truncation).
        eps: floor on G(t) to avoid division blow-up in the tail.

    Returns:
        numpy array of per-sample weights (0 for censored subjects and for events past tau).
    """
    time = np.asarray(time, dtype="float64")
    event = np.asarray(event, dtype="float64")
    # KM estimate of the CENSORING survival: events are the censoring events (1 - event).
    cens = 1.0 - event
    order = np.argsort(time, kind="mergesort")
    t_s, c_s = time[order], cens[order]
    n = len(t_s)
    G = np.ones(n)                                    # G at each unique time, product form
    at_risk = n
    g = 1.0
    # step through in time order, dropping the censoring survival at each censoring event
    uniq = {}
    surv_at = np.empty(n)
    for k in range(n):
        if k > 0 and t_s[k] != t_s[k - 1]:
            pass
        surv_at[k] = g
        # after observing subjects at this time, update at-risk and g if this is a censor time
        # (we update g when leaving the time point; simpler: recompute stepwise below)
    # Robust stepwise KM over unique times
    uniq_times = np.unique(t_s)
    g = 1.0
    Gt = {}
    for ut in uniq_times:
        n_risk = np.sum(t_s >= ut)
        d_c = np.sum((t_s == ut) & (c_s > 0.5))       # censoring events at ut
        Gt[ut] = g                                    # G just before events at ut (left-continuous)
        if n_risk > 0:
            g = g * (1.0 - d_c / n_risk)
    # weight per original sample
    w = np.zeros(len(time))
    for idx in range(len(time)):
        if event[idx] < 0.5:
            continue
        if tau is not None and time[idx] > tau:
            continue
        Gti = max(Gt.get(time[idx], g), eps)
        w[idx] = 1.0 / (Gti ** 2)
    return w


def ipcw_concordance_loss(risk, time, event, ipcw_weight=None, temperature=0.1, tau=None):
    """IPCW / Uno-weighted sigmoid concordance loss.

    Args:
        risk:  (B,) predicted risk scores (higher = shorter survival).
        time:  (B,) observed times.
        event: (B,) 1 if event observed, 0 if censored.
        ipcw_weight: optional (B,) per-sample weights w_i = 1/G(t_i)^2. If None, they are
                     computed from this batch with `km_censoring_weights`. For stability prefer
                     precomputing weights once from the full training set and passing them in.
        temperature: sigmoid smoothing; 0.1 is a good default.
        tau: optional truncation time used only when weights are computed from the batch.

    Returns:
        scalar loss, the IPCW-weighted mean of the smoothed misordering rate. Its value
        approximates one minus Uno's C-index.
    """
    if ipcw_weight is None:
        w_np = km_censoring_weights(time.detach().cpu().numpy() if torch.is_tensor(time) else time,
                                    event.detach().cpu().numpy() if torch.is_tensor(event) else event,
                                    tau=tau)
        ipcw_weight = torch.as_tensor(w_np, dtype=risk.dtype, device=risk.device)
    ti = time.unsqueeze(1)
    tj = time.unsqueeze(0)
    comparable = (event.unsqueeze(1) > 0.5) & (tj > ti)          # (B, B), i is the case
    W = ipcw_weight.unsqueeze(1) * comparable                    # weight keyed on the case i
    denom = W.sum()
    if denom <= 0:
        return risk.new_zeros(())
    diff = risk.unsqueeze(1) - risk.unsqueeze(0)
    per_pair = torch.sigmoid(-diff / temperature) * W
    return per_pair.sum() / denom
