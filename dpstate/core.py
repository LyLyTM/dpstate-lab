"""Exact small-scale model of cross-step numerical state leakage in DP-SGD.

Reconstruction from the abstract of arXiv:2612.32043 (Commey, submitted
19 Dec 2026).  Only the abstract was read, so every mechanism below is an
explicit toy reconstruction, not a reproduction of the author's proofs or
GPU measurements:

* A low-precision tensor is modelled as a rational grid: with scale ``s``
  (the amax the scale was derived from) and ``levels`` mantissa steps, the
  representable values are ``k * s / levels`` for ``|k| <= levels``,
  rounded to nearest (ties away from zero) and saturated at ``+-s``.
* Delayed amax: the scale at a step is the maximum amax seen in a ring
  buffer of the previous ``H`` steps.  A single large record at step 0
  therefore fixes a coarse grid for the next ``H`` benign steps.
* Shared scale: one per-tensor scale for a whole minibatch, so one record
  coarsens the grid for every benign row in the same step.
* Dynamic loss scale: overflow halves the loss scale; it doubles back
  after ``K`` consecutive clean steps (GradScaler-style), doubling the
  effective quantisation step in unscaled units meanwhile.
* Stateless per-row scaling (RowWise): each row's scale comes from that
  row alone, so a record cannot touch benign rows or future steps.

All separations are exact ``Fraction`` objects.  Floats appear only where
the quantity is intrinsically transcendental: Gaussian privacy profiles,
ROC-AUC of a log-likelihood-ratio auditor, and entropies.
"""

from __future__ import annotations

import math
from fractions import Fraction
from math import comb

F = Fraction


# --------------------------------------------------------------------------
# Rational quantisation grid
# --------------------------------------------------------------------------

def quantize(x: F, scale: F, levels: int) -> F:
    """Round ``x`` to the grid ``k * scale / levels``, saturating at scale."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    if levels <= 0:
        raise ValueError("levels must be positive")
    step = scale / levels
    mag = abs(x) / step
    k = mag.numerator // mag.denominator  # floor
    if mag - k >= F(1, 2):
        k += 1
    if k > levels:
        k = levels
    out = k * step
    return out if x >= 0 else -out


def quantize_vector(xs, scale: F, levels: int):
    return [quantize(x, scale, levels) for x in xs]


def erase_threshold(g: F, levels: int) -> F:
    """Smallest scale above which ``g`` quantises to exactly zero.

    ``quantize(g, s, levels) == 0`` iff ``|g| < s / (2 * levels)``, i.e.
    ``s > 2 * levels * |g|``.  At equality the tie rounds away from zero,
    so the threshold itself does not erase.
    """
    return 2 * levels * abs(g)


def step_difference(g: F, scale_present: F, scale_absent: F, levels: int) -> F:
    """Per-step released-mean difference (absent minus present world)."""
    return quantize(g, scale_absent, levels) - quantize(g, scale_present, levels)


# --------------------------------------------------------------------------
# Delayed amax ring buffer
# --------------------------------------------------------------------------

def delayed_differences(
    g: F,
    record_amax: F,
    benign_amax: F,
    horizon: int,
    levels: int,
    steps: int,
    amax_cap: F | None = None,
    flush_every: int | None = None,
):
    """Differences on benign steps 1..``steps`` after a step-0 record.

    The record's amax (optionally capped before entering the buffer) sets
    the scale for the next ``horizon`` steps; a buffer flush every
    ``flush_every`` steps truncates the influence to that many steps.
    In the absent world the scale is always ``benign_amax``.
    """
    eff_amax = record_amax if amax_cap is None else min(record_amax, amax_cap)
    reach = horizon if flush_every is None else min(horizon, flush_every)
    scale_present = max(eff_amax, benign_amax)
    diffs = []
    for t in range(1, steps + 1):
        s = scale_present if t <= reach else benign_amax
        diffs.append(step_difference(g, s, benign_amax, levels))
    return diffs


def decay_differences(
    g: F,
    record_amax: F,
    benign_amax: F,
    rho: F,
    levels: int,
    steps: int,
):
    """Exponentially decaying amax state: ``s_t = max(benign, A * rho**t)``."""
    diffs = []
    state = record_amax
    for _ in range(1, steps + 1):
        state = state * rho
        s = max(state, benign_amax)
        diffs.append(step_difference(g, s, benign_amax, levels))
    return diffs


def separation_sq(diffs) -> F:
    """Squared L2 separation of the frozen transcript (exact)."""
    return sum((d * d for d in diffs), F(0))


def separation(diffs) -> float:
    return math.sqrt(float(separation_sq(diffs)))


def rowwise_differences(g: F, horizon: int, levels: int, steps: int):
    """Stateless per-row scaling: benign rows/steps are untouched."""
    return [F(0)] * steps


def affected_fraction(q: F, horizon: int) -> F:
    """Fraction of steps whose scale a record can touch under Poisson
    subsampling with rate ``q`` per step and an ``horizon``-step buffer:
    a step is affected iff the record was sampled in one of the previous
    ``horizon`` steps, probability ``1 - (1 - q)**horizon`` (exact)."""
    return 1 - (1 - q) ** horizon


# --------------------------------------------------------------------------
# Shared per-tensor scale inside one minibatch
# --------------------------------------------------------------------------

def shared_batch_sums(n: int, g: F, record_value: F, record_amax: F,
                      clip: F, levels: int):
    """Released gradient *sums* with one shared scale for the batch.

    Absent world: ``n`` benign rows of value ``g``, scale from the benign
    amax ``|g|``.  Present world: one row is the record (its released
    value is clipped to ``clip`` first, as DP-SGD requires) but the
    shared scale comes from the record's unclipped amax, coarsening the
    grid for every benign row too.
    """
    benign_scale = abs(g)
    absent = n * quantize(g, benign_scale, levels)
    clipped = max(-clip, min(clip, record_value))
    present = quantize(clipped, record_amax, levels) + (n - 1) * quantize(
        g, record_amax, levels
    )
    return absent, present


def shared_batch_difference(n: int, g: F, record_value: F, record_amax: F,
                            clip: F, levels: int) -> F:
    absent, present = shared_batch_sums(
        n, g, record_value, record_amax, clip, levels
    )
    return absent - present


# --------------------------------------------------------------------------
# Dynamic loss scale (GradScaler-style)
# --------------------------------------------------------------------------

def loss_scale_steps(overflow_at_zero: bool, growth_interval: int, steps: int):
    """Effective quantisation-step multiplier on benign steps 1..``steps``.

    An overflow at step 0 halves the loss scale, doubling the grid step
    in unscaled units; after ``growth_interval`` consecutive clean steps
    the scale doubles back.  Returns multipliers (Fractions, 1 or 2).
    """
    mult = F(2) if overflow_at_zero else F(1)
    clean = 0
    out = []
    for _ in range(steps):
        out.append(mult)
        clean += 1
        if mult > 1 and clean >= growth_interval:
            mult = F(1)
    return out


def loss_scale_differences(g: F, base_step: F, growth_interval: int,
                           steps: int):
    """Differences when the benign grid step is ``base_step`` normally and
    ``2 * base_step`` while the loss scale is halved.  The grid here is a
    plain lattice ``k * step`` (no saturation), modelled by choosing a
    scale large enough never to saturate."""
    diffs = []
    for mult in loss_scale_steps(True, growth_interval, steps):
        step_present = base_step * mult
        # lattice quantisation with the given step: scale = step * levels
        levels = 10 ** 6
        q_present = quantize(g, step_present * levels, levels)
        q_absent = quantize(g, base_step * levels, levels)
        diffs.append(q_absent - q_present)
    return diffs


# --------------------------------------------------------------------------
# Multi-coordinate rows: shared scale vs per-row scale
# --------------------------------------------------------------------------

def vector_difference(benign, record_amax: F, levels: int):
    """Per-coordinate differences for one benign row under a shared scale
    set by ``record_amax``, versus its own per-row scale ``max|benign|``."""
    own_scale = max(abs(x) for x in benign)
    return [
        quantize(x, own_scale, levels) - quantize(x, record_amax, levels)
        for x in benign
    ]


def quantisation_mse(xs, scale: F, levels: int) -> F:
    """Mean squared quantisation error of a row under the given scale."""
    return sum(
        ((x - quantize(x, scale, levels)) ** 2 for x in xs), F(0)
    ) / len(xs)


# --------------------------------------------------------------------------
# The scale itself as an un-noised channel
# --------------------------------------------------------------------------

def scale_bucket(amax: F) -> int:
    """Power-of-two bucket a logged scale reveals: ceil(log2(amax))."""
    if amax <= 0:
        raise ValueError("amax must be positive")
    b = 0
    if amax >= 1:
        while F(2) ** b < amax:
            b += 1
    else:
        while F(2) ** b >= amax:
            b -= 1
        b += 1
    return b


def bucket_entropy(amaxes, probs) -> float:
    """Entropy (bits) of the power-of-two scale bucket under a prior over
    record amax values.  If the scale is logged/released, this is exactly
    the mutual information about the record: the bucket is deterministic
    given the record, and no DP noise ever touches it."""
    bucket_p: dict[int, F] = {}
    for a, p in zip(amaxes, probs):
        bucket_p[scale_bucket(a)] = bucket_p.get(scale_bucket(a), F(0)) + p
    return -sum(float(p) * math.log2(float(p)) for p in bucket_p.values())


# --------------------------------------------------------------------------
# Gaussian privacy profile, trigger mixture, naive accountant
# --------------------------------------------------------------------------

def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def phi_inv(p: float) -> float:
    lo, hi = -12.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def delta_gaussian(eps: float, mu: float) -> float:
    """Hockey-stick divergence of N(mu,1) vs N(0,1) at e**eps (GDP)."""
    if mu <= 0:
        return 0.0
    return phi(-eps / mu + mu / 2) - math.exp(eps) * phi(-eps / mu - mu / 2)


def epsilon_gaussian(delta: float, mu: float) -> float:
    lo, hi = 0.0, 400.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if delta_gaussian(mid, mu) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def auc(mu: float) -> float:
    """ROC-AUC of the optimal LLR auditor between N(0,1) and N(mu,1)."""
    return phi(mu / math.sqrt(2.0))


def mu_for_auc(target: float) -> float:
    return math.sqrt(2.0) * phi_inv(target)


def delta_trigger(eps: float, q: float, mu: float) -> float:
    """Exact hockey-stick divergence for the shared-trigger mixture.

    Present world: with probability ``1 - q`` the record is never sampled
    at step 0 and the transcript is exactly the absent world's; with
    probability ``q`` it triggers the buffer and the whole frozen
    transcript shifts by separation ``mu`` (in noise units).  So
    ``P = (1-q) N(0,1) + q N(mu,1)`` against ``Q = N(0,1)`` along the
    shift direction.  Closed form via the LLR threshold.
    """
    if mu <= 0 or q <= 0:
        return 0.0
    if q >= 1.0:
        return delta_gaussian(eps, mu)
    t = math.log((math.exp(eps) - 1.0 + q) / q)
    return (1.0 - q - math.exp(eps)) * phi(-mu / 2 - t / mu) + q * phi(
        mu / 2 - t / mu
    )


def epsilon_trigger(delta: float, q: float, mu: float) -> float:
    lo, hi = 0.0, 400.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if delta_trigger(mid, q, mu) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def delta_naive(eps: float, horizon: int, q: float, per_step_mu: float) -> float:
    """What a per-step accountant *thinks* the divergence is.

    It models ``K ~ Binomial(horizon, q)`` independent participations,
    each shifting one step by ``per_step_mu``, so conditional on ``K``
    the transcript is ``N(sqrt(K) * per_step_mu, 1)`` along the shift
    direction.  The likelihood ratio is monotone in the sufficient
    statistic ``Z``, giving an exact threshold form.
    """
    weights = []
    for k in range(horizon + 1):
        p = comb(horizon, k) * q ** k * (1.0 - q) ** (horizon - k)
        if p > 0:
            weights.append((p, math.sqrt(k) * per_step_mu))
    def log_ratio(z: float) -> float:
        terms = [math.log(p) + mu * z - mu * mu / 2 for p, mu in weights]
        m = max(terms)
        return m + math.log(sum(math.exp(t - m) for t in terms))

    lo, hi = -30.0, 60.0
    if log_ratio(hi) <= eps:
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if log_ratio(mid) < eps:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    return sum(p * phi(mu - z) for p, mu in weights) - math.exp(eps) * phi(-z)


def epsilon_naive(delta: float, horizon: int, q: float,
                  per_step_mu: float) -> float:
    lo, hi = 0.0, 400.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if delta_naive(mid, horizon, q, per_step_mu) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
