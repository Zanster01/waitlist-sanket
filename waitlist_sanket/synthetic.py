"""Synthetic data generator + logistic-regression training (stdlib only).

The generator encodes *assumptions* (documented below), not real railway
data. Training on it and evaluating on a held-out synthetic split proves
the pipeline is calibrated *to those assumptions* — it does NOT prove
accuracy on real trains. That distinction is the whole point of this
project's honesty section.
"""
from __future__ import annotations

import math
import random

from .model import FEATURE_NAMES, feature_vector

# True (assumed) effects used only to generate synthetic outcomes.
TRUE_EFFECTS = {
    "intercept": 2.9, "log_waitlist": -0.95, "days_saturation": 1.55,
    "log_waitlist_x_days": 0.18,
    "quota_TQ": -1.10, "quota_PQ": -0.35, "quota_RL": -0.55,
    "quota_LD": 0.45, "quota_SS": 0.35,
    "season_peak": -0.85, "season_lean": 0.55,
    "route_metro_metro": -0.65, "route_long_haul": -0.30, "route_short": 0.35,
}
_QUOTA_W = [("GN", 0.55), ("TQ", 0.15), ("PQ", 0.10), ("RL", 0.08),
            ("LD", 0.06), ("SS", 0.06)]
_SEASON_W = [("normal", 0.5), ("peak", 0.3), ("lean", 0.2)]
_ROUTE_W = [("long_haul", 0.35), ("metro_metro", 0.25),
            ("regional", 0.2), ("short", 0.2)]


def _pick(rng, weighted):
    r, acc = rng.random(), 0.0
    for name, w in weighted:
        acc += w
        if r <= acc:
            return name
    return weighted[-1][0]


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def generate(n: int = 6000, seed: int = 42) -> list[dict]:
    """Clearly-labelled synthetic journeys with a confirmed/not outcome."""
    rng = random.Random(seed)
    rows = []
    true_coef = [TRUE_EFFECTS[name] for name in FEATURE_NAMES]
    for _ in range(n):
        waitlist = max(1, int(math.exp(rng.uniform(0, math.log(300)))))
        days = round(rng.uniform(0, 90), 1)
        quota = _pick(rng, _QUOTA_W)
        season = _pick(rng, _SEASON_W)
        route = _pick(rng, _ROUTE_W)
        x = feature_vector(waitlist, days, quota, season, route)
        p = _sigmoid(sum(c * v for c, v in zip(true_coef, x)))
        rows.append({
            "waitlist": waitlist, "days": days, "quota": quota,
            "season": season, "route": route,
            "confirmed": 1 if rng.random() < p else 0,
            "synthetic": True,
        })
    return rows


def _solve(a, b):
    """Gaussian elimination with partial pivoting (small dense system)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def train_logistic(rows, ridge: float = 1.0, iterations: int = 25):
    """IRLS (Newton) logistic regression with a small ridge penalty."""
    dim = len(FEATURE_NAMES)
    coef = [0.0] * dim
    xs = [feature_vector(r["waitlist"], r["days"], r["quota"],
                         r["season"], r["route"]) for r in rows]
    ys = [r["confirmed"] for r in rows]
    for _ in range(iterations):
        grad = [0.0] * dim
        hess = [[0.0] * dim for _ in range(dim)]
        for x, y in zip(xs, ys):
            p = _sigmoid(sum(c * v for c, v in zip(coef, x)))
            w = max(p * (1 - p), 1e-9)
            for i in range(dim):
                grad[i] += x[i] * (y - p)
                xi_w = x[i] * w
                for j in range(dim):
                    hess[i][j] += xi_w * x[j]
        for i in range(1, dim):  # do not penalise intercept
            grad[i] -= ridge * coef[i]
            hess[i][i] += ridge
        step = _solve(hess, grad)
        coef = [c + s for c, s in zip(coef, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return coef


def evaluate(rows, coef) -> dict:
    """AUC, Brier score, log-loss and calibration bins on given rows."""
    scored = []
    for r in rows:
        x = feature_vector(r["waitlist"], r["days"], r["quota"],
                           r["season"], r["route"])
        p = _sigmoid(sum(c * v for c, v in zip(coef, x)))
        scored.append((p, r["confirmed"]))
    # AUC via Mann-Whitney rank statistic.
    pos = [p for p, y in scored if y == 1]
    neg = [p for p, y in scored if y == 0]
    wins = sum(1.0 if pp > nn else 0.5 if pp == nn else 0.0
               for pp in pos for nn in neg) if len(pos) * len(neg) < 4_000_000 else None
    if wins is None:  # rank-based fallback for large inputs
        order = sorted(scored)
        ranks, i = {}, 0
        # average ranks for ties
        sorted_ps = [p for p, _ in order]
        rank_of = {}
        while i < len(order):
            j = i
            while j + 1 < len(order) and sorted_ps[j + 1] == sorted_ps[i]:
                j += 1
            rank_of[i] = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[k] = rank_of[i]
            i = j + 1
        rank_sum_pos = sum(ranks[k] for k, (_, y) in enumerate(order) if y == 1)
        auc = (rank_sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    else:
        auc = wins / (len(pos) * len(neg))
    brier = sum((p - y) ** 2 for p, y in scored) / len(scored)
    eps = 1e-12
    logloss = -sum(y * math.log(max(p, eps)) + (1 - y) * math.log(max(1 - p, eps))
                   for p, y in scored) / len(scored)
    bins = []
    for lo in [i / 10 for i in range(10)]:
        in_bin = [(p, y) for p, y in scored if lo <= p < lo + 0.1 or (lo == 0.9 and p == 1.0)]
        if in_bin:
            bins.append({
                "bin": f"{lo:.1f}-{lo + 0.1:.1f}", "n": len(in_bin),
                "predicted": round(sum(p for p, _ in in_bin) / len(in_bin), 3),
                "observed": round(sum(y for _, y in in_bin) / len(in_bin), 3),
            })
    return {"n": len(rows), "auc": round(auc, 4), "brier": round(brier, 4),
            "log_loss": round(logloss, 4), "calibration_bins": bins,
            "note": "Metrics on SYNTHETIC held-out data only — not real-world accuracy."}
