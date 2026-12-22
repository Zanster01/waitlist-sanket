"""WaitlistSanket model: logistic-style confirmation probability.

IMPORTANT HONESTY NOTE
----------------------
There is NO real Indian Railways / IRCTC data in this project, and no
scraping. The coefficients below were fitted (IRLS logistic regression,
see synthetic.py) on a *clearly-labelled synthetic* dataset generated
from hand-chosen assumptions about how waitlists behave. So the output
is a transparent, calibrated-on-synthetic-data *estimate for learning
and planning*, not an official prediction and not a guarantee. Real
confirmation depends on cancellations, chart preparation, quota
release and the specific train — none of which this model can see.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

QUOTAS = {
    "GN": "General",
    "TQ": "Tatkal",
    "PQ": "Pooled quota",
    "RL": "Remote location",
    "LD": "Ladies",
    "SS": "Senior citizen",
}
SEASONS = {"lean": "Lean / off-season", "normal": "Normal", "peak": "Peak (festival/summer)"}
ROUTES = {
    "regional": "Regional / intra-state",
    "short": "Short distance",
    "long_haul": "Long haul",
    "metro_metro": "Metro-to-metro (high demand)",
}

# Feature order is part of the model contract; synthetic.py uses the same.
FEATURE_NAMES = [
    "intercept", "log_waitlist", "days_saturation", "log_waitlist_x_days",
    "quota_TQ", "quota_PQ", "quota_RL", "quota_LD", "quota_SS",
    "season_peak", "season_lean",
    "route_metro_metro", "route_long_haul", "route_short",
]

# Fitted by synthetic.train_logistic() on generate(6000, seed=42).
# Regenerate with: python3 -m waitlist_sanket --train
COEFFICIENTS = [
    2.8883, -0.9644, 1.2558, 0.2559,
    -1.0387, -0.2867, -0.3582, 0.4072, 0.5338,
    -0.8674, 0.5930,
    -0.6516, -0.2831, 0.3989,
]

DISCLAIMER = (
    "Ye sirf ek andaaza hai, guarantee nahi. Model synthetic (banaye hue) "
    "data par train hua hai, asli IRCTC/Railways data par nahi. Asli "
    "confirmation chart banne tak cancellations aur quota release par "
    "nirbhar karti hai. Official status ke liye hamesha IRCTC / NTES dekho."
)


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def feature_vector(waitlist: int, days: float, quota: str,
                   season: str, route: str) -> list[float]:
    """Engineered features. Days effect saturates: day 2->12 matters far
    more than day 70->80, so we use 1-exp(-days/22), not raw days."""
    log_wl = math.log(max(waitlist, 1))
    days_sat = 1.0 - math.exp(-max(days, 0.0) / 22.0)
    return [
        1.0,
        log_wl,
        days_sat,
        log_wl * days_sat,
        1.0 if quota == "TQ" else 0.0,
        1.0 if quota == "PQ" else 0.0,
        1.0 if quota == "RL" else 0.0,
        1.0 if quota == "LD" else 0.0,
        1.0 if quota == "SS" else 0.0,
        1.0 if season == "peak" else 0.0,
        1.0 if season == "lean" else 0.0,
        1.0 if route == "metro_metro" else 0.0,
        1.0 if route == "long_haul" else 0.0,
        1.0 if route == "short" else 0.0,
    ]


def validate(waitlist, days, quota, season, route):
    if not isinstance(waitlist, int) or isinstance(waitlist, bool):
        raise ValueError("waitlist number poora number (integer) hona chahiye")
    if not 1 <= waitlist <= 1000:
        raise ValueError("waitlist number 1 se 1000 ke beech rakho")
    if not 0 <= days <= 180:
        raise ValueError("days to journey 0 se 180 ke beech rakho")
    if quota not in QUOTAS:
        raise ValueError(f"quota inme se ek ho: {', '.join(QUOTAS)}")
    if season not in SEASONS:
        raise ValueError(f"season inme se ek ho: {', '.join(SEASONS)}")
    if route not in ROUTES:
        raise ValueError(f"route inme se ek ho: {', '.join(ROUTES)}")


@dataclass
class Prediction:
    waitlist: int
    days: float
    quota: str
    season: str
    route: str
    probability: float          # 0..1 point estimate
    low: float                  # uncertainty range (model uncertainty)
    high: float
    verdict: str
    factors: list = field(default_factory=list)  # [(label, direction, note)]
    disclaimer: str = DISCLAIMER

    def to_dict(self):
        return {
            "waitlist": self.waitlist, "days_to_journey": self.days,
            "quota": self.quota, "season": self.season, "route": self.route,
            "probability": round(self.probability, 4),
            "uncertainty_range": [round(self.low, 4), round(self.high, 4)],
            "verdict": self.verdict,
            "factors": [{"factor": f[0], "effect": f[1], "note": f[2]}
                        for f in self.factors],
            "disclaimer": self.disclaimer,
            "data_note": "Synthetic-data model. Not official. No IRCTC data, no scraping.",
        }


def predict(waitlist: int, days: float, quota: str = "GN",
            season: str = "normal", route: str = "long_haul",
            coefficients=None) -> Prediction:
    quota = str(quota).upper()
    season = str(season).lower()
    route = str(route).lower()
    validate(waitlist, days, quota, season, route)
    coef = coefficients if coefficients is not None else COEFFICIENTS
    x = feature_vector(waitlist, days, quota, season, route)
    logit = sum(c * v for c, v in zip(coef, x))
    prob = _sigmoid(logit)

    # Honest uncertainty: wider when inputs are extreme (model has least
    # synthetic support there). This is a model-uncertainty band, NOT a
    # statistical confidence interval from real railway data.
    delta = 0.45
    if waitlist > 150:
        delta += 0.20
    if days > 60 or days < 1:
        delta += 0.15
    if quota == "TQ":
        delta += 0.15
    if season == "peak":
        delta += 0.10
    delta = min(delta, 0.95)
    low, high = _sigmoid(logit - delta), _sigmoid(logit + delta)

    if prob >= 0.75:
        verdict = "Chance achha hai — phir bhi backup plan rakho"
    elif prob >= 0.45:
        verdict = "Coin-toss wala zone — kuch bhi ho sakta hai"
    elif prob >= 0.20:
        verdict = "Chance kam hai — dusra option taiyaar rakho"
    else:
        verdict = "Chance bahut kam hai — sirf is bharose mat raho"

    # Explainable factors: signed contribution of each feature group.
    contrib = {name: c * v for name, c, v in zip(FEATURE_NAMES, coef, x)}
    groups = [
        ("Waitlist number", contrib["log_waitlist"] + contrib["log_waitlist_x_days"],
         f"WL {waitlist} — number jitna bada, chance utna kam"),
        ("Journey tak ke din", contrib["days_saturation"],
         f"{days:g} din bache hain — zyada din matlab zyada cancellations ka mauka"),
        ("Quota", sum(v for k, v in contrib.items() if k.startswith("quota_")),
         f"{quota} ({QUOTAS[quota]})"),
        ("Season", contrib["season_peak"] + contrib["season_lean"], SEASONS[season]),
        ("Route type", sum(v for k, v in contrib.items() if k.startswith("route_")),
         ROUTES[route]),
    ]
    factors = [(label, "madad karta hai (+)" if val > 0.05 else
                "chance ghatata hai (−)" if val < -0.05 else "lagbhag neutral",
                note) for label, val, note in groups]

    return Prediction(waitlist, days, quota, season, route,
                      prob, low, high, verdict, factors)


def format_prediction(p: Prediction) -> str:
    lines = [
        f"WL {p.waitlist} | {p.days:g} din bache | quota {p.quota} | "
        f"{p.season} season | {p.route} route",
        f"Confirmation chance (andaaza): {p.probability * 100:.0f}%  "
        f"(uncertainty range {p.low * 100:.0f}%–{p.high * 100:.0f}%)",
        f"Verdict: {p.verdict}",
        "Kyun:",
    ]
    for label, effect, note in p.factors:
        lines.append(f"  - {label}: {effect} — {note}")
    lines.append(f"⚠️  {p.disclaimer}")
    return "\n".join(lines)
