"""CLI: python -m waitlist_sanket --wl 45 --days 12 --quota GN --season peak --route metro_metro"""
from __future__ import annotations

import argparse
import json

from .model import QUOTAS, ROUTES, SEASONS, format_prediction, predict


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="waitlist-sanket",
        description="Train waitlist confirmation ka andaaza — synthetic-data "
                    "model, official nahi. No scraping, 100% offline.")
    p.add_argument("--wl", type=int, help="waitlist number, e.g. 45")
    p.add_argument("--days", type=float, help="journey tak kitne din bache, e.g. 12")
    p.add_argument("--quota", default="GN", choices=list(QUOTAS))
    p.add_argument("--season", default="normal", choices=list(SEASONS))
    p.add_argument("--route", default="long_haul", choices=list(ROUTES))
    p.add_argument("--json", action="store_true")
    p.add_argument("--train", action="store_true",
                   help="synthetic data par model dobara train karke coefficients dikhao")
    p.add_argument("--evaluate", action="store_true",
                   help="held-out synthetic data par AUC/Brier/calibration dikhao")
    args = p.parse_args(argv)

    if args.train or args.evaluate:
        from .model import COEFFICIENTS, FEATURE_NAMES
        from .synthetic import evaluate, generate, train_logistic
        train_rows = generate(6000, seed=42)
        if args.train:
            coef = train_logistic(train_rows)
            print("Synthetic data (seed=42, n=6000) par train kiye coefficients:")
            for name, c in zip(FEATURE_NAMES, coef):
                print(f"  {name}: {c:.4f}")
            print("\nNote: ye synthetic assumptions par fit hain, asli railway data par nahi.")
            return 0
        test_rows = generate(2000, seed=123)  # held-out, different seed
        print(json.dumps(evaluate(test_rows, COEFFICIENTS), indent=2))
        return 0

    if args.wl is None or args.days is None:
        # Friendly demo instead of an error wall.
        print("Example chala raha hoon (apne number ke liye --wl aur --days do):\n")
        demo = predict(45, 12, "GN", "peak", "metro_metro")
        print(format_prediction(demo))
        print("\nUsage: python3 -m waitlist_sanket --wl 45 --days 12 "
              "--quota GN --season peak --route metro_metro")
        return 0

    try:
        pred = predict(args.wl, args.days, args.quota, args.season, args.route)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(pred.to_dict(), indent=2, ensure_ascii=False)
          if args.json else format_prediction(pred))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
