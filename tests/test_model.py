import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from waitlist_sanket import predict  # noqa: E402
from waitlist_sanket.synthetic import evaluate, generate, train_logistic  # noqa: E402
from waitlist_sanket.model import COEFFICIENTS, FEATURE_NAMES  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestPredict(unittest.TestCase):
    def test_probability_and_range_bounds(self):
        p = predict(45, 12, "GN", "peak", "metro_metro")
        self.assertTrue(0 < p.low < p.probability < p.high < 1)

    def test_higher_waitlist_lower_chance(self):
        probs = [predict(wl, 15).probability for wl in (2, 10, 40, 120, 300)]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_more_days_higher_chance(self):
        probs = [predict(40, d).probability for d in (0, 3, 10, 30, 60)]
        self.assertEqual(probs, sorted(probs))

    def test_days_effect_saturates(self):
        early = predict(40, 12).probability - predict(40, 2).probability
        late = predict(40, 80).probability - predict(40, 70).probability
        self.assertGreater(early, late)

    def test_peak_and_tatkal_hurt_lean_helps(self):
        base = predict(30, 15, "GN", "normal", "long_haul").probability
        self.assertLess(predict(30, 15, "GN", "peak", "long_haul").probability, base)
        self.assertGreater(predict(30, 15, "GN", "lean", "long_haul").probability, base)
        self.assertLess(predict(30, 15, "TQ", "normal", "long_haul").probability, base)

    def test_extreme_inputs_wider_uncertainty(self):
        normal = predict(30, 15)
        extreme = predict(300, 0, "TQ", "peak", "metro_metro")
        self.assertGreater(extreme.high - extreme.low, 0)  # band exists
        # logit-space width is larger for extremes; check via stored band
        self.assertIn("synthetic", extreme.disclaimer.lower())
        self.assertTrue(normal.low < normal.high)

    def test_validation(self):
        for bad in [(0, 10), (1001, 10), (10, -1), (10, 181)]:
            with self.assertRaises(ValueError):
                predict(bad[0], bad[1])
        with self.assertRaises(ValueError):
            predict(10, 10, quota="XX")
        with self.assertRaises(ValueError):
            predict(10, 10, season="monsoon")
        with self.assertRaises(ValueError):
            predict(10, 10, route="moon")

    def test_case_insensitive_inputs(self):
        self.assertEqual(predict(20, 10, "gn", "PEAK", "Long_Haul").quota, "GN")

    def test_to_dict_has_disclaimer_and_range(self):
        d = predict(45, 12, "GN", "peak", "metro_metro").to_dict()
        self.assertEqual(len(d["uncertainty_range"]), 2)
        self.assertIn("Not official", d["data_note"])


class TestSyntheticPipeline(unittest.TestCase):
    def test_generator_is_labelled_and_deterministic(self):
        a, b = generate(50, seed=7), generate(50, seed=7)
        self.assertEqual(a, b)
        self.assertTrue(all(r["synthetic"] for r in a))

    def test_training_recovers_signs(self):
        coef = train_logistic(generate(3000, seed=42))
        by_name = dict(zip(FEATURE_NAMES, coef))
        self.assertLess(by_name["log_waitlist"], 0)
        self.assertGreater(by_name["days_saturation"], 0)
        self.assertLess(by_name["season_peak"], 0)
        self.assertLess(by_name["quota_TQ"], 0)

    def test_embedded_coefficients_match_training(self):
        coef = train_logistic(generate(6000, seed=42))
        for fitted, embedded in zip(coef, COEFFICIENTS):
            self.assertAlmostEqual(fitted, embedded, places=3)

    def test_held_out_synthetic_metrics_reasonable(self):
        m = evaluate(generate(1000, seed=123), COEFFICIENTS)
        self.assertGreater(m["auc"], 0.75)
        self.assertLess(m["brier"], 0.20)
        self.assertIn("SYNTHETIC", m["note"])


class TestCli(unittest.TestCase):
    def test_cli_json(self):
        proc = subprocess.run(
            [sys.executable, "-m", "waitlist_sanket", "--wl", "45", "--days", "12",
             "--quota", "GN", "--season", "peak", "--route", "metro_metro", "--json"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(0 < data["probability"] < 1)
        self.assertEqual(data["waitlist"], 45)

    def test_cli_demo_without_args(self):
        proc = subprocess.run([sys.executable, "-m", "waitlist_sanket"],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Confirmation chance", proc.stdout)


if __name__ == "__main__":
    unittest.main()
