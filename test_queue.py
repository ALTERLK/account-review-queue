import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from core import (
    FEATURES,
    ROOT,
    aggregate,
    counts,
    load_ranker,
    matrix,
    predict,
    rank,
    rates,
    top,
)
from service import app
from uncertainty import hits


class Queue(unittest.TestCase):
    def test_exclusions(self):
        self.assertFalse(
            set(FEATURES)
            & {
                "month",
                "fraud_bool",
                "customer_age",
                "income",
                "device_fraud_count",
                "credit_risk_score",
                "housing_status",
                "employment_status",
            }
        )

    def test_ties(self):
        scores = np.array([0.1, 0.8, 0.8, 0.2])
        np.testing.assert_array_equal(rank(scores, [0, 3, 1, 2]), [2, 1, 3, 0])

    def test_floor_per_month(self):
        self.assertEqual(int(top(np.arange(108168), 0.02).sum()), 2163)
        self.assertEqual(int(top(np.arange(96843), 0.02).sum()), 1936)
        self.assertEqual(top(np.arange(49), 0.02).sum(), 0)

    def test_invalid_budget(self):
        for f in [-0.1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                top(np.arange(10), f)

    def test_bad_scores(self):
        for a in [np.nan, np.inf, -np.inf]:
            with self.assertRaises(ValueError):
                rank([a], [1])

    def test_counts(self):
        x = rates(counts([1, 1, 0, 0, 0], [1, 0, 1, 1, 0]))
        self.assertEqual(x["false_referrals"], 2)
        self.assertAlmostEqual(x["precision"], 1 / 3)
        self.assertAlmostEqual(x["recall"], 1 / 2)
        self.assertAlmostEqual(x["fpr"], 2 / 3)

    def test_zero_denominators(self):
        self.assertIsNone(rates(counts([0], [0]))["recall"])
        self.assertIsNone(rates(counts([0], [0]))["precision"])
        self.assertIsNone(rates(counts([1], [0]))["fpr"])

    def test_micro_average(self):
        x = aggregate([counts([1], [1]), counts([1, 1, 1], [0, 0, 0])])
        self.assertAlmostEqual(x["recall"], 0.25)

    def test_bootstrap_against_explicit_duplicates(self):
        rng = np.random.default_rng(484)
        for size in (1, 40, 250):
            for _ in range(20):
                n = rng.integers(0, size + 1)
                y = rng.integers(0, 2, size)
                ids = rng.permutation(size)
                w = np.bincount(rng.integers(0, size, size), minlength=size)
                expected = y[np.repeat(ids, w[ids])[:n]].sum()
                self.assertEqual(hits(ids, w, y, n), expected)

    def test_corrupt_artifact_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            p = Path(d)
            (p / "policy.json").write_bytes(
                (ROOT / "artifacts" / "policy.json").read_bytes()
            )
            (p / "ranker.txt").write_text("unusable")
            with self.assertRaisesRegex(ValueError, "Model mismatch"):
                load_ranker(p)


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.model, cls.meta = load_ranker(ROOT / "artifacts")
        cls.row = json.loads((ROOT / "example.json").read_text())["rows"][0]

    def test_health(self):
        r = self.client.get("/health").json()
        self.assertTrue(r["ready"])
        self.assertEqual(r["model"], self.meta["model_sha256"][:12])

    def test_limits(self):
        for rows in [[], [self.row] * 513]:
            self.assertEqual(
                self.client.post("/score", json={"rows": rows}).status_code, 422
            )

    def test_bad_rows(self):
        no_device = self.row.copy()
        del no_device["device_os"]
        for row in [
            no_device,
            dict(self.row, fraud_bool=1),
            dict(self.row, month=5),
            dict(self.row, customer_age=40),
            dict(self.row, device_os=" "),
            dict(self.row, velocity_6h="NaN"),
        ]:
            self.assertEqual(
                self.client.post("/score", json={"rows": [row]}).status_code, 422
            )

    def test_unknown_category(self):
        r = self.client.post(
            "/score", json={"rows": [dict(self.row, device_os="unseen")]}
        ).json()
        self.assertEqual(r["unknown_categories"]["device_os"], 1)

    def test_input_order(self):
        x, fields = matrix(pd.DataFrame([self.row]), self.meta["levels"])
        z, other = matrix(
            pd.DataFrame([dict(reversed(list(self.row.items())))]), self.meta["levels"]
        )
        np.testing.assert_array_equal(x, z)
        self.assertEqual(fields, other)

    def test_batch_matches_inline(self):
        vals = [self.row, dict(self.row, session_length_in_minutes=15)]
        expected = predict(self.model, self.meta, pd.DataFrame(vals))
        items = self.client.post("/score", json={"rows": vals}).json()["results"]
        np.testing.assert_allclose(
            [r["risk_score"] for r in items], expected, atol=1e-12, rtol=0
        )
        self.assertEqual(
            [r["send_to_review"] for r in items],
            list(expected >= self.meta["frozen_cut"]),
        )


if __name__ == "__main__":
    unittest.main()
