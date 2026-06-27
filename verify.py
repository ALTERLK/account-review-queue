"""Independently recompute quotas in SQLite and replay the held-out rows via ASGI."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from core import FEATURES, ROOT, read_data, write_json
from service import app

ART = ROOT / "artifacts"


def sql_check(values, threshold):
    with sqlite3.connect(":memory:") as con:
        values.to_sql("evaluation", con, index=False)
        sql = (ROOT / "audit.sql").read_text(encoding="utf8")
        checked = pd.read_sql_query(sql, con, params={"threshold": threshold})
    report = pd.read_csv(ART / "monthly.csv")
    report = report[(report.month >= 6) & (report.budget == 0.02)]
    assert len(checked) == 2 and len(report) == 10
    for rec in report.itertuples():
        row = checked[checked.month == rec.month].iloc[0]
        assert rec.n == row.n and rec.fraud == row.fraud
        assert rec.found == row[rec.model]
        assert (
            rec.reviewed == row["above_cut" if rec.model == "fixed_cut" else "budget"]
        )
        assert rec.false_referrals == rec.reviewed - rec.found
    checked.to_csv(ART / "sql_crosscheck.csv", index=False)
    print(checked.to_string(index=False), flush=True)


def main(csv):
    with np.load(ART / "evaluation.npz") as saved:
        values = pd.DataFrame(dict(saved))
    meta = json.loads((ART / "policy.json").read_text())
    sql_check(values, meta["frozen_cut"])
    source = read_data(csv)
    held = source.loc[source.month >= 6]
    expected = values[values.month >= 6]
    np.testing.assert_array_equal(held.fraud_bool.values, expected.fraud_bool.values)
    np.testing.assert_array_equal(held.month.values, expected.month.values)
    source = held.loc[:, list(FEATURES)]
    scores = expected.lightgbm.to_numpy()
    flags = scores >= meta["frozen_cut"]
    errors = diff = unknown = batches = 0
    maximum = 0.0
    with TestClient(app) as client:
        for i in range(0, len(source), 512):
            data = source.iloc[i : i + 512].to_dict("records")
            res = client.post("/score", json={"rows": data})
            res.raise_for_status()
            ret = res.json()
            assert ret["model"] == meta["model_sha256"][:12]
            slots = ret["results"]
            assert len(slots) == len(data)
            ds = np.abs(
                np.array([r["risk_score"] for r in slots]) - scores[i : i + 512]
            )
            maximum = max(maximum, float(ds.max()))
            errors += int((ds > 1e-12).sum())
            diff += int(
                (
                    np.array([r["send_to_review"] for r in slots]) != flags[i : i + 512]
                ).sum()
            )
            unknown += sum(ret["unknown_categories"].values())
            batches += 1
    evidence = dict(
        rows=len(source),
        batches=batches,
        method="FastAPI in-process TestClient",
        model=meta["model_sha256"][:12],
        score_tolerance=1e-12,
        max_abs_error=maximum,
        score_mismatches=errors,
        decision_mismatches=diff,
        unknown_categorical_values=unknown,
    )
    print(evidence)
    if errors or diff:
        raise RuntimeError("Replay did not match frozen evaluation")
    write_json(ART / "replay.json", evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    main(parser.parse_args().csv)
