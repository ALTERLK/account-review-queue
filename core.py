"""Data contract and queue policy shared by offline evaluation and local scoring."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE_SHA = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"
SEED = 2027
BUDGETS = (0.005, 0.01, 0.02, 0.05)
PRIMARY = 0.02
CATEGORICAL = ("payment_type", "source", "device_os")
NUMERIC = (
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "device_distinct_emails_8w",
)
FEATURES = NUMERIC + CATEGORICAL
ACTIVITY = {
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "zip_count_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "device_distinct_emails_8w",
    "session_length_in_minutes",
    "keep_alive_session",
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


def read_data(path):
    if sha(path) != SOURCE_SHA:
        raise ValueError(
            "Expected unmodified BAF Base.csv. Verify the source and checksum."
        )
    data = pd.read_csv(
        path,
        usecols=list(FEATURES) + ["month", "fraud_bool", "customer_age"],
        dtype={n: "float32" for n in NUMERIC},
    )
    if (
        len(data) != 1_000_000
        or data.isna().any().any()
        or set(data.month) != set(range(8))
        or set(data.fraud_bool) != {0, 1}
    ):
        raise ValueError("Unexpected BAF schema")
    return data


def learn_levels(frame):
    return {f: sorted(frame[f].unique().tolist()) for f in CATEGORICAL}


def matrix(frame, levels):
    # All-zero dummies represent a new categorical value. The API reports its count.
    x = frame.loc[:, list(NUMERIC)].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input")
    columns = list(NUMERIC)
    parts = [x]
    for field in CATEGORICAL:
        for j, cat in enumerate(levels[field]):
            columns.append(f"{field}_{j}")
            parts.append((frame[field].to_numpy() == cat).reshape(-1, 1))
    return np.concatenate(parts, axis=1), columns


def rank(scores, tie):
    if len(scores) != len(tie) or not np.isfinite(scores).all():
        raise ValueError("Invalid score vector")
    return np.lexsort((tie, -np.asarray(scores)))


def top(order, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid budget")
    out = np.zeros(len(order), dtype=bool)
    out[order[: int(len(order) * fraction)]] = True
    return out


def counts(labels, chosen):
    y = np.asarray(labels, dtype=bool)
    c = np.asarray(chosen, dtype=bool)
    if y.shape != c.shape:
        raise ValueError("Mismatched decisions")
    return dict(
        n=len(y), fraud=int(y.sum()), reviewed=int(c.sum()), found=int((y & c).sum())
    )


def rates(values):
    n, positives, k, tp = (values[key] for key in ("n", "fraud", "reviewed", "found"))
    fp = k - tp
    return {
        **values,
        "false_referrals": fp,
        "missed": positives - tp,
        "precision": tp / k if k else None,
        "recall": tp / positives if positives else None,
        "fpr": fp / (n - positives) if n > positives else None,
        "review_rate": k / n if n else None,
    }


def aggregate(rows):
    return rates(
        {
            key: sum(row[key] for row in rows)
            for key in ("n", "fraud", "reviewed", "found")
        }
    )


def load_ranker(folder):
    import lightgbm as lgb

    meta = json.loads((folder / "policy.json").read_text(encoding="utf8"))
    if sha(folder / "ranker.txt") != meta["model_sha256"]:
        raise ValueError("Model mismatch")
    bst = lgb.Booster(model_str=(folder / "ranker.txt").read_text(encoding="utf8"))
    if bst.feature_name() != meta["columns"]:
        raise ValueError("Feature-order mismatch")
    return bst, meta


def predict(bst, meta, frame):
    x, columns = matrix(frame, meta["levels"])
    if columns != meta["columns"]:
        raise ValueError("Different input schema")
    return bst.predict(x, num_threads=1)
