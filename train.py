"""Train the queue rankers and freeze validation choices before scoring future months."""

import argparse
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

from core import (
    ACTIVITY,
    BUDGETS,
    PRIMARY,
    ROOT,
    SEED,
    SOURCE_SHA,
    aggregate,
    counts,
    learn_levels,
    load_ranker,
    matrix,
    predict,
    rank,
    rates,
    read_data,
    sha,
    top,
    write_json,
)


def boost(x, y, valid, target, names):
    params = dict(
        objective="binary",
        metric="average_precision",
        num_leaves=31,
        learning_rate=0.05,
        min_data_in_leaf=250,
        lambda_l2=5.0,
        feature_fraction=0.85,
        num_threads=4,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    data = lgb.Dataset(x, label=y, feature_name=names)
    check = lgb.Dataset(valid, label=target, reference=data)
    return lgb.train(
        params,
        data,
        num_boost_round=400,
        valid_sets=[check],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )


def quality(y, scores):
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }


def main(path, out):
    warnings.simplefilter("error", ConvergenceWarning)
    out.mkdir(exist_ok=True, parents=True)
    d = read_data(path)
    train = d.month.lt(5).to_numpy()
    val = d.month.eq(5).to_numpy()
    test = d.month.ge(6).to_numpy()
    assert (
        not (train & val | train & test | val & test).any()
        and (train | val | test).all()
    )
    y = d.fraud_bool.to_numpy(dtype=np.int8)
    levels = learn_levels(d.loc[train])
    x, cols = matrix(d, levels)
    print("Train, validation, test:", train.sum(), val.sum(), test.sum(), flush=True)
    models = {}
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=2000, random_state=SEED)
    tree.fit(x[train], y[train])
    models["shallow_tree"] = tree.predict_proba(x)[:, 1]
    (out / "rules.txt").write_text(
        export_text(tree, feature_names=cols, show_weights=True, decimals=5),
        encoding="utf8",
    )
    scale = StandardScaler().fit(x[train])
    z = scale.transform(x)
    with threadpool_limits(limits=1, user_api="blas"):
        linear = LogisticRegression(C=1.0, max_iter=500, tol=1e-7).fit(
            z[train], y[train]
        )
        models["logistic"] = linear.predict_proba(z)[:, 1]
    print("Logistic iterations:", linear.n_iter_, flush=True)
    del z
    active = [i for i, key in enumerate(cols) if key not in ACTIVITY]
    base = x[:, active]
    ablated = boost(base[train], y[train], base[val], y[val], [cols[i] for i in active])
    models["gbm_without_activity"] = ablated.predict(base[~train], num_threads=4)
    del base
    bst = boost(x[train], y[train], x[val], y[val], cols)
    (out / "ranker.txt").write_bytes(bst.model_to_string().encode("utf8"))
    valid_scores = bst.predict(x[val], num_threads=4)
    frozen_cut = float(np.sort(valid_scores)[-int(val.sum() * PRIMARY)])
    meta = dict(
        model_sha256=sha(out / "ranker.txt"),
        dataset_sha256=SOURCE_SHA,
        levels=levels,
        columns=cols,
        frozen_cut=frozen_cut,
        queue_fraction=PRIMARY,
        train_months=list(range(5)),
        validation_month=5,
        iterations=int(bst.best_iteration),
        ablated_iterations=int(ablated.best_iteration),
    )
    write_json(out / "policy.json", meta)
    models["lightgbm"] = bst.predict(x[~train], num_threads=4)
    for key in ("logistic", "shallow_tree"):
        models[key] = models[key][~train]
    reloaded, policy = load_ranker(out)
    np.testing.assert_allclose(
        predict(reloaded, policy, d.loc[test].iloc[:4096]),
        models["lightgbm"][val.sum() : val.sum() + 4096],
        rtol=0,
        atol=1e-12,
    )
    print("Frozen after month 5. Best iteration:", bst.best_iteration, flush=True)
    # No refitting after this point. Store just the ranks' inputs locally for independent replay.
    frame = d.loc[~train, ["month", "fraud_bool", "customer_age"]].reset_index(
        drop=True
    )
    for k, v in models.items():
        frame[k] = v
    frame["tie"] = np.random.default_rng(SEED).permutation(len(frame))
    np.savez_compressed(
        out / "evaluation.npz", **{c: frame[c].to_numpy() for c in frame}
    )
    details = []
    audits = []
    scoring = []
    for month, rows in frame.groupby("month"):
        actual = rows.fraud_bool.to_numpy()
        for name in models:
            raw = rows[name].to_numpy()
            scoring.append(dict(month=int(month), model=name, **quality(actual, raw)))
            order = rank(raw, rows.tie.to_numpy())
            for b in BUDGETS:
                mask = top(order, b)
                details.append(
                    dict(
                        month=int(month),
                        model=name,
                        budget=b,
                        **rates(counts(actual, mask)),
                    )
                )
                if b == PRIMARY and name in {"logistic", "lightgbm"}:
                    for group, g in (
                        ("under_50", rows.customer_age.to_numpy() < 50),
                        ("50_plus", rows.customer_age.to_numpy() >= 50),
                    ):
                        audits.append(
                            dict(
                                month=int(month),
                                model=name,
                                group=group,
                                **rates(counts(actual[g], mask[g])),
                            )
                        )
        details.append(
            dict(
                month=int(month),
                model="fixed_cut",
                budget=PRIMARY,
                **rates(counts(actual, rows.lightgbm.to_numpy() >= frozen_cut)),
            )
        )
    for file, rows in (
        ("monthly", details),
        ("age_audit", audits),
        ("ranking", scoring),
    ):
        pd.DataFrame(rows).to_csv(out / (file + ".csv"), index=False)
    pooled = []
    for name in [*models, "fixed_cut"]:
        for b in BUDGETS:
            subset = [
                r
                for r in details
                if r["model"] == name and r["budget"] == b and r["month"] >= 6
            ]
            if subset:
                pooled.append(dict(model=name, budget=b, **aggregate(subset)))
    pd.DataFrame(pooled).to_csv(out / "holdout.csv", index=False)
    pd.DataFrame(
        [
            dict(
                month=int(m),
                n=len(g),
                fraud=int(g.fraud_bool.sum()),
                fraud_rate=float(g.fraud_bool.mean()),
            )
            for m, g in d.groupby("month")
        ]
    ).to_csv(out / "population.csv", index=False)
    print(
        pd.DataFrame(pooled).query("budget == 0.02").to_string(index=False), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts")
    args = p.parse_args()
    main(args.csv, args.out)
