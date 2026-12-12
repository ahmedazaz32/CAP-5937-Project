"""Baselines and verifier training with 5-fold CV on the training questions.

Usage: python src/train_verifiers.py results/features/qwen2.5-coder-3b.csv results/verifier

Folds are grouped by question pattern. A verifier scores every candidate and the
top scoring one is picked.
"""
import itertools
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from features import feature_columns  # noqa: E402

SEED = 5937
N_FOLDS = 5

GRIDS = {
    "logistic_regression": (lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)),
                            {"C": [0.01, 0.1, 1.0, 10.0]}),
    "random_forest": (lambda max_depth, min_samples_leaf: RandomForestClassifier(
                          n_estimators=400, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                          n_jobs=-1, random_state=SEED),
                      {"max_depth": [None, 6, 12], "min_samples_leaf": [1, 5]}),
    "xgboost": (lambda max_depth, learning_rate, n_estimators: XGBClassifier(
                    max_depth=max_depth, learning_rate=learning_rate, n_estimators=n_estimators,
                    subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbosity=0),
                {"max_depth": [3, 5], "learning_rate": [0.03, 0.1], "n_estimators": [200, 400]}),
    "lightgbm": (lambda num_leaves, learning_rate, n_estimators: LGBMClassifier(
                     num_leaves=num_leaves, learning_rate=learning_rate, n_estimators=n_estimators,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1),
                 {"num_leaves": [7, 15], "learning_rate": [0.03, 0.1], "n_estimators": [200, 400]}),
    "mlp": (lambda hidden, alpha: make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=hidden, alpha=alpha, max_iter=300, early_stopping=True, random_state=SEED)),
            {"hidden": [(32,), (64, 32)], "alpha": [1e-4, 1e-2, 1.0]}),
}


def pick_accuracy(df, score_col):
    """Share of questions where the top scoring candidate is right (ties: earliest)."""
    picked = df.sort_values(["qid", score_col, "cand"], ascending=[True, False, True]).groupby("qid").head(1)
    return picked["correct"].mean()


def baselines(df):
    out = {}
    g = df.groupby("qid")
    out["first_candidate"] = df[df.cand == 0]["correct"].mean()
    out["random_candidate"] = g["correct"].mean().mean()
    votes = []
    for _, grp in g:
        ok = grp[grp.result_key.notna()]
        if ok.empty:
            votes.append(int(grp.sort_values("cand").iloc[0]["correct"]))
            continue
        sizes = ok.groupby("result_key")["cand"].agg(["size", "min"]).sort_values(["size", "min"], ascending=[False, True])
        key = sizes.index[0]
        votes.append(int(ok[ok.result_key == key].sort_values("cand").iloc[0]["correct"]))
    out["majority_vote"] = float(np.mean(votes))
    out["oracle_any_right"] = g["correct"].max().mean()
    return out


def folds(df):
    """5 folds grouped by pattern (patterns shuffled with a fixed seed)."""
    patterns = sorted(df.template.unique())
    rng = np.random.default_rng(SEED)
    order = {p: i for i, p in enumerate(rng.permutation(patterns))}
    groups = df.template.map(order).values
    return list(GroupKFold(n_splits=N_FOLDS).split(df, groups=groups))


def cross_validate(make, df, cols, splits):
    oof = np.zeros(len(df))
    X, y = df[cols].values, df["correct"].values
    for tr, va in splits:
        model = make()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X[tr], y[tr])
        oof[va] = model.predict_proba(X[va])[:, 1]
    scored = df.assign(score=oof)
    return oof, pick_accuracy(scored, "score"), roc_auc_score(y, oof)


def main(features_csv, out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_csv)
    train = df[df.split == "train"].reset_index(drop=True)
    cols = feature_columns(train)
    print(f"training: {train.qid.nunique()} questions, {len(train)} candidates, {len(cols)} features, "
          f"{train.template.nunique()} patterns\n")

    base = baselines(train)
    print("Baselines on the training questions (no training involved):")
    for k, v in base.items():
        print(f"  {k:20s} {v:.3f}")

    splits = folds(train)
    rows, best = [], {}
    print("\nCross-validation (5 folds by pattern), pick accuracy / candidate ROC-AUC:")
    for name, (make, grid) in GRIDS.items():
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, values))
            oof, acc, auc = cross_validate(lambda: make(**params), train, cols, splits)
            rows.append({"model": name, "params": json.dumps(params, default=str), "pick_accuracy": acc, "roc_auc": auc})
            if name not in best or (acc, auc) > (best[name]["pick_accuracy"], best[name]["roc_auc"]):
                best[name] = {"params": params, "pick_accuracy": acc, "roc_auc": auc, "oof": oof}
        b = best[name]
        print(f"  {name:20s} best {b['pick_accuracy']:.3f} / {b['roc_auc']:.3f}  with {b['params']}")

    pd.DataFrame(rows).to_csv(out / "cv_all_settings.csv", index=False)
    json.dump({"baselines_train": base,
               "best": {k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in best.items()},
               "folds": "5 folds grouped by question pattern", "features": cols},
              open(out / "cv_summary.json", "w"), indent=1, default=str)
    oof = train[["qid", "cand", "template", "db", "correct"]].copy()
    for name, b in best.items():
        oof[name] = b["oof"]
    oof.to_csv(out / "cv_out_of_fold_scores.csv", index=False)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
