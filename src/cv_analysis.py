"""More analysis on the training CV results: McNemar vs majority vote, feature group
ablation, feature importance and the escalation threshold check.

Usage: python src/cv_analysis.py results/features/qwen2.5-coder-3b.csv results/verifier
"""
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from features import FEATURE_PREFIXES, feature_columns  # noqa: E402
from train_verifiers import SEED, cross_validate, folds  # noqa: E402


def picks(df, score_col):
    return df.sort_values(["qid", score_col, "cand"], ascending=[True, False, True]).groupby("qid").head(1).set_index("qid")


def majority_picks(df):
    out = {}
    for qid, grp in df.groupby("qid"):
        ok = grp[grp.result_key.notna()]
        if ok.empty:
            out[qid] = int(grp.sort_values("cand").iloc[0]["correct"])
            continue
        sizes = ok.groupby("result_key")["cand"].agg(["size", "min"]).sort_values(["size", "min"], ascending=[False, True])
        out[qid] = int(ok[ok.result_key == sizes.index[0]].sort_values("cand").iloc[0]["correct"])
    return pd.Series(out)


def mcnemar_test(a, b):
    """Exact McNemar test. a and b are 0/1 values, one per question."""
    table = [[int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())],
             [int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())]]
    return table[0][1], table[1][0], mcnemar(table, exact=True).pvalue


def main(features_csv, out_dir):
    out = pathlib.Path(out_dir)
    df = pd.read_csv(features_csv)
    train = df[df.split == "train"].reset_index(drop=True)
    cols = feature_columns(train)
    summary = json.load(open(out / "cv_summary.json"))
    oof = pd.read_csv(out / "cv_out_of_fold_scores.csv")
    train = train.merge(oof.drop(columns=["template", "db", "correct"]), on=["qid", "cand"])
    results = {}

    maj = majority_picks(train)
    print("1. McNemar vs majority vote (training CV picks; only right/wrong DISAGREEMENTS count):")
    results["mcnemar_vs_majority"] = {}
    for name in summary["best"]:
        p = picks(train, name)["correct"].reindex(maj.index)
        only_v, only_m, pval = mcnemar_test(p.values, maj.values)
        results["mcnemar_vs_majority"][name] = {"only_verifier_right": only_v, "only_majority_right": only_m, "p_value": pval}
        print(f"   {name:20s} verifier-only right {only_v:3d}  majority-only right {only_m:3d}  p = {pval:.4f}")

    print("\n2. Feature-group ablation (best XGBoost setting, pick accuracy):")
    params = summary["best"]["xgboost"]["params"]
    make = lambda: XGBClassifier(**params, subsample=0.8, colsample_bytree=0.8, n_jobs=4,  # noqa: E731
                                 random_state=SEED, verbosity=0)
    splits = folds(train)
    _, full_acc, full_auc = cross_validate(make, train, cols, splits)
    results["ablation"] = {"all features": {"pick_accuracy": full_acc, "roc_auc": full_auc}}
    print(f"   all features         {full_acc:.3f}  (AUC {full_auc:.3f})")
    for prefix in FEATURE_PREFIXES:
        keep = [c for c in cols if not c.startswith(prefix)]
        _, acc, auc = cross_validate(make, train, keep, splits)
        results["ablation"][f"without {prefix}"] = {"pick_accuracy": acc, "roc_auc": auc}
        print(f"   without {prefix:12s} {acc:.3f}  (AUC {auc:.3f})")

    print("\n3. Top features of the XGBoost verifier (gain, trained on all training questions):")
    model = make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train[cols].values, train["correct"].values)
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    gain.index = [cols[int(k[1:])] for k in gain.index]
    gain = (gain / gain.sum()).sort_values(ascending=False)
    results["top_features"] = gain.head(15).round(4).to_dict()
    for k, v in gain.head(12).items():
        print(f"   {k:24s} {v:.3f}")

    print("\n4. Self-correction trigger on training CV (XGBoost): flag a question if its best score < t")
    best_score = train.groupby("qid")["xgboost"].max()
    picked_ok = picks(train, "xgboost")["correct"].reindex(best_score.index)
    any_ok = train.groupby("qid")["correct"].max().reindex(best_score.index)
    results["trigger"] = []
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        flag = best_score < t
        row = {"threshold": t, "flagged": int(flag.sum()), "flagged_with_wrong_pick": int((flag & (picked_ok == 0)).sum()),
               "flagged_with_no_right_candidate": int((flag & (any_ok == 0)).sum()),
               "wrong_picks_not_flagged": int((~flag & (picked_ok == 0)).sum())}
        results["trigger"].append(row)
        print(f"   t={t:.1f}  flagged {row['flagged']:3d}  of which wrong pick {row['flagged_with_wrong_pick']:3d} "
              f"(no right candidate at all {row['flagged_with_no_right_candidate']:3d}); wrong picks missed {row['wrong_picks_not_flagged']:3d}")
    json.dump(results, open(out / "cv_analysis.json", "w"), indent=1, default=float)
    print(f"\nSaved to {out}/cv_analysis.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
