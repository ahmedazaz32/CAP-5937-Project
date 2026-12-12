r"""Final test: score the test questions' queries with the saved verifiers.

Usage: python src/final_test.py results/features/qwen2.5-coder-3b.csv results/verifier/final_models results/final_test

For the LoRA model's queries:
    python src/final_test.py results/features/qwen2.5-coder-3b-sft.csv results/verifier/final_models \
        results/final_test_sft --train-features results/features/qwen2.5-coder-3b.csv
"""
import hashlib
import itertools
import json
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

VERIFIERS = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]
PICKERS = ["first_attempt", "majority_vote"] + VERIFIERS
TEST_SETS = {"in_domain": "test_in_domain", "out_of_domain": "test_out_of_domain"}


def majority_pick(grp):
    """Candidate whose answer most candidates share (ties: earliest). First one if none ran."""
    ok = grp[grp.result_key.notna()]
    if ok.empty:
        return int(grp.cand.min())
    sizes = ok.groupby("result_key")["cand"].agg(["size", "min"]).sort_values(["size", "min"], ascending=[False, True])
    return int(sizes["min"].iloc[0])


def picks_table(df):
    """One row per question with each method's pick and whether it is right."""
    rows = []
    for qid, g in df.groupby("qid", sort=True):
        g = g.sort_values("cand")
        correct = dict(zip(g.cand, g.correct))
        r = {"qid": qid, "db": g.db.iloc[0], "template": g.template.iloc[0], "new_pattern": bool(g.new_pattern.iloc[0]),
             "random_expected": g.correct.mean(), "oracle": int(g.correct.max())}
        chosen = {"first_attempt": int(g.cand.min()), "majority_vote": majority_pick(g)}
        for v in VERIFIERS:
            best = g.sort_values([v, "cand"], ascending=[False, True]).iloc[0]
            chosen[v] = int(best.cand)
            r[f"{v}_top_score"] = float(best[v])
        for m, c in chosen.items():
            r[f"{m}_cand"], r[m] = c, int(correct[c])
        rows.append(r)
    return pd.DataFrame(rows)


def accuracy_rows(p, set_name, part):
    out = []
    n = len(p)
    for m in PICKERS + ["oracle"]:
        k = int(p[m].sum())
        lo, hi = proportion_confint(k, n, method="wilson")
        out.append({"test_set": set_name, "part": part, "method": m, "n": n, "right": k,
                    "accuracy": k / n, "ci95_low": lo, "ci95_high": hi})
    out.append({"test_set": set_name, "part": part, "method": "random_attempt (expected)", "n": n,
                "right": None, "accuracy": p.random_expected.mean(), "ci95_low": None, "ci95_high": None})
    return out


def mcnemar_rows(p, set_name):
    rows = []
    for a, b in itertools.combinations(PICKERS, 2):
        only_a = int(((p[a] == 1) & (p[b] == 0)).sum())
        only_b = int(((p[a] == 0) & (p[b] == 1)).sum())
        both = int(((p[a] == 1) & (p[b] == 1)).sum())
        neither = int(((p[a] == 0) & (p[b] == 0)).sum())
        pval = mcnemar([[both, only_a], [only_b, neither]], exact=True).pvalue
        rows.append({"test_set": set_name, "a": a, "b": b, "acc_a": p[a].mean(), "acc_b": p[b].mean(),
                     "only_a_right": only_a, "only_b_right": only_b, "p_value": pval})
    adj = multipletests([r["p_value"] for r in rows], method="holm")[1]
    for r, q in zip(rows, adj):
        r["p_holm"] = q
        r["significant_0.05_holm"] = bool(q < 0.05)
    return rows


def main(features_csv, models_dir, out_dir, train_features=None):
    models_dir, out = pathlib.Path(models_dir), pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(models_dir / "manifest.json"))
    cols = manifest["features"]
    df = pd.read_csv(features_csv)
    train_df = pd.read_csv(train_features) if train_features else df
    train = train_df[train_df.split == "train"].reset_index(drop=True)
    sha = hashlib.sha1(pd.util.hash_pandas_object(train[cols + ["correct"]]).values).hexdigest()
    assert sha == manifest["training_rows_sha1"], "features differ from the ones the models were trained on"
    test = df[df.split.isin(TEST_SETS.values())].reset_index(drop=True)
    for v in VERIFIERS:
        test[v] = joblib.load(models_dir / f"{v}.joblib").predict_proba(test[cols].values)[:, 1]
    test[["qid", "cand", "db", "split", "template", "new_pattern", "correct"] + VERIFIERS].to_csv(
        out / "test_candidate_scores.csv", index=False)

    acc, mcn, auc, all_picks = [], [], [], []
    for set_name, split in TEST_SETS.items():
        t = test[test.split == split]
        p = picks_table(t)
        p.insert(1, "test_set", set_name)
        all_picks.append(p)
        acc += accuracy_rows(p, set_name, "all")
        if set_name == "in_domain":
            acc += accuracy_rows(p[~p.new_pattern], set_name, "seen patterns")
            acc += accuracy_rows(p[p.new_pattern], set_name, "new patterns")
            for db in sorted(p.db.unique()):
                acc += accuracy_rows(p[p.db == db], set_name, db)
        mcn += mcnemar_rows(p, set_name)
        for v in VERIFIERS:
            auc.append({"test_set": set_name, "verifier": v, "roc_auc": roc_auc_score(t.correct, t[v])})
    pd.concat(all_picks).to_csv(out / "test_picks.csv", index=False)
    acc, mcn, auc = pd.DataFrame(acc), pd.DataFrame(mcn), pd.DataFrame(auc)
    acc.to_csv(out / "accuracy.csv", index=False)
    mcn.to_csv(out / "mcnemar.csv", index=False)
    auc.to_csv(out / "roc_auc.csv", index=False)

    for set_name in TEST_SETS:
        n = acc[(acc.test_set == set_name) & (acc.part == "all")].n.iloc[0]
        print(f"\n=== {set_name} test: {n} questions ===")
        a = acc[(acc.test_set == set_name) & (acc.part == "all")]
        for _, r in a.iterrows():
            ci = f"  [{r.ci95_low:.3f}, {r.ci95_high:.3f}]" if pd.notna(r.ci95_low) else ""
            print(f"  {r.method:26s} {r.accuracy:.3f}{ci}")
        print("  candidate ROC-AUC: " + ", ".join(f"{r.verifier} {r.roc_auc:.3f}" for _, r in auc[auc.test_set == set_name].iterrows()))
        main_row = mcn[(mcn.test_set == set_name) & (mcn.a == "majority_vote") & (mcn.b == "xgboost")].iloc[0]
        print(f"  MAIN TEST xgboost vs majority vote: xgboost-only right {main_row.only_b_right}, "
              f"majority-only right {main_row.only_a_right}, exact McNemar p = {main_row.p_value:.4g}")
    print(f"\nSaved to {out}/ (accuracy.csv, mcnemar.csv, roc_auc.csv, test_picks.csv, test_candidate_scores.csv)")


if __name__ == "__main__":
    args = sys.argv[1:]
    extra = {}
    if "--train-features" in args:
        i = args.index("--train-features")
        extra["train_features"] = args[i + 1]
        del args[i:i + 2]
    main(*args, **extra)
