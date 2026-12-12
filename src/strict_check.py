"""Score the final test picks again with the strict matching rule (no name joining).

Usage: python src/strict_check.py results/final_test
"""
import pathlib
import sys

import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

ROOT = pathlib.Path(__file__).resolve().parent.parent
METHODS = ["first_attempt", "majority_vote", "logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]


def main(final_dir):
    final_dir = pathlib.Path(final_dir)
    picks = pd.read_csv(final_dir / "test_picks.csv")
    feats = pd.read_csv(ROOT / "results" / "features" / "qwen2.5-coder-3b.csv", usecols=["qid", "cand", "correct_strict"])
    strict = {(q, c): s for q, c, s in feats.itertuples(index=False)}
    rows = []
    for set_name, p in picks.groupby("test_set", sort=False):
        s = {m: p.apply(lambda r: strict[(r.qid, r[f"{m}_cand"])], axis=1) for m in METHODS}
        oracle_strict = feats[feats.qid.isin(p.qid)].groupby("qid").correct_strict.max().mean()
        for m in METHODS:
            rows.append({"test_set": set_name, "method": m, "accuracy_lenient": p[m].mean(),
                         "accuracy_strict": s[m].mean()})
        rows.append({"test_set": set_name, "method": "oracle", "accuracy_lenient": p.oracle.mean(),
                     "accuracy_strict": oracle_strict})
        a, b = s["majority_vote"], s["xgboost"]
        table = [[int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())],
                 [int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())]]
        print(f"{set_name}: strict rule, xgboost vs majority vote: xgboost-only right {table[1][0]}, "
              f"majority-only right {table[0][1]}, p = {mcnemar(table, exact=True).pvalue:.3g}")
    out = pd.DataFrame(rows)
    out.to_csv(final_dir / "accuracy_strict_vs_lenient.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
