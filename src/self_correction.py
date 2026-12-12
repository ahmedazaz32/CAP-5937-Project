"""Self-correction: when the verifier's best score is below a threshold, use the 32B answer.

Usage: python src/self_correction.py results/self_correction

The threshold is chosen on the training CV scores and then applied once to the test sets.
"""
import itertools
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

THRESHOLDS = [round(x, 2) for x in np.arange(0, 1.0001, 0.05)] + [1.01]  # 1.01 = always escalate
BIG = "qwen2.5-coder-32b"


def big_labels():
    return {json.loads(line)["qid"]: int(json.loads(line)["correct"])
            for line in open(ROOT / "results" / "labels" / f"{BIG}.jsonl")}


def curve(score, small_ok, big_ok):
    rows = []
    for t in THRESHOLDS:
        esc = score < t
        rows.append({"threshold": t, "escalated_share": esc.mean(),
                     "accuracy": np.where(esc, big_ok, small_ok).mean()})
    return pd.DataFrame(rows)


def main(out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    big = big_labels()

    # 1. choose the threshold on training questions (cross-validated verifier scores)
    oof = pd.read_csv(ROOT / "results" / "verifier" / "cv_out_of_fold_scores.csv")
    tr = oof.sort_values(["qid", "xgboost", "cand"], ascending=[True, False, True]).groupby("qid").head(1)
    tr = tr.assign(big=tr.qid.map(big))
    train_curve = curve(tr.xgboost.values, tr.correct.values, tr.big.values)
    train_curve.to_csv(out / "train_threshold_curve.csv", index=False)
    best = train_curve.sort_values(["accuracy", "threshold"], ascending=[False, True]).iloc[0]
    t = float(best.threshold)
    choice = {"threshold": t, "rule": "highest training accuracy (ties: smaller threshold)",
              "train_accuracy": float(best.accuracy), "train_escalated_share": float(best.escalated_share),
              "train_verifier_only": float(tr.correct.mean()), "train_32b_only": float(tr.big.mean())}
    json.dump(choice, open(out / "chosen_threshold.json", "w"), indent=1)
    print(f"Chosen on training questions: t = {t} (training accuracy {best.accuracy:.3f}, "
          f"{best.escalated_share:.1%} escalated; verifier only {tr.correct.mean():.3f}, 32B only {tr.big.mean():.3f})")

    # 2. apply once to the test sets
    picks = pd.read_csv(ROOT / "results" / "final_test" / "test_picks.csv")
    picks["big"] = picks.qid.map(big)
    assert picks.big.notna().all(), "32B answer missing for a test question"
    picks["escalated"] = picks.xgboost_top_score < t
    picks["agent"] = np.where(picks.escalated, picks.big, picks.xgboost)
    picks[["qid", "test_set", "db", "new_pattern", "xgboost_top_score", "xgboost", "big", "escalated", "agent"]].to_csv(
        out / "test_agent_picks.csv", index=False)
    methods = {"3B + verifier (no escalation)": "xgboost", "32B alone": "big", "agent with escalation": "agent"}
    acc, tests, curves = [], [], []
    for set_name, p in picks.groupby("test_set", sort=False):
        parts = [("all", p)]
        if set_name == "in_domain":
            parts += [("seen patterns", p[~p.new_pattern]), ("new patterns", p[p.new_pattern])]
        for part, q in parts:
            for label, col in methods.items():
                k, n = int(q[col].sum()), len(q)
                lo, hi = proportion_confint(k, n, method="wilson")
                acc.append({"test_set": set_name, "part": part, "method": label, "n": n, "accuracy": k / n,
                            "ci95_low": lo, "ci95_high": hi,
                            "share_sent_to_32b": {"xgboost": 0.0, "big": 1.0, "agent": q.escalated.mean()}[col]})
        rows = []
        for (la, a), (lb, b) in itertools.combinations(methods.items(), 2):
            only_a, only_b = int(((p[a] == 1) & (p[b] == 0)).sum()), int(((p[a] == 0) & (p[b] == 1)).sum())
            both, neither = int(((p[a] == 1) & (p[b] == 1)).sum()), int(((p[a] == 0) & (p[b] == 0)).sum())
            rows.append({"test_set": set_name, "a": la, "b": lb, "only_a_right": only_a, "only_b_right": only_b,
                         "p_value": mcnemar([[both, only_a], [only_b, neither]], exact=True).pvalue})
        for r, q in zip(rows, multipletests([r["p_value"] for r in rows], method="holm")[1]):
            r["p_holm"] = q
        tests += rows
        c = curve(p.xgboost_top_score.values, p.xgboost.values, p.big.values)
        c.insert(0, "test_set", set_name)
        curves.append(c)
    acc, tests = pd.DataFrame(acc), pd.DataFrame(tests)
    acc.to_csv(out / "test_accuracy.csv", index=False)
    tests.to_csv(out / "test_mcnemar.csv", index=False)
    pd.concat(curves).to_csv(out / "test_threshold_curve.csv", index=False)  # descriptive only; t was fixed above

    for set_name in picks.test_set.unique():
        print(f"\n=== {set_name} test ===")
        for _, r in acc[(acc.test_set == set_name) & (acc.part == "all")].iterrows():
            print(f"  {r.method:32s} {r.accuracy:.3f}  [{r.ci95_low:.3f}, {r.ci95_high:.3f}]  sent to 32B: {r.share_sent_to_32b:.1%}")
        for _, r in tests[tests.test_set == set_name].iterrows():
            print(f"  {r.a} vs {r.b}: only-first right {r.only_a_right}, only-second right {r.only_b_right}, "
                  f"p = {r.p_value:.3g} (Holm {r.p_holm:.3g})")
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main(sys.argv[1])
