"""Compare the original 3B with the LoRA fine-tuned 3B on the test sets.

Usage: python src/compare_lora.py results/final_test results/final_test_sft results/lora_comparison
"""
import pathlib
import sys

import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

METHODS = ["first_attempt", "majority_vote", "xgboost", "oracle"]


def main(base_dir, sft_dir, out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(pathlib.Path(base_dir) / "test_picks.csv")
    sft = pd.read_csv(pathlib.Path(sft_dir) / "test_picks.csv")
    m = base.merge(sft[["qid"] + METHODS], on="qid", suffixes=("_base", "_sft"), validate="one_to_one")
    assert len(m) == len(base) == len(sft), "the two models were scored on different questions"
    acc, tests = [], []
    for set_name, p in m.groupby("test_set", sort=False):
        parts = [("all", p)]
        if set_name == "in_domain":
            parts += [("seen patterns", p[~p.new_pattern]), ("new patterns", p[p.new_pattern])]
        for part, q in parts:
            for meth in METHODS:
                acc.append({"test_set": set_name, "part": part, "method": meth, "n": len(q),
                            "base_3b": q[f"{meth}_base"].mean(), "lora_3b": q[f"{meth}_sft"].mean(),
                            "change": q[f"{meth}_sft"].mean() - q[f"{meth}_base"].mean()})
        rows = []
        for meth in ["first_attempt", "majority_vote", "xgboost"]:
            a, b = p[f"{meth}_base"], p[f"{meth}_sft"]
            only_base, only_sft = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            both, neither = int(((a == 1) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())
            rows.append({"test_set": set_name, "method": meth, "only_base_right": only_base, "only_lora_right": only_sft,
                         "p_value": mcnemar([[both, only_base], [only_sft, neither]], exact=True).pvalue})
        for r, q in zip(rows, multipletests([r["p_value"] for r in rows], method="holm")[1]):
            r["p_holm"] = q
        tests += rows
    acc, tests = pd.DataFrame(acc), pd.DataFrame(tests)
    acc.to_csv(out / "accuracy.csv", index=False)
    tests.to_csv(out / "mcnemar.csv", index=False)
    pd.set_option("display.width", 160)
    print(acc.round(3).to_string(index=False))
    print()
    print(tests.round(5).to_string(index=False))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
