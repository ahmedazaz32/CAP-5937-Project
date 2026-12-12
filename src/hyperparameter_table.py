"""Make the hyperparameter search table from the CV results.

Usage: python src/hyperparameter_table.py
"""
import json
import pathlib

import pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent / "results" / "verifier"
MODELS = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM", "mlp": "MLP"}
PARAM_NAMES = {"C": "C", "max_depth": "max depth", "min_samples_leaf": "min samples per leaf",
               "learning_rate": "learning rate", "n_estimators": "trees", "num_leaves": "leaves",
               "hidden": "hidden layers", "alpha": "alpha"}


def value_text(v):
    if v is None:
        return "no limit"
    if isinstance(v, list):
        return "(" + ", ".join(str(x) for x in v) + ")"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def sort_key(v):
    # small to large, "no limit" last
    if v is None:
        return (1, 0)
    if isinstance(v, list):
        return (0, len(v))
    return (0, v)


def chosen_text(params):
    parts = []
    for key, v in params.items():
        if key == "C":
            parts.append(f"C = {value_text(v)}")
        elif key in ("n_estimators", "num_leaves"):
            parts.append(f"{value_text(v)} {PARAM_NAMES[key]}")
        else:
            parts.append(f"{PARAM_NAMES[key]} {value_text(v)}")
    return ", ".join(parts)


cv = pd.read_csv(R / "cv_all_settings.csv")
summary = json.load(open(R / "cv_summary.json"))
rows = []
for model, name in MODELS.items():
    g = cv[cv.model == model]
    settings = [json.loads(p) for p in g.params]
    tried = []
    for key in settings[0]:
        values = []
        for s in settings:
            if s[key] not in values:
                values.append(s[key])
        values.sort(key=sort_key)
        tried.append(f"{PARAM_NAMES[key]}: " + ", ".join(value_text(v) for v in values))
    best = summary["best"][model]
    assert best["pick_accuracy"] == g.pick_accuracy.max()
    rows.append({"model": name, "settings_tried": "; ".join(tried), "n_settings": len(g),
                 "chosen_setting": chosen_text(best["params"]),
                 "cv_accuracy_chosen_pct": round(100 * best["pick_accuracy"], 2),
                 "worst_setting_pct": round(100 * g.pick_accuracy.min(), 2),
                 "best_setting_pct": round(100 * g.pick_accuracy.max(), 2)})
rows.append({"model": "Majority vote (no training)", "settings_tried": "", "n_settings": "",
             "chosen_setting": "",
             "cv_accuracy_chosen_pct": round(100 * summary["baselines_train"]["majority_vote"], 2),
             "worst_setting_pct": "", "best_setting_pct": ""})
table = pd.DataFrame(rows)
table.to_csv(R / "hyperparameter_table.csv", index=False)
print(table.to_string(index=False))
