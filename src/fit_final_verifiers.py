"""Train each verifier with its best CV setting on all 400 training questions and save it.

Usage: python src/fit_final_verifiers.py results/features/qwen2.5-coder-3b.csv results/verifier
"""
import datetime
import hashlib
import json
import pathlib
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from features import feature_columns  # noqa: E402
from train_verifiers import GRIDS  # noqa: E402


def main(features_csv, out_dir):
    out = pathlib.Path(out_dir)
    models_dir = out / "final_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_csv)
    train = df[df.split == "train"].reset_index(drop=True)
    cols = feature_columns(train)
    X, y = train[cols].values, train["correct"].values
    best = json.load(open(out / "cv_summary.json"))["best"]
    print(f"training on {train.qid.nunique()} questions, {len(train)} queries, {len(cols)} features\n")

    manifest = {"trained_on": "all 400 training questions (split == 'train')",
                "rows": len(train), "features": cols,
                "training_rows_sha1": hashlib.sha1(pd.util.hash_pandas_object(train[cols + ["correct"]]).values).hexdigest(),
                "date": datetime.date.today().isoformat(), "models": {}}
    for name, (make, _) in GRIDS.items():
        params = dict(best[name]["params"])
        if name == "mlp":
            params["hidden"] = tuple(params["hidden"])
        model = make(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)
        info = {"params": best[name]["params"], "cv_pick_accuracy": best[name]["pick_accuracy"]}
        last = model[-1] if hasattr(model, "steps") else model
        if name == "mlp":
            info["epochs_run"] = int(last.n_iter_)
            info["best_epoch_kept"] = int(np.argmax(last.validation_scores_)) + 1
        if name == "logistic_regression":
            info["solver_iterations"] = int(last.n_iter_[0])
        path = models_dir / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        info["file"] = str(path.relative_to(out))
        manifest["models"][name] = info
        extra = {k: v for k, v in info.items() if k in ("epochs_run", "best_epoch_kept", "solver_iterations")}
        print(f"  {name:20s} {best[name]['params']}  {extra if extra else ''}  -> {path.name} "
              f"({path.stat().st_size / 1024:.0f} KB)")
    json.dump(manifest, open(models_dir / "manifest.json", "w"), indent=1)
    print(f"\nSaved 5 models and manifest.json to {models_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
