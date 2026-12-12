"""Make the report figures from the saved results.

Usage: python src/make_figures.py results/figures
"""
import json
import pathlib
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = ROOT / "results"
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
NAMES = {"first_attempt": "First attempt", "majority_vote": "Majority vote",
         "logistic_regression": "Logistic regression", "random_forest": "Random forest",
         "xgboost": "XGBoost", "lightgbm": "LightGBM", "mlp": "Neural network (MLP)"}
VERIFIERS = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
})


def save(fig, out, name):
    fig.savefig(out / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


def fig_main(out):
    acc = pd.read_csv(R / "final_test" / "accuracy.csv")
    acc = acc[acc.part == "all"]
    order = ["first_attempt", "majority_vote"] + VERIFIERS
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (set_name, title) in zip(axes, [("in_domain", "In-domain test (450 questions)"),
                                            ("out_of_domain", "Out-of-domain test: movies (350 questions)")]):
        a = acc[acc.test_set == set_name].set_index("method")
        y = np.arange(len(order))[::-1]
        vals = a.loc[order, "accuracy"].values
        err = np.vstack([vals - a.loc[order, "ci95_low"].values, a.loc[order, "ci95_high"].values - vals])
        colors = [GRAY, GRAY] + [BLUE] * len(VERIFIERS)
        ax.barh(y, vals, height=0.6, color=colors, xerr=err, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
        for yi, v, c in zip(y, vals, colors):
            ax.text(0.012, yi, f"{v:.1%}", va="center", fontsize=8, fontweight="bold",
                    color="white" if c == BLUE else INK)
        oracle = a.loc["oracle", "accuracy"]
        ax.axvline(oracle, color=INK, linestyle="--", linewidth=1)
        ax.text(oracle + 0.01, len(order) - 0.55, f"best possible\n{oracle:.1%}", ha="left", va="center",
                fontsize=8, color=INK)
        ax.set_ylim(-0.6, len(order) - 0.1)
        ax.set_xlim(0, 0.95)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("accuracy")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_yticks(y, [NAMES[m] for m in order])
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(handles, ["no training (baseline)", "trained verifier"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.55, -0.06))
    fig.suptitle("Picking 1 of the 5 queries per question: trained verifiers vs. baselines (error bars: 95% confidence interval)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig1_main_results.png")


def fig_training_curves(out):
    mlp = joblib.load(R / "verifier" / "final_models" / "mlp.joblib")[-1]
    log = json.load(open(R / "lora" / "train_log.json"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    ep = np.arange(1, len(mlp.loss_curve_) + 1)
    best = int(np.argmax(mlp.validation_scores_)) + 1
    ax = axes[0]
    ax.plot(ep, mlp.loss_curve_, color=BLUE, linewidth=2)
    ax.axvline(best, color=INK2, linestyle="--", linewidth=1)
    ax.text(best + 0.6, max(mlp.loss_curve_) * 0.97, f"best epoch\n({best})", fontsize=8, color=INK2, va="top")
    ax.set_title("MLP verifier: training loss", loc="left")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax = axes[1]
    ax.plot(ep, mlp.validation_scores_, color=BLUE, linewidth=2)
    ax.axvline(best, color=INK2, linestyle="--", linewidth=1)
    ax.text(best - 1, 0.72, f"stopped early at epoch {len(ep)};\nbest epoch ({best}) kept",
            fontsize=8, color=INK2, ha="right", va="bottom")
    ax.set_title("MLP verifier: validation accuracy", loc="left")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax = axes[2]
    upd = pd.DataFrame(log["updates"])
    per_epoch = len(upd) // log["settings"]["epochs"]
    ax.plot(upd["update"] / per_epoch, upd["train_loss"], color=BLUE, linewidth=2, label="training loss")
    ev = pd.DataFrame(log["epochs"])
    ax.plot(ev.epoch, ev.valid_loss, color=ORANGE, linewidth=2, marker="o", markersize=5,
            label="validation loss")
    ax.set_yscale("log")
    ax.set_title("LoRA fine-tuning of the 3B model", loc="left")
    ax.set_xlabel("epoch")
    ax.set_xticks(range(log["settings"]["epochs"] + 1))
    ax.set_ylabel("loss (log scale)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, out, "fig2_training_curves.png")


def fig_self_correction(out):
    curve = pd.read_csv(R / "self_correction" / "test_threshold_curve.csv")
    chosen = json.load(open(R / "self_correction" / "chosen_threshold.json"))["threshold"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for (set_name, label), color in zip([("in_domain", "in-domain test (450 questions)"), ("out_of_domain", "out-of-domain test: movies (350 questions)")], [BLUE, ORANGE]):
        c = curve[curve.test_set == set_name].sort_values("escalated_share")
        ax.plot(c.escalated_share, c.accuracy, color=color, linewidth=2, label=label)
        pt = c[np.isclose(c.threshold, chosen)].iloc[0]
        ax.scatter([pt.escalated_share], [pt.accuracy], s=60, color=color, edgecolor="white", linewidth=1.5, zorder=4)
        ax.annotate(f"agent: {pt.accuracy:.1%},\n{pt.escalated_share:.0%} of questions sent",
                    (pt.escalated_share, pt.accuracy), xytext=(10, 14 if set_name == "out_of_domain" else -34),
                    textcoords="offset points", ha="left", fontsize=8, color=INK)
    ax.text(0.015, 0.637, "3B + verifier only", fontsize=8, color=INK2)
    ax.text(1.0, 0.802, "32B alone", fontsize=8, color=INK2, ha="right", va="top")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.63, 0.885)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("questions sent to the 32B model")
    ax.set_ylabel("accuracy")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Self-correction: send the question to the 32B model if the best verifier score is below {chosen}",
                 loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig3_self_correction.png")


def fig_lora(out):
    acc = pd.read_csv(R / "lora_comparison" / "accuracy.csv")
    parts = [("in_domain", "seen patterns", "In-domain,\nseen patterns\n(200 questions)"),
             ("in_domain", "new patterns", "In-domain,\nnew patterns\n(250 questions)"),
             ("out_of_domain", "all", "Out-of-domain:\nmovies\n(350 questions)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (method, title) in zip(axes, [("first_attempt", "First attempt (taking the first of 5 queries)"), ("xgboost", "XGBoost picks 1 of 5 queries")]):
        x = np.arange(len(parts))
        for k, (col, label, color) in enumerate([("base_3b", "original 3B", BLUE), ("lora_3b", "LoRA fine-tuned 3B", ORANGE)]):
            vals = [acc[(acc.test_set == s) & (acc.part == p) & (acc.method == method)][col].iloc[0] for s, p, _ in parts]
            xs = x + (k - 0.5) * 0.36
            ax.bar(xs, vals, width=0.34, color=color, label=label)
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, [lab for _, _, lab in parts])
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("accuracy")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("LoRA fine-tuning on flights + NBA: big gains on familiar questions, a collapse on the new database",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, "fig4_lora_vs_original.png")


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_main(out)
    fig_training_curves(out)
    fig_self_correction(out)
    fig_lora(out)
