"""
CSCI 479 - Model Evaluation Assignment (German Credit)
Evaluates Model 1 (Naive Bayes) and Model 2 (Decision Tree) from their
"probability of good" scores on the 200-item test set.

Positive class = "good".
Usage:  python3 model_evaluation.py GermanCredit_ModelEvaluation.xlsx
"""
import sys
import numpy as np
import pandas as pd


def roc_curve(y, score):
    """FPR/TPR at every distinct score used as threshold (highest first)."""
    ts = np.sort(np.unique(score))[::-1]
    pos, neg = y.sum(), len(y) - y.sum()
    fpr = [0.0] + [((score >= t) & (y == 0)).sum() / neg for t in ts]
    tpr = [0.0] + [((score >= t) & (y == 1)).sum() / pos for t in ts]
    return np.array(fpr), np.array(tpr), ts


def roc_auc_score(y, score):
    """ROC index = area under the ROC curve (trapezoid rule, Lecture 8 slide 12)."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))

# ---- Cost matrix (CHECK against your Assignment 1/2 handout) ----
COST_FP = 5   # predicted good, actually bad  (loan given to a bad customer)
COST_FN = 1   # predicted bad, actually good  (good customer turned away)

# Constraint for the designed measure: don't accept a threshold that
# approves fewer than this share of the actually-good applicants.
MIN_RECALL = 0.50


def load(path):
    df = pd.read_excel(path, header=None, skiprows=2)
    df = df.iloc[:, :4]
    df.columns = ["id", "target", "m1", "m2"]
    df = df.dropna(subset=["id"])
    df["y"] = (df["target"].str.strip().str.lower() == "good").astype(int)
    return df


def metrics(y, score, t):
    pred = (score >= t).astype(int)          # >= : score equal to threshold counts as good
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = tp + tn + fp + fn
    div = lambda a, b: a / b if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    spec = div(tn, tn + fp)
    return {
        "threshold": t, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": div(tp + tn, n),
        "misclass": div(fp + fn, n),
        "precision": prec,
        "recall_TPR": rec,
        "specificity_TNR": spec,
        "FPR": 1 - spec,
        "avg_class_acc": (rec + spec) / 2,
        "F1": div(2 * prec * rec, prec + rec),
        "cost": COST_FP * fp + COST_FN * fn,
        "cost_per_item": (COST_FP * fp + COST_FN * fn) / n,
    }


def sweep(y, score):
    # every distinct score is a meaningful cut-off, plus one above the max (approve nobody)
    ts = np.unique(np.concatenate([score, [score.max() + 0.001]]))
    return pd.DataFrame([metrics(y, score, t) for t in ts])


def optimal(table):
    ok = table[table["recall_TPR"] >= MIN_RECALL]
    # minimise cost; break ties with higher precision, then higher recall
    return ok.sort_values(["cost", "precision", "recall_TPR"],
                          ascending=[True, False, False]).iloc[0]


def main(path):
    df = load(path)
    y = df["y"].values
    print(f"Test items: {len(df)}  good={y.sum()}  bad={len(y) - y.sum()}")
    print(f"Cost matrix: FP={COST_FP}, FN={COST_FN}\n")

    base = {
        "approve everyone": COST_FP * (len(y) - y.sum()),
        "reject everyone": COST_FN * y.sum(),
    }
    print("Baselines (no model):", base, "\n")

    pd.set_option("display.float_format", "{:.3f}".format)
    pd.set_option("display.width", 160)
    results = {}
    for name, col in [("Model 1 (Naive Bayes)", "m1"), ("Model 2 (Decision Tree)", "m2")]:
        s = df[col].values
        auc = roc_auc_score(y, s)
        tab = sweep(y, s)
        at05 = metrics(y, s, 0.5)
        best = optimal(tab)
        results[name] = (auc, at05, best, tab, s)

        print("=" * 70)
        print(name)
        print(f"ROC index (AUC): {auc:.3f}")
        print("\nAt threshold 0.5:")
        print(pd.Series(at05).to_string())
        print(f"\nOptimal threshold (min cost, recall >= {MIN_RECALL}):")
        print(best.to_string())
        tab.to_csv(f"sweep_{col}.csv", index=False)

    # side-by-side summary
    rows = []
    for name, (auc, a, b, _, _) in results.items():
        for label, m in [("t=0.5", a), (f"optimal t={b['threshold']:.3f}", b)]:
            rows.append({"model": name, "setting": label, "AUC": auc,
                         **{k: m[k] for k in ["TP", "TN", "FP", "FN", "accuracy", "precision",
                                              "recall_TPR", "specificity_TNR", "F1", "cost"]}})
    summary = pd.DataFrame(rows)
    print("\n" + "=" * 70 + "\nSUMMARY")
    print(summary.to_string(index=False))
    summary.to_csv("summary.csv", index=False)

    # plots (skipped if matplotlib isn't installed)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(5.5, 5))
        for name, (auc, _, _, _, s) in results.items():
            fpr, tpr, _ = roc_curve(y, s)
            plt.plot(fpr, tpr, label=f"{name}  AUC={auc:.3f}")
        plt.plot([0, 1], [0, 1], "k--", lw=0.8, label="random")
        plt.xlabel("False positive rate (FPR)")
        plt.ylabel("True positive rate (TPR / recall)")
        plt.title("ROC curves")
        plt.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        plt.savefig("roc_curves.png", dpi=150)

        plt.figure(figsize=(6.5, 4))
        for name, (_, _, b, tab, _) in results.items():
            plt.plot(tab["threshold"], tab["cost"], label=name)
            plt.scatter([b["threshold"]], [b["cost"]], zorder=3)
        plt.xlabel("Threshold")
        plt.ylabel(f"Total cost ({COST_FP}*FP + {COST_FN}*FN)")
        plt.title("Cost vs threshold")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig("cost_vs_threshold.png", dpi=150)
        print("\nSaved roc_curves.png and cost_vs_threshold.png")
    except ImportError:
        print("\nmatplotlib not installed - skipped plots")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "GermanCredit_ModelEvaluation.xlsx")