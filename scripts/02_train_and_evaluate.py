"""
02_train_and_evaluate.py
========================
CS 178 Project - Step 2: Tune and evaluate four classifiers.

Task: binary classification - will a diabetic patient's hospital encounter be followed
by a readmission within 30 days?  (readmitted == "<30"  -> 1, else 0)

Classifiers (all scikit-learn):
    1. Logistic Regression            hyperparameter: C (inverse L2 strength)
    2. k-Nearest Neighbors            hyperparameters: k, weights (uniform / distance)
    3. Feedforward Neural Network     hyperparameters: hidden layer sizes, alpha (L2)
       (MLPClassifier)
    4. Random Forest                  hyperparameters: max_depth, min_samples_leaf, n_estimators

Methodology (see report section 4; data prep lives in common.py):
    * Split GROUPED BY PATIENT: 60% train / 20% validation / 20% test.
    * Each hyperparameter setting is fit on TRAIN and scored on VALIDATION by ROC AUC.
      The best setting is refit on TRAIN+VALIDATION and evaluated once on TEST.
    * Decision threshold: the positive class is rare (~11%), so a 0.5 threshold predicts
      almost no positives. Each model's threshold maximizes F1 on VALIDATION and is then
      applied unchanged to TEST.

Outputs:
    results/02_hyperparameter_search.csv   every setting tried + validation AUC
    results/02_test_metrics.csv            final test metrics per classifier
    results/02_confusion_matrices.csv      test confusion matrix per classifier
    results/02_error_overlap.csv           overlap of errors between classifiers
    results/02_error_analysis.csv          caught vs missed readmissions (feature means)
    results/02_learning_curve.csv          validation AUC vs. training-set size
    results/02_rf_feature_importance.csv   random-forest impurity importances
    results/02_details.txt                 human-readable log of everything
    figures/fig3_* ... fig7_*              result figures

Run from the project folder (after 01_load_and_explore.py):
    ~/.venvs/cs178/bin/python scripts/02_train_and_evaluate.py
"""
import itertools
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from common import FIG, RES, SEED, load_data

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ===========================================================================
# 1. Data (cleaning + grouped split are in common.py)
# ===========================================================================
d = load_data()
X, y = d.X, d.y
NUMERIC, CATEGORICAL = d.NUMERIC, d.CATEGORICAL
train_idx, val_idx, test_idx = d.train_idx, d.val_idx, d.test_idx
trval_idx = np.concatenate([train_idx, val_idx])
log(f"Raw encounters: {d.n_raw:,}; after removing expired / hospice: {len(X):,}")
log(f"Positive rate (<30-day readmission): {y.mean():.4f}")
log(f"Features: {len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical")
for name, idx in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
    log(f"{name:>10}: {len(idx):6,} encounters ({len(idx) / len(X):.1%}), "
        f"positive rate {y[idx].mean():.4f}")

pre = d.make_preprocessor().fit(X.iloc[train_idx])
Xtr, Xva = pre.transform(X.iloc[train_idx]), pre.transform(X.iloc[val_idx])
ytr, yva = y[train_idx], y[val_idx]
log(f"Encoded feature dimension: {Xtr.shape[1]}")

# ===========================================================================
# 2. Hyperparameter search on the validation set
# ===========================================================================
GRIDS = {
    "Logistic Regression": (
        lambda p: LogisticRegression(C=p["C"], max_iter=3000),
        [{"C": c} for c in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]],
    ),
    "k-Nearest Neighbors": (
        lambda p: KNeighborsClassifier(n_neighbors=p["k"], weights=p["weights"], n_jobs=-1),
        [{"k": k, "weights": w} for k, w in
         itertools.product([1, 5, 15, 51, 101, 201, 401, 801, 1601], ["uniform", "distance"])],
    ),
    # Feedforward neural network: ReLU hidden layers, Adam, sigmoid output (log-loss).
    # early_stopping holds out 10% of the TRAINING data internally to decide when to stop.
    "Neural Network (MLP)": (
        lambda p: MLPClassifier(hidden_layer_sizes=p["hidden"], alpha=p["alpha"],
                                batch_size=256, learning_rate_init=1e-3, max_iter=200,
                                early_stopping=True, n_iter_no_change=10,
                                random_state=SEED),
        [{"hidden": h, "alpha": a} for h, a in
         itertools.product([(16,), (64,), (256,), (64, 32), (128, 64)], [1e-4, 1e-2, 1.0])],
    ),
    "Random Forest": (
        lambda p: RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                         min_samples_leaf=p["min_samples_leaf"],
                                         n_jobs=-1, random_state=SEED),
        [{"n_estimators": n, "max_depth": dd, "min_samples_leaf": l} for n, dd, l in
         itertools.product([100, 300], [5, 10, 20, None], [1, 10, 50])],
    ),
}
NAMES = list(GRIDS)

search_rows, best = [], {}
for name, (make, grid) in GRIDS.items():
    log(f"\n--- Hyperparameter search: {name} ({len(grid)} settings) ---")
    for params in grid:
        t0 = time.time()
        m = make(params).fit(Xtr, ytr)
        p_tr = m.predict_proba(Xtr)[:, 1] if name != "k-Nearest Neighbors" else None
        p_va = m.predict_proba(Xva)[:, 1]
        row = {"classifier": name, "params": str(params),
               "train_auc": roc_auc_score(ytr, p_tr) if p_tr is not None else np.nan,
               "val_auc": roc_auc_score(yva, p_va), "seconds": time.time() - t0,
               **{k: (str(v) if isinstance(v, tuple) else v) for k, v in params.items()}}
        if name == "Neural Network (MLP)":
            row["epochs"] = m.n_iter_
        search_rows.append(row)
        log(f"  {params}  train AUC={row['train_auc']:.4f}  val AUC={row['val_auc']:.4f}  "
            f"({row['seconds']:.1f}s)")
    rows = [r for r in search_rows if r["classifier"] == name]
    best_row = max(rows, key=lambda r: r["val_auc"])
    best[name] = eval(best_row["params"])
    log(f"  BEST {name}: {best[name]}  val AUC={best_row['val_auc']:.4f}")

search_df = pd.DataFrame(search_rows)
search_df.to_csv(RES / "02_hyperparameter_search.csv", index=False)

# ===========================================================================
# 3. Pick each model's decision threshold on VALIDATION (max F1)
# ===========================================================================
thresholds = {}
for name, (make, _) in GRIDS.items():
    p_va = make(best[name]).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    prec, rec, thr = precision_recall_curve(yva, p_va)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    thresholds[name] = float(thr[np.argmax(f1[:-1])])
    log(f"{name}: validation-chosen threshold = {thresholds[name]:.4f} "
        f"(val F1 = {f1[:-1].max():.4f})")

# ===========================================================================
# 4. Final: refit on TRAIN+VALIDATION, evaluate ONCE on TEST
# ===========================================================================
pre_final = d.make_preprocessor().fit(X.iloc[trval_idx])
Xtv, Xte = pre_final.transform(X.iloc[trval_idx]), pre_final.transform(X.iloc[test_idx])
ytv, yte = y[trval_idx], y[test_idx]

test_rows, test_pred, test_prob, final_models, cm_rows = [], {}, {}, {}, []
for name, (make, _) in GRIDS.items():
    m = make(best[name]).fit(Xtv, ytv)
    final_models[name] = m
    p_te, p_tv = m.predict_proba(Xte)[:, 1], m.predict_proba(Xtv)[:, 1]
    yhat = (p_te >= thresholds[name]).astype(int)
    test_prob[name], test_pred[name] = p_te, yhat
    tn, fp, fn, tp = confusion_matrix(yte, yhat).ravel()
    cm_rows.append({"classifier": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    test_rows.append({
        "classifier": name, "best_params": str(best[name]), "threshold": thresholds[name],
        "train_auc": roc_auc_score(ytv, p_tv),
        "test_auc": roc_auc_score(yte, p_te),
        "test_avg_precision": average_precision_score(yte, p_te),
        "test_accuracy": accuracy_score(yte, yhat),
        "test_balanced_accuracy": balanced_accuracy_score(yte, yhat),
        "test_precision": precision_score(yte, yhat),
        "test_recall": recall_score(yte, yhat),
        "test_specificity": tn / (tn + fp),
        "test_f1": f1_score(yte, yhat),
    })

test_rows.append({"classifier": "Baseline (always 'no')", "test_auc": 0.5,
                  "test_avg_precision": yte.mean(), "test_accuracy": 1 - yte.mean(),
                  "test_balanced_accuracy": 0.5, "test_precision": 0.0,
                  "test_recall": 0.0, "test_specificity": 1.0, "test_f1": 0.0})
test_df = pd.DataFrame(test_rows)
test_df.to_csv(RES / "02_test_metrics.csv", index=False)
cm_df = pd.DataFrame(cm_rows)
cm_df.to_csv(RES / "02_confusion_matrices.csv", index=False)
log("\n=== TEST RESULTS ===\n" + test_df.round(4).to_string(index=False))
log("\n=== TEST CONFUSION MATRICES (rows: actual, cols: predicted) ===\n"
    + cm_df.to_string(index=False))

# ===========================================================================
# 5. Do the classifiers make the same errors?
# ===========================================================================
overlap_rows = []
for a, b in itertools.permutations(NAMES, 2):
    for kind, mask in [("false negatives", yte == 1), ("false positives", yte == 0)]:
        ea = set(np.where(mask & (test_pred[a] != yte))[0])
        eb = set(np.where(mask & (test_pred[b] != yte))[0])
        overlap_rows.append({"A": a, "B": b, "error_type": kind, "n_errors_A": len(ea),
                             "n_errors_B": len(eb),
                             "pct_of_A_errors_also_made_by_B": 100 * len(ea & eb) / max(len(ea), 1)})
overlap_df = pd.DataFrame(overlap_rows)
overlap_df.to_csv(RES / "02_error_overlap.csv", index=False)
log("\n=== ERROR OVERLAP ===\n" + overlap_df.round(1).to_string(index=False))
all_wrong = np.all([test_pred[n] != yte for n in NAMES], axis=0)
log(f"Test positives missed by ALL {len(NAMES)}: {np.sum(all_wrong & (yte == 1))} of {yte.sum()} "
    f"({np.mean(all_wrong[yte == 1]):.1%})")
log(f"Test negatives flagged by ALL {len(NAMES)}: {np.sum(all_wrong & (yte == 0))} of "
    f"{(yte == 0).sum()} ({np.mean(all_wrong[yte == 0]):.1%})")

# Error analysis: readmissions missed by every model vs caught by every model
caught = np.all([test_pred[n] == 1 for n in NAMES], axis=0) & (yte == 1)
missed = all_wrong & (yte == 1)
Xte_raw = X.iloc[test_idx]
cmp = pd.DataFrame({
    "caught_by_all (TP)": Xte_raw[caught][NUMERIC].mean(),
    "missed_by_all (FN)": Xte_raw[missed][NUMERIC].mean(),
    "all_test_negatives": Xte_raw[yte == 0][NUMERIC].mean()})
log(f"\n=== ERROR ANALYSIS: mean feature values (caught n={caught.sum()}, missed n={missed.sum()}) ===\n"
    + cmp.round(2).to_string())
log("\nPrimary diagnosis of missed readmissions (%):\n"
    + (Xte_raw[missed]["diag_1"].value_counts(normalize=True) * 100).round(1).to_string())
log("\nPrimary diagnosis of all test encounters (%):\n"
    + (Xte_raw["diag_1"].value_counts(normalize=True) * 100).round(1).to_string())
cmp.to_csv(RES / "02_error_analysis.csv")

# ===========================================================================
# 6. Feature importance (RF impurity, aggregated back to original columns) + LR coefs
# ===========================================================================
feat_names = pre_final.get_feature_names_out()
orig = [f.split("__", 1)[1] for f in feat_names]
orig = [o if o in NUMERIC else next(c for c in CATEGORICAL if o.startswith(c + "_")) for o in orig]
imp = pd.Series(final_models["Random Forest"].feature_importances_, index=orig)
imp = imp.groupby(level=0).sum().sort_values(ascending=False)
imp.to_csv(RES / "02_rf_feature_importance.csv", header=["importance"])
log("\n=== RF feature importance (top 15) ===\n" + imp.head(15).round(4).to_string())
coef = pd.Series(final_models["Logistic Regression"].coef_[0], index=feat_names).sort_values()
log("\n=== LR largest coefficients ===\n" + pd.concat([coef.head(8), coef.tail(8)]).round(3).to_string())

# ===========================================================================
# 7. Learning curve: validation AUC vs. amount of training data
# ===========================================================================
lc_rows = []
rng = np.random.default_rng(SEED)
for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
    sub = rng.permutation(len(ytr))[: int(frac * len(ytr))]
    for name, (make, _) in GRIDS.items():
        p = dict(best[name])
        if name == "k-Nearest Neighbors":
            p["k"] = min(p["k"], len(sub) - 1)
        m = make(p).fit(Xtr[sub], ytr[sub])
        lc_rows.append({"classifier": name, "train_fraction": frac, "n_train": len(sub),
                        "val_auc": roc_auc_score(yva, m.predict_proba(Xva)[:, 1])})
lc_df = pd.DataFrame(lc_rows)
lc_df.to_csv(RES / "02_learning_curve.csv", index=False)
log("\n=== LEARNING CURVE ===\n" + lc_df.pivot(index="n_train", columns="classifier",
                                                values="val_auc").round(4).to_string())

# ===========================================================================
# 8. Figures
# ===========================================================================
COLORS = {"Logistic Regression": "#1f6feb", "k-Nearest Neighbors": "#9aa0a6",
          "Neural Network (MLP)": "#bf8700", "Random Forest": "#2da44e"}

# Fig 3: hyperparameter curves (validation AUC)
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
s = search_df[search_df.classifier == "Logistic Regression"]
axes[0].semilogx(s["C"], s["val_auc"], "o-", color=COLORS["Logistic Regression"])
axes[0].set(xlabel="C (inverse regularization strength)", ylabel="Validation ROC AUC",
            title="Logistic Regression")
s = search_df[search_df.classifier == "k-Nearest Neighbors"]
for w, ls in [("uniform", "-"), ("distance", "--")]:
    t = s[s.weights == w]
    axes[1].semilogx(t["k"], t["val_auc"], "o" + ls, color="#555", label=f"weights={w}")
axes[1].set(xlabel="k (number of neighbors)", title="k-Nearest Neighbors")
axes[1].legend(frameon=False)
s = search_df[search_df.classifier == "Neural Network (MLP)"]
for a, shade in zip([1e-4, 1e-2, 1.0], ["#f2cc60", "#d4a72c", "#7d4e00"]):
    t = s[s.alpha == a]
    axes[2].plot(t["hidden"], t["val_auc"], "o-", color=shade, label=f"alpha={a:g}")
axes[2].set(xlabel="hidden layer sizes", title="Neural Network (MLP)")
axes[2].tick_params(axis="x", rotation=30)
axes[2].legend(frameon=False, fontsize=8)
s = search_df[search_df.classifier == "Random Forest"].copy()
s["depth"] = s["max_depth"].fillna(40)
for l, shade in zip([1, 10, 50], ["#a6dbb4", "#5cbf76", "#1a7f37"]):
    t = s[(s.min_samples_leaf == l) & (s.n_estimators == 300)]
    axes[3].plot(t["depth"], t["val_auc"], "o-", color=shade, label=f"min_samples_leaf={l}")
axes[3].set_xticks([5, 10, 20, 40], ["5", "10", "20", "None"])
axes[3].set(xlabel="max_depth (300 trees)", title="Random Forest")
axes[3].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig3_hyperparameter_search.png", dpi=200)

# Fig 4: ROC curves on test
fig, ax = plt.subplots(figsize=(4.8, 4.5))
for name in NAMES:
    fpr, tpr, _ = roc_curve(yte, test_prob[name])
    ax.plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC={roc_auc_score(yte, test_prob[name]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test-set ROC curves")
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig4_test_roc.png", dpi=200)

# Fig 5: learning curves
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for name in NAMES:
    t = lc_df[lc_df.classifier == name]
    ax.semilogx(t["n_train"], t["val_auc"], "o-", color=COLORS[name], label=name)
ax.set(xlabel="Training examples (log scale)", ylabel="Validation ROC AUC", title="Learning curves")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig5_learning_curve.png", dpi=200)

# Fig 6: RF feature importance
fig, ax = plt.subplots(figsize=(6, 4.5))
top12 = imp.head(12)[::-1]
ax.barh(top12.index, top12.values, color=COLORS["Random Forest"])
ax.set(xlabel="Impurity importance (summed over one-hot columns)",
       title="Random Forest: most important features")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig6_rf_feature_importance.png", dpi=200)

# Fig 7: test confusion matrices
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, r in zip(axes, cm_rows):
    M = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
    ax.imshow(M, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred: no", "pred: <30"])
    ax.set_yticks([0, 1], ["actual: no", "actual: <30"])
    ax.set_title(r["classifier"], fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig7_confusion_matrices.png", dpi=200)

(RES / "02_details.txt").write_text("\n".join(LOG))
log("\nDone. Results in results/, figures in figures/.")
