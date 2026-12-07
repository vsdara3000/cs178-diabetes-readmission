"""
03_complexity_and_interpretability.py
=====================================
CS 178 Project - Step 3: Model-complexity curves and interpretability.

Uses only TRAIN and VALIDATION data (the test set is never touched here).
Requires 02_train_and_evaluate.py to have run (reads the selected hyperparameters
from results/02_test_metrics.csv).

Parts
-----
A. Complexity vs. error: for each classifier, sweep one complexity knob and plot
   training and validation "ranking error" = 1 - ROC AUC.
   (Plain error rate is uninformative here: at a 0.5 threshold almost every model
   predicts "not readmitted" and scores ~11% error.)
   Following the lecture hint, models are trained on a 20,000-encounter subsample of
   TRAIN so that overfitting is visible and the sweep is fast.
       Logistic Regression : C          (larger C  = weaker L2 penalty = more complex)
       kNN                 : k          (smaller k = more complex), uniform weights
       Neural Network      : # hidden units in one layer (no early stopping, tiny L2)
       Random Forest       : max_depth  (100 trees, min_samples_leaf=1)
B. Drop-one-feature ablation: refit Logistic Regression and Random Forest (selected
   hyperparameters, full TRAIN) once per original feature with that feature removed,
   and once per feature GROUP removed; record the drop in validation AUC.
C. Permutation importance (validation set) for LR, MLP and RF: shuffle one original
   feature at a time and measure the drop in AUC (no refitting).
D. What do the hidden units do? Train a small 8-unit network and correlate each hidden
   unit's activation with the input features and the label.

Outputs: results/03_*.csv, results/03_details.txt, figures/fig8_* ... fig10_*

Run from the project folder:
    ~/.venvs/cs178/bin/python scripts/03_complexity_and_interpretability.py
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from common import FIG, RES, SEED, load_data

warnings.filterwarnings("ignore", category=ConvergenceWarning)
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


d = load_data()
X, y = d.X, d.y
ytr, yva = y[d.train_idx], y[d.val_idx]
pre = d.make_preprocessor().fit(X.iloc[d.train_idx])
Xtr, Xva = pre.transform(X.iloc[d.train_idx]), pre.transform(X.iloc[d.val_idx])

best = {r.classifier: eval(r.best_params) for r in
        pd.read_csv(RES / "02_test_metrics.csv").dropna(subset=["best_params"]).itertuples()}
log(f"Selected hyperparameters (from script 02): {best}")


def make(name, p):
    if name == "Logistic Regression":
        return LogisticRegression(C=p["C"], max_iter=3000)
    if name == "k-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=p["k"], weights=p["weights"], n_jobs=-1)
    if name == "Neural Network (MLP)":
        return MLPClassifier(hidden_layer_sizes=p["hidden"], alpha=p["alpha"], batch_size=256,
                             max_iter=200, early_stopping=True, n_iter_no_change=10,
                             random_state=SEED)
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                  min_samples_leaf=p["min_samples_leaf"], n_jobs=-1,
                                  random_state=SEED)


# ===========================================================================
# A. Complexity vs. error (20,000-encounter training subsample)
# ===========================================================================
rng = np.random.default_rng(SEED)
sub = rng.permutation(len(ytr))[:20000]
Xs, ys = Xtr[sub], ytr[sub]

SWEEPS = {
    "Logistic Regression": ("C (inverse L2 strength)", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000],
                            lambda v: LogisticRegression(C=v, max_iter=5000)),
    "k-Nearest Neighbors": ("1 / k  (k = number of neighbors)", [801, 401, 201, 101, 51, 25, 11, 5, 3, 1],
                            lambda v: KNeighborsClassifier(n_neighbors=v, n_jobs=-1)),
    "Neural Network (MLP)": ("hidden units (one layer)", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                             lambda v: MLPClassifier(hidden_layer_sizes=(v,), alpha=1e-5,
                                                     batch_size=256, max_iter=100,
                                                     random_state=SEED)),
    "Random Forest": ("max_depth (100 trees)", [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30],
                      lambda v: RandomForestClassifier(n_estimators=100, max_depth=v,
                                                       n_jobs=-1, random_state=SEED)),
}
cx_rows = []
for name, (label, values, mk) in SWEEPS.items():
    log(f"\n--- Complexity sweep: {name} ---")
    for v in values:
        m = mk(v).fit(Xs, ys)
        tr = roc_auc_score(ys, m.predict_proba(Xs)[:, 1])
        va = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        cx_rows.append({"classifier": name, "knob": label, "value": v,
                        "train_auc": tr, "val_auc": va,
                        "train_error": 1 - tr, "val_error": 1 - va})
        log(f"  {label} = {v}: train AUC {tr:.4f}  val AUC {va:.4f}")
cx = pd.DataFrame(cx_rows)
cx.to_csv(RES / "03_complexity_curves.csv", index=False)

fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
for ax, (name, (label, values, _)) in zip(axes, SWEEPS.items()):
    t = cx[cx.classifier == name]
    xv = 1 / t["value"] if name == "k-Nearest Neighbors" else t["value"]
    ax.plot(xv, t["train_error"], "o-", color="#9aa0a6", label="training")
    ax.plot(xv, t["val_error"], "o-", color="#1f6feb", label="validation")
    if name != "Random Forest":
        ax.set_xscale("log")
    i = t["val_error"].idxmin()
    ax.axvline((1 / t.loc[i, "value"]) if name == "k-Nearest Neighbors" else t.loc[i, "value"],
               color="k", ls=":", lw=0.8)
    ax.set(title=name, xlabel=label + "  → more complex")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Ranking error (1 − ROC AUC)")
axes[0].legend(frameon=False)
fig.suptitle("Complexity vs. error (trained on 20,000 encounters; dotted line = lowest validation error)",
             fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig8_complexity_vs_error.png", dpi=200)

# ===========================================================================
# B. Drop-one-feature ablation (LR and RF, refit on full TRAIN)
# ===========================================================================
ALL = d.NUMERIC + d.CATEGORICAL
MEDS = [c for c in d.CATEGORICAL if c not in {
    "race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "medical_specialty", "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult"}]
GROUPS = {
    "GROUP: prior-year visits": ["number_outpatient", "number_emergency", "number_inpatient"],
    "GROUP: medications (all drug columns, change, diabetesMed)": MEDS,
    "GROUP: diagnoses (diag_1-3, number_diagnoses)": ["diag_1", "diag_2", "diag_3", "number_diagnoses"],
    "GROUP: lab results (A1C, glucose)": ["A1Cresult", "max_glu_serum"],
    "GROUP: admission/discharge info": ["admission_type_id", "discharge_disposition_id",
                                        "admission_source_id", "medical_specialty"],
    "GROUP: demographics": ["race", "gender", "age"],
    "GROUP: stay (time, labs, procedures, meds count)": ["time_in_hospital", "num_lab_procedures",
                                                          "num_procedures", "num_medications"],
}
removals = {f: [f] for f in ALL} | GROUPS


def ablate(name, removed):
    num = [c for c in d.NUMERIC if c not in removed]
    cat = [c for c in d.CATEGORICAL if c not in removed]
    p = d.make_preprocessor(num, cat).fit(X.iloc[d.train_idx])
    params = dict(best[name])
    m = make(name, params)
    if name == "Random Forest":
        m.set_params(n_jobs=2)
    m.fit(p.transform(X.iloc[d.train_idx]), ytr)
    return roc_auc_score(yva, m.predict_proba(p.transform(X.iloc[d.val_idx]))[:, 1])


abl_rows = []
for name in ["Logistic Regression", "Random Forest"]:
    full = ablate(name, [])
    log(f"\n--- Ablation: {name} (full model val AUC {full:.4f}) ---")
    aucs = Parallel(n_jobs=8)(delayed(ablate)(name, rem) for rem in removals.values())
    for key, auc in zip(removals, aucs):
        abl_rows.append({"classifier": name, "removed": key, "val_auc": auc,
                         "full_val_auc": full, "auc_drop": full - auc})
abl = pd.DataFrame(abl_rows).sort_values(["classifier", "auc_drop"], ascending=[True, False])
abl.to_csv(RES / "03_feature_ablation.csv", index=False)
for name in ["Logistic Regression", "Random Forest"]:
    t = abl[abl.classifier == name]
    log(f"\n=== Ablation {name}: groups ===\n"
        + t[t.removed.str.startswith("GROUP")][["removed", "val_auc", "auc_drop"]].round(4).to_string(index=False))
    s = t[~t.removed.str.startswith("GROUP")]
    log(f"\n=== Ablation {name}: single features, top 10 drops ===\n"
        + s.head(10)[["removed", "val_auc", "auc_drop"]].round(4).to_string(index=False))
    log(f"Single features whose removal IMPROVED val AUC: "
        f"{(s.auc_drop < 0).sum()} of {len(s)} (largest gain {-s.auc_drop.min():.4f})")

# ===========================================================================
# C. Permutation importance on validation (no refitting)
# ===========================================================================
Xva_raw = X.iloc[d.val_idx].reset_index(drop=True)
perm_rows = []
for name in ["Logistic Regression", "Neural Network (MLP)", "Random Forest"]:
    m = make(name, best[name]).fit(Xtr, ytr)
    base = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
    for f in ALL:
        drops = []
        for rep in range(3):
            Xp = Xva_raw.copy()
            Xp[f] = np.random.default_rng(SEED + rep).permutation(Xp[f].to_numpy())
            drops.append(base - roc_auc_score(yva, m.predict_proba(pre.transform(Xp))[:, 1]))
        perm_rows.append({"classifier": name, "feature": f, "auc_drop_mean": np.mean(drops),
                          "auc_drop_std": np.std(drops)})
perm = pd.DataFrame(perm_rows)
perm.to_csv(RES / "03_permutation_importance.csv", index=False)
pv = perm.pivot(index="feature", columns="classifier", values="auc_drop_mean")
pv = pv.loc[pv.mean(axis=1).sort_values(ascending=False).index]
log("\n=== Permutation importance (val AUC drop), top 12 ===\n" + pv.head(12).round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
top = pv.head(12)[::-1]
ypos = np.arange(len(top))
for i, (name, c) in enumerate([("Logistic Regression", "#1f6feb"),
                                ("Neural Network (MLP)", "#bf8700"),
                                ("Random Forest", "#2da44e")]):
    ax.barh(ypos + (i - 1) * 0.27, top[name], height=0.27, color=c, label=name)
ax.set_yticks(ypos, top.index)
ax.set(xlabel="Drop in validation ROC AUC when the feature is shuffled",
       title="Permutation importance: models rely on the same few features")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig9_permutation_importance.png", dpi=200)

# ===========================================================================
# D. What are the hidden units doing? (small 8-unit network)
# ===========================================================================
small = MLPClassifier(hidden_layer_sizes=(8,), alpha=1e-2, batch_size=256, max_iter=200,
                      early_stopping=True, n_iter_no_change=10, random_state=SEED).fit(Xtr, ytr)
small_auc = roc_auc_score(yva, small.predict_proba(Xva)[:, 1])
H = np.maximum(0, Xva @ small.coefs_[0] + small.intercepts_[0])  # ReLU activations on validation
out_w = small.coefs_[1][:, 0]  # weight from each hidden unit to the output logit
feat_names = [f.split("__", 1)[1] for f in pre.get_feature_names_out()]
log(f"\n--- Hidden units: 8-unit network, val AUC {small_auc:.4f} ---")
corr = pd.DataFrame(
    [[np.corrcoef(H[:, u], Xva[:, j])[0, 1] if H[:, u].std() > 0 and Xva[:, j].std() > 0 else 0.0
      for j in range(Xva.shape[1])] for u in range(H.shape[1])],
    index=[f"unit {u + 1}" for u in range(H.shape[1])], columns=feat_names)
hu_rows = []
for u in range(H.shape[1]):
    active = (H[:, u] > 0).mean()
    lab = np.corrcoef(H[:, u], yva)[0, 1] if H[:, u].std() > 0 else 0.0
    topf = corr.iloc[u].abs().sort_values(ascending=False).head(4).index
    desc = ", ".join(f"{f} ({corr.iloc[u][f]:+.2f})" for f in topf)
    hu_rows.append({"unit": u + 1, "fraction_active": active, "output_weight": out_w[u],
                    "corr_with_readmission": lab, "most_correlated_inputs": desc})
    log(f"  unit {u + 1}: active {active:.0%}, output weight {out_w[u]:+.2f}, "
        f"corr w/ label {lab:+.3f} | {desc}")
pd.DataFrame(hu_rows).to_csv(RES / "03_hidden_units.csv", index=False)

keyf = corr.abs().max(axis=0).sort_values(ascending=False).head(14).index
fig, ax = plt.subplots(figsize=(10, 4.2))
im = ax.imshow(corr[keyf].to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(keyf)), keyf, rotation=40, ha="right", fontsize=8)
ax.set_yticks(range(8), [f"unit {u + 1} (w_out {out_w[u]:+.1f})" for u in range(8)], fontsize=8)
fig.colorbar(im, ax=ax, label="correlation of activation with input")
ax.set_title(f"8-unit network (val AUC {small_auc:.3f}): what each hidden unit responds to")
fig.tight_layout()
fig.savefig(FIG / "fig10_hidden_units.png", dpi=200)

(RES / "03_details.txt").write_text("\n".join(LOG))
log("\nDone.")
