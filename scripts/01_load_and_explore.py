"""
01_load_and_explore.py
======================
CS 178 Project - Step 1: Download the dataset and explore it.

Dataset: "Diabetes 130-US Hospitals for Years 1999-2008" (UCI ML Repository, id=296)
         https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

What this script does
---------------------
1. Fetches the dataset with `ucimlrepo` and caches it to data/diabetes_raw.csv
   (so later scripts don't need to re-download).
2. Prints / saves summary statistics to results/01_exploration_summary.txt
3. Saves exploration figures to figures/

Run from the project folder:
    ~/.venvs/cs178/bin/python scripts/01_load_and_explore.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed; we only save PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
FIG = PROJECT / "figures"
RES = PROJECT / "results"
for d in (DATA, FIG, RES):
    d.mkdir(exist_ok=True)

RAW_CSV = DATA / "diabetes_raw.csv"


# ---------------------------------------------------------------------------
# 1. Load (download once, then use the cached CSV)
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    if RAW_CSV.exists():
        return pd.read_csv(RAW_CSV, low_memory=False)
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=296)
    parts = [ds.data.features, ds.data.targets]
    if ds.data.ids is not None:  # encounter_id / patient_nbr live here
        parts.insert(0, ds.data.ids)
    df = pd.concat(parts, axis=1)
    df.to_csv(RAW_CSV, index=False)
    return df


df = load_raw()
df = df.replace("?", np.nan)  # the raw file uses "?" for missing values

# ---------------------------------------------------------------------------
# 2. Summary statistics
# ---------------------------------------------------------------------------
lines = []
p = lines.append
p(f"Rows (encounters): {len(df):,}")
p(f"Columns: {df.shape[1]}")
if "patient_nbr" in df:
    p(f"Unique patients: {df['patient_nbr'].nunique():,}")
p("\nColumns and dtypes:\n" + df.dtypes.to_string())

p("\nTarget 'readmitted' distribution:")
vc = df["readmitted"].value_counts()
p((pd.concat([vc, (vc / len(df) * 100).round(2)], axis=1, keys=["count", "pct"])).to_string())

miss = (df.isna().mean() * 100).sort_values(ascending=False)
p("\nPercent missing (columns with any missing):\n" + miss[miss > 0].round(2).to_string())

num_cols = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
p("\nNumeric feature summary:\n" + df[num_cols].describe().T.round(2).to_string())

df["readmit_lt30"] = (df["readmitted"] == "<30").astype(int)
p("\n<30-day readmission rate by age group (%):\n"
  + (df.groupby("age")["readmit_lt30"].mean() * 100).round(2).to_string())
p("\n<30-day readmission rate by number of prior inpatient visits (capped at 5) (%):\n"
  + (df.groupby(df["number_inpatient"].clip(upper=5))["readmit_lt30"].mean() * 100).round(2).to_string())
p("\nMean of numeric features by <30-day readmission (0 = no, 1 = yes):\n"
  + df.groupby("readmit_lt30")[num_cols].mean().T.round(2).to_string())

summary = "\n".join(lines)
print(summary)
(RES / "01_exploration_summary.txt").write_text(summary)

# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
GREY, BLUE = "#9aa0a6", "#1f6feb"

# Fig 1: target class distribution
fig, ax = plt.subplots(figsize=(6, 3.5))
order = ["NO", ">30", "<30"]
counts = df["readmitted"].value_counts().reindex(order)
bars = ax.bar(["Not readmitted", "Readmitted >30 days", "Readmitted <30 days"], counts,
              color=[GREY, GREY, BLUE])
for b, c in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, c, f"{c:,}\n({c / len(df):.1%})",
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Encounters")
ax.set_title("Only ~11% of encounters are readmitted within 30 days")
ax.set_ylim(0, counts.max() * 1.2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig1_class_distribution.png", dpi=200)

# Fig 2: readmission rate vs prior inpatient visits and age
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
r = df.groupby(df["number_inpatient"].clip(upper=5))["readmit_lt30"].agg(["mean", "size"])
axes[0].bar([str(i) if i < 5 else "5+" for i in r.index], r["mean"] * 100, color=BLUE)
axes[0].set_xlabel("Inpatient visits in prior year")
axes[0].set_ylabel("<30-day readmission rate (%)")
axes[0].set_title("Prior inpatient visits strongly predict readmission")
r2 = df.groupby("age")["readmit_lt30"].mean() * 100
axes[1].bar([a.strip("[)") for a in r2.index], r2.values, color=GREY)
axes[1].set_xlabel("Age group (years)")
axes[1].set_title("Age has a weaker effect")
axes[1].tick_params(axis="x", rotation=45)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(df["readmit_lt30"].mean() * 100, color="k", ls="--", lw=0.8)
fig.tight_layout()
fig.savefig(FIG / "fig2_readmission_rate_by_feature.png", dpi=200)

print("\nSaved figures to", FIG)
