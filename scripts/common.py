"""
common.py
=========
Shared data loading, cleaning, preprocessing and the train/validation/test split.
Imported by 02_train_and_evaluate.py and 03_complexity_and_interpretability.py so that
every script uses EXACTLY the same data and split.

Main entry point:
    d = load_data()
    d.X, d.y, d.groups                 cleaned features / labels / patient ids
    d.train_idx, d.val_idx, d.test_idx grouped-by-patient split (60/20/20)
    d.make_preprocessor()              fresh (unfitted) ColumnTransformer
    d.NUMERIC, d.CATEGORICAL           feature lists
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 178
PROJECT = Path(__file__).resolve().parent.parent
DATA, FIG, RES = PROJECT / "data", PROJECT / "figures", PROJECT / "results"

# Patients who died or went to hospice cannot be readmitted (as in Strack et al. 2014)
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

NUMERIC = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]

# Columns dropped:
#   encounter_id, patient_nbr  - identifiers (patient_nbr only used for the grouped split)
#   weight (~97% missing), payer_code (~40% missing, insurance not clinical)
#   readmitted                 - the target
DROP = ["encounter_id", "patient_nbr", "weight", "payer_code", "readmitted"]


def icd9_group(code):
    """Map an ICD-9 code to a broad disease group (grouping from Strack et al. 2014)."""
    if pd.isna(code):
        return "Missing"
    if code[0] in "EV":
        return "Other"
    c = float(code)
    if 390 <= c <= 459 or int(c) == 785: return "Circulatory"
    if 460 <= c <= 519 or int(c) == 786: return "Respiratory"
    if 520 <= c <= 579 or int(c) == 787: return "Digestive"
    if int(c) == 250:                    return "Diabetes"
    if 800 <= c <= 999:                  return "Injury"
    if 710 <= c <= 739:                  return "Musculoskeletal"
    if 580 <= c <= 629 or int(c) == 788: return "Genitourinary"
    if 140 <= c <= 239:                  return "Neoplasms"
    return "Other"


@dataclass
class Data:
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    NUMERIC: list
    CATEGORICAL: list
    n_raw: int

    def make_preprocessor(self, numeric=None, categorical=None):
        """One-hot categoricals, standardize numerics (needed for LR, kNN and the MLP)."""
        numeric = self.NUMERIC if numeric is None else numeric
        categorical = self.CATEGORICAL if categorical is None else categorical
        return ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                  sparse_output=False), categorical),
        ])


def load_data() -> Data:
    df = pd.read_csv(DATA / "diabetes_raw.csv", low_memory=False).replace("?", np.nan)
    n_raw = len(df)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)].copy()

    y = (df["readmitted"] == "<30").astype(int).to_numpy()
    groups = df["patient_nbr"].to_numpy()

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].map(icd9_group)
    # Age bracket "[70-80)" -> midpoint 75 (keeps the ordering information)
    df["age"] = df["age"].str.extract(r"\[(\d+)-").astype(float) + 5
    # Medical specialty: 70+ levels, ~49% missing -> 10 most common + Other + Missing
    top_spec = df["medical_specialty"].value_counts().index[:10]
    df["medical_specialty"] = np.where(df["medical_specialty"].isna(), "Missing",
                                       np.where(df["medical_specialty"].isin(top_spec),
                                                df["medical_specialty"], "Other"))

    X = df.drop(columns=[c for c in DROP if c in df])
    X = X.loc[:, X.nunique(dropna=False) > 1]  # drop constant columns (never-used drugs)
    categorical = [c for c in X.columns if c not in NUMERIC]
    X[categorical] = X[categorical].astype(str)  # integer ids are categories, not numbers
    X = X.reset_index(drop=True)

    # Grouped split: 20% of patients -> test; remaining 80% -> 75/25 train/validation
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trval_idx, test_idx = next(gss.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_rel, va_rel = next(gss2.split(X.iloc[trval_idx], y[trval_idx], groups[trval_idx]))
    return Data(X, y, groups, trval_idx[tr_rel], trval_idx[va_rel], test_idx,
                NUMERIC, categorical, n_raw)
