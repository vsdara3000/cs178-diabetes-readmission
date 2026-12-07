# CS 178 Project — Predicting 30-Day Hospital Readmission of Diabetic Patients

Dataset: [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI id 296)

Classifiers compared: **k-Nearest Neighbors**, **Logistic Regression**, **Feedforward Neural Network** (`MLPClassifier`), **Random Forest** (all scikit-learn).

## Folder layout

| Path | What it holds |
| --- | --- |
| `scripts/common.py` | Shared data cleaning, preprocessing and the grouped 60/20/20 train/val/test split (imported by scripts 02 and 03) |
| `scripts/01_load_and_explore.py` | Downloads the data (via `ucimlrepo`), writes summary stats and exploration figures |
| `scripts/02_train_and_evaluate.py` | Hyperparameter search for all 4 classifiers, final test evaluation, confusion matrices, error overlap and error analysis, learning curves, RF feature importance |
| `scripts/03_complexity_and_interpretability.py` | Complexity-vs-error curves, drop-one-feature ablation, permutation importance, neural-network hidden-unit analysis (train/validation only) |
| `data/diabetes_raw.csv` | Cached copy of the raw dataset (created by script 01) |
| `results/01_exploration_summary.txt` | Dataset summary statistics |
| `results/02_details.txt` | Full log of script 02 (every number in the report comes from here) |
| `results/02_run_stdout.txt` | Raw console output of the final run of script 02 |
| `results/02_hyperparameter_search.csv` | Every hyperparameter setting tried and its validation ROC AUC |
| `results/02_test_metrics.csv` | Final test-set metrics per classifier |
| `results/02_confusion_matrices.csv` | Test-set confusion matrix per classifier |
| `results/02_error_overlap.csv` | How often classifier A's errors are also made by classifier B |
| `results/02_learning_curve.csv` | Validation AUC vs. training-set size |
| `results/02_error_analysis.csv` | Feature means for caught vs. missed readmissions |
| `results/02_rf_feature_importance.csv` | Random-forest feature importances |
| `results/03_details.txt` / `03_run_stdout.txt` | Full log of script 03 |
| `results/03_complexity_curves.csv` | Training and validation AUC across each complexity sweep |
| `results/03_feature_ablation.csv` | Validation AUC with each feature / feature group removed (LR, RF) |
| `results/03_permutation_importance.csv` | Validation AUC drop when each feature is shuffled (LR, MLP, RF) |
| `results/03_hidden_units.csv` | What each hidden unit of an 8-unit network responds to |
| `figures/fig1_…` to `fig10_…` | All figures (matplotlib versions) |
| (venv) | Python environment lives outside OneDrive at `~/.venvs/cs178` (installs into OneDrive are very slow) |

## How to reproduce

```bash
uv venv ~/.venvs/cs178
uv pip install --python ~/.venvs/cs178/bin/python ucimlrepo scikit-learn pandas numpy matplotlib
~/.venvs/cs178/bin/python scripts/01_load_and_explore.py
~/.venvs/cs178/bin/python scripts/02_train_and_evaluate.py      # ~25 min (neural-network search is the slow part)
~/.venvs/cs178/bin/python scripts/03_complexity_and_interpretability.py   # ~15 min, needs 02's results
```

All randomness uses seed `178`.
