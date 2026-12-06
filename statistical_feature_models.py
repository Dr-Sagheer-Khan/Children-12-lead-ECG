r"""Statistical-feature classification with patient-grouped cross-validation.

Input : prepared_data/dataset_manifest.csv and prepared_data/signals/*.npy
        (the 566 quality-checked recordings from the clean P03 dataset).
Steps : 1) pre-process each lead (50 Hz IIR notch + 4th-order 0.5-40 Hz
           Butterworth band-pass, zero-phase), first <=24 s;
        2) compute 8 statistical features per lead (one row per lead);
        3) evaluate 7 classifiers with 5-fold StratifiedGroupKFold
           (all rows of a patient stay in the same fold) for
           binary, four-class and 12-lead identification tasks;
        4) save tables, pooled out-of-fold confusion matrices and
           permutation feature importance of the best model.
Usage : run after one of the model scripts has created prepared_data/:
            python statistical_feature_models.py
        or give the folders explicitly:
            python statistical_feature_models.py <project_folder> <output_folder>
Needs : numpy, pandas, scipy, scikit-learn, matplotlib
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import iirnotch, butter, filtfilt
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, matthews_corrcoef, confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
FS, MAX_SECONDS, SEED, N_FOLDS = 500, 24, 42, 5
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FEATURES = ["Mean", "Standard_Deviation", "RMS", "Median", "IQR", "Peak_to_Peak", "Skewness", "Kurtosis"]
FEATURE_LABELS = {"Mean": "Mean", "Standard_Deviation": "Standard deviation", "RMS": "RMS",
                  "Median": "Median", "IQR": "IQR", "Peak_to_Peak": "Peak-to-peak amplitude",
                  "Skewness": "Skewness", "Kurtosis": "Kurtosis"}

HERE = Path(__file__).resolve().parent
project = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
out = Path(sys.argv[2]) if len(sys.argv) > 2 else project / "results_statistical_features"
out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- features
b_n, a_n = iirnotch(50.0, Q=30.0, fs=FS)
b_bp, a_bp = butter(4, [0.5, 40.0], btype="bandpass", fs=FS)


def lead_features(x):
    q1, q3 = np.percentile(x, [25, 75])
    return [x.mean(), x.std(), np.sqrt(np.mean(x ** 2)), np.median(x), q3 - q1,
            x.max() - x.min(), skew(x), kurtosis(x)]


manifest = pd.read_csv(project / "prepared_data" / "dataset_manifest.csv")
rows = []
for _, r in manifest.iterrows():
    sig = np.load(project / "prepared_data" / "signals" / (Path(r.Filename).stem + ".npy"))
    sig = sig[:, : FS * MAX_SECONDS].astype(np.float64)
    sig = filtfilt(b_bp, a_bp, filtfilt(b_n, a_n, sig, axis=1), axis=1)
    for li, lead in enumerate(LEADS):
        rows.append([r.Filename, r.Patient_ID, lead, sig.shape[1], int(r.Binary_Label),
                     r.Four_Class_Label, int(r.Four_Class_Eligible)] + lead_features(sig[li]))
feat = pd.DataFrame(rows, columns=["Filename", "Patient_ID", "Lead", "Samples", "Binary_Label",
                                   "Four_Class_Label", "Four_Class_Eligible"] + FEATURES)
invalid = feat[feat[FEATURES].isna().any(axis=1)]
if len(invalid):
    print("Excluded feature rows with undefined values (flat lead after filtering):")
    print(invalid[["Filename", "Lead"]].to_string(index=False))
    invalid[["Filename", "Lead"]].to_csv(out / "excluded_feature_rows.csv", index=False)
feat = feat.dropna(subset=FEATURES).reset_index(drop=True)
feat.to_csv(out / "statistical_features.csv", index=False)

# ---------------------------------------------------------------- models
def models():
    return {
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "Gaussian Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    }


def metrics(y, p, binary):
    m = {"Accuracy": accuracy_score(y, p), "Balanced accuracy": balanced_accuracy_score(y, p)}
    if binary:
        m.update({"Sensitivity": recall_score(y, p, pos_label=1), "Specificity": recall_score(y, p, pos_label=0),
                  "F1-score": f1_score(y, p, pos_label=1)})
    else:
        m.update({"Macro F1": f1_score(y, p, average="macro"), "Weighted F1": f1_score(y, p, average="weighted"),
                  "Macro precision": precision_score(y, p, average="macro", zero_division=0)})
    m["MCC"] = matthews_corrcoef(y, p)
    return m


def run_task(name, df, target, labels, binary):
    X, y, g = df[FEATURES].to_numpy(), df[target].to_numpy(), df.Patient_ID.to_numpy()
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(X, y, g))
    # sanity check: no patient in both train and test
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te])
    fold_rows, oof = [], {}
    for mname, _ in models().items():
        pred = np.empty(len(y), dtype=object)
        for k, (tr, te) in enumerate(folds):
            mdl = models()[mname].fit(X[tr], y[tr])
            p = mdl.predict(X[te]); pred[te] = p
            fold_rows.append({"Model": mname, "Fold": k + 1, **metrics(y[te], p, binary)})
        oof[mname] = pred
    fr = pd.DataFrame(fold_rows)
    summary = fr.drop(columns="Fold").groupby("Model", sort=False).agg(["mean", "std"])
    summary = summary.sort_values(("Balanced accuracy", "mean"), ascending=False)
    fr.to_csv(out / f"{name}_fold_metrics.csv", index=False)
    summary.to_csv(out / f"{name}_summary_mean_sd.csv")
    best = summary.index[0]

    # pooled out-of-fold confusion matrix of the best model
    cm = confusion_matrix(y, oof[best].astype(y.dtype), labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"{name}_{best.replace(' ', '_')}_confusion.csv")
    tick = ["Normal", "Abnormal"] if binary else labels
    fig, ax = plt.subplots(figsize=(7.5 if len(labels) > 4 else 6, 6.5 if len(labels) > 4 else 5.2), dpi=300)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8 if len(labels) > 4 else 11,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), tick, rotation=45 if len(labels) > 4 else 0)
    ax.set_yticks(range(len(labels)), tick)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
    ax.set_title(f"{best} - pooled out-of-fold predictions\n(5-fold patient-grouped CV)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    fig.savefig(out / f"{name}_confusion_matrix.png"); plt.close(fig)

    # permutation importance of the best model, averaged over test folds
    imp = []
    for tr, te in folds:
        mdl = models()[best].fit(X[tr], y[tr])
        r = permutation_importance(mdl, X[te], y[te], scoring="balanced_accuracy",
                                   n_repeats=10, random_state=SEED, n_jobs=-1)
        imp.append(r.importances_mean)
    imp = np.array(imp)
    imp_df = pd.DataFrame({"Feature": [FEATURE_LABELS[f] for f in FEATURES],
                           "Mean_decrease_balanced_accuracy": imp.mean(0), "SD_across_folds": imp.std(0)})
    pos = imp_df.Mean_decrease_balanced_accuracy.clip(lower=0)
    imp_df["Normalized_positive_importance_pct"] = 100 * pos / pos.sum()
    imp_df = imp_df.sort_values("Mean_decrease_balanced_accuracy", ascending=False)
    imp_df.to_csv(out / f"{name}_permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    d = imp_df.iloc[::-1]
    ax.barh(d.Feature, d.Mean_decrease_balanced_accuracy, xerr=d.SD_across_folds, color="#2f6fae", capsize=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Mean decrease in balanced accuracy after permutation")
    ax.set_title(f"Permutation feature importance - {best}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"{name}_feature_importance.png"); plt.close(fig)
    return summary, best, cm, imp_df, len(df), df.Patient_ID.nunique()


report = {}
binary = feat.copy()
report["binary"] = run_task("binary", binary, "Binary_Label", [0, 1], True)
four = feat[feat.Four_Class_Eligible == 1].copy()
report["four_class"] = run_task("four_class", four, "Four_Class_Label", ["Normal", "Sinus", "TWave", "QTc"], False)
report["lead"] = run_task("lead_identification", feat, "Lead", LEADS, False)

with open(out / "run_summary.json", "w") as f:
    json.dump({k: {"best_model": v[1], "rows": v[4], "patients": v[5]} for k, v in report.items()}, f, indent=2)
for k, v in report.items():
    print(f"\n=== {k} (rows={v[4]}, patients={v[5]}) best={v[1]}")
    print((v[0].xs("mean", axis=1, level=1) * 100).round(2).to_string())
