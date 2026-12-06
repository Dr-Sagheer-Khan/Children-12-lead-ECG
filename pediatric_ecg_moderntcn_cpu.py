"""CPU-only pediatric 12-lead ECG binary and four-class ModernTCN training.

Folder layout beside this script
---------------------------------
pediatric_ecg_project/
    pediatric_ecg_moderntcn_cpu.py
    data/
        Normal/*.xlsx
        QTc/*.xlsx
        Sinus/*.xlsx
        TWave/*.xlsx

The same abnormal filename may occur in several abnormal folders. It is loaded
once and remains Abnormal for the binary task, but overlapping abnormal records
are excluded from the four-class task because multiclass labels must be unique.
Patient IDs are parsed from the filename before the first underscore, so E01,
E02, etc. for the same patient always remain in the same data partition.

Outputs
-------
prepared_data/: validated float32 .npy signals, manifest, quality report, splits
results_moderntcn/: trained CPU models, metrics, predictions, histories and figures

Install once in the VS Code terminal:
    pip install numpy pandas openpyxl scikit-learn matplotlib seaborn torch

Run:
    python pediatric_ecg_moderntcn_cpu.py
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# USER SETTINGS
# =============================================================================

RANDOM_STATE = 42
WINDOW_SAMPLES = 5_000          # 10-second CNN input
MINIMUM_SAMPLES = WINDOW_SAMPLES
EVALUATION_VIEWS = 3            # first, middle and last 10-second views
EXPECTED_SAMPLING_HZ = 500
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

BATCH_SIZE = 8                  # CPU-friendly ModernTCN batch size
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 10
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
REBUILD_PREPARED_DATA = False   # Reuse the exact prepared split from the CNN run

SCRIPT_FOLDER = Path(__file__).resolve().parent


def locate_project_and_data_folders() -> tuple[Path, Path]:
    """Accept the script either above or inside the data folder."""
    required_names = ["Normal", "QTc", "Sinus", "TWave"]

    # Recommended arrangement: project/script.py and project/data/Normal...
    nested_data = SCRIPT_FOLDER / "data"
    if all((nested_data / name).is_dir() for name in required_names):
        return SCRIPT_FOLDER, nested_data

    # Also accepted: project/data/script.py and project/data/Normal...
    if all((SCRIPT_FOLDER / name).is_dir() for name in required_names):
        project = (
            SCRIPT_FOLDER.parent
            if SCRIPT_FOLDER.name.lower() == "data"
            else SCRIPT_FOLDER
        )
        return project, SCRIPT_FOLDER

    expected_1 = SCRIPT_FOLDER / "data"
    expected_2 = SCRIPT_FOLDER
    raise FileNotFoundError(
        "The four ECG folders could not be located.\n\n"
        "The program accepts either arrangement:\n"
        f"1) {expected_1}\\Normal, QTc, Sinus, TWave\n"
        f"2) {expected_2}\\Normal, QTc, Sinus, TWave\n\n"
        "Folder names must be exactly: Normal, QTc, Sinus, TWave."
    )


PROJECT_FOLDER, DATA_FOLDER = locate_project_and_data_folders()
PREPARED_FOLDER = PROJECT_FOLDER / "prepared_data"
SIGNAL_FOLDER = PREPARED_FOLDER / "signals"
RESULTS_FOLDER = PROJECT_FOLDER / "results_moderntcn"

CLASS_FOLDERS = {
    "Normal": DATA_FOLDER / "Normal",
    "QTc": DATA_FOLDER / "QTc",
    "Sinus": DATA_FOLDER / "Sinus",
    "TWave": DATA_FOLDER / "TWave",
}

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]
ABNORMAL_LABELS = ["QTc", "Sinus", "TWave"]
FOUR_CLASS_NAMES = ["Normal", "Sinus", "TWave", "QTc"]
FOUR_CLASS_TO_CODE = {name: code for code, name in enumerate(FOUR_CLASS_NAMES)}
DEVICE = torch.device("cpu")


# =============================================================================
# REPRODUCIBILITY AND UTILITIES
# =============================================================================

def set_random_seeds(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def patient_and_exam(filename: str) -> tuple[str, str]:
    """Parse P03035_E02.xlsx -> (P03035, E02)."""
    stem = Path(filename).stem.strip()
    parts = stem.split("_", maxsplit=1)
    patient_id = parts[0].upper()
    examination_id = parts[1].upper() if len(parts) == 2 else "UNKNOWN"
    return patient_id, examination_id


def safe_stem(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem)


def read_ecg_excel(path: Path) -> tuple[np.ndarray | None, dict]:
    """Read and validate one workbook; return (12, samples) float32 signal."""
    report = {"Path": str(path), "Status": "ERROR", "Message": ""}
    try:
        frame = pd.read_excel(path, sheet_name=0, engine="openpyxl")
        frame.columns = [str(column).strip() for column in frame.columns]
        upper_to_original = {column.upper(): column for column in frame.columns}

        missing = [lead for lead in LEADS if lead.upper() not in upper_to_original]
        if missing:
            report["Message"] = f"Missing leads: {missing}"
            return None, report

        selected_columns = [upper_to_original[lead.upper()] for lead in LEADS]
        numeric = frame[selected_columns].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            count = int(numeric.isna().sum().sum())
            report["Message"] = f"Contains {count} missing/non-numeric ECG values"
            return None, report

        if len(numeric) < MINIMUM_SAMPLES:
            report["Message"] = (
                f"Requires at least {MINIMUM_SAMPLES} rows, found {len(numeric)}"
            )
            return None, report

        if "time_seconds" in frame.columns:
            times = pd.to_numeric(frame["time_seconds"], errors="coerce").to_numpy()
            if np.isnan(times).any() or len(times) < 2:
                report["Message"] = "Invalid time_seconds column"
                return None, report
            median_dt = float(np.median(np.diff(times)))
            measured_hz = 1.0 / median_dt if median_dt > 0 else np.nan
            if not np.isclose(measured_hz, EXPECTED_SAMPLING_HZ, rtol=0.001):
                report["Message"] = (
                    f"Expected {EXPECTED_SAMPLING_HZ} Hz, found {measured_hz:.3f} Hz"
                )
                return None, report

        signal = numeric.to_numpy(dtype=np.float32).T  # (12, 10000)
        if not np.isfinite(signal).all():
            report["Message"] = "Signal contains infinity or invalid values"
            return None, report
        if np.any(np.std(signal, axis=1) == 0):
            report["Message"] = "At least one lead is constant"
            return None, report

        report.update({
            "Status": "OK",
            "Message": "Validated",
            "Rows": signal.shape[1],
            "Leads": signal.shape[0],
            "Duration_Seconds": signal.shape[1] / EXPECTED_SAMPLING_HZ,
        })
        return signal, report
    except Exception as error:
        report["Message"] = f"{type(error).__name__}: {error}"
        return None, report


# =============================================================================
# DATA PREPARATION
# =============================================================================

def discover_files() -> dict[str, list[tuple[str, Path]]]:
    """Group folder entries by case-insensitive filename."""
    grouped: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for label, folder in CLASS_FOLDERS.items():
        if not folder.exists():
            raise FileNotFoundError(f"Required folder not found: {folder}")
        for path in sorted(folder.glob("*.xlsx")):
            if not path.name.startswith("~$"):
                grouped[path.name.lower()].append((label, path))
    if not grouped:
        raise RuntimeError(f"No .xlsx files were found under {DATA_FOLDER}")
    return grouped


def choose_best_patient_split(manifest: pd.DataFrame) -> dict[str, str]:
    """Find a reproducible patient split with approximately preserved labels."""
    split_columns = [
        "Binary_Label", "MC_Normal", "MC_Sinus", "MC_TWave", "MC_QTc"
    ]
    patient_table = (
        manifest.groupby("Patient_ID")[split_columns]
        .max()
        .sort_index()
    )
    patients = patient_table.index.to_numpy()
    labels = patient_table.to_numpy(dtype=float)
    global_prevalence = labels.mean(axis=0)
    n = len(patients)
    n_train = max(1, round(TRAIN_FRACTION * n))
    n_validation = max(1, round(VALIDATION_FRACTION * n))

    best_score = np.inf
    best_mapping = None
    for attempt in range(2_000):
        rng = np.random.default_rng(RANDOM_STATE + attempt)
        order = rng.permutation(n)
        groups = {
            "train": order[:n_train],
            "validation": order[n_train:n_train + n_validation],
            "test": order[n_train + n_validation:],
        }
        if len(groups["test"]) == 0:
            continue
        score = 0.0
        valid = True
        for indices in groups.values():
            subset = labels[indices]
            positives = subset.sum(axis=0)
            if np.any(positives == 0):
                valid = False
                break
            score += float(np.abs(subset.mean(axis=0) - global_prevalence).sum())
        if valid and score < best_score:
            best_score = score
            best_mapping = {
                patient: split
                for split, indices in groups.items()
                for patient in patients[indices]
            }

    if best_mapping is None:
        raise RuntimeError(
            "A patient-level split containing every label in every partition "
            "could not be created. Check the unique-patient label counts."
        )
    return best_mapping


def prepare_dataset() -> pd.DataFrame:
    PREPARED_FOLDER.mkdir(exist_ok=True)
    SIGNAL_FOLDER.mkdir(exist_ok=True)
    grouped = discover_files()
    quality_rows = []
    manifest_rows = []
    valid_recordings = 0

    print(f"Found {sum(map(len, grouped.values()))} folder entries")
    print(f"Found {len(grouped)} unique filenames before validation")

    for position, (_, entries) in enumerate(sorted(grouped.items()), start=1):
        filename = entries[0][1].name
        labels = {label for label, _ in entries}
        abnormal = labels.intersection(ABNORMAL_LABELS)

        if "Normal" in labels and abnormal:
            quality_rows.append({
                "Filename": filename,
                "Path": " | ".join(str(path) for _, path in entries),
                "Status": "WARNING",
                "Message": (
                    "Appears in Normal and abnormal folders; abnormal labels "
                    "override Normal"
                ),
            })

        signals = []
        entry_reports = []
        for label, path in entries:
            signal, report = read_ecg_excel(path)
            report.update({"Filename": filename, "Source_Label": label})
            quality_rows.append(report)
            entry_reports.append(report)
            if signal is not None:
                signals.append((label, path, signal))

        if len(signals) != len(entries):
            continue

        reference = signals[0][2]
        if any(not np.array_equal(reference, signal) for _, _, signal in signals[1:]):
            quality_rows.append({
                "Filename": filename,
                "Path": " | ".join(str(path) for _, path, _ in signals),
                "Status": "EXCLUDED",
                "Message": "Same filename has different ECG values across folders",
            })
            continue

        patient_id, examination_id = patient_and_exam(filename)
        output_name = f"{safe_stem(filename)}.npy"
        output_path = SIGNAL_FOLDER / output_name
        np.save(output_path, reference, allow_pickle=False)

        # A specific abnormal annotation overrides placement in Normal.
        is_normal = int(len(abnormal) == 0 and "Normal" in labels)
        qtc = int("QTc" in labels)
        sinus = int("Sinus" in labels)
        twave = int("TWave" in labels)
        if is_normal:
            four_class_label = "Normal"
        elif len(abnormal) == 1:
            four_class_label = next(iter(abnormal))
        else:
            four_class_label = "Excluded_Overlap"
        manifest_rows.append({
            "Filename": filename,
            "Patient_ID": patient_id,
            "Examination_ID": examination_id,
            "Signal_Path": str(output_path.resolve()),
            "Normal": is_normal,
            "QTc": qtc,
            "Sinus": sinus,
            "TWave": twave,
            "Binary_Label": int(qtc or sinus or twave),
            "Four_Class_Label": four_class_label,
            "Four_Class_Code": (
                FOUR_CLASS_TO_CODE[four_class_label]
                if four_class_label in FOUR_CLASS_TO_CODE else -1
            ),
            "Four_Class_Eligible": int(four_class_label in FOUR_CLASS_TO_CODE),
            "MC_Normal": int(four_class_label == "Normal"),
            "MC_Sinus": int(four_class_label == "Sinus"),
            "MC_TWave": int(four_class_label == "TWave"),
            "MC_QTc": int(four_class_label == "QTc"),
            "Source_Folders": ";".join(sorted(labels)),
        })
        valid_recordings += 1

        if position % 25 == 0 or position == len(grouped):
            print(
                f"Processed {position}/{len(grouped)} unique filenames | "
                f"valid recordings: {valid_recordings}"
            )

    quality = pd.DataFrame(quality_rows)
    quality.to_csv(PREPARED_FOLDER / "data_quality_report.csv", index=False)
    manifest = pd.DataFrame(manifest_rows)
    if manifest.empty:
        raise RuntimeError("No valid ECG recordings remained after validation.")

    # Always preserve the pre-split table for transparent diagnostics.
    manifest.to_csv(PREPARED_FOLDER / "pre_split_manifest.csv", index=False)
    patient_label_counts = (
        manifest.groupby("Patient_ID")
        .agg(
            Examinations=("Filename", "count"),
            Normal=("Normal", "max"),
            Abnormal=("Binary_Label", "max"),
            QTc=("QTc", "max"),
            Sinus=("Sinus", "max"),
            TWave=("TWave", "max"),
            Four_Class_Eligible=("Four_Class_Eligible", "sum"),
        )
    )
    count_summary = pd.DataFrame({
        "Item": ["Unique patients", "Valid examinations", "Normal patients",
                 "Abnormal patients", "QTc patients", "Sinus patients",
                 "TWave patients", "Four-class eligible examinations",
                 "Four-class Normal examinations", "Four-class Sinus examinations",
                 "Four-class TWave examinations", "Four-class QTc examinations",
                 "Four-class overlap exclusions"],
        "Count": [
            manifest["Patient_ID"].nunique(), len(manifest),
            int(patient_label_counts["Normal"].sum()),
            int(patient_label_counts["Abnormal"].sum()),
            int(patient_label_counts["QTc"].sum()),
            int(patient_label_counts["Sinus"].sum()),
            int(patient_label_counts["TWave"].sum()),
            int(manifest["Four_Class_Eligible"].sum()),
            int(manifest["MC_Normal"].sum()),
            int(manifest["MC_Sinus"].sum()),
            int(manifest["MC_TWave"].sum()),
            int(manifest["MC_QTc"].sum()),
            int((manifest["Four_Class_Label"] == "Excluded_Overlap").sum()),
        ],
    })
    count_summary.to_csv(PREPARED_FOLDER / "pre_split_counts.csv", index=False)
    print("\nVALID DATA BEFORE SPLITTING")
    print(count_summary.to_string(index=False))

    # Prevent two examinations from the same patient leaking across partitions.
    split_mapping = choose_best_patient_split(manifest)
    manifest["Split"] = manifest["Patient_ID"].map(split_mapping)
    manifest.to_csv(PREPARED_FOLDER / "dataset_manifest.csv", index=False)

    summary = (
        manifest.groupby("Split")
        .agg(
            Unique_Patients=("Patient_ID", "nunique"),
            Examinations=("Filename", "count"),
            Normal=("Normal", "sum"),
            Abnormal=("Binary_Label", "sum"),
            QTc=("QTc", "sum"),
            Sinus=("Sinus", "sum"),
            TWave=("TWave", "sum"),
            Four_Class_Eligible=("Four_Class_Eligible", "sum"),
            MC_Normal=("MC_Normal", "sum"),
            MC_Sinus=("MC_Sinus", "sum"),
            MC_TWave=("MC_TWave", "sum"),
            MC_QTc=("MC_QTc", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(PREPARED_FOLDER / "split_summary.csv", index=False)

    # Training-only per-lead normalization statistics.
    total_samples = 0
    lead_sum = np.zeros(len(LEADS), dtype=np.float64)
    lead_sum_squared = np.zeros(len(LEADS), dtype=np.float64)
    for path in manifest.loc[manifest["Split"] == "train", "Signal_Path"]:
        signal = np.load(path, allow_pickle=False)
        lead_sum += signal.sum(axis=1, dtype=np.float64)
        lead_sum_squared += np.square(signal, dtype=np.float64).sum(axis=1)
        total_samples += signal.shape[1]
    mean = lead_sum / total_samples
    variance = np.maximum(lead_sum_squared / total_samples - mean ** 2, 1e-12)
    std = np.sqrt(variance)
    np.savez(PREPARED_FOLDER / "training_normalization.npz",
             mean=mean.astype(np.float32), std=std.astype(np.float32))

    print("\nDATA PREPARATION COMPLETE")
    print(summary.to_string(index=False))
    print(f"Manifest: {PREPARED_FOLDER / 'dataset_manifest.csv'}")
    print(f"Quality report: {PREPARED_FOLDER / 'data_quality_report.csv'}")
    return manifest


# =============================================================================
# PYTORCH DATASET AND MODEL
# =============================================================================

class ECGDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, task: str, training: bool,
                 mean: np.ndarray, std: np.ndarray):
        self.frame = frame.reset_index(drop=True)
        self.task = task
        self.training = training
        self.mean = mean[:, None]
        self.std = std[:, None]

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        signal = np.load(row["Signal_Path"], allow_pickle=False).astype(np.float32)
        signal = (signal - self.mean) / self.std

        if self.training:
            maximum_start = signal.shape[1] - WINDOW_SAMPLES
            start = np.random.randint(0, maximum_start + 1)
            signal_tensor = torch.from_numpy(
                signal[:, start:start + WINDOW_SAMPLES].copy()
            )
        else:
            # Deterministic views spanning the full recording; logits are averaged.
            maximum_start = signal.shape[1] - WINDOW_SAMPLES
            starts = np.linspace(
                0, maximum_start, num=EVALUATION_VIEWS, dtype=int
            )
            views = [signal[:, start:start + WINDOW_SAMPLES] for start in starts]
            signal_tensor = torch.from_numpy(np.stack(views).copy())

        if self.task == "binary":
            target = torch.tensor([row["Binary_Label"]], dtype=torch.float32)
        else:
            target = torch.tensor(int(row["Four_Class_Code"]), dtype=torch.long)
        return signal_tensor, target, row["Filename"]


class ModernTCNBlock(nn.Module):
    """Large-kernel depthwise temporal block with inverted bottleneck mixing."""
    def __init__(self, channels: int, kernel_size: int = 51,
                 expansion: int = 2, dropout: float = 0.10):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("ModernTCN kernel size must be odd.")
        hidden_channels = channels * expansion
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=channels, bias=False
        )
        self.norm = nn.BatchNorm1d(channels)
        self.channel_mixer = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, channels, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(self.depthwise(x))
        x = self.channel_mixer(x)
        return x + residual


class Downsample1D(nn.Module):
    """Reduce temporal resolution and increase representation channels."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.Conv1d(
                in_channels, out_channels, kernel_size=5,
                stride=2, padding=2, bias=False
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x)


class ECGModernTCN(nn.Module):
    """Compact ModernTCN for raw normalized 12-lead ECG on CPU."""
    def __init__(self, output_units: int):
        super().__init__()
        # The stem mixes the 12 ECG leads and reduces 5,000 samples to 1,250.
        self.stem = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.stages = nn.Sequential(
            ModernTCNBlock(32, kernel_size=51),
            ModernTCNBlock(32, kernel_size=51),
            Downsample1D(32, 64),
            ModernTCNBlock(64, kernel_size=51),
            ModernTCNBlock(64, kernel_size=51),
            Downsample1D(64, 128),
            ModernTCNBlock(128, kernel_size=31),
            ModernTCNBlock(128, kernel_size=31),
            Downsample1D(128, 256),
            ModernTCNBlock(256, kernel_size=21),
            ModernTCNBlock(256, kernel_size=21),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.40),
            nn.Linear(256, output_units),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


def forward_with_views(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Average logits across deterministic evaluation windows."""
    if inputs.ndim == 4:  # batch, views, leads, time
        batch, views, leads, samples = inputs.shape
        logits = model(inputs.reshape(batch * views, leads, samples))
        return logits.reshape(batch, views, -1).mean(dim=1)
    return model(inputs)


def collect_outputs(model, loader, criterion):
    model.eval()
    losses, logits_all, targets_all, names_all = [], [], [], []
    with torch.no_grad():
        for inputs, targets, names in loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            logits = forward_with_views(model, inputs)
            losses.append(float(criterion(logits, targets).item()))
            logits_all.append(logits.cpu().numpy())
            targets_all.append(targets.cpu().numpy())
            names_all.extend(names)
    return (
        float(np.mean(losses)),
        np.vstack(logits_all),
        np.concatenate(targets_all, axis=0),
        names_all,
    )


def train_model(task: str, manifest: pd.DataFrame) -> tuple[nn.Module, dict]:
    task_folder = RESULTS_FOLDER / task
    task_folder.mkdir(parents=True, exist_ok=True)
    normalization = np.load(PREPARED_FOLDER / "training_normalization.npz")
    mean, std = normalization["mean"], normalization["std"]

    task_manifest = (
        manifest
        if task == "binary"
        else manifest[manifest["Four_Class_Eligible"] == 1]
    )
    frames = {
        split: task_manifest[task_manifest["Split"] == split].copy()
        for split in ["train", "validation", "test"]
    }
    datasets = {
        split: ECGDataset(frame, task, split == "train", mean, std)
        for split, frame in frames.items()
    }
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=0,       # Most reliable setting for Windows/VS Code
            pin_memory=False,
        )
        for split, dataset in datasets.items()
    }

    output_units = 1 if task == "binary" else 4
    model = ECGModernTCN(output_units).to(DEVICE)
    if task == "binary":
        train_targets = frames["train"][["Binary_Label"]].to_numpy(dtype=np.float32)
        positives = train_targets.sum(axis=0)
        negatives = len(train_targets) - positives
        if np.any(positives == 0):
            raise RuntimeError("Binary training split contains no abnormal ECGs.")
        positive_weight = torch.tensor(
            negatives / positives, dtype=torch.float32, device=DEVICE
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    else:
        class_counts = (
            frames["train"]["Four_Class_Code"]
            .value_counts().reindex(range(4), fill_value=0).to_numpy()
        )
        if np.any(class_counts == 0):
            raise RuntimeError(
                "Four-class training data is missing at least one pure class. "
                f"Counts: {dict(zip(FOUR_CLASS_NAMES, class_counts))}"
            )
        class_weights = len(frames["train"]) / (4.0 * class_counts)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
        )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_state, best_validation_loss = None, np.inf
    epochs_without_improvement = 0
    history_rows = []
    print(f"\nTraining {task} ModernTCN on CPU...")

    for epoch in range(1, MAX_EPOCHS + 1):
        start_time = time.time()
        model.train()
        training_losses = []
        for inputs, targets, _ in loaders["train"]:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            training_losses.append(float(loss.item()))

        training_loss = float(np.mean(training_losses))
        validation_loss, _, _, _ = collect_outputs(
            model, loaders["validation"], criterion
        )
        scheduler.step(validation_loss)
        learning_rate = optimizer.param_groups[0]["lr"]
        history_rows.append({
            "Epoch": epoch,
            "Training_Loss": training_loss,
            "Validation_Loss": validation_loss,
            "Learning_Rate": learning_rate,
            "Seconds": time.time() - start_time,
        })
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | train={training_loss:.5f} "
            f"| val={validation_loss:.5f} | lr={learning_rate:.2e}"
        )

        if validation_loss < best_validation_loss - 1e-5:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print("Early stopping activated.")
                break

    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": model.state_dict(),
        "task": task,
        "leads": LEADS,
        "window_samples": WINDOW_SAMPLES,
        "sampling_hz": EXPECTED_SAMPLING_HZ,
        "normalization_mean": mean,
        "normalization_std": std,
    }, task_folder / f"best_{task}_moderntcn_cpu.pt")

    history = pd.DataFrame(history_rows)
    history.to_csv(task_folder / "training_history.csv", index=False)
    plt.figure(figsize=(7, 4.5))
    plt.plot(history["Epoch"], history["Training_Loss"], label="Training")
    plt.plot(history["Epoch"], history["Validation_Loss"], label="Validation")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"{task.title()} CNN Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(task_folder / "training_history.png", dpi=300)
    plt.close()

    return model, {"loaders": loaders, "criterion": criterion, "frames": frames}


# =============================================================================
# THRESHOLDS, METRICS AND FIGURES
# =============================================================================

def sigmoid(array: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(array, -50, 50)))


def select_f1_thresholds(targets: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    thresholds = []
    for column in range(targets.shape[1]):
        best_threshold, best_f1 = 0.5, -1.0
        for threshold in np.arange(0.10, 0.901, 0.01):
            predictions = (probabilities[:, column] >= threshold).astype(int)
            score = f1_score(targets[:, column], predictions, zero_division=0)
            if score > best_f1:
                best_f1, best_threshold = score, float(threshold)
        thresholds.append(best_threshold)
    return np.asarray(thresholds)


def evaluate_binary(model, context) -> None:
    folder = RESULTS_FOLDER / "binary"
    _, val_logits, val_targets, _ = collect_outputs(
        model, context["loaders"]["validation"], context["criterion"]
    )
    test_loss, test_logits, targets, filenames = collect_outputs(
        model, context["loaders"]["test"], context["criterion"]
    )
    val_probabilities = sigmoid(val_logits)
    probabilities = sigmoid(test_logits)
    threshold = float(select_f1_thresholds(val_targets, val_probabilities)[0])
    predicted = (probabilities[:, 0] >= threshold).astype(int)
    actual = targets[:, 0].astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "Test_Loss": test_loss,
        "Validation_Selected_Threshold": threshold,
        "Accuracy": accuracy_score(actual, predicted),
        "Balanced_Accuracy": balanced_accuracy_score(actual, predicted),
        "Precision_Abnormal": precision_score(actual, predicted, zero_division=0),
        "Sensitivity_Abnormal": recall_score(actual, predicted, zero_division=0),
        "Specificity_Normal": tn / (tn + fp) if tn + fp else np.nan,
        "F1_Abnormal": f1_score(actual, predicted, zero_division=0),
        "MCC": matthews_corrcoef(actual, predicted),
        "ROC_AUC": roc_auc_score(actual, probabilities[:, 0]),
        "PR_AUC": average_precision_score(actual, probabilities[:, 0]),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    pd.DataFrame([metrics]).to_csv(folder / "binary_test_metrics.csv", index=False)
    pd.DataFrame({
        "Filename": filenames,
        "Actual": actual,
        "Predicted": predicted,
        "Abnormal_Probability": probabilities[:, 0],
    }).to_csv(folder / "binary_test_predictions.csv", index=False)
    with open(folder / "binary_test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    plt.figure(figsize=(5, 4.2))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Abnormal"],
                yticklabels=["Normal", "Abnormal"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Binary ModernTCN — Patient-Held-Out Test Set")
    plt.tight_layout(); plt.savefig(folder / "binary_confusion_matrix.png", dpi=300)
    plt.close()
    print("\nBINARY TEST METRICS")
    print(pd.DataFrame([metrics]).to_string(index=False))


def evaluate_four_class(model, context) -> None:
    folder = RESULTS_FOLDER / "four_class"
    test_loss, logits, targets, filenames = collect_outputs(
        model, context["loaders"]["test"], context["criterion"]
    )
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    predicted = probabilities.argmax(axis=1)
    actual = targets.astype(int)

    metrics = {
        "Test_Loss": test_loss,
        "Accuracy": accuracy_score(actual, predicted),
        "Balanced_Accuracy": balanced_accuracy_score(actual, predicted),
        "Macro_Precision": precision_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "Macro_Recall": recall_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "Macro_F1": f1_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "Weighted_F1": f1_score(
            actual, predicted, average="weighted", zero_division=0
        ),
        "MCC": matthews_corrcoef(actual, predicted),
        "Macro_ROC_AUC_OVR": roc_auc_score(
            actual, probabilities, labels=range(4), multi_class="ovr", average="macro"
        ),
    }
    pd.DataFrame([metrics]).to_csv(
        folder / "four_class_test_metrics.csv", index=False
    )

    report = classification_report(
        actual, predicted, labels=range(4), target_names=FOUR_CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        folder / "four_class_classification_report.csv"
    )

    predictions = pd.DataFrame({
        "Filename": filenames,
        "Actual_Code": actual,
        "Actual_Class": [FOUR_CLASS_NAMES[value] for value in actual],
        "Predicted_Code": predicted,
        "Predicted_Class": [FOUR_CLASS_NAMES[value] for value in predicted],
    })
    for index, class_name in enumerate(FOUR_CLASS_NAMES):
        predictions[f"Probability_{class_name}"] = probabilities[:, index]
    predictions.to_csv(folder / "four_class_test_predictions.csv", index=False)

    matrix = confusion_matrix(actual, predicted, labels=range(4))
    plt.figure(figsize=(7, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=FOUR_CLASS_NAMES, yticklabels=FOUR_CLASS_NAMES)
    plt.xlabel("Predicted class"); plt.ylabel("Actual class")
    plt.title("Four-Class ModernTCN — Patient-Held-Out Test Set")
    plt.tight_layout()
    plt.savefig(folder / "four_class_confusion_matrix.png", dpi=300)
    plt.close()

    print("\nFOUR-CLASS TEST METRICS")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(pd.DataFrame(report).transpose().to_string())


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    set_random_seeds()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    print("Device:", DEVICE)
    print("Project folder:", PROJECT_FOLDER)
    print("Detected ECG data folder:", DATA_FOLDER)

    manifest_path = PREPARED_FOLDER / "dataset_manifest.csv"
    if REBUILD_PREPARED_DATA or not manifest_path.exists():
        manifest = prepare_dataset()
    else:
        manifest = pd.read_csv(manifest_path)
        required_new_columns = {
            "Four_Class_Label", "Four_Class_Code", "Four_Class_Eligible"
        }
        if not required_new_columns.issubset(manifest.columns):
            print("Existing manifest predates four-class preparation; rebuilding it.")
            manifest = prepare_dataset()
        else:
            print("Using existing prepared dataset:", manifest_path)

    RESULTS_FOLDER.mkdir(exist_ok=True)
    configuration = {
        "device": str(DEVICE),
        "minimum_samples": MINIMUM_SAMPLES,
        "window_samples": WINDOW_SAMPLES,
        "evaluation_views": EVALUATION_VIEWS,
        "sampling_hz": EXPECTED_SAMPLING_HZ,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "random_state": RANDOM_STATE,
        "patient_level_split": True,
        "normal_abnormal_conflict_policy": "abnormal_overrides_normal",
        "four_class_names": FOUR_CLASS_NAMES,
        "four_class_overlap_policy": "exclude_from_four_class_only",
    }
    with open(RESULTS_FOLDER / "run_configuration.json", "w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=2)

    binary_model, binary_context = train_model("binary", manifest)
    evaluate_binary(binary_model, binary_context)

    four_class_model, four_class_context = train_model("four_class", manifest)
    evaluate_four_class(four_class_model, four_class_context)

    print("\nALL PROCESSING AND CPU TRAINING COMPLETE")
    print("Prepared data:", PREPARED_FOLDER)
    print("Models and results:", RESULTS_FOLDER)


if __name__ == "__main__":
    main()
