# Toward Pediatric Cardiac Digital Twins: ECG Signal Processing and Explainable AI

Code and label files for the paper by Sagheer Khan and Moataz Ahmed (KFUPM).

The study uses the P03 hospital subset of the public ZZU pediatric ECG database
(Tan et al., 2025, *Scientific Data* 12:867, https://doi.org/10.1038/s41597-025-05225-z).
It compares seven classifiers on lead-wise statistical features with three deep
learning models (1D-CNN, ResNet1D, ModernTCN) for:

- binary classification: Normal vs Abnormal
- four-class classification: Normal, sinus tachycardia, T-wave abnormality, prolonged QTc
- lead identification (12 leads, statistical features only)

## Data

The ECG signals are **not** included in this repository. Download the database from
figshare: https://doi.org/10.6084/m9.figshare.27078763 and unzip it.

Labels come from the database's official diagnostic codes (`CHN_code` in
`AttributesDictionary.csv`):

| Class | Code | Recordings |
|---|---|---|
| Normal | only A1/A2 | 181 |
| Sinus tachycardia | C13 | 237 |
| T-wave abnormality | L123 | 249 |
| Prolonged QTc | L125 | 53 |

That gives 606 recordings from 541 patients. 112 recordings carry more than one
abnormal label: they count as Abnormal in the binary task and are excluded from the
four-class task. After the signal-quality checks in the model scripts, 566 recordings
from 507 patients remain.

## Files

| File | Purpose |
|---|---|
| `build_dataset.py` | Step 1: reads the public WFDB records and writes `data/Normal`, `data/Sinus`, `data/TWave`, `data/QTc` |
| `pediatric_ecg_1dcnn_cpu.py` | 1D-CNN, binary and four-class (patient-level 70/15/15 split) |
| `pediatric_ecg_resnet1d_cpu.py` | ResNet1D, same split |
| `pediatric_ecg_moderntcn_cpu.py` | ModernTCN, same split |
| `statistical_feature_models.py` | 8 statistical features per lead, 7 classifiers, 5-fold patient-grouped cross-validation, permutation importance |
| `labels/P03_clean_labels.csv` | The 606 labelled recordings and their diagnostic codes |
| `labels/patient_split_566.csv` | The 566 recordings after quality checks, with their train/validation/test split |
| `labels/split_summary.csv`, `labels/pre_split_counts.csv` | Counts per split and class |
| `expected_results/statistical_features/` | Output of `statistical_feature_models.py` reported in the paper |

## How to run

```bash
pip install -r requirements.txt

# 1. Build the labelled dataset from the downloaded database
python build_dataset.py --database path/to/unzipped/database

# 2. Deep learning models (CPU; each creates prepared_data/ on first run)
python pediatric_ecg_1dcnn_cpu.py
python pediatric_ecg_resnet1d_cpu.py
python pediatric_ecg_moderntcn_cpu.py

# 3. Statistical-feature models (uses prepared_data/ from step 2)
python statistical_feature_models.py
```

All scripts use `random_state = 42`. In every experiment, all recordings of a
patient stay in the same partition or fold, so no patient appears in both training
and testing.

## Citation

If you use this code, please cite the paper (details to be added on publication)
and the database:

Tan J, Fan H, Luo J, Zhou Y, Wang N, Wang X, Liu G, Liu C, Wang Z. A pediatric ECG
database with disease diagnosis covering 11643 children. *Scientific Data* 12, 867 (2025).

## License

Code: MIT (see `LICENSE`). The ECG data remain under the license of the original database.
