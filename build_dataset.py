r"""Step 1 - build the labelled P03 dataset from the public ZZU pediatric ECG database.

Download the database (Tan et al., 2025, Scientific Data;
https://doi.org/10.6084/m9.figshare.27078763) and unzip it. Then run:

    python build_dataset.py --database <unzipped database folder>

Labels are taken from the official Chinese diagnostic codes (CHN_code) in
AttributesDictionary.csv, for hospital subset P03 only:
    Normal = codes are only A1/A2 (Normal ECG / Otherwise normal ECG)
    Sinus  = C13  (sinus tachycardia)
    TWave  = L123 (T-wave abnormality)
    QTc    = L125 (prolonged QTc interval)
An abnormal code overrides Normal. A recording with more than one abnormal
label is written into each of its folders; the model scripts keep it as
Abnormal for the binary task and exclude it from the four-class task.

Output: data/Normal, data/Sinus, data/TWave, data/QTc, one .xlsx per recording
(columns: time_seconds and the 12 leads in mV), which is the input format of
the model scripts. The derived labels are checked against
labels/P03_clean_labels.csv (606 recordings: 181 Normal, 237 Sinus,
249 TWave, 53 QTc).
Needs: numpy, pandas, openpyxl
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
CLASSES = ["Normal", "Sinus", "TWave", "QTc"]
CODES = {"Sinus": "C13", "TWave": "L123", "QTc": "L125"}
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def derive_labels(attributes: pd.DataFrame) -> pd.DataFrame:
    p03 = attributes[attributes["ECG_ID"].str.startswith("P03")].copy()
    codes = p03["CHN_code"].fillna("").apply(
        lambda s: {c.strip().strip("'") for c in s.split(";") if c.strip()})
    for cls, code in CODES.items():
        p03[cls] = codes.apply(lambda c, code=code: code in c)
    p03["Normal"] = codes.apply(lambda c: len(c) > 0 and c <= {"A1", "A2"}) & ~(
        p03["Sinus"] | p03["TWave"] | p03["QTc"])
    return p03[p03[CLASSES].any(axis=1)].reset_index(drop=True)


def read_wfdb(header: Path) -> tuple[np.ndarray, int]:
    """Read a format-16 WFDB record and return (12 x N signal in mV, fs)."""
    lines = header.read_text().splitlines()
    _, n_sig, fs, n_samp = lines[0].split()[:4]
    n_sig, fs = int(n_sig), int(fs)
    gains, baselines, names = [], [], []
    for line in lines[1:1 + n_sig]:
        parts = line.split()
        if parts[1] != "16":
            raise ValueError(f"{header}: only WFDB format 16 is supported")
        m = re.match(r"([\d.eE+-]+)(?:\((-?\d+)\))?", parts[2])
        gains.append(float(m.group(1)))
        baselines.append(int(m.group(2)) if m.group(2) else int(parts[4]))
        names.append(parts[-1].upper())
    raw = np.fromfile(header.with_suffix(".dat"), dtype="<i2").reshape(-1, n_sig).T
    signal = (raw - np.array(baselines)[:, None]) / np.array(gains)[:, None]
    order = [names.index(lead) for lead in LEADS]
    return signal[order], fs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, type=Path,
                        help="unzipped database folder (contains AttributesDictionary.csv)")
    parser.add_argument("--out", type=Path, default=REPO / "data")
    args = parser.parse_args()

    attributes_file = next(args.database.rglob("AttributesDictionary.csv"))
    labels = derive_labels(pd.read_csv(attributes_file))

    reference = pd.read_csv(REPO / "labels" / "P03_clean_labels.csv").set_index("ECG_ID")[CLASSES]
    derived = labels.set_index("ECG_ID")[CLASSES]
    if not (derived.sort_index().astype(bool).equals(reference.sort_index().astype(bool))):
        raise SystemExit("Derived labels differ from labels/P03_clean_labels.csv - check the database version.")
    print(f"{len(labels)} recordings:", labels[CLASSES].sum().to_dict())

    headers = {h.stem: h for h in args.database.rglob("P03*.hea")}
    for cls in CLASSES:
        (args.out / cls).mkdir(parents=True, exist_ok=True)
    missing = []
    for i, row in labels.iterrows():
        header = headers.get(row.ECG_ID)
        if header is None:
            missing.append(row.ECG_ID)
            continue
        signal, fs = read_wfdb(header)
        frame = pd.DataFrame(signal.T, columns=LEADS)
        frame.insert(0, "time_seconds", np.arange(signal.shape[1]) / fs)
        for cls in CLASSES:
            if row[cls]:
                frame.to_excel(args.out / cls / f"{row.ECG_ID}.xlsx", index=False)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(labels)} written")

    for cls in CLASSES:
        print(f"{cls:6s}: {len(list((args.out / cls).glob('*.xlsx')))} files")
    print("Missing records:", len(missing), missing[:10])


if __name__ == "__main__":
    main()
