"""Logika bersama untuk training dan aplikasi: skema, preprocessing, validasi, artefak.

Semua aturan di sini mengikuti notebook ProjekML_MuhammadFirdausF_3TID.ipynb.
Modul ini sengaja tidak bergantung pada Streamlit agar mudah diuji.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = "decision_tree_model.joblib"
FEATURES_FILE = "feature_columns.json"
METADATA_FILE = "metadata.json"

TARGET = "class"
LABELS = {1: "CKD", 0: "Not CKD"}
MISSING_MARKERS = {"", "?", "NA", "N/A", "na"}  # sama dengan notebook
MAX_ROWS = 5000

# Urutan 24 variabel asli
RAW_COLUMNS = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "htn", "dm", "cad", "appet",
    "pe", "ane",
]

# label, satuan, batas wajar input (min, max), wajib bilangan bulat,
# rentang pada dataset (dari df.describe() di notebook).
# Batas wajar hanya untuk menangkap salah ketik, BUKAN nilai rujukan klinis.
NUMERIC = {
    "age": ("Usia", "tahun", 1, 120, True, (2, 90)),
    "bp": ("Tekanan darah", "mmHg", 30, 250, True, (50, 180)),
    "sg": ("Berat jenis urine", "tanpa satuan", 1.000, 1.060, False, (1.005, 1.025)),
    "al": ("Albumin urine", "skor 0-5", 0, 5, True, (0, 5)),
    "su": ("Gula urine", "skor 0-5", 0, 5, True, (0, 5)),
    "bgr": ("Glukosa darah sewaktu", "mg/dL", 10, 1000, False, (22, 490)),
    "bu": ("Urea darah", "mg/dL", 1, 500, False, (1.5, 391)),
    "sc": ("Kreatinin serum", "mg/dL", 0.1, 100, False, (0.4, 76)),
    "sod": ("Natrium", "mEq/L", 1, 200, False, (4.5, 163)),
    "pot": ("Kalium", "mEq/L", 1, 60, False, (2.5, 47)),
    "hemo": ("Hemoglobin", "g/dL", 1, 25, False, (3.1, 17.8)),
    "pcv": ("Packed cell volume (hematokrit)", "%", 5, 70, False, (9, 54)),
    "wbcc": ("Jumlah sel darah putih", "sel/cumm", 500, 100000, True, (2200, 26400)),
    "rbcc": ("Jumlah sel darah merah", "juta/cumm", 0.5, 12, False, (2.1, 8.0)),
}

# label, kategori (urutan alfabetis, sama dengan pd.get_dummies)
CATEGORICAL = {
    "rbc": ("Sel darah merah pada urine", ["abnormal", "normal"]),
    "pc": ("Sel nanah (pus cell)", ["abnormal", "normal"]),
    "pcc": ("Gumpalan sel nanah", ["notpresent", "present"]),
    "ba": ("Bakteri", ["notpresent", "present"]),
    "htn": ("Hipertensi", ["no", "yes"]),
    "dm": ("Diabetes melitus", ["no", "yes"]),
    "cad": ("Penyakit arteri koroner", ["no", "yes"]),
    "appet": ("Nafsu makan", ["good", "poor"]),
    "pe": ("Edema kaki (pedal edema)", ["no", "yes"]),
    "ane": ("Anemia", ["no", "yes"]),
}

# 34 fitur: 14 numerik lalu kolom one-hot, sama dengan keluaran notebook
FEATURE_COLUMNS = [c for c in RAW_COLUMNS if c in NUMERIC] + [
    f"{col}_{cat}" for col, (_, cats) in CATEGORICAL.items() for cat in cats
]

# Nilai imputasi yang tercetak pada keluaran notebook (dihitung dari 400 baris)
NOTEBOOK_IMPUTATION = {
    "age": 55.0, "bp": 80.0, "sg": 1.02, "al": 0.0, "su": 0.0, "bgr": 121.0,
    "bu": 42.0, "sc": 1.3, "sod": 138.0, "pot": 4.4, "hemo": 12.65, "pcv": 40.0,
    "wbcc": 8000.0, "rbcc": 4.8,
    "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
    "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
}

MODEL_PARAMS = dict(criterion="gini", max_depth=5, min_samples_split=5,
                    min_samples_leaf=2, random_state=42)

NOTEBOOK_RESULT = {
    "accuracy": 0.975, "precision": 0.98, "recall": 0.98, "f1": 0.98,
    "confusion_matrix": [[29, 1], [1, 49]], "depth": 5, "leaves": 8,
}


class InputError(ValueError):
    """Kesalahan input yang pesannya aman ditampilkan ke pengguna."""

    def __init__(self, messages):
        self.messages = [messages] if isinstance(messages, str) else list(messages)
        super().__init__("; ".join(self.messages))


def is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() in MISSING_MARKERS


def check_numeric(col: str, value) -> float:
    label, unit, low, high, integer, _ = NUMERIC[col]
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise InputError(f"{label} ({col}): '{value}' bukan angka. Gunakan titik untuk desimal.")
    if not math.isfinite(number):
        raise InputError(f"{label} ({col}): nilai harus berupa angka terhingga.")
    if not low <= number <= high:
        raise InputError(f"{label} ({col}): {number:g} di luar batas wajar {low:g} - {high:g} ({unit}).")
    if integer and not number.is_integer():
        raise InputError(f"{label} ({col}): harus bilangan bulat, bukan {number:g}.")
    return number


def check_categorical(col: str, value) -> str:
    label, cats = CATEGORICAL[col]
    text = str(value).strip()  # notebook hanya menghapus spasi, tidak mengubah huruf
    if text not in cats:
        raise InputError(f"{label} ({col}): kategori '{text}' tidak dikenal. Pilihan: {', '.join(cats)}.")
    return text


def validate_records(records: list[dict], imputation: dict | None = None):
    """Validasi baris berisi 24 variabel asli.

    imputation=None berarti nilai kosong ditolak. Jika diisi (harus atas
    persetujuan pengguna), setiap pengisian dicatat dan dikembalikan.
    Hasil: (DataFrame bersih, daftar catatan pengisian).
    """
    errors, filled, clean = [], [], []
    for number, record in enumerate(records, start=1):
        row = {}
        for col in RAW_COLUMNS:
            value = record.get(col)
            if is_missing(value):
                if imputation is None:
                    errors.append(f"Baris {number}: kolom '{col}' belum diisi.")
                    continue
                value = imputation[col]
                filled.append(f"Baris {number}: '{col}' kosong, diisi {value}.")
            try:
                check = check_numeric if col in NUMERIC else check_categorical
                row[col] = check(col, value)
            except InputError as exc:
                errors.extend(f"Baris {number}: {m}" for m in exc.messages)
        clean.append(row)
    if errors:
        raise InputError(errors)
    return pd.DataFrame(clean, columns=RAW_COLUMNS), filled


def encode(raw: pd.DataFrame) -> pd.DataFrame:
    """Ubah 24 variabel (sudah valid) menjadi 34 fitur dengan skema tetap."""
    data = {}
    for name in FEATURE_COLUMNS:
        if name in NUMERIC:
            data[name] = raw[name].astype(float)
        else:
            col, category = name.split("_", 1)
            data[name] = (raw[col] == category).astype(int)
    return pd.DataFrame(data, columns=FEATURE_COLUMNS)


def validate_encoded(records: list[dict]) -> pd.DataFrame:
    """Validasi CSV yang sudah berformat 34 fitur (seperti ckd_prepared_data.csv)."""
    errors, clean = [], []
    for number, record in enumerate(records, start=1):
        row = {}
        for name in FEATURE_COLUMNS:
            value = record.get(name)
            if is_missing(value):
                errors.append(f"Baris {number}: kolom '{name}' kosong.")
                continue
            if name in NUMERIC:
                try:
                    row[name] = check_numeric(name, value)
                except InputError as exc:
                    errors.extend(f"Baris {number}: {m}" for m in exc.messages)
            elif str(value).strip() in {"0", "1", "0.0", "1.0"}:
                row[name] = int(float(value))
            else:
                errors.append(f"Baris {number}: kolom '{name}' harus 0 atau 1, bukan '{value}'.")
        for col, (_, cats) in CATEGORICAL.items():
            flags = [row.get(f"{col}_{c}") for c in cats]
            if None not in flags and sum(flags) != 1:
                errors.append(f"Baris {number}: tepat satu kolom '{col}_*' harus bernilai 1.")
        clean.append(row)
    if errors:
        raise InputError(errors)
    return pd.DataFrame(clean, columns=FEATURE_COLUMNS)


def read_csv_upload(filename: str, content: bytes):
    """Baca CSV apa adanya (semua teks). Hasil: (format, records, daftar kolom)."""
    if not filename.lower().endswith(".csv"):
        raise InputError("File harus berekstensi .csv.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InputError("File tidak dapat dibaca. Simpan sebagai 'CSV UTF-8'.")
    if "\x00" in text:
        raise InputError("Isi file bukan teks CSV.")
    try:
        rows = [r for r in csv.reader(io.StringIO(text), strict=True) if any(c.strip() for c in r)]
    except csv.Error:
        raise InputError("Struktur CSV rusak (periksa tanda kutip dan pemisah kolom).")
    if not rows:
        raise InputError("File CSV kosong.")
    header = [h.strip() for h in rows[0]]
    if len(header) == 1 and ";" in header[0]:
        raise InputError("Pemisah kolom harus koma (,) dan desimal memakai titik (.). "
                         "File ini memakai titik koma.")
    duplicates = sorted({h for h in header if header.count(h) > 1})
    if duplicates:
        raise InputError(f"Nama kolom ganda: {', '.join(duplicates)}.")
    body = rows[1:]
    if not body:
        raise InputError("File hanya berisi judul kolom, tidak ada data.")
    if len(body) > MAX_ROWS:
        raise InputError(f"Maksimal {MAX_ROWS} baris per file.")
    bad = [str(i) for i, r in enumerate(body, start=1) if len(r) != len(header)]
    if bad:
        raise InputError(f"Jumlah isian tidak sama dengan jumlah kolom pada baris: {', '.join(bad[:10])}.")

    present = set(header)
    if set(RAW_COLUMNS) <= present:
        fmt = "raw"
    elif set(FEATURE_COLUMNS) <= present:
        fmt = "encoded"
    else:
        one_hot = set(FEATURE_COLUMNS) - set(NUMERIC)
        expected = FEATURE_COLUMNS if present & one_hot else RAW_COLUMNS
        missing = [c for c in expected if c not in present]
        raise InputError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}.")
    return fmt, [dict(zip(header, r)) for r in body], header


def predict(model, features: pd.DataFrame) -> pd.DataFrame:
    if list(features.columns) != FEATURE_COLUMNS:
        raise InputError("Susunan fitur tidak sesuai dengan model.")
    classes = list(model.classes_)
    proba = model.predict_proba(features)
    labels = model.predict(features)
    return pd.DataFrame({
        "Prediksi": [LABELS[int(v)] for v in labels],
        "Probabilitas CKD": proba[:, classes.index(1)],
        "Probabilitas Not CKD": proba[:, classes.index(0)],
    })


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_artifacts(model_dir: Path = MODEL_DIR):
    """Muat model dan metadata. Menolak artefak yang hilang atau tidak konsisten."""
    paths = [model_dir / n for n in (MODEL_FILE, FEATURES_FILE, METADATA_FILE)]
    missing = [f"models/{p.name}" for p in paths if not p.exists()]
    if missing:
        raise InputError(f"Artefak belum tersedia: {', '.join(missing)}. Jalankan: python train_model.py")
    model_path, features_path, metadata_path = paths
    try:
        features = json.loads(features_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["sklearn_version"] != sklearn.__version__:
            raise InputError(f"Model dibuat dengan scikit-learn {metadata['sklearn_version']}, "
                             f"sedangkan yang terpasang {sklearn.__version__}. Samakan versinya "
                             "atau jalankan ulang train_model.py.")
        if metadata["model_sha256"] != file_hash(model_path):
            raise InputError("File model tidak cocok dengan metadata. Jalankan ulang train_model.py.")
        model = joblib.load(model_path)  # hanya muat file buatan sendiri
        consistent = (
            isinstance(model, DecisionTreeClassifier)
            and features == FEATURE_COLUMNS
            and list(model.feature_names_in_) == FEATURE_COLUMNS
            and sorted(int(c) for c in model.classes_) == [0, 1]
        )
        if not consistent:
            raise InputError("Model atau daftar fitur tidak sesuai skema 34 fitur.")
        _ = metadata["imputation"], metadata["metrics"], metadata["matches_notebook"]
    except InputError:
        raise
    except Exception:
        raise InputError("Artefak model rusak atau tidak lengkap. Jalankan ulang train_model.py.")
    return model, metadata
