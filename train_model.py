"""Latih Decision Tree sesuai notebook dan simpan model beserta metadata.

Pemakaian:
    python train_model.py                      # mencari file di folder data/
    python train_model.py --raw PATH.csv       # dataset asli 400 baris x 25 kolom
    python train_model.py --prepared PATH.csv  # ckd_prepared_data.csv (35 kolom)
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import ckd_core as core

RAW_PATH = core.BASE_DIR / "data" / "chronic_kidney_disease.csv"
PREPARED_PATH = core.BASE_DIR / "data" / "ckd_prepared_data.csv"


def prepare_from_raw(path: Path):
    """Langkah Data Cleaning dan Transformation, sama dengan notebook."""
    df = pd.read_csv(path)
    expected = core.RAW_COLUMNS + [core.TARGET]
    if sorted(df.columns) != sorted(expected):
        sys.exit(f"Kolom dataset asli tidak sesuai. Dibutuhkan: {', '.join(expected)}")
    df = df[expected]

    text_cols = list(core.CATEGORICAL) + [core.TARGET]
    for col in text_cols:
        df[col] = df[col].str.strip()
    df = df.replace(list(core.MISSING_MARKERS), np.nan)
    for col in core.NUMERIC:
        df[col] = pd.to_numeric(df[col])  # gagal dengan jelas bila ada teks asing
    df[core.TARGET] = df[core.TARGET].str.lower()
    df = df.drop_duplicates().reset_index(drop=True)

    imputation = {}
    for col in core.NUMERIC:
        imputation[col] = float(df[col].median())
    for col in core.CATEGORICAL:
        imputation[col] = str(df[col].mode()[0])
    df = df.fillna(imputation)

    for col, (_, cats) in core.CATEGORICAL.items():
        unknown = sorted(set(df[col]) - set(cats))
        if unknown:
            sys.exit(f"Kategori tidak dikenal pada '{col}': {unknown}")
    target = df[core.TARGET].map({"ckd": 1, "notckd": 0})
    if target.isna().any():
        sys.exit("Label target harus 'ckd' atau 'notckd'.")

    prepared = core.encode(df)
    prepared[core.TARGET] = target.astype(int)
    return prepared, imputation


def load_prepared(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if list(df.columns) != core.FEATURE_COLUMNS + [core.TARGET]:
        sys.exit("Kolom atau urutan ckd_prepared_data.csv tidak sama dengan 34 fitur + 'class'.")
    if df.isna().any().any() or not set(df[core.TARGET]) <= {0, 1}:
        sys.exit("Dataset prepared mengandung nilai kosong atau label selain 0/1.")
    return df


def train(prepared: pd.DataFrame):
    X = prepared[core.FEATURE_COLUMNS]
    y = prepared[core.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(**core.MODEL_PARAMS).fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, pos_label=1)),
        "recall": float(recall_score(y_test, pred, pos_label=1)),
        "f1": float(f1_score(y_test, pred, pos_label=1)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "depth": int(model.get_depth()),
        "leaves": int(model.get_n_leaves()),
    }
    return model, metrics, len(X_train), len(X_test)


def matches_notebook(metrics: dict, n_train: int, n_test: int) -> bool:
    ref = core.NOTEBOOK_RESULT
    return (
        (n_train, n_test) == (320, 80)
        and all(metrics[k] == ref[k] for k in ("confusion_matrix", "depth", "leaves"))
        and all(round(metrics[k], 2) == round(ref[k], 2) for k in ("precision", "recall", "f1"))
        and abs(metrics["accuracy"] - ref["accuracy"]) < 1e-9
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Training model Decision Tree CKD")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--raw", type=Path)
    source.add_argument("--prepared", type=Path)
    parser.add_argument("--out", type=Path, default=core.MODEL_DIR)
    args = parser.parse_args(argv)

    raw_path, prepared_path = args.raw, args.prepared
    if raw_path is None and prepared_path is None:
        if RAW_PATH.exists():
            raw_path = RAW_PATH
        elif PREPARED_PATH.exists():
            prepared_path = PREPARED_PATH
        else:
            sys.exit(f"Dataset belum ada. Letakkan salah satu file ini:\n  {RAW_PATH}\n  {PREPARED_PATH}")
    chosen = raw_path or prepared_path
    if not chosen.exists():
        sys.exit(f"File tidak ditemukan: {chosen}")

    if raw_path:
        prepared, imputation = prepare_from_raw(raw_path)
        imputation_source = "dihitung dari dataset asli"
        differing = [
            k for k, v in core.NOTEBOOK_IMPUTATION.items()
            if not (math.isclose(imputation[k], v) if k in core.NUMERIC else imputation[k] == v)
        ]
        if differing:
            print(f"PERINGATAN: median/modus berbeda dari notebook pada: {differing}")
        if args.out == core.MODEL_DIR and not PREPARED_PATH.exists():
            prepared.to_csv(PREPARED_PATH, index=False)
    else:
        prepared = load_prepared(prepared_path)
        imputation, differing = core.NOTEBOOK_IMPUTATION, []
        imputation_source = "diambil dari keluaran notebook"

    model, metrics, n_train, n_test = train(prepared)
    same = matches_notebook(metrics, n_train, n_test) and not differing

    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / core.MODEL_FILE
    joblib.dump(model, model_path)
    (args.out / core.FEATURES_FILE).write_text(
        json.dumps(core.FEATURE_COLUMNS, indent=2), encoding="utf-8")
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "model_sha256": core.file_hash(model_path),
        "params": core.MODEL_PARAMS,
        "n_rows": len(prepared), "n_train": n_train, "n_test": n_test,
        "class_counts": {core.LABELS[int(k)]: int(v)
                         for k, v in prepared[core.TARGET].value_counts().items()},
        "imputation": imputation,
        "imputation_source": imputation_source,
        "categories": {k: v[1] for k, v in core.CATEGORICAL.items()},
        "metrics": metrics,
        "matches_notebook": same,
    }
    (args.out / core.METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Data training/testing : {n_train}/{n_test}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1']:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")
    print("COCOK dengan hasil notebook." if same else
          "TIDAK COCOK dengan notebook. Periksa dataset dan versi scikit-learn.")
    print(f"Artefak disimpan di {args.out}")
    print(f"Untuk deploy, kunci versi di requirements.txt: scikit-learn=={sklearn.__version__}")


if __name__ == "__main__":
    main()
