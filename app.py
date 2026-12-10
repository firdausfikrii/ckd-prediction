"""Aplikasi Streamlit demonstrasi klasifikasi CKD dengan Decision Tree."""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

import ckd_core as core

DISCLAIMER = ("Aplikasi ini adalah implementasi akademik, **bukan alat diagnosis medis** "
              "dan bukan pengganti pemeriksaan atau konsultasi tenaga kesehatan.")


@st.cache_resource(show_spinner=False)
def get_artifacts():
    return core.load_artifacts()


def try_artifacts():
    try:
        return (*get_artifacts(), None)
    except core.InputError as exc:
        return None, None, exc.messages[0]


def show_errors(messages, limit=20):
    st.error("Data belum dapat diprediksi:\n\n" + "\n".join(f"- {m}" for m in messages[:limit]))
    if len(messages) > limit:
        st.caption(f"...dan {len(messages) - limit} masalah lainnya.")


def show_metrics(metrics):
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    cols[1].metric("Precision (CKD)", f"{metrics['precision']:.2f}")
    cols[2].metric("Recall (CKD)", f"{metrics['recall']:.2f}")
    cols[3].metric("F1-Score (CKD)", f"{metrics['f1']:.2f}")
    st.caption("Hasil eksperimen pada 80 data testing. Bukan jaminan performa untuk data baru.")


def explain_results():
    st.info(
        "**Cara membaca hasil.** 'CKD' atau 'Not CKD' adalah kelas yang dipilih model "
        "berdasarkan pola pada data latih. Probabilitas pada Decision Tree adalah proporsi "
        "kelas data latih di ujung cabang yang sama, sehingga nilai 100% **bukan** berarti "
        "pasti. Model dilatih pada data yang terbatas (320 baris) dan dapat salah.\n\n"
        + DISCLAIMER)


def page_home():
    st.title("CKD Prediction")
    st.write("Demonstrasi klasifikasi biner Chronic Kidney Disease (penyakit ginjal kronis) "
             "dengan **Decision Tree Classifier** (supervised learning).")
    st.warning(DISCLAIMER)
    _, metadata, problem = try_artifacts()
    st.subheader("Ringkasan dataset")
    cols = st.columns(4)
    cols[0].metric("Jumlah data", "400")
    cols[1].metric("Variabel asli", "24")
    cols[2].metric("Fitur setelah encoding", "34")
    cols[3].metric("Training / testing", "320 / 80")
    st.caption("Target 'class': 1 = CKD (250 data), 0 = Not CKD (150 data).")
    st.subheader("Metrik evaluasi eksperimen")
    show_metrics(metadata["metrics"] if metadata else core.NOTEBOOK_RESULT)
    if problem:
        st.error(f"Model belum siap digunakan. {problem}")
        st.caption("Angka di atas berasal dari notebook eksperimen.")


def render_manual(model):
    st.caption("Semua 24 isian wajib. Gunakan data tanpa identitas pribadi. "
               "Aplikasi tidak menyimpan isian ke file.")
    version = st.session_state.setdefault("form_version", 0)
    values = {}
    st.subheader("Data numerik")
    columns = st.columns(2)
    for i, (col, (label, unit, low, high, integer, _)) in enumerate(core.NUMERIC.items()):
        values[col] = columns[i % 2].number_input(
            f"{label} ({unit})", value=None, step=1.0 if integer else 0.005 if col == "sg" else 0.1, format="%g",
            placeholder="Belum diisi", key=f"{col}_{version}",
            help=f"Kolom dataset: {col}. Batas input {low:g} - {high:g}.")
        columns[i % 2].caption(f"`{col}`")
    st.subheader("Data kategorikal")
    columns = st.columns(2)
    for i, (col, (label, cats)) in enumerate(core.CATEGORICAL.items()):
        values[col] = columns[i % 2].selectbox(
            label, cats, index=None, placeholder="Pilih...", key=f"{col}_{version}")
        columns[i % 2].caption(f"`{col}`")

    if st.button("Kosongkan formulir"):
        st.session_state["form_version"] = version + 1
        st.rerun()

    empty = [c for c in core.RAW_COLUMNS if values[c] is None]
    problems = []
    for col in core.RAW_COLUMNS:
        if values[col] is not None:
            try:
                (core.check_numeric if col in core.NUMERIC else core.check_categorical)(col, values[col])
            except core.InputError as exc:
                problems.extend(exc.messages)
    if problems:
        show_errors(problems)
    if empty:
        st.info(f"{len(empty)} isian belum diisi: {', '.join(empty)}.")

    st.subheader("Ringkasan input")
    st.dataframe(pd.DataFrame({
        "Variabel": core.RAW_COLUMNS,
        "Keterangan": [(core.NUMERIC.get(c) or core.CATEGORICAL[c])[0] for c in core.RAW_COLUMNS],
        "Nilai": ["(kosong)" if values[c] is None else
                  f"{values[c]:g}" if c in core.NUMERIC else values[c] for c in core.RAW_COLUMNS],
    }), hide_index=True)

    outside = [c for c, spec in core.NUMERIC.items()
               if values[c] is not None and not spec[5][0] <= values[c] <= spec[5][1]]
    if outside:
        st.warning(f"Nilai {', '.join(outside)} berada di luar rentang dataset eksperimen, "
                   "sehingga hasil model lebih tidak dapat diandalkan.")

    ready = not empty and not problems
    # Hasil hanya ditampilkan selama input tidak berubah sejak tombol ditekan
    snapshot = tuple(values[c] for c in core.RAW_COLUMNS)
    if st.button("Prediksi", type="primary", disabled=not ready):
        st.session_state["predicted_for"] = snapshot
    if ready and st.session_state.get("predicted_for") == snapshot:
        raw, _ = core.validate_records([values])
        result = core.predict(model, core.encode(raw)).iloc[0]
        st.subheader("Hasil prediksi")
        st.markdown(f"## {result['Prediksi']}")
        left, right = st.columns(2)
        left.metric("Probabilitas model: CKD", f"{result['Probabilitas CKD']:.1%}")
        right.metric("Probabilitas model: Not CKD", f"{result['Probabilitas Not CKD']:.1%}")
        explain_results()


def render_csv(model, metadata):
    st.markdown(
        "Unggah CSV (pemisah koma, desimal titik) dengan salah satu format:\n"
        "1. **24 variabel asli**: " + ", ".join(f"`{c}`" for c in core.RAW_COLUMNS) + "\n"
        "2. **34 fitur hasil encoding**, seperti `ckd_prepared_data.csv`.\n\n"
        "Urutan kolom bebas karena akan disusun ulang sesuai urutan training. "
        "Kolom `class` dan kolom tambahan tidak dipakai. Jangan sertakan identitas pribadi.")
    template = ",".join(core.RAW_COLUMNS) + "\n"
    st.download_button("Unduh template CSV (tanpa data)", template, "template_input.csv", "text/csv")

    upload = st.file_uploader("Pilih file CSV", type=["csv"])
    allow_impute = st.checkbox(
        "Izinkan pengisian nilai kosong dengan median/modus data eksperimen (format 24 variabel)",
        value=False)
    if upload is None:
        return
    try:
        fmt, records, header = core.read_csv_upload(upload.name, upload.getvalue())
        used = core.RAW_COLUMNS if fmt == "raw" else core.FEATURE_COLUMNS
        extra = [c for c in header if c not in used]
        if extra:
            st.warning(f"Kolom berikut tidak dipakai dan tidak disertakan di hasil: {', '.join(extra)}.")
        if fmt == "raw":
            data, filled = core.validate_records(
                records, metadata["imputation"] if allow_impute else None)
            features = core.encode(data)
        else:
            data, filled = core.validate_encoded(records), []
            features = data
    except core.InputError as exc:
        show_errors(exc.messages)
        return

    if filled:
        st.warning(f"{len(filled)} nilai kosong diisi atas persetujuan Anda.")
        with st.expander("Lihat rincian pengisian"):
            st.text("\n".join(filled))

    result = pd.concat([core.predict(model, features), data], axis=1)
    result.insert(0, "Baris", range(1, len(result) + 1))
    notes = {i: [] for i in result["Baris"]}
    for note in filled:
        row, detail = note.split(": ", 1)
        notes[int(row.split()[1])].append(detail)
    result["Catatan pengisian"] = [" ".join(notes[i]) for i in result["Baris"]]

    st.subheader("Hasil prediksi")
    left, right = st.columns(2)
    left.metric("Diprediksi CKD", int((result["Prediksi"] == "CKD").sum()))
    right.metric("Diprediksi Not CKD", int((result["Prediksi"] == "Not CKD").sum()))
    st.dataframe(result, hide_index=True)
    st.download_button("Unduh hasil (CSV)", result.to_csv(index=False).encode("utf-8"),
                       "hasil_prediksi_ckd.csv", "text/csv")
    explain_results()


def page_predict():
    st.title("Prediksi")
    st.warning(DISCLAIMER)
    model, metadata, problem = try_artifacts()
    if problem:
        st.error(f"Model belum siap digunakan. {problem}")
        return
    if not metadata["matches_notebook"]:
        st.warning("Model ini hasil training yang TIDAK identik dengan eksperimen di notebook.")
    mode = st.radio("Cara memasukkan data", ["Input Manual", "Unggah CSV"], horizontal=True)
    if mode == "Input Manual":
        render_manual(model)
    else:
        render_csv(model, metadata)


def page_info():
    st.title("Informasi Model")
    _, metadata, problem = try_artifacts()
    st.write("Algoritma: **Decision Tree Classifier** (scikit-learn).")
    st.table(pd.DataFrame({"Parameter": list(core.MODEL_PARAMS),
                           "Nilai": [str(v) for v in core.MODEL_PARAMS.values()]}))
    metrics = metadata["metrics"] if metadata else core.NOTEBOOK_RESULT
    st.subheader("Evaluasi eksperimen (data testing)")
    show_metrics(metrics)
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(metrics["confusion_matrix"],
                          index=["Aktual Not CKD", "Aktual CKD"],
                          columns=["Prediksi Not CKD", "Prediksi CKD"]))
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    st.caption(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}.")
    st.subheader("Keterbatasan")
    st.markdown(
        "- Metrik di atas **tidak** mengukur kebenaran prediksi untuk data baru yang Anda masukkan.\n"
        "- Data testing hanya 80 baris dan berasal dari dataset yang sama dengan data latih.\n"
        "- Median/modus dihitung dari seluruh 400 data sebelum pembagian, sehingga evaluasi "
        "bisa sedikit optimistis.")
    if problem:
        st.error(f"Model belum siap digunakan. {problem}")
    else:
        st.caption(f"scikit-learn {metadata['sklearn_version']}, dilatih {metadata['trained_at']}. "
                   + ("Cocok dengan hasil notebook." if metadata["matches_notebook"]
                      else "TIDAK cocok dengan hasil notebook."))


def main():
    st.set_page_config(page_title="CKD Prediction", page_icon="🩺", layout="centered")
    pages = {"Beranda": page_home, "Prediksi": page_predict, "Informasi Model": page_info}
    choice = st.sidebar.radio("Navigasi", list(pages))
    st.sidebar.caption("Proyek akademik. Bukan diagnosis medis.")
    try:
        pages[choice]()
    except Exception:  # detail hanya ke log server, bukan ke pengguna
        logging.exception("Kesalahan aplikasi")
        st.error("Terjadi kesalahan saat memproses. Muat ulang halaman atau periksa data Anda.")


main()
