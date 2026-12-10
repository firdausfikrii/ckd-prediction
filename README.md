# CKD Prediction

Aplikasi demonstrasi klasifikasi Chronic Kidney Disease dengan Decision Tree Classifier.
**Bukan alat diagnosis medis.**

## Struktur proyek

```
ckd_prediction_app/
├── app.py              Antarmuka Streamlit (Beranda, Prediksi, Informasi Model)
├── ckd_core.py         Skema, preprocessing, validasi, pemuatan model
├── train_model.py      Training dan penyimpanan artefak
├── requirements.txt    Daftar library
├── README.md
├── .streamlit/config.toml   Tema dan pengaturan server
├── models/             Diisi oleh train_model.py
│   ├── decision_tree_model.joblib
│   ├── feature_columns.json     34 fitur sesuai urutan training
│   └── metadata.json            median/modus, kategori, versi, metrik
├── data/               Taruh dataset di sini
├── assets/             Template CSV dan contoh sintetis
└── tests/test_core.py  Uji otomatis
```

Tambahan dari struktur awal: `ckd_core.py` (agar training dan aplikasi memakai preprocessing
yang sama), `metadata.json`, `tests/`, dan `.streamlit/`.

## File yang harus Anda sediakan

Salah satu dari:

- `data/chronic_kidney_disease.csv` (disarankan): dataset asli 400 baris, 25 kolom.
  Median dan modus dihitung langsung dari file ini.
- `data/ckd_prepared_data.csv`: hasil Data Preparation (34 fitur + `class`).
  Median dan modus diambil dari keluaran notebook.

## Instalasi dan menjalankan (Windows, PowerShell)

Butuh Python 3.12 atau 3.13 (64-bit). Ekstrak ZIP, buka PowerShell di folder `ckd_prediction_app`:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train_model.py
.venv\Scripts\python -m streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501. Hentikan dengan `Ctrl+C`.

`train_model.py` harus mencetak **COCOK dengan hasil notebook** (confusion matrix
`[[29, 1], [1, 49]]`, kedalaman 5, 8 daun). Jika tidak, model berbeda dari eksperimen:
periksa dataset dan versi scikit-learn. Hasil dapat berbeda bila data, pembagian data,
atau proses training berubah.

## Format CSV

Pemisah koma, desimal titik, encoding UTF-8. Contoh judul kolom ada di
`assets/template_input.csv`. `assets/contoh_input_SINTETIS.csv` berisi **data sintetis
buatan untuk demonstrasi, bukan data pasien nyata**.

Format 34 fitur (seperti `ckd_prepared_data.csv`) juga diterima. Kolom `class` diabaikan.
Nilai kosong (``, `?`, `NA`, `N/A`, `na`) ditolak kecuali Anda mencentang izin pengisian.
Huruf kategori harus persis (`yes`, bukan `Yes`), karena notebook tidak mengubah huruf fitur.

## Arti variabel

Batas input hanya untuk menangkap salah ketik, bukan nilai rujukan klinis.

| Kolom | Arti | Satuan / pilihan |
|---|---|---|
| `age` | Usia | tahun; batas input 1-120; bilangan bulat |
| `bp` | Tekanan darah | mmHg; batas input 30-250; bilangan bulat |
| `sg` | Berat jenis urine | tanpa satuan; batas input 1-1.06 |
| `al` | Albumin urine | skor 0-5; batas input 0-5; bilangan bulat |
| `su` | Gula urine | skor 0-5; batas input 0-5; bilangan bulat |
| `rbc` | Sel darah merah pada urine | abnormal / normal |
| `pc` | Sel nanah (pus cell) | abnormal / normal |
| `pcc` | Gumpalan sel nanah | notpresent / present |
| `ba` | Bakteri | notpresent / present |
| `bgr` | Glukosa darah sewaktu | mg/dL; batas input 10-1000 |
| `bu` | Urea darah | mg/dL; batas input 1-500 |
| `sc` | Kreatinin serum | mg/dL; batas input 0.1-100 |
| `sod` | Natrium | mEq/L; batas input 1-200 |
| `pot` | Kalium | mEq/L; batas input 1-60 |
| `hemo` | Hemoglobin | g/dL; batas input 1-25 |
| `pcv` | Packed cell volume (hematokrit) | %; batas input 5-70 |
| `wbcc` | Jumlah sel darah putih | sel/cumm; batas input 500-100000; bilangan bulat |
| `rbcc` | Jumlah sel darah merah | juta/cumm; batas input 0.5-12 |
| `htn` | Hipertensi | no / yes |
| `dm` | Diabetes melitus | no / yes |
| `cad` | Penyakit arteri koroner | no / yes |
| `appet` | Nafsu makan | good / poor |
| `pe` | Edema kaki (pedal edema) | no / yes |
| `ane` | Anemia | no / yes |

## Panduan pengujian

Uji otomatis:

```powershell
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest -q
```

Uji manual:

| Langkah | Hasil yang diharapkan |
|---|---|
| Jalankan aplikasi sebelum training | Pesan "Model belum siap digunakan" |
| Formulir dikosongkan | Tombol Prediksi nonaktif, daftar isian kosong tampil |
| Isi `al` = 7 | Pesan di luar batas 0-5 |
| Isi semua dengan baris contoh sintetis | Hasil CKD / Not CKD dan probabilitas |
| Unggah `contoh_input_SINTETIS.csv` | 2 baris hasil, peringatan kolom `keterangan` |
| Hapus satu kolom dari CSV | Nama kolom yang hilang disebutkan |
| Tulis `maybe` pada `htn` | Pesan kategori tidak dikenal |
| Kosongkan satu sel | Ditolak; setelah dicentang, diisi dan dilaporkan |

## Error umum

| Masalah | Solusi |
|---|---|
| `py` tidak dikenali | Instal Python dari python.org, centang "Add to PATH" |
| `Dataset belum ada` | Taruh CSV di folder `data/` dengan nama di atas |
| Versi scikit-learn tidak sama | Jalankan ulang `train_model.py` di lingkungan yang sama |
| CSV dari Excel memakai `;` | Simpan ulang dengan pemisah koma dan desimal titik |
| Port 8501 terpakai | Tambahkan `--server.port 8502` |

## Deploy ke Streamlit Community Cloud

1. Model di `models/` sudah dilatih dan COCOK dengan notebook (jalankan ulang `train_model.py` bila ingin membuat ulang).
2. `requirements.txt` sudah mengunci scikit-learn, pandas, numpy, dan joblib sesuai model.
   Kunci juga versi Streamlit yang terpasang (`.venv\Scripts\python -m pip show streamlit`).
3. Unggah folder ini ke repository GitHub, **termasuk tiga file di `models/`**.
   Folder `data/*.csv` sengaja tidak ikut (lihat `.gitignore`).
4. Di share.streamlit.io, pilih repository tersebut dengan file utama `app.py`, dan pilih
   versi Python yang sama dengan `python_version` di metadata.

Siapa pun yang memiliki tautan aplikasi publik dapat mengirim data ke server. Ingatkan
pengguna agar tidak memasukkan identitas pasien.
