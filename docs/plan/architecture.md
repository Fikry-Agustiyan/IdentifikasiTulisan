# Arsitektur & Rencana Implementasi — Handwriting Writer Identification

## 1. Tujuan & Batasan Proyek (Scope)
Aplikasi web berbasis Python + Streamlit untuk mengidentifikasi penulis dari gambar tulisan tangan yang diunggah pengguna.

- **Tipe Klasifikasi:** *Closed-set classification* (hanya mengenali 45 kelas penulis dari dataset `MLD`).
- **Identitas Output:** Wajib menampilkan *code name* (nama subfolder kelas, contoh: `D230023`), **dilarang** menampilkan nama asli peserta.
- **Non-Goals (Dilarang Dibangun):** Tidak boleh ada backend API terpisah (FastAPI/Flask), database, autentikasi user, ensemble multi-model, atau frontend HTML/JS terpisah (`design-taste-frontend` tidak digunakan untuk aplikasi ini).

## 2. Fakta Aktual Environment & Dataset
- **Dataset Lokal (`MLD/`):** 45 kelas penulis, total **2.248 gambar** (split 70/30: **1.575 training**, **673 validation**).
- **Environment Lokal:** Windows 11, Python 3.12.16 (`venv312`), `tensorflow 2.21.0`, `keras 3.15.1`, `streamlit 1.67.0`, `pillow 13.0.0`, `numpy 2.5.5`.
- **Target Deployment:** Streamlit Community Cloud (gratis, Linux CPU, batas RAM efektif ~1 GB).
- **Workflow Agent:** Mengikuti `AGENTS.md` (Plan Gate wajib, `ponytail` di setiap perubahan kode, `ponytail-review` pada diff, `graphify` untuk pemetaan).

## 3. Arsitektur Model & Pipeline ML
- **Model Utama:** `InceptionV3(input_shape=(224, 224, 3), include_top=False, weights='imagenet')` dengan seluruh base layer dibekukan (`trainable=False`).
- **Custom Head (sesuai notebook & `train.py`):** Output diambil dari layer `mixed7` -> `Flatten()` -> `Dense(1024, relu)` -> `Dropout(0.2)` -> `Dense(45, softmax)`.
- **Training (`train.py`):** `RMSprop(lr=1e-4)`, `categorical_crossentropy`, `batch_size=16`, `epochs=50`, `EarlyStopping(patience=10, restore_best_weights=True)`, `ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True)`. Augmentasi hanya diterapkan pada data training; validasi murni `rescale=1./255`.
- **Preprocessing Inference (WAJIB IDENTIK):**
  1. Konversi gambar ke mode `RGB`.
  2. Resize ke `(224, 224)`.
  3. Konversi ke array `float32` dan normalisasi `pixel / 255.0`.
  4. Tambah dimensi batch menjadi `(1, 224, 224, 3)`.
- **Mapping Kelas:** Membaca `class_names.json` (`{"0": "D230023", ...}`) hasil ekspor langsung dari `train_generator.class_indices`.

## 4. Alur Sistem

```mermaid
flowchart LR
    A[Upload Gambar] --> B[src/validation.py<br/>Cek Ekstensi, Ukuran <=5MB,<br/>Integritas PIL, Dimensi Min]
    B -->|Gagal| C[Tampilkan Error Spesifik]
    B -->|Valid| D[src/inference.py<br/>RGB -> 224x224 -> 1/255]
    D --> E[InceptionV3<br/>best_model.keras]
    E --> F[Softmax 45 Kelas +<br/>class_names.json]
    F --> G{Top-1 Confidence >= 0.50?}
    G -->|Ya| H[Tampilkan Top-1 & Top-3 Code Name]
    G -->|Tidak| I[Tampilkan Warning Low Confidence<br/>+ Disclaimer Closed-Set + Top-3]
```

## 5. Struktur Direktori Target
```text
Handwriting-Identification/
├── AGENTS.md                 # Aturan workflow OpenCode (READ-ONLY)
├── docs/
│   └── plan/
│       └── architecture.md   # Kontrak arsitektur & pelacakan milestone
├── src/
│   ├── __init__.py
│   ├── config.py             # Konstanta konfigurasi aplikasi & model
│   ├── validation.py         # Validasi input file & gambar
│   └── inference.py          # Load model, preprocessing, prediksi Top-K
├── tests/
│   ├── test_validation.py    # Unit test validasi input
│   └── test_inference.py     # Unit test preprocessing & inference
├── app.py                    # UI Streamlit (single-file entry point)
├── train.py                  # Script training InceptionV3
├── class_names.json          # Mapping index kelas -> code name (45 kelas)
├── best_model.keras          # Model artifact (di-ignore Git)
├── requirements.txt          # Dependency produksi Streamlit Cloud
└── .gitignore                # Ignore MLD/, venv312/, *.keras, *.h5, cache
```

## 6. Kontrak Modul (Implementation Spec)

### `src/config.py`
- `MODEL_PATH = Path("best_model.keras")`
- `MODEL_URL = os.getenv("MODEL_URL", "")` (opsional untuk auto-download saat deploy)
- `CLASS_NAMES_PATH = Path("class_names.json")`
- `IMG_SIZE = (224, 224)`
- `MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024` (5 MB)
- `MIN_IMAGE_DIMENSION = 32` (piksel, menolak gambar rusak/terlalu kecil)
- `ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}`
- `LOW_CONFIDENCE_THRESHOLD = 0.50`
- `TOP_K = 3`

### `src/validation.py`
- `validate_uploaded_image(file_bytes: bytes, filename: str) -> Image.Image`
  - Cek ekstensi file terhadap `ALLOWED_EXTENSIONS`.
  - Cek ukuran `len(file_bytes) > 0` dan `<= MAX_FILE_SIZE_BYTES`.
  - Buka dengan Pillow (`Image.open(BytesIO(file_bytes))`), verifikasi integritas (`img.verify()`), lalu buka ulang dan konversi ke `RGB`.
  - Cek dimensi minimal (`width >= 32` dan `height >= 32`).
  - Jika gagal, lempar `ValueError` dengan pesan bahasa Indonesia yang jelas untuk user.

### `src/inference.py`
- `ensure_model_available() -> Path`: Cek `MODEL_PATH`. Jika tidak ada dan `MODEL_URL` tersedia, unduh menggunakan `urllib.request` (stdlib, tanpa dependency tambahan). Jika keduanya tidak ada, lempar `FileNotFoundError`.
- `load_class_names(path: Path = CLASS_NAMES_PATH) -> dict[int, str]`: Muat dan validasi JSON berisi 45 mapping kelas.
- `load_inference_model(path: Path = MODEL_PATH) -> tf.keras.Model`: Load model dengan `compile=False` (lebih cepat dan hemat RAM).
- `preprocess_image(img: Image.Image) -> np.ndarray`: Konversi RGB -> resize `(224, 224)` -> `float32 / 255.0` -> shape `(1, 224, 224, 3)`.
- `predict_writer(model, img: Image.Image, class_names: dict[int, str], top_k: int = 3) -> dict`:
  - Return:
    ```python
    {
        "top_prediction": {"code_name": str, "confidence": float},
        "top_k": [{"code_name": str, "confidence": float}, ...],
        "is_low_confidence": bool,  # top_1_confidence < LOW_CONFIDENCE_THRESHOLD
    }
    ```

### `app.py` (Streamlit UI)
- Load model dan `class_names` sekali saja menggunakan `@st.cache_resource`.
- Layout bersih, responsif, tanpa CSS hack berlebihan:
  - Header & deskripsi singkat (termasuk disclaimer *closed-set* 45 penulis).
  - File uploader (drag-and-drop `.jpg`, `.jpeg`, `.png`, maks 5 MB).
  - Preview gambar yang diunggah.
  - Tombol/aksi prediksi dengan `st.spinner`.
  - Hasil utama: Code Name penulis + persentase confidence.
  - Jika `is_low_confidence == True`: tampilkan `st.warning` bahwa confidence rendah (gambar mungkin buram, berbeda dari data training, non-tulisan tangan, atau penulis di luar 45 kelas).
  - Tabel/progress bar Top-3 kandidat prediksi.
  - Expander/sidebar informasi model (InceptionV3 `mixed7`, input 224x224, 45 kelas anonim).
  - Tangani semua error (`ValueError`, `FileNotFoundError`, exception inference) secara aman tanpa menampilkan traceback mentah ke pengguna.

## 7. Privasi, Risiko Teknis & Mitigasi
1. **Privasi Dataset Mahasiswa:** Folder `MLD/` wajib berada di `.gitignore` dan **tidak pernah** di-commit ke GitHub. Aplikasi hanya menyimpan `class_names.json` yang berisi *code name* anonim.
2. **Ukuran File Model (>100 MB) & Batas RAM Streamlit Cloud (~1 GB):**
   - *Risiko:* Layer `Flatten` setelah `mixed7` menghasilkan ~113 juta parameter (`best_model.keras` bisa berukuran >400 MB jika menyertakan optimizer state). File ini melebihi batas 100 MB GitHub dan berisiko menyebabkan *Out of Memory* di Streamlit Cloud.
   - *Mitigasi Wajib (sebelum M8):* Setelah `train.py` selesai, ekspor ulang model tanpa optimizer state (`model.save("best_model.keras", include_optimizer=False)`), lalu evaluasi ukuran file dan konsumsi RAM saat `load_model(..., compile=False)`. Host file model di **GitHub Releases** atau **Hugging Face Hub**, dan atur environment variable `MODEL_URL` di Streamlit Cloud Secrets. Jika RAM masih melewati 1 GB saat uji lokal/deploy, evaluasi konversi ke TFLite (Float16) atau penyesuaian arsitektur head dengan persetujuan pemilik proyek.
3. **Input Non-Tulisan Tangan / Penulis di Luar Dataset:** Softmax selalu menghasilkan total probabilitas 100% ke 45 kelas. Aplikasi wajib menampilkan disclaimer dan peringatan saat confidence < 50%.

## 8. Milestone & Status Implementasi
- [x] **M1 — Analisis Notebook & Dataset:** Verifikasi arsitektur InceptionV3 `mixed7` dan 45 subfolder `MLD/` (2.248 gambar).
- [x] **M2 — Setup Environment:** `venv312` (Python 3.12.16), dependency lokal, `.gitignore`, Git init.
- [x] **M3 — Training & Ekspor Model:** Selesai (best `val_accuracy: 83.95%` di Epoch 23, `best_model.keras` tanpa optimizer state = `467.19 MB`, `class_names.json` 45 kelas terverifikasi).
- [ ] **M4 — Modul Core & Unit Test:** Implementasi `src/config.py`, `src/validation.py`, `src/inference.py`, `tests/test_validation.py`, `tests/test_inference.py`. *Acceptance:* `pytest` lulus 100% dan inference nyata pada 1 gambar sampel `MLD/` menghasilkan output valid.
- [ ] **M5 — Fondasi UI Streamlit:** Implementasi `app.py` (layout, upload, validasi, preview, info model). *Acceptance:* Aplikasi berjalan lokal via `streamlit run app.py` tanpa error, input invalid ditolak rapi.
- [ ] **M6 — Integrasi Inference ke UI:** Hubungkan `app.py` dengan `src/inference.py` (`@st.cache_resource`, Top-1, Top-3, confidence bar, low-confidence warning, error handling). *Acceptance:* Upload gambar tulisan tangan menghasilkan prediksi *code name* & Top-3 secara end-to-end.
- [ ] **M7 — Testing, Review & Audit:** Jalankan `pytest`, uji skenario edge-case (file bukan gambar, file >5MB, gambar non-tulisan tangan), jalankan `ponytail-review` dan `ponytail-audit`.
- [ ] **M8 — Deployment Gratis:** Upload `best_model.keras` ke GitHub Releases / Hugging Face, push repo bersih ke GitHub, deploy ke Streamlit Community Cloud, verifikasi live URL.