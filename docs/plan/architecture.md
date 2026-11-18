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
- **Artifact Inference Utama:** `best_model.tflite` (TFLite **Float16**, ~233 MB) — dimuat oleh **satu loader TFLite** di `src/inference.py` agar lokal & produksi identik. `best_model.keras` hanya sumber konversi (tidak dimuat saat runtime).
- **Konversi & Paritas (M4):** `convert_tflite.py` mengonversi `.keras` → `.tflite` Float16 dan memverifikasi paritas `max|keras−tflite| < 1e-2` pada beberapa sampel `MLD/` sebelum artifact dipakai.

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
├── .streamlit/
│   └── config.toml           # Tema light + toolbarMode=minimal + gatherUsageStats=false
├── src/
│   ├── __init__.py
│   ├── config.py             # Konstanta konfigurasi aplikasi & model
│   ├── validation.py         # Validasi input file & gambar
│   ├── inference.py          # Load model, preprocessing, prediksi Top-K
│   └── image_utils.py        # EXIF transpose, rotasi 90°, thumbnail
├── views/                    # UI multi-halaman (st.navigation top)
│   ├── __init__.py
│   ├── common.py             # Loader cache + konstanta + format_pct + topk_chart
│   ├── identify.py           # Halaman utama: ruang kerja identifikasi
│   └── methodology.py        # Metodologi & Benchmark (placeholder M6.2, penuh M6.4)
├── tests/
│   ├── test_validation.py    # Unit test validasi input
│   ├── test_inference.py     # Unit test preprocessing & inference
│   └── test_image_utils.py   # Unit test transform gambar
├── app.py                    # Router: set_page_config + st.navigation(position="top")
├── train.py                  # Script training InceptionV3
├── convert_tflite.py         # Konversi .keras -> .tflite Float16 + uji paritas
├── class_names.json          # Mapping index kelas -> code name (45 kelas)
├── best_model.keras          # Model sumber konversi (di-ignore Git)
├── best_model.tflite         # Artifact inference utama, Float16 (di-ignore Git)
├── requirements.txt          # Dependency produksi Streamlit Cloud
├── pytest.ini                # Konfigurasi pytest (pythonpath)
└── .gitignore                # Ignore MLD/, venv312/, *.keras, *.h5, *.tflite, cache
```

## 6. Kontrak Modul (Implementation Spec)

### `src/config.py`
- `BASE_DIR = Path(__file__).resolve().parent.parent`
- `MODEL_PATH = BASE_DIR / "best_model.keras"` (sumber konversi, tidak dimuat runtime)
- `TFLITE_PATH = BASE_DIR / "best_model.tflite"` (artifact inference utama)
- `MODEL_URL = os.getenv("MODEL_URL", "")` (opsional untuk auto-download `best_model.tflite` saat deploy)
- `CLASS_NAMES_PATH = BASE_DIR / "class_names.json"`
- `IMG_SIZE = (224, 224)`
- `MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024` (5 MB)
- `MIN_IMAGE_DIMENSION = 32` (piksel, menolak gambar rusak/terlalu kecil)
- `MAX_IMAGE_PIXELS = 50_000_000` (guard decompression bomb)
- `ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}`
- `LOW_CONFIDENCE_THRESHOLD = 0.50`
- `TOP_K = 3`

### `src/validation.py`
- `validate_uploaded_image(file_bytes: bytes, filename: str) -> Image.Image`
  - Set `Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS` sebagai guard decompression bomb.
  - Cek ekstensi file terhadap `ALLOWED_EXTENSIONS`.
  - Cek ukuran `len(file_bytes) > 0` dan `<= MAX_FILE_SIZE_BYTES`.
  - Buka dengan Pillow (`Image.open(BytesIO(file_bytes))`), verifikasi integritas (`img.verify()`), lalu buka ulang dan konversi ke `RGB`.
  - Cek dimensi minimal (`width >= 32` dan `height >= 32`) dan total piksel `<= MAX_IMAGE_PIXELS`.
  - Jika gagal, lempar `ValueError` dengan pesan bahasa Indonesia yang jelas untuk user.

### `src/inference.py`
- `ensure_model_available(model_url: str | None = None, min_size_bytes: int = 100 * 1024 * 1024) -> Path`: Jika `TFLITE_PATH` ada, kembalikan. Jika tidak, unduh `model_url or MODEL_URL` via `urllib.request.urlopen(timeout=60)` ke file `.tmp`, verifikasi ukuran `>= min_size_bytes` (jika kurang: hapus `.tmp`, lempar `ValueError`), lalu `os.replace` atomik ke `TFLITE_PATH` agar file tidak pernah korup. Tanpa URL → `FileNotFoundError`.
- `load_class_names(path: Path = CLASS_NAMES_PATH) -> dict[int, str]`: Muat dan validasi JSON 45 mapping (key dikonversi ke `int`).
- `load_inference_model(model_url: str | None = None) -> tf.lite.Interpreter`: Panggil `ensure_model_available(model_url)`, buat `tf.lite.Interpreter`, lalu `allocate_tensors()`. **Satu-satunya loader** (lokal & produksi identik).
- `preprocess_image(img: Image.Image) -> np.ndarray`: Konversi RGB -> resize `(224, 224)` -> `float32 / 255.0` -> shape `(1, 224, 224, 3)`.
- `predict_writer(interpreter, img: Image.Image, class_names: dict[int, str], top_k: int = 3) -> dict`: `set_tensor`/`invoke`/`get_tensor` dibungkus `threading.Lock` modul (interpreter di-cache lintas sesi Streamlit, tidak thread-safe), lalu argsort Top-K.
  - Return:
    ```python
    {
        "top_prediction": {"code_name": str, "confidence": float},
        "top_k": [{"code_name": str, "confidence": float}, ...],
        "is_low_confidence": bool,  # top_1_confidence < LOW_CONFIDENCE_THRESHOLD
    }
    ```

### `convert_tflite.py`
- Muat `best_model.keras` (`compile=False`), konversi ke TFLite Float16 (`Optimize.DEFAULT` + `supported_types=[tf.float16]`), simpan ke `best_model.tflite`.
- Verifikasi ukuran `< 300 MB` dan **paritas fungsional** pada beberapa sampel `MLD/` (satu per kelas terpilih): `argmax` wajib identik di semua sampel, dan `max|keras−tflite| < 1e-2` hanya digate pada sampel ber-confidence `>= LOW_CONFIDENCE_THRESHOLD` (sampel low-confidence cukup argmax sama; noise Float16 teramplifikasi absolut). Gagal → `AssertionError`.

### `app.py` (Router)
- `st.set_page_config(page_title=..., page_icon="✍️", layout="wide")`.
- `st.navigation(pages, position="top")` dengan 2 halaman callable: `identify.render` (default) dan `methodology.render`.

### `views/common.py`
- `get_model_url()` (`st.secrets` + fallback env) dan `@st.cache_resource load_resources(model_url)` — model dimuat sekali, lintas halaman.
- Konstanta: `NUM_CLASSES=45`, `VAL_ACCURACY=0.8395`, `ARCHITECTURE="InceptionV3 · mixed7"`, `BENCHMARKS` (InceptionV3 0.82, Xception 0.73, ResNet50 0.26), `ARTIFACT_SIZES_MB` (899.38/467.19/233.25), `format_pct()`.
- `topk_chart(top_k, dark=False) -> alt.Chart`: bar chart Top-K latar transparan + warna teks/grid/aksen adaptif tema (gelap di light, terang di dark).

### `src/image_utils.py`
- `apply_exif_transpose(img) -> Image` (auto-orientasi EXIF), `rotate_clockwise(img, times=1) -> Image` (putar 90° CW, mod 4), `make_thumbnail(img, max_side=240) -> bytes` (PNG).

### `views/identify.py`
- Header + 3 badge arsitektur (`InceptionV3 · mixed7`, `45 Kelas`, `Closed-Set`) — tanpa ukuran file.
- 2 kolom: kiri uploader (`max_upload_size=5`) → `validate_uploaded_image` → `apply_exif_transpose` → preview → Putar 90° (`session_state`, mod 4, reset saat ganti file via `file_id`) → toggle Lihat Input 224×224 → tombol primary; kanan kartu hasil (`st.container(border=True)`): Top-1 + `st.badge` 3 level (Tinggi ≥75%, Sedang 50–74%, Rendah <50%) + margin Top-1−Top-2 (+catatan <15 pp) + `topk_chart` + warning low-confidence + disclaimer closed-set.
- EXIF & rotasi diterapkan pada gambar yang dipakai inference.

### `views/methodology.py`
- M6.2: placeholder tipis. M6.4: benchmark + alur produksi + tab Direktori 45 code name.

### Data Presentasi Terverifikasi (dipakai `views/`)
- Eksperimen notebook (`Citra.ipynb`, `classification_report`): InceptionV3 **82%** (puncak val_accuracy **86.31%**), Xception **73%**, ResNet50 **26%**.
- Model produksi (`train.py`, 45 kelas, validasi murni tanpa augmentasi): InceptionV3 val_accuracy **83.95%** (Epoch 23).
- Artifact: **899.38 MB** (`.keras` + optimizer) → **467.19 MB** (`.keras` tanpa optimizer) → **233.25 MB** (TFLite Float16).
- Halaman: **Identifikasi** (default, workspace) + **Metodologi & Benchmark** (M6.4); sidebar *history* + toggle dark mode di M6.3. Model hanya dimuat di Identifikasi secara lazy via `@st.cache_resource`; Metodologi tidak menyentuh model.

## 7. Privasi, Risiko Teknis & Mitigasi
1. **Privasi Dataset Mahasiswa:** Folder `MLD/` wajib berada di `.gitignore` dan **tidak pernah** di-commit ke GitHub. Aplikasi hanya menyimpan `class_names.json` yang berisi *code name* anonim.
2. **Ukuran Model & Batas RAM Streamlit Cloud (~1 GB):**
   - *Keputusan:* Inference memakai `best_model.tflite` (TFLite **Float16**, ~233 MB) alih-alih `.keras` (467 MB), memangkas bobot di RAM ~50% dan memakai satu loader TFLite untuk lokal & produksi.
   - *Verifikasi:* `convert_tflite.py` memastikan ukuran `< 300 MB`, `argmax` 5/5 identik, dan `max|keras−tflite| < 1e-2` pada sampel confident sebelum artifact dipakai.
   - *Hosting:* `best_model.tflite` (>100 MB) di-host di **GitHub Releases** / **Hugging Face Hub**; set `MODEL_URL` di Streamlit Cloud **Secrets** (dibaca `app.py` via `st.secrets`, fallback ke environment variable). Unduhan ber-timeout 60 dtk + cek ukuran + `os.replace` atomik.
   - *Sisa risiko:* `tensorflow-cpu` tetap memuat runtime TF; jika RAM masih menembus 1 GB saat uji deploy, evaluasi `tflite-runtime` atau retrain head dengan `GlobalAveragePooling2D` (perlu persetujuan pemilik proyek).
3. **Input Non-Tulisan Tangan / Penulis di Luar Dataset:** Softmax selalu menghasilkan total probabilitas 100% ke 45 kelas. Aplikasi wajib menampilkan disclaimer dan peringatan saat confidence < 50%.

## 8. Milestone & Status Implementasi
- [x] **M1 — Analisis Notebook & Dataset:** Verifikasi arsitektur InceptionV3 `mixed7` dan 45 subfolder `MLD/` (2.248 gambar).
- [x] **M2 — Setup Environment:** `venv312` (Python 3.12.16), dependency lokal, `.gitignore`, Git init.
- [x] **M3 — Training & Ekspor Model:** Selesai (best `val_accuracy: 83.95%` di Epoch 23, `best_model.keras` tanpa optimizer state = `467.19 MB`, `class_names.json` 45 kelas terverifikasi).
- [x] **M4 — Core + Konversi TFLite + Unit Test:**
  1. `convert_tflite.py` → `best_model.tflite` (Float16), verifikasi ukuran `< 300 MB` & paritas fungsional (argmax 5/5 + `max|keras−tflite| < 1e-2` pada sampel confident) di sampel `MLD/`.
  2. `src/config.py`, `src/validation.py` (guard `Image.MAX_IMAGE_PIXELS`), `src/inference.py` (loader TFLite tunggal).
  3. `tests/test_validation.py`, `tests/test_inference.py`.
  4. `requirements.txt` dirapikan (hapus `scikit-learn`, pin rentang versi aman).
  *Acceptance:* `pytest` lulus 100% dan smoke test inference nyata pada 1 gambar sampel `MLD/` menghasilkan output valid.
  *Hasil (2026-11-18):* `best_model.tflite` = 233,25 MB; argmax 5/5 identik; `max|keras−tflite|` sampel confident = 0,002219; `pytest` 14 passed; smoke `MLD/D230023` → `D230023` (0,9991).
- [x] **M5 — Fondasi UI Streamlit:** `app.py` (layout, upload, validasi, preview, info model) selesai; integrasi model sengaja ditunda ke M6. *Acceptance:* AppTest startup 0 exception; `pytest` 14 passed.
  *Hasil (2026-11-19):* `app.py` dibuat; `AppTest` startup 0 exception; preview/tombol terverifikasi via AppTest terisolasi; error `ValueError` → `st.error`.
- [x] **M6 — Integrasi Inference ke UI:** `app.py` terhubung ke `src/inference.py` (`@st.cache_resource`, spinner, Top-1 metric, low-confidence warning, Top-3 progress, error handling). Interpreter di-cache lintas sesi sehingga `predict_writer` diserialisasi dengan `threading.Lock`. *Acceptance:* Upload gambar tulisan tangan menghasilkan prediksi *code name* & Top-3 secara end-to-end.
  *Hasil (2026-11-19):* `threading.Lock` + unduhan atomik (timeout 60 dtk, cek `min_size_bytes`, `.tmp` + `os.replace`) diterapkan; `MODEL_URL` dari `st.secrets` + fallback env; `pytest` 16 passed (termasuk end-to-end validate→predict); AppTest startup 0 exception; headless health OK.
- [x] **M6.1 — Tema + Navigasi + Beranda:** `.streamlit/config.toml`, `views/common.py` (loader dipindah + `MODEL_STATS`/`BENCHMARKS`/`format_pct`), `views/home.py`, `views/studio.py` (pindahan sementara), `app.py` jadi router `st.navigation` (Beranda + Studio). *Acceptance:* `pytest` 100%; AppTest Beranda 0 exception; Studio render 0 exception.
  *Hasil (2026-11-19):* `pytest` 16 passed; AppTest Beranda 0 exception (metrik 45 kelas / 83.95% / 233.25 MB, tombol CTA ada); klik CTA → Studio 0 exception (judul berubah); Studio render 0 exception (1 uploader); headless health OK (config.toml valid).
- [x] **M6.2 — Navigasi Atas + Halaman Identifikasi:** `[client] toolbarMode=minimal`; `app.py` top-nav (Identifikasi default + Metodologi placeholder); hapus `views/home.py`, rename `studio.py`→`identify.py`; `src/image_utils.py` + `tests/test_image_utils.py`; halaman Identifikasi 2 kolom (EXIF otomatis, Putar 90°, input 224, badge 3 level, margin, `topk_chart` adaptif). *Acceptance:* `pytest` 100%; AppTest default 0 exception; headless OK.
  *Hasil (2026-11-19):* `pytest` 21 passed (bertambah 5 test image_utils, termasuk EXIF orientation); AppTest Identifikasi 0 exception (heading + 1 uploader + placeholder); headless health OK.
- [ ] **M6.3 — Sidebar History + Dark Mode + Ekspor:** riwayat ≤20 (metadata + thumbnail PNG ≤240px, tanpa bytes gambar) bisa diklik buka ulang; `+ Identifikasi Baru`; toggle dark (CSS kondisional) + chart adaptif; ekspor CSV/JSON; hapus riwayat. *Acceptance:* AppTest sidebar 0 exception; helper ekspor & `topk_chart` teruji; visual dark dicek manual.
- [ ] **M6.4 — Metodologi & Benchmark:** `views/methodology.py` penuh (benchmark chart, alur produksi, tab Direktori 45 code name + filter). *Acceptance:* AppTest halaman 0 exception; filter berfungsi.
- [ ] **M7 — Testing, Review & Audit:** Jalankan `pytest`, uji skenario edge-case (file bukan gambar, file >5MB, gambar non-tulisan tangan), jalankan `ponytail-review` dan `ponytail-audit`.
- [ ] **M8 — Deployment Gratis:** Upload `best_model.tflite` ke GitHub Releases / Hugging Face, set `MODEL_URL` (environment variable) di Streamlit Cloud, push repo bersih ke GitHub, deploy ke Streamlit Community Cloud, verifikasi live URL & pemakaian RAM.