# Keuangan Pasangan — On-Device Byte-Level AI (< 40 MB) + Google Sheets Sync

Aplikasi pencatatan keuangan pribadi **pasangan** di Android (**Kotlin + Jetpack Compose**) yang berjalan **100% offline** di perangkat untuk membaca **foto struk belanja fisik**, **screenshot bukti transaksi digital (QRIS/m-Banking/e-Wallet)**, dan **input teks cepat bahasa sehari-hari / copy-paste chat & notifikasi**, dengan sinkronisasi tanpa biaya server ke **Google Spreadsheet bersama**.

Lihat desain arsitektur lengkap di [`docs/ARCHITECTURE_BLUEPRINT.md`](docs/ARCHITECTURE_BLUEPRINT.md).

---

## Ringkasan Arsitektur & Ukuran Model (< 40 MB)

| Komponen | Spesifikasi | Ukuran Terverifikasi |
| :--- | :--- | :---: |
| **Stage 0 — OCR** | Google ML Kit Text Recognition v2 (Mode *Bundled*) | ~4.5 MB |
| **Stage 1 — Language Model** | `KeuanganByteMQAEncoder` (8-layer UTF-8 Byte-Level, Bidirectional Block-Compressed Full-MQA, ONNX **INT8**) | **13.26 MB** (< 14 MB) |
| **Tokenizer** | UTF-8 Raw Bytes (`vocab = 264`, 0% OOD) | **0 KB** |
| **Stage 2 — Validator & Formatter** | Pure Kotlin (Byte-Span Aggregator, Colloquial IDR/Date, Math Validator, Couple Memory) | < 0.2 MB |
| **Runtime Native** | `onnxruntime-android` (`arm64-v8a`) | ~7.0 MB |
| **Total Aset AI + Runtime** | | **~24.8 MB** (jauh di bawah 40 MB) |

---

## Struktur Direktori

* `.gitignore` — Mengecualikan `.venv/`, `ml/artifacts/`, `ml/data_cache/`, dan cache Gradle agar unggahan ke GitHub tetap bersih & ringan, sementara `android-app/app/src/main/assets/keuangan_byte_mqa_int8.onnx` (~13.2 MB) tetap dapat di-commit setelah training selesai.
* `docs/ARCHITECTURE_BLUEPRINT.md` — Blueprint arsitektur, skema 4 tab Spreadsheet, dan kontrak `TransactionDraft`.
* `ml/` — Proyek Python berbasis **`uv`** (`pyproject.toml` dengan extra `cu138` & `cpu`):
  * `ml/pyproject.toml` — Konfigurasi `uv` resmi multi-index PyTorch (`pytorch-cu138` & `pytorch-cpu`).
  * `ml/keuangan_ml/schema.py` — Vocabulary UTF-8 byte (`264`), 25 label BIO, 3 tipe dokumen, 3 arus kas, 12 kategori pasangan.
  * `ml/keuangan_ml/data/` — Pemeta dataset asli Indonesia **CORD** (`cord_mapper.py`), generator 65.000+ sampel multi-modal + split OOD (`synthetic_generator.py`), dan augmentasi *noise* OCR + *Layout Dropout* (`ocr_noise.py`).
  * `ml/keuangan_ml/model/byte_mqa_encoder.py` — Arsitektur 8-layer `KeuanganByteMQAEncoder` (pure-`MatMul` block compression untuk kompatibilitas penuh INT8 ONNX Runtime Mobile).
  * `ml/keuangan_ml/stage2/validator_formatter.py` — Implementasi referensi Stage 2 (diuji 1-to-1 dengan modul Kotlin).
  * `ml/download_cord.py` — Auto-downloader anotasi JSON `naver-clova-ix/cord-v2` dari HuggingFace Hub.
  * `ml/train_remote_gpu.py` — Pipeline training GPU Remote PC (`bf16`/TF32, `pin_memory`, `--resume` checkpoint, `--compile`, evaluasi OOD per epoch, export ONNX INT8 < 14 MB, & `--deploy-android-asset`).
  * `ml/run_remote_cu138.sh` & `ml/run_remote_cu138.ps1` — Skrip siap jalan 1-perintah dengan `uv` di Remote PC (Linux SSH atau Windows).
* `android-app/` — Proyek Android Kotlin Native + Jetpack Compose:
  * `ai/` — `MlKitBundledOcrEngine.kt`, `SpatialLineSorterAndByteMapper.kt`, `KeuanganByteMqaOnnxEngine.kt`.
  * `stage2/` — `IndonesianNormalizer.kt`, `Stage2ValidatorAndFormatter.kt`.
  * `ui/` — `CaptureAndQuickTextScreen.kt`, `TransactionPreviewConfirmScreen.kt` (Form Pratinjau dengan *highlight* kuning), `CoupleDashboardScreen.kt`.
  * `data/local/` & `sync/` — Room SQLite *offline-first* + `GoogleSheetsSyncClient.kt` (4 tab: `Transaksi`, `Detail_Item`, `Kamus_Merchant`, `Konfigurasi`) + `CoupleSheetsSyncWorker.kt`.

---

## 1. Alur Unggah ke GitHub (Dari PC Lokal)

Folder `ml/artifacts/` dan cache lainnya sudah dikecualikan di `.gitignore`, sehingga repo siap langsung diunggah:

```powershell
git init
git add .
git commit -m "Initial Keuangan Pasangan Byte-MQA & Android app"
git branch -M main
git remote add origin <URL_REPO_GITHUB_ANDA>
git push -u origin main
```

Untuk pengujian lokal cepat di PC CPU (dengan `uv`):

```powershell
cd ml
uv sync --extra cpu --extra dev
uv run pytest tests -v
```

---

## 2. Training Penuh di Remote PC NVIDIA CUDA (`cu138` dari `venv` Project Lain) dengan `uv`

Karena `torch` (`cu138`) berada di **`venv` milik project lain** di Remote PC Anda, kita **tidak menginstal paket apa pun ke dalam `venv` project lain tersebut** agar project lain tetap 100% bersih dan bebas bentrok versi.

Sebagai gantinya, `ml/setup_isolated_venv.py` membuat **`Keuangan/ml/.venv` tersendiri** menggunakan `uv venv` (dengan base Python ABI yang sama persis), memasang `onnx`/`onnxruntime`/`datasets`/`pytest` hanya ke `Keuangan/ml/.venv`, lalu menambahkan file jembatan 1 baris `_external_cu138.pth` untuk meminjam `torch` (`cu138`) secara **100% *read-only*** (0 GB duplikasi disk, 0 detik unduh PyTorch).

### Cara Cepat (1 Perintah — Aman untuk Project Lain)
* **Linux / WSL (SSH / `tmux`):**
  ```bash
  git clone <URL_REPO_GITHUB_ANDA>
  cd Keuangan/ml
  chmod +x run_remote_cu138.sh

  # Jalankan pertama kali dengan menunjuk path venv project lain (100% read-only):
  ./run_remote_cu138.sh --source-venv /path/ke/project-lain/.venv

  # Untuk run / resume berikutnya, ml/.venv sudah tertaut:
  ./run_remote_cu138.sh
  ```
* **Windows Remote PC (PowerShell):**
  ```powershell
  git clone <URL_REPO_GITHUB_ANDA>
  cd Keuangan\ml

  # Jalankan pertama kali dengan menunjuk path venv project lain (100% read-only):
  .\run_remote_cu138.ps1 -SourceVenv C:\path\ke\project-lain\.venv

  # Untuk run / resume berikutnya:
  .\run_remote_cu138.ps1
  ```

### Cara Manual Step-by-Step
```bash
cd Keuangan/ml

# 1. Buat ml/.venv terisolasi + tautkan torch cu138 read-only dari project lain
python3 setup_isolated_venv.py --source-venv /path/ke/project-lain/.venv

# 2. Verifikasi GPU & seluruh unit test di dalam ml/.venv
.venv/bin/python -m pytest tests -v

# 3. Unduh anotasi JSON dataset asli Indonesia CORD-v2 (~1.000 struk)
.venv/bin/python download_cord.py --output-dir data_cache/cord

# 4. Jalankan training penuh (bf16 + TF32 + checkpoint --resume + auto-copy INT8 ONNX ke android-app/assets/)
.venv/bin/python -u train_remote_gpu.py \
  --samples 65000 \
  --pretrain-epochs 3 \
  --finetune-epochs 10 \
  --batch-size 32 \
  --num-workers 4 \
  --resume \
  --deploy-android-asset
```

Setelah selesai, model terlatih (`~13.26 MB`) otomatis tersalin ke `android-app/app/src/main/assets/keuangan_byte_mqa_int8.onnx`. Anda cukup `git add android-app/app/src/main/assets/ && git commit -m "Add trained Byte-MQA INT8 model" && git push` dari Remote PC, lalu `git pull` di laptop lokal Anda!

---

## 3. Membuka & Menjalankan Aplikasi Android

1. Buka folder `android-app/` di **Android Studio** (JDK 17, Android SDK 35).
2. Pastikan `keuangan_byte_mqa_int8.onnx` hasil training Remote PC sudah berada di `android-app/app/src/main/assets/` (`label_metadata.json` sudah tersedia).
3. Buat 1 file **Google Spreadsheet**, bagikan akses **Editor** ke akun Google pasangan Anda, lalu masukkan **Spreadsheet ID** pada menu **Sheet** di tab *Riwayat* aplikasi — aplikasi otomatis membuat 4 tab (`Transaksi`, `Detail_Item`, `Kamus_Merchant`, `Konfigurasi`) beserta *header*-nya saat sinkronisasi pertama.
