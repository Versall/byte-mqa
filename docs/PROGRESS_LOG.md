# Log Pencatatan Proses & Progres Proyek: Keuangan Pasangan (Byte-MQA < 40 MB)

Dokumen ini mencatat secara kronologis **setiap proses yang telah berhasil diselesaikan dan diverifikasi**, masalah yang diperbaiki di tengah jalan, serta status tahapan yang sedang berjalan.

---

## Bagian A — Proses yang Telah Berhasil & Terverifikasi (`BERHASIL`)

| ID | Tanggal | Proses / Tahapan | Ringkasan Hasil & Perbaikan | Bukti Verifikasi | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **P01** | 2026-12-31 | **Perancangan Blueprint Arsitektur & Skema Data** | Menetapkan desain aplikasi keuangan pribadi pasangan (*offline-first* Room + Google Sheets 4 tab), multi-modal (Struk Fisik, Screenshot QRIS/m-Banking, & Input Teks Cepat), Form Pratinjau *highlight* kuning, serta model *UTF-8 Byte-Level Bidirectional Block-Compressed Full-MQA* (< 40 MB total). | [ARCHITECTURE_BLUEPRINT.md](ARCHITECTURE_BLUEPRINT.md) selesai & disepakati. | **BERHASIL** |
| **P02** | 2026-12-31 | **Fase 1 — Pipeline Data Byte-Level, CORD Mapper, & Generator 65k+ Multi-Modal + OOD** | Membangun vocabulary UTF-8 mentah (`264`, 0 KB tokenizer, 0% OOD), menyelaraskan tepat **25 label BIO** (12 entitas × B/I + `O`), dukungan token menempel (`Rp36rb`, `ROTI18.500`), pemeta `CORD-v2`, augmentasi *noise* OCR + *Layout Dropout* 15%, serta split uji OOD terpisah. | `pytest ml/tests/test_data_pipeline.py` → **5/5 PASSED**. | **BERHASIL** |
| **P03** | 2026-12-31 | **Fase 2 — Model 8-Layer `KeuanganByteMQAEncoder`, Stage 2 Reference, & Export ONNX INT8** | Membangun 8-layer U-Net Byte-Level + *Overlapping Block Compression* berbasis `MatMul` murni (bebas error `ConvInteger` di Android). Sempat terukur `14.36 MB` pada `ffn_dim=768` lalu dioptimasi ke `ffn_dim=640` (`12,722,172` param) → turun ke **13.264 MB** (< 14 MB). | `pytest ml/tests/test_model_stage2_onnx.py` → **4/4 PASSED**; paritas INT8 **99.98%**; latensi CPU **18.0 ms** (`L=512B`). | **BERHASIL** |
| **P04** | 2026-12-31 | **Fase 3–5 — Aplikasi Android Kotlin + Jetpack Compose + Room + Sync 4-Tab Sheets** | Membangun 14 modul Kotlin: ML Kit Bundled (~4.5 MB), Spatial Line Sorter & UTF-8 Byte Mapper, ONNX Runtime Mobile wrapper, Stage 2 Validator (*Colloquial IDR*, tanggal relatif, cek matematika & duplikat pasangan), UI Capture/Teks Cepat, Form Pratinjau *highlight* kuning, Room DB, dan `WorkManager` sinkronisasi 4-tab Google Sheets. | **14/14 file Kotlin** lolos cek konsistensi *import* internal (`0` missing); `label_metadata.json` identik 100% (hash SHA256 cocok). | **BERHASIL** |
| **P05** | 2026-12-31 | **Infrastruktur Remote PC (`uv` + Jembatan Read-Only `_external_cu138.pth`)** | Beralih dari Kaggle ke Remote PC GPU. Membuat `ml/pyproject.toml`, `.gitignore`, dan `ml/setup_isolated_venv.py` agar `ml/.venv` terisolasi meminjam PyTorch dari `E:\Robby\Diffusion-Model\.venv` secara **100% *read-only*** (0 perubahan di venv project lain). Memperbaiki `readme = "../README.md"` di `pyproject.toml`. | Terdeteksi aktif di Remote PC: **NVIDIA GeForce RTX 5060 Ti (`PyTorch 2.15.0+cu134`, `CUDA 13.4`, `AMP=torch.bfloat16`)**. | **BERHASIL** |
| **P06** | 2026-12-31 | **Verifikasi Penuh Pra-Training & Unduh Dataset `CORD-v2` di Remote PC (`E:\`)** | Menambahkan `onnxscript>=0.1.0` & kompatibilitas `export_onnx.py` untuk PyTorch 2.15, menerapkan *atomic checkpoint save*, serta mengalihkan `TEMP`/`TMP`/`--basetemp`/`HF_HOME` ke drive proyek `E:\Robby\byte-mqa\ml\data_cache\` setelah terdeteksi ruang kosong drive `C:` penuh. | **12/12 pytest PASSED** di lokal & Remote PC; anotasi JSON `CORD-v2` berhasil diunduh ke drive `E:\` dan training penuh dimulai. | **BERHASIL** |
| **P07-Log** | 2027-01-01 | **Sistem Pencatatan Otomatis Proses Berhasil (`PROGRESS_LOG.md` & `process_logger.py`)** | Menambahkan buku catatan progres proyek ini serta logger *append-only* (`ml/keuangan_ml/process_logger.py`) yang otomatis mencatat setiap tahapan sukses ke `artifacts/process_history.jsonl` & `artifacts/PROCESS_LOG.md` pada setiap eksekusi pipeline berikutnya. | Terverifikasi lewat `pytest ml/tests` (**12/12 PASSED**). | **BERHASIL** |

---

## Bagian B — Proses yang Sedang Berjalan & Tahap Berikutnya

| ID | Status | Proses / Tahapan | Catatan & Target Output |
| :---: | :---: | :--- | :--- |
| **P07** | **SEDANG BERJALAN** | **Full GPU Training `KeuanganByteMQAEncoder` di RTX 5060 Ti** | Menjalankan 3 epoch *Byte-Span Masking Pretraining* + 10 epoch *Multi-Task Fine-Tuning* pada ~70.000 sampel (65.000 sintetis + 5× `CORD-v2`). Progres per epoch sedang tercatat live di Remote PC pada `ml/artifacts/train_log.jsonl` dan `ml/artifacts/remote_train.log`. |
| **P08** | **MENUNGGU P07** | **Evaluasi Akhir per Domain + OOD & Deploy Model INT8 Terlatih** | Mencatat hasil akhir `entity_f1`, `total_exact_match`, `category_top1_acc` (Struk Fisik, Screenshot Digital, Teks User, & OOD) dari `evaluation_report.json` serta menyalin `keuangan_byte_mqa_int8.onnx` final ke `android-app/app/src/main/assets/`. |
| **P09** | **MENUNGGU P08** | **Build APK Android Studio & Uji Lapangan + Live Google Sheets Sync** | Membuka `android-app/` di Android Studio, uji pindai struk asli / screenshot QRIS / ketikan teks di HP Android, serta memverifikasi sinkronisasi 4 tab Google Spreadsheet bersama pasangan. |

---

## Bagian C — Catatan Hasil Evaluasi Training (Diisi Setelah P07 Selesai)

*(Belum diisi — menunggu training RTX 5060 Ti selesai dan menghasilkan `ml/artifacts/evaluation_report.json`.)*
