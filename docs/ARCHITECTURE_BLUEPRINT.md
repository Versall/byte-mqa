# Blueprint Arsitektur & Skema Data: Keuangan Pasangan (On-Device AI < 40 MB)

Dokumen ini merangkum desain arsitektur sistem, spesifikasi model *Small Language Model* (< 40 MB), kontrak data internal, skema sinkronisasi Google Spreadsheet, serta strategi *training* berbasis **`uv` di Remote PC NVIDIA CUDA (`cu138`)** untuk aplikasi pencatatan keuangan pribadi pasangan di Android.

---

## 1. Ringkasan Visi & Tujuan Produk

* **Target Pengguna:** Pasangan (suami-istri / pasangan) yang ingin mencatat dan memantau keuangan rumah tangga bersama secara rapi dan tersinkronisasi.
* **Platform & Stack:** Android **Kotlin Native (Jetpack Compose)** dengan arsitektur *offline-first* (**Room SQLite**).
* **100% On-Device AI & Privasi:** Seluruh pemrosesan transaksi berjalan offline di perangkat pengguna tanpa mengirim gambar struk atau teks pribadi ke server pihak ketiga.
* **Multi-Modal Input (Gambar & Teks):** Mendukung 3 kanal input utama dalam satu model AI terpadu:
  1. **Foto Struk Belanja Fisik** (minimarket, restoran, SPBU, apotek, nota kasir).
  2. **Screenshot Bukti Transaksi Digital** (QRIS, BCA, Mandiri, BRI, BSI, GoPay, OVO, DANA, ShopeePay, dll.).
  3. **Input Teks Langsung dari User:** Ketikan cepat bahasa sehari-hari (mis. `"beli kopi 2 cup 36rb pakai qris kemarin"`, `"gaji masuk 8.5jt ke bca"`) maupun *copy-paste* teks notifikasi bank/SMS atau daftar belanja dari chat (WhatsApp).
* **Cakupan Bahasa & Mata Uang:** Fokus transaksi Indonesia (Bahasa Indonesia + istilah Inggris lazim di struk/m-Banking lokal) dengan mata uang utama Rupiah (`IDR`).
* **Konfirmasi Pengguna (*Human-in-the-Loop*):** Hasil pembacaan AI diproses dan divalidasi oleh Stage 2, lalu ditampilkan di **Form Pratinjau (Preview UI)** dengan *highlight* otomatis pada kolom yang skor keyakinannya rendah atau memiliki selisih hitung matematika. Pengguna cukup memeriksa/mengedit ringan lalu menekan **Setuju**.
* **Sinkronisasi Pasangan Tanpa Biaya Server (Rp 0/bulan):** Data yang telah dikonfirmasi disimpan di Room DB lokal, lalu disinkronkan dua arah ke satu file **Google Spreadsheet bersama** melalui **Google Sheets API v4**.

---

## 2. Alokasi Anggaran Ukuran Model (< 40 MB Total)

Total seluruh komponen AI dirancang jauh di bawah batas **40 MB**, dengan ruang lega bahkan jika dihitung bersama pustaka *runtime* native per arsitektur CPU (melalui Android App Bundle `.aab`).

| Komponen | Teknologi / Spesifikasi | Estimasi Ukuran | Keterangan |
| :--- | :--- | :---: | :--- |
| **Stage 0 — OCR** | Google ML Kit Text Recognition v2 (Latin, Mode *Bundled*) | **~4.5 MB** | Tertanam langsung di APK; 100% offline sejak detik pertama instalasi tanpa unduhan awal Play Services. |
| **Stage 1 — Language Model** | `KeuanganByteMQAEncoder` (~12.0M param, 8-Layer Byte-Level Bidirectional Block-Compressed MQA, ONNX **INT8**) | **~12.3 MB** | Satu model *byte-level* yang sama menangani input 2D OCR **sekaligus** teks 1D user (**100% bebas OOD**, **0 MB** tambahan model). |
| **Tokenizer & Metadata** | UTF-8 Raw Byte Mapper (`vocab = 264`: `0x00..0xFF` + 8 token kontrol) + JSON label | **< 0.02 MB** | **0 KB file BPE tokenizer** (`encodeToByteArray(Charsets.UTF_8)` langsung di Kotlin). |
| **Stage 2 — Validator & Formatter** | Engine deterministik Pure Kotlin | **< 0.2 MB** | Byte-span aggregator, validasi matematika, normalisasi angka/singkatan (`rb`/`k`/`jt`), tanggal relatif, deteksi duplikat, & pemetaan Spreadsheet. |
| **Subtotal Aset AI (OCR + LM + Metadata)** | | **~17.0 MB** | **Lebih dari 55% di bawah batas 40 MB.** |
| **Runtime Inferensi** | `onnxruntime-android` (per-ABI `arm64-v8a` via `.aab`) | **~7.0 MB** | Pustaka native C++ dengan kernel *dense* ARM NEON / XNNPACK (< 30 ms di CPU HP). |
| **Total Keseluruhan (Aset AI + Runtime)** | | **~24.0 MB** | Makin jauh di bawah target **< 40 MB**. |

---

## 3. Arsitektur Multi-Stage On-Device Pipeline

Sistem menggunakan pendekatan **Multi-Stage** untuk memisahkan ekstraksi teks mentah, pemahaman struktur semantik berbasis posisi, dan validasi logika finansial. Pendekatan ini mencegah halusinasi angka sekaligus menghasilkan skor keyakinan akurat di setiap kolom.

```mermaid
flowchart TD
    A["Input Gambar (Kamera / Galeri / Share Screenshot)"] --> B["Stage 0: Google ML Kit OCR Bundled (~4.5 MB)"]
    B --> C["Spatial Line Sorter & UTF-8 Byte Mapper (Koordinat 1..1000 per Byte)"]
    T["Input Teks User (Ketikan Cepat / Copy-Paste Chat & Notifikasi)"] --> TP["Text UTF-8 Byte Mapper (Bypass OCR, Koordinat Netral 0, OCR Conf = 1.0)"]
    C --> D["Stage 1: KeuanganByteMQAEncoder ONNX INT8 (~12.3 MB, 8-Layer Compressed Full-MQA)"]
    TP --> D
    D --> D1["Head A: Byte-Level Token Tagging (25 Label BIO)"]
    D --> D2["Head B: Tipe Sumber & Arus Kas"]
    D --> D3["Head C: 12 Kategori Pasangan"]
    D1 --> E["Stage 2: Byte-Span Aggregator, Validator & Formatter (Kotlin)"]
    D2 --> E
    D3 --> E
    M["Memori Lokal: Room DB & Kamus Merchant Pasangan"] --> E
    E --> F["Form Pratinjau UI (Highlight Kuning jika Ragu / Selisih)"]
    F -->|"User Cek, Edit & Klik Setuju"| G["Simpan ke Room DB Lokal (PENDING_SYNC)"]
    G --> H["WorkManager Background Sync"]
    H <--> I["Google Spreadsheet Bersama Pasangan (Sheets API v4)"]
```

### Tahap 0: Pra-Pemrosesan Jalur Gambar (OCR) & Jalur Teks Langsung ke UTF-8 Bytes
* **Jalur Gambar (Foto Struk / Screenshot):**
  1. **Google ML Kit Text Recognition v2 (Bundled):** Mengubah gambar menjadi hierarki `TextBlock` → `Line` → `Element` beserta `boundingBox (left, top, right, bottom)` dan `ocr_confidence (0.0 – 1.0)`.
  2. **Spatial Line Sorter & UTF-8 Byte Mapper (Kotlin):** Mengelompokkan elemen kata yang memiliki pusat vertikal (`y_center`) sejajar dalam toleransi `±40%` tinggi rata-rata huruf ke dalam satu baris logis dari kiri ke kanan, mengoreksi kemiringan struk, lalu mengonversi tiap karakter menjadi **UTF-8 bytes murni**. Setiap byte mewarisi koordinat `boundingBox` kata induknya yang dinormalisasi ke rentang integer **`1..1000`** `(x0, y0, x1, y1, width, height)` beserta `ocr_confidence`-nya.
* **Jalur Teks Langsung User (*Bypass* Stage 0 OCR):**
  * Input berupa ketikan cepat bahasa sehari-hari maupun *copy-paste* notifikasi bank / daftar belanja chat langsung **melewati ML Kit OCR**.
  * **Text UTF-8 Byte Mapper (Kotlin)** langsung mengonversi string ke `UTF-8 bytes`, menetapkan `ocr_confidence = 1.0`, dan memberi nilai koordinat khusus **`0` (`[NO_LAYOUT / PURE_TEXT]`)** pada seluruh fitur spasial 2D. Dengan cara ini, model Stage 1 yang sama secara eksplisit mengenali input teks 1D murni.

### Tahap 1: Byte-Level Bidirectional Block-Compressed MQA Encoder (`KeuanganByteMQAEncoder`)
Model **8-layer Bidirectional Encoder** berbasis **UTF-8 Byte-Level** yang memadukan mekanisme **kompresi blok token ala DeepSeek ($\varphi$)** dengan **Full Bidirectional Attention (100% *dense*, tanpa *sparse selection*, tanpa KV Cache)** dan **Multi-Query Attention (MQA)**.

1. **Input UTF-8 Byte-Level (`vocab = 264`, `max_bytes = 2.048`, 100% Anti-OOD):**
   * Kosakata tetap berisi `256` raw UTF-8 bytes (`0x00..0xFF`) + `8` token kontrol khusus (`[PAD]`, `[CLS]`, `[SEP]`, `[LINE]`, `[MASK]`, dll.) → **0 KB file tokenizer eksternal** dan **0% `<UNK>`** terhadap nama warung lokal unik, kode SKU kasir, *typo* OCR parah (`Rp15.5O0`), singkatan kasual (`2x18rb`), emoji chat, maupun token menempel tanpa spasi (`AQUA600ML3.500`).
   * **Embedding Mikro (~0.35 MB INT8):** `Byte Embedding (264 × 192)` + proyeksi spasial 2D `0..1000` (`x0, y0, x1, y1, width, height` dengan indeks **`0`** khusus `[NO_LAYOUT / PURE_TEXT]`, indeks **`1..1000`** untuk koordinat nyata OCR) ke dimensi `192`.
2. **Tahap 1A — Byte-to-Patch Downsampler ($4\times$, `2.048 → 512`) & U-Net Residual Skip:**
   * Dua blok ringan *Depthwise-Separable Conv1D + SwiGLU* bekerja pada resolusi byte (`d = 192`) untuk menangkap morfologi karakter, pola angka, dan singkatan (`Rp`, `.000`, `rb`, `jt`).
   * Lapisan *overlapping patch compression* (`stride = 4`, proyeksi `192 → 384`) memadatkan `2.048` byte menjadi **`L_seq = 512` token laten** agar seluruh layer FFN di backbone berjalan super cepat (< 25–30 ms di CPU HP), sembari menyimpan jalur *U-Net residual skip-connection* pada resolusi byte murni (`2.048`) untuk Head A.
3. **Tahap 1B — 8-Layer Bidirectional Compressed Full-Attention + MQA (Tanpa Sparse, Tanpa KV Cache):**
   * **Tanpa KV Cache (Non-Causal):** Karena seluruh urutan diproses serentak dalam **1 kali *forward pass* dua arah**, tidak ada *KV Cache* di RAM.
   * **Full Dense Attention di Atas Blok Terkompresi (Tanpa Sparse Selection):** Berbeda dari DeepSeek CSA/NSA yang memakai cabang *sparse top-k selection* untuk konteks ratusan ribu token, panjang struk kita moderat (`≤ 2.048` byte). Oleh karena itu, kita mempertahankan **mekanisme kompresi blok token ($\varphi$) ala DeepSeek**, lalu menjalankan **100% Full Bidirectional Attention** (tanpa membuang blok/sparse). Hasilnya: relasi global item-ke-subtotal-ke-total tertangkap penuh sekaligus 100% berjalan di kernel *dense* ARM NEON / XNNPACK pada ONNX Runtime Mobile tanpa *overhead* `TopK`/`Gather` dinamis.
   * **Multi-Head Query ($Q$):** $H = 6$ heads ($d_h = 64$, dengan 1D RoPE) pada resolusi penuh backbone ($L_{seq} = 512$).
   * **DeepSeek-Style Block Token Compressor ($\varphi_{KV}$) + MQA (1 Shared Head $K, V$):** Operator kompresi blok $\varphi$ (Conv1D/MLP berbobot posisi *intra-block* dengan ukuran blok $l = 8$ dan *stride* $s = 4$ yang saling *overlap*) memadatkan sekuens `512` menjadi **$L_{cmp} = 128$ token memori terkompresi**, lalu memproyeksikannya hanya ke **1 kepala Key bersama ($\tilde{K} \in \mathbb{R}^{128 \times 64}$) dan 1 kepala Value bersama ($\tilde{V} \in \mathbb{R}^{128 \times 64}$)** (**MQA**).
   * **Full Bidirectional Attention + Gated Local Detail Branch:** Setiap kepala Query menghitung perhatian penuh dua arah terhadap seluruh blok terkompresi:

$$\text{Attn}^{(h)}\!\left(Q^{(h)}, \tilde{K}, \tilde{V}\right) = \text{softmax}\!\left(\frac{Q^{(h)} \tilde{K}^T}{\sqrt{d_h}}\right)\tilde{V}$$

   * Dipadukan secara paralel dengan cabang lokal ringan *Gated Depthwise Conv1D ($k = 7$)* agar konteks global seluruh struk dan ketajaman detail posisi bertetangga sama-sama terjaga.
   * **Feed-Forward Network:** Pre-`RMSNorm` + `SwiGLU` (`384 → 1024 → 384`). Total parameter seluruh model **~12.0 juta parameter** (~48 MB FP32 → **~12.3 MB setelah INT8 Quantization**).
4. **Tahap 1C — Byte-Level Decompressor & 3 Multi-Task Output Heads:**
   * **Upsampling (`512 → 2.048`) + Residual Skip dari Tahap 1A → Head A (25 Label BIO Tingkat Byte):** Karena prediksi BIO dilakukan pada tingkat byte dan dirakit ulang oleh *Byte-Span Aggregator* di Kotlin, model mampu memisahkan entitas yang menempel tanpa spasi akibat OCR maupun ketikan cepat (mis. `"Rp36rb"` → `Rp`=`O`, `36rb`=`B-TOTAL`; atau `"ROTI18.500"` → `ROTI`=`ITEM_NAME`, `18.500`=`ITEM_TOTAL_PRICE`).
     * `O` — Teks non-target / pengalih (`TUNAI`, `KEMBALI`, nomor referensi panjang, alamat cabang, *header* jam/baterai status bar HP pada *screenshot*, kata sambung kasual seperti `"beli"`, `"pakai"`, `"di"`).
     * `B-MERCHANT`, `I-MERCHANT` — Nama toko/restoran atau nama penerima/pengirim transfer.
     * `B-DATE`, `I-DATE` — Tanggal transaksi (termasuk frasa relatif seperti `"kemarin"`, `"hari ini"`, `"2 hari lalu"`).
     * `B-TIME`, `I-TIME` — Jam transaksi (bukan jam di status bar HP).
     * `B-ITEM_NAME`, `I-ITEM_NAME` — Nama barang/menu.
     * `B-ITEM_QTY`, `I-ITEM_QTY` — Jumlah/berat barang (mis. `2`, `2 cup`, `1.5kg`).
     * `B-ITEM_UNIT_PRICE`, `I-ITEM_UNIT_PRICE` — Harga satuan barang.
     * `B-ITEM_TOTAL_PRICE`, `I-ITEM_TOTAL_PRICE` — Total harga per baris barang.
     * `B-SUBTOTAL`, `I-SUBTOTAL` — Subtotal sebelum diskon/pajak.
     * `B-DISCOUNT`, `I-DISCOUNT` — Total potongan/diskon/voucher.
     * `B-TAX_ADMIN`, `I-TAX_ADMIN` — PPN, *service charge*, atau biaya admin bank/BI-FAST/top-up.
     * `B-TOTAL`, `I-TOTAL` — Nominal akhir yang benar-benar dibayar/ditransfer.
     * `B-PAYMENT_METHOD`, `I-PAYMENT_METHOD` — Tunai, QRIS, BCA, Mandiri, BRI, GoPay, OVO, DANA, ShopeePay, Debit, dll.
   * ***Attentive Pooling* dari Backbone `512` → Head B (Klasifikasi Sumber & Arus Kas):**
     * `doc_type`: `PHYSICAL_RECEIPT` | `DIGITAL_SCREENSHOT` | `USER_TEXT`
     * `cashflow_type`: `EXPENSE` (Pengeluaran) | `INCOME` (Pemasukan) | `TRANSFER_TOPUP` (Pindah Dana / Top-Up internal pasangan)
   * ***Attentive Pooling* dari Backbone `512` → Head C (Klasifikasi Kategori Rumah Tangga / Pasangan — 12 Kategori Standar):**
     * `MAKAN_JAJAN` (Makan di luar, kopi, pesan antar)
     * `BELANJA_DAPUR` (Groceries, minimarket, pasar, kebutuhan harian rumah)
     * `RUMAH_TAGIHAN` (Listrik, air, internet, IPL, gas, sewa/cicilan)
     * `TRANSPORTASI` (BBM, parkir, tol, ojek online, servis kendaraan)
     * `KESEHATAN_PERAWATAN` (Obat, dokter, perawatan tubuh/kebersihan)
     * `HIBURAN_KENCAN` (Nonton, liburan, langganan streaming, hobi berdua)
     * `BELANJA_PRIBADI` (Pakaian, gadget, kebutuhan pribadi)
     * `KELUARGA_SOSIAL` (Hadiah, kondangan, orang tua, donasi)
     * `BIAYA_ADMIN` (Biaya admin bank/top-up murni)
     * `PEMASUKAN_GAJI` (Gaji, bonus, hasil usaha/freelance)
     * `PEMASUKAN_LAIN` (Cashback, refund, hadiah masuk)
     * `TRANSFER_INTERNAL` (Top-up e-Wallet / pindah saldo antar rekening pasangan)
* **Skor Keyakinan Gabungan (*Combined Field Confidence*):**
  $$\text{field\_confidence} = \sqrt{\text{ocr\_confidence} \times \text{model\_token\_probability}}$$

### Tahap 2: Validation, Couple Memory, & Spreadsheet Formatter Engine
Berjalan secara deterministik di Kotlin (< 5 ms) untuk memastikan data bersih, konsisten secara matematis, dan siap masuk ke layar konfirmasi serta Spreadsheet.

1. **Perakitan Baris Item & Inferensi Total Otomatis (*Line-Item Grouping*):**
   * Memasangkan `ITEM_NAME`, `ITEM_QTY` (default `1` bila tidak tertulis), `ITEM_UNIT_PRICE`, dan `ITEM_TOTAL_PRICE` berdasarkan kedekatan sumbu `Y` (untuk struk OCR, termasuk format minimarket 2 baris) atau urutan baris/klausa (untuk teks ketikan & daftar belanja *copy-paste* chat).
   * **Inferensi Total pada Input Teks:** Jika user menempelkan daftar belanja multi-baris tanpa menulis baris `"Total"` (mis. `"Ayam 38rb\nTelur 28rb"`), Stage 2 otomatis menghitung `total_akhir = sum(items)`. Jika ketikan singkat hanya menyebut satu nominal (mis. `"makan bakso berdua 45rb tunai"`), nominal tersebut otomatis ditetapkan sebagai `total_akhir`.
2. **Normalisasi Format Indonesia & Bahasa Sehari-hari:**
   * **Nominal Rupiah & *Colloquial IDR Parser*:** Membersihkan format formal (`Rp 15.500,-` → `15500`, `25,000.00` → `25000`) sekaligus mengonversi singkatan ketikan sehari-hari (`36rb` / `36 ribu` / `36k` → `36000`, `1.5jt` / `1,5 juta` → `1500000`). Khusus untuk sumber OCR pada token nominal/tanggal, diterapkan perbaikan *typo* karakter (`O`/`o` → `0`, `l`/`I` → `1`, `S` → `5`, `B` → `8`).
   * **Tanggal Formal & *Relative Date Resolver*:** Menormalisasi format lokal (`31/12/26`, `31 Des 2026`, `2026-12-31`) ke ISO-8601 (`YYYY-MM-DD`, `HH:mm`), serta menyelesaikan tanggal relatif terhadap jam perangkat (`"hari ini"` / `"tadi"` → `LocalDate.now()`, `"kemarin"` → `H-1`, `"2 hari lalu"` / `"kemarin lusa"` → `H-2`). Jika ketikan singkat user tidak menyebut tanggal sama sekali, otomatis diisi `LocalDate.now()` dengan penanda *inferred* agar terlihat jelas di Form Pratinjau.
   * Semua hasil input teks tetap melewati **Form Pratinjau UI** agar pengguna dapat mengonfirmasi hasil konversi singkatan/tanggal sebelum klik **Setuju**.
3. **Kamus Memori Merchant Pasangan (*Couple Merchant Memory*):**
   * Mencocokkan teks OCR `merchant` ke tabel lokal `Kamus_Merchant` (mis. `PT INDOMARCO PRISMATAMA` atau `IDM PURI` → nama bersih `Indomaret`, kategori `BELANJA_DAPUR`).
   * Jika pasangan pernah mengoreksi nama atau kategori suatu merchant pada Form Konfirmasi sebelumnya, preferensi pasangan tersebut diprioritaskan dan disinkronkan ke HP pasangan.
4. **Aturan Validasi & Penanda Konfirmasi UI (`ValidationFlags`):**
   * `MATH_TOTAL_MISMATCH`: Daftar item terdeteksi, tetapi `sum(items) - diskon + pajak_admin != total_akhir` dengan selisih > Rp 100 (toleransi pembulatan kasir).
   * `ITEM_CALC_MISMATCH`: Pada suatu baris item, `qty * harga_satuan - diskon_item != total_harga_item`.
   * `LOW_CONFIDENCE`: Field memiliki `field_confidence < 0.80` atau field wajib (`total_akhir`, `tanggal`, `merchant`) kosong → otomatis diberi *highlight* kuning `"Perlu Dicek"` di Form Pratinjau.
   * `POSSIBLE_DUPLICATE`: Membuat sidik jari transaksi (`tanggal + total_akhir + prefix_merchant_dinormalisasi`) dan mencocokkannya dengan Room DB lokal yang sudah tersinkron dari pasangan, sehingga mencegah suami & istri mencatat struk atau bukti transfer yang sama dua kali.

---

## 4. Kontrak Data Internal (Stage 2 → Form Pratinjau UI)

Berikut contoh struktur *payload* `TransactionDraft` (JSON / Kotlin Data Class) yang dihasilkan oleh Stage 2 untuk me-render Form Pratinjau UI beserta indikator *highlight* validasinya:

```json
{
  "draft_id": "9f2c8b41-3d1a-4c9e-a761-82b4f5e0112a",
  "doc_type": "PHYSICAL_RECEIPT",
  "cashflow_type": {
    "value": "EXPENSE",
    "confidence": 0.98
  },
  "merchant": {
    "raw_ocr": "IDM PURI KEMBANGAN",
    "normalized": "Indomaret",
    "matched_from_memory": true,
    "confidence": 0.95
  },
  "tanggal": {
    "value": "2026-12-31",
    "confidence": 0.94
  },
  "waktu": {
    "value": "19:42",
    "confidence": 0.91
  },
  "kategori": {
    "value": "BELANJA_DAPUR",
    "source": "COUPLE_MEMORY",
    "confidence": 0.97
  },
  "metode_bayar": {
    "value": "QRIS",
    "confidence": 0.93
  },
  "summary_amounts": {
    "subtotal": { "value": 42500, "confidence": 0.92 },
    "diskon": { "value": 2000, "confidence": 0.89 },
    "pajak_admin": { "value": 0, "confidence": 1.0 },
    "total_akhir": { "value": 40500, "confidence": 0.96 }
  },
  "items": [
    {
      "nama_item": "AQUA 600ML",
      "qty": 2.0,
      "harga_satuan": 3500,
      "diskon_item": 0,
      "total_harga": 7000,
      "confidence": 0.94,
      "needs_review": false
    },
    {
      "nama_item": "SARI ROTI TAWAR",
      "qty": 1.0,
      "harga_satuan": 18500,
      "diskon_item": 0,
      "total_harga": 18500,
      "confidence": 0.72,
      "needs_review": true
    },
    {
      "nama_item": "ULTRA MILK 1L",
      "qty": 1.0,
      "harga_satuan": 17000,
      "diskon_item": 0,
      "total_harga": 17000,
      "confidence": 0.91,
      "needs_review": false
    }
  ],
  "fingerprint_duplikat": "2026-12-31|40500|indomaret",
  "validation_warnings": [
    {
      "code": "LOW_CONFIDENCE",
      "target_field": "items[1].nama_item",
      "severity": "WARNING",
      "message": "Tulisan 'SARI ROTI TAWAR' agak buram (72%), mohon periksa kembali."
    }
  ]
}
```

#### Contoh Ringkas `TransactionDraft` dari Input Teks Langsung (`USER_TEXT`)
Input ketikan user pada tanggal `2026-12-31`: `"beli kopi kenangan 2 cup 36rb pakai qris kemarin"` → menghasilkan kontrak data yang persis sama:

```json
{
  "draft_id": "4b19e7a0-6e2d-4c44-9a11-70d3c2e8f910",
  "doc_type": "USER_TEXT",
  "cashflow_type": { "value": "EXPENSE", "confidence": 0.99 },
  "merchant": { "raw_ocr": "kopi kenangan", "normalized": "Kopi Kenangan", "matched_from_memory": true, "confidence": 0.96 },
  "tanggal": { "value": "2026-12-30", "confidence": 0.95 },
  "waktu": { "value": null, "confidence": 1.0 },
  "kategori": { "value": "MAKAN_JAJAN", "source": "MODEL", "confidence": 0.97 },
  "metode_bayar": { "value": "QRIS", "confidence": 0.98 },
  "summary_amounts": {
    "subtotal": { "value": 36000, "confidence": 0.98 },
    "diskon": { "value": 0, "confidence": 1.0 },
    "pajak_admin": { "value": 0, "confidence": 1.0 },
    "total_akhir": { "value": 36000, "confidence": 0.98 }
  },
  "items": [
    {
      "nama_item": "Kopi",
      "qty": 2.0,
      "harga_satuan": 18000,
      "diskon_item": 0,
      "total_harga": 36000,
      "confidence": 0.95,
      "needs_review": false
    }
  ],
  "fingerprint_duplikat": "2026-12-30|36000|kopikenangan",
  "validation_warnings": []
}
```

---

## 5. Skema Sinkronisasi Google Spreadsheet Bersama Pasangan

Satu file Google Spreadsheet dibagi (*Share* akses Editor) antara akun Google Pasangan A dan Pasangan B. Struktur dipecah menjadi **4 Tab (Sheet)** datar agar kompatibel langsung dengan `spreadsheets.values.append` / `batchUpdate` (Google Sheets API v4) sekaligus mudah dibuatkan grafik/Pivot langsung di Google Sheets.

### Tab 1: `Transaksi` (1 baris = 1 struk / bukti bayar)

| Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `transaction_id` | String (UUID v4) | Primary key unik lintas perangkat |
| `tanggal` | Date (`YYYY-MM-DD`) | Tanggal transaksi |
| `waktu` | String (`HH:mm`) | Waktu transaksi (opsional jika tidak tertera) |
| `dicatat_oleh` | String | Profil pencatat (mis. `Pasangan A` / `Pasangan B`) |
| `arus_kas` | Enum | `EXPENSE` / `INCOME` / `TRANSFER_TOPUP` |
| `kategori` | String | Kode/nama kategori pasangan |
| `merchant` | String | Nama merchant atau tujuan/pengirim transfer bersih |
| `metode_bayar` | String | Tunai, QRIS, BCA, Mandiri, GoPay, DANA, dll. |
| `subtotal` | Integer (IDR) | Jumlah sebelum diskon & pajak/admin |
| `diskon` | Integer (IDR) | Total potongan/diskon |
| `pajak_admin` | Integer (IDR) | PPN, *service charge*, atau biaya admin |
| `total_akhir` | Integer (IDR) | Nominal bersih akhir |
| `jumlah_item` | Integer | Banyaknya baris item pada tab `Detail_Item` (`0` untuk transfer murni) |
| `sumber_input` | Enum | `PHYSICAL_RECEIPT` / `DIGITAL_SCREENSHOT` / `TEXT_INPUT` / `MANUAL` |
| `catatan` | String | Catatan tambahan dari pengguna di Form Konfirmasi |
| `fingerprint_duplikat` | String | Kunci deteksi struk ganda antar pasangan (`tanggal\|total\|merchant`) |
| `updated_at` | ISO-8601 UTC | Timestamp perubahan terakhir untuk resolusi konflik sinkronisasi |
| `is_deleted` | Boolean | `FALSE` / `TRUE` (*soft-delete* agar penghapusan tersinkron aman) |

### Tab 2: `Detail_Item` (1 baris = 1 item belanjaan)

| Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `item_id` | String (UUID v4) | Primary key unik item |
| `transaction_id` | String (UUID v4) | Foreign key merujuk ke tab `Transaksi` |
| `tanggal` | Date (`YYYY-MM-DD`) | Didenormalisasi agar mudah difilter langsung di Google Sheets |
| `merchant` | String | Nama merchant induk |
| `nama_item` | String | Nama produk/menu |
| `qty` | Decimal | Kuantitas atau berat (mendukung pecahan mis. `1.25` kg) |
| `harga_satuan` | Integer (IDR) | Harga per unit |
| `diskon_item` | Integer (IDR) | Diskon khusus baris item (jika ada) |
| `total_harga` | Integer (IDR) | Total harga item setelah diskon baris |

### Tab 3: `Kamus_Merchant` (Memori Pembelajaran Pasangan)

| Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `pola_ocr_merchant` | String | Teks mentah / *prefix* dari OCR (mis. `PT INDOMARCO`, `IDM PURI`) |
| `nama_merchant_bersih` | String | Nama standar yang ditampilkan (mis. `Indomaret`) |
| `kategori_default` | String | Kategori pilihan terakhir pasangan (mis. `BELANJA_DAPUR`) |
| `updated_by` | String | Pasangan yang terakhir memperbarui aturan |
| `updated_at` | ISO-8601 UTC | Waktu pembaruan terakhir |

### Tab 4: `Konfigurasi` (Profil Pasangan & Daftar Kategori)

| Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `key` | String | Nama pengaturan (mis. `schema_version`, `partner_a_name`, `partner_b_name`, `custom_categories`) |
| `value` | String / JSON | Nilai konfigurasi aktif |
| `updated_at` | ISO-8601 UTC | Waktu pembaruan terakhir |

### Alur Sinkronisasi *Offline-First*
1. Pengguna menekan **Setuju** pada Form Konfirmasi → data langsung tersimpan ke **Room Database** lokal dengan status `PENDING_SYNC` (pengalaman aplikasi instan tanpa menunggu internet).
2. Jika pengguna mengedit nama merchant atau kategori, entri pada tabel lokal `Kamus_Merchant` ikut diperbarui dengan status `PENDING_SYNC`.
3. **Android `WorkManager`** (dengan *constraint* `NetworkType.CONNECTED`) secara otomatis mendorong baris `PENDING_SYNC` ke Google Spreadsheet (`values.append` untuk data baru, `values.batchUpdate` untuk edit/*soft-delete*) sekaligus menarik pembaruan transaksi dan `Kamus_Merchant` milik pasangan berdasarkan `updated_at` terakhir (*last-write-wins*).

---

## 6. Strategi Dataset & Pipeline Training di Remote PC CUDA (`cu138` + `uv`)

Seluruh proses *training*, evaluasi OOD, dan kuantisasi dirancang agar berjalan optimal di **Remote PC NVIDIA CUDA (`cu138`)** menggunakan **`ml/.venv` terisolasi** (`ml/setup_isolated_venv.py` via `uv`) yang meminjam `torch` `cu138` secara **100% *read-only*** dari `venv` project lain melalui `_external_cu138.pth` (tanpa mengotori `venv` project lain), akselerasi **TF32 + `bfloat16`**, *multi-worker DataLoader* (`pin_memory=True`), serta *checkpoint* `--resume` agar aman terhadap pemutusan koneksi SSH.

### Sumber Data Latih
1. **Dataset Asli — CORD (*Consolidated Receipt Dataset*):**
   * ~1.000 struk asli Indonesia (restoran, kafe, toko ritel) yang sudah memiliki koordinat kata per kata serta anotasi item, subtotal, pajak, dan total.
   * Dibuatkan *mapper* otomatis untuk mengonversi label CORD ke **25 label BIO** dan **12 kategori pasangan**.
2. **Generator Data Sintetis Indonesia (65.000+ Sampel):**
   * **Struk Kertas Fisik (~25.000 sampel, koordinat `1..1000`):** Mensimulasikan tata letak koordinat ML Kit dari struk Indomaret, Alfamart, supermarket, restoran/kafe (format POS Moka, Majoo, Pawoon, Qasir), SPBU Pertamina, apotek, dan parkir. Menyertakan variasi 1-baris & 2-baris item, diskon coret, PPN 11%, serta pengalih `TUNAI` dan `KEMBALI` (berlabel `O`) agar model tidak keliru memilih kembalian sebagai total.
   * **Screenshot Bukti Transaksi Digital (~25.000 sampel, koordinat `1..1000`):** Mensimulasikan tata letak koordinat aplikasi BCA Mobile / myBCA, Livin' by Mandiri, BRImo, BSI, QRIS berbagai aplikasi, GoPay, OVO, DANA, ShopeePay, SeaBank, dan Bank Jago. Mencakup pembayaran QRIS keluar, transfer keluar + biaya admin BI-FAST Rp 2.500, top-up e-Wallet, dan uang masuk. **Sangat penting:** menyertakan simulasi *distractor* layar HP seperti jam & baterai pada status bar (`19:45`, `88%`, `5G`) serta nomor referensi panjang berlabel `O`.
   * **Input Teks User (~15.000 sampel, koordinat netral `0` / `[NO_LAYOUT]`):**
     * **Ketikan Cepat Bahasa Sehari-hari (~8.000 sampel):** Gaya santai pasangan Indonesia, singkatan nominal (`rb`, `k`, `jt`), tanpa tanda baca rapi, multi-item dalam satu kalimat, tanggal relatif (`kemarin`, `tadi siang`, `2 hari lalu`), pemasukan (`gaji masuk 8.5jt ke bca`), dan top-up (`isi gopay 200rb dari bca admin 1rb`).
     * **Copy-Paste Notifikasi & Daftar Belanja Chat (~7.000 sampel):** Template teks notifikasi *push*/SMS BCA, Mandiri, BRI, BNI, Jago, SeaBank, GoPay, OVO, DANA, ShopeePay, serta daftar belanja multi-baris ala WhatsApp tanpa baris `"Total"`.
   * **Simulasi Noise OCR & *Layout Dropout*:** Pergeseran/kemiringan koordinat `Y` (±15 unit), kata tergabung/terpotong, *typo* karakter khas OCR (`0`↔`O`, `1`↔`l`/`I`, `5`↔`S`, `Rp`→`Pp`), serta **Layout Dropout (15%)** saat melatih sampel OCR (mengubah koordinat acak menjadi `0`) agar *encoder* tetap kuat memahami konteks teks murni 1D maupun tata letak 2D.

### Tahapan Training & Evaluasi di Remote PC (`cu138`)
1. **Byte-Level Pre-Encoding (`vocab = 264`):** Tanpa tahap training tokenizer; teks dikodekan deterministik ke UTF-8 bytes (`0..255` + 8 token kontrol) sehingga 100% identik antara pipeline Python dan aplikasi Kotlin di Android (bebas *tokenizer drift*). Dataset CORD-v2 diunduh otomatis (hanya anotasi JSON) lewat `ml/download_cord.py`.
2. **Byte-Span Masking Pretraining Singkat (gaya ByT5):** Melatih *backbone* `KeuanganByteMQAEncoder` memprediksi rentang acak `3–12` byte yang ditutupi `[MASK]` dengan *Layout Dropout (15%)* + `bf16`/TF32 pada 65.000+ sampel agar model menguasai hubungan spasial 2D, kompresi blok $\varphi$, dan bahasa transaksi 1D.
3. **Multi-Task Supervised Fine-Tuning + Per-Epoch Best Checkpoint:** Melatih 3 *head* secara bersamaan (Byte-Level BIO Focal + Cross-Entropy + Classification Loss untuk `doc_type`, `cashflow_type`, dan `kategori`) dengan *oversampling* pada dataset asli CORD, menyimpan `latest_checkpoint.pt` (mendukung `--resume`) serta `keuangan_byte_mqa_best.pt` terbaik berdasarkan evaluasi validasi & OOD tiap *epoch*.
4. **Export ONNX, Kuantisasi INT8, & Auto-Deploy Android Asset:** Mengonversi *best checkpoint* ke **ONNX Opset 17**, menerapkan kuantisasi **INT8** via ONNX Runtime, lalu menyalin langsung artefak final ke `android-app/app/src/main/assets/` (`--deploy-android-asset`):
   * Ukuran file `.onnx` wajib **< 14 MB** (terverifikasi **13.26 MB**).
   * Target metrik evaluasi awal (diuji terpisah untuk Struk Fisik, Screenshot Digital, dan Input Teks User — termasuk uji OOD nama merchant/produk baru yang tidak pernah muncul di data latih): **Entity F1 ≥ 92%**, **Exact Match `TOTAL` ≥ 96%**, **Exact Match `DATE` ≥ 95%**, dan **Category Top-1 Accuracy ≥ 90%**.

---

## 7. Roadmap Pengerjaan Bertahap (Milestones)

| Fase | Fokus Pekerjaan | Deliverable Utama |
| :---: | :--- | :--- |
| **Fase 1** | **Pipeline Data & Generator Sintetis** | Skrip pemeta dataset CORD + downloader `download_cord.py` + Generator 65.000+ sampel (struk fisik, *screenshot* QRIS/m-Banking, ketikan cepat harian, & *copy-paste* notifikasi/chat) + simulator *noise* OCR & anotasi BIO tingkat byte. |
| **Fase 2** | **Model PyTorch, Training Remote PC (`cu138`) & Export ONNX INT8** | `ml/pyproject.toml` (`uv` extra `cu138`/`cpu`), UTF-8 Byte Mapper (`264` vocab), arsitektur 8-layer `KeuanganByteMQAEncoder`, pipeline `train_remote_gpu.py` (`bf16`/TF32 + `--resume` + `--deploy-android-asset`), skrip `run_remote_cu138.{sh,ps1}`, dan artefak `.onnx` INT8 (< 14 MB). |
| **Fase 3** | **Core Engine Android (Kotlin)** | Modul Android untuk ML Kit Bundled Wrapper, Spatial Line Sorter & UTF-8 Byte Mapper (*tanpa library BPE*), Text Pre-Processor (*bypass* OCR), ONNX Runtime Inference, dan Stage 2 (Byte-Span Aggregator, Colloquial IDR & Relative Date Parser, Math Validator, Duplicate Fingerprint, Kamus Merchant). |
| **Fase 4** | **UI Jetpack Compose & Form Konfirmasi** | Alur Kamera/Galeri/Share Screenshot & **Input Teks Cepat / Share Text** → **Form Pratinjau UI dengan Highlight Validasi** → Riwayat & Ringkasan Transaksi Pasangan. |
| **Fase 5** | **Room Offline DB & Sinkronisasi Google Sheets** | Penyimpanan lokal *offline-first* (Room), integrasi Google Sign-In & Google Sheets API v4 (4 tab), serta `WorkManager` sinkronisasi dua arah pasangan. |
