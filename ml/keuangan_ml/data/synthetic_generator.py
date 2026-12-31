"""Multi-modal Indonesian financial synthetic dataset generator (Byte-Level, 65k+ ready).

Generates 3 input modalities + a strictly disjoint OOD benchmark split:
  1. PHYSICAL_RECEIPT (2D coords 1..1000): Minimarket 1-line & 2-line, Resto/Cafe POS, SPBU, Apotek, Parkir.
  2. DIGITAL_SCREENSHOT (2D coords 1..1000): QRIS, BCA/Mandiri/BRI/BSI/SeaBank/Jago transfers, GoPay/OVO/DANA/ShopeePay,
     including phone status-bar distractors (clock, battery, 5G) and reference numbers.
  3. USER_TEXT (coords 0 = [NO_LAYOUT]): Casual Indonesian couple quick-entry ("beli kopi 2 cup 36rb qris kemarin"),
     glued shorthand ("ayam1kg 38rb"), push/SMS notifications, and multi-line WhatsApp shopping lists.
"""

from __future__ import annotations

import datetime
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from keuangan_ml.data.ocr_noise import apply_layout_dropout, apply_ocr_augmentation
from keuangan_ml.schema import (
    ByteSpanToken,
    EncodedByteSample,
    NO_LAYOUT_COORD,
    PAD_ID,
    PAD_MULTIPLE,
    encode_lines_to_bytes,
    pad_length_to_multiple,
)

# ---------------------------------------------------------------------------
# In-Distribution Catalogs (Train / Val)
# ---------------------------------------------------------------------------
ID_MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

MINIMARKET_MERCHANTS = [
    ("INDOMARET PURI KEMBANGAN", "BELANJA_DAPUR"),
    ("PT INDOMARCO PRISMATAMA", "BELANJA_DAPUR"),
    ("ALFAMART SUDIRMAN 21", "BELANJA_DAPUR"),
    ("ALFAMIDI BINTARO JAYA", "BELANJA_DAPUR"),
    ("SUPERINDO KEBAYORAN", "BELANJA_DAPUR"),
    ("LAWSON STATION SCBD", "MAKAN_JAJAN"),
    ("FAMILYMART GRAND INDONESIA", "MAKAN_JAJAN"),
]

RESTO_MERCHANTS = [
    ("KOPI KENANGAN KEMANG", "MAKAN_JAJAN"),
    ("FORECAST COFFEE TEBET", "MAKAN_JAJAN"),
    ("RM SEDERHANA PADANG", "MAKAN_JAJAN"),
    ("SATE KHAS SENAYAN", "MAKAN_JAJAN"),
    ("BAKMI GM PONDOK INDAH", "MAKAN_JAJAN"),
    ("MIE GACOAN DEPOK", "MAKAN_JAJAN"),
    ("SOLARIA KOTA KASABLANKA", "MAKAN_JAJAN"),
    ("HOKBEN MARGO CITY", "MAKAN_JAJAN"),
    ("JANJI JIWA SENOPATI", "MAKAN_JAJAN"),
]

UTILITY_OTHER_MERCHANTS = [
    ("SPBU PERTAMINA 34.12109", "TRANSPORTASI"),
    ("SHELL ANTASARI", "TRANSPORTASI"),
    ("APOTEK KIMIA FARMA", "KESEHATAN_PERAWATAN"),
    ("GUARDIAN SENAYAN CITY", "KESEHATAN_PERAWATAN"),
    ("SECURE PARKING MALL", "TRANSPORTASI"),
    ("XXI CINEMA GANDARIA", "HIBURAN_KENCAN"),
    ("UNIQLO PIM 3", "BELANJA_PRIBADI"),
    ("PLN TOKEN LISTRIK", "RUMAH_TAGIHAN"),
    ("INDIHOME INTERNET", "RUMAH_TAGIHAN"),
]

GROCERY_ITEMS = [
    ("AQUA 600ML", 3500),
    ("INDOMIE GORENG 85G", 3200),
    ("SARI ROTI TAWAR", 18500),
    ("ULTRA MILK FULL CREAM 1L", 19000),
    ("MINYAK GORENG BIMOLI 2L", 37500),
    ("TELUR AYAM NEGERI 1KG", 28500),
    ("BERAS PANDAN WANGI 5KG", 74000),
    ("SABUN LIFEBUOY 450ML", 24500),
    ("PASEO TISU 250S", 15000),
    ("GULA PASIR GULAKU 1KG", 17500),
    ("KECAP BANGO 520ML", 23000),
    ("RINSO DETERJEN 770G", 27000),
    ("LE MINERALE 1500ML", 6500),
    ("CHITATO SAPI PANGGANG", 12500),
]

FOOD_ITEMS = [
    ("ES KOPI SUSU MANTAN", 18000),
    ("AMERICANO ICED", 22000),
    ("NASI RENDANG PADANG", 32000),
    ("AYAM POP SPECIAL", 26000),
    ("BAKMI SPECIAL GM", 38000),
    ("PANGSIT GORENG ISI 5", 19000),
    ("MIE HOMPIMPA LV 2", 12000),
    ("UDANG KEJU", 11000),
    ("ES TEH MANIS", 7000),
    ("NASI GORENG SEAFOOD", 42000),
    ("SATE AYAM 10 TUSUK", 45000),
    ("CROISSANT BUTTER", 25000),
]

FUEL_ITEMS = [
    ("PERTALITE", 10000),
    ("PERTAMAX", 12950),
    ("SHELL SUPER", 13400),
]

HEALTH_ITEMS = [
    ("PANADOL EXTRA 10S", 16500),
    ("VITAMIN C 500MG", 35000),
    ("TOLAK ANGIN CAIR 5S", 21000),
    ("HANSAPLAST PLESTER", 12000),
    ("CETAPHIL CLEANSER 125ML", 89000),
]

PAYMENT_METHODS = ["TUNAI", "QRIS", "DEBIT BCA", "BCA", "MANDIRI", "BRI", "GOPAY", "OVO", "DANA", "SHOPEEPAY", "SEABANK", "JAGO"]

DIGITAL_BANKS = [
    ("BCA mobile", "BCA", 2500),
    ("myBCA", "BCA", 2500),
    ("Livin' by Mandiri", "MANDIRI", 2500),
    ("BRImo", "BRI", 2500),
    ("BSI Mobile", "BSI", 2500),
    ("SeaBank", "SEABANK", 0),
    ("Bank Jago", "JAGO", 0),
    ("GoPay", "GOPAY", 1000),
    ("DANA", "DANA", 1500),
    ("OVO", "OVO", 1000),
    ("ShopeePay", "SHOPEEPAY", 1000),
]

TRANSFER_RECIPIENTS = [
    ("WARUNG BU SITI", "MAKAN_JAJAN"),
    ("TOKO SAYUR SEGAR", "BELANJA_DAPUR"),
    ("PLN PASCABAYAR", "RUMAH_TAGIHAN"),
    ("PDAM AIR BERSIH", "RUMAH_TAGIHAN"),
    ("LAUNDRY KILOAN RAPI", "RUMAH_TAGIHAN"),
    ("KLINIK GIGI SEHAT", "KESEHATAN_PERAWATAN"),
    ("BENGKEL AHASS MOTOR", "TRANSPORTASI"),
    ("MAMA DI KAMPUNG", "KELUARGA_SOSIAL"),
    ("TOKOPEDIA PAYMENT", "BELANJA_PRIBADI"),
    ("SHOPEE CHECKOUT", "BELANJA_PRIBADI"),
    ("SPOTIFY DUO", "HIBURAN_KENCAN"),
]

INCOME_SENDERS = [
    ("PT TEKNOLOGI NUSANTARA", "PEMASUKAN_GAJI"),
    ("PAYROLL PT KARYA DIGITAL", "PEMASUKAN_GAJI"),
    ("HONOR FREELANCE DESAIN", "PEMASUKAN_GAJI"),
    ("CASHBACK PROMO QRIS", "PEMASUKAN_LAIN"),
    ("REFUND TOKOPEDIA", "PEMASUKAN_LAIN"),
]

# ---------------------------------------------------------------------------
# Strictly Disjoint Out-Of-Distribution (OOD) Catalogs for Evaluation
# ---------------------------------------------------------------------------
OOD_MINIMARKET_MERCHANTS = [
    ("TOSERBA YOGYA CIUMBULEUIT", "BELANJA_DAPUR"),
    ("KOPERASI KARYAWAN SEJAHTERA", "BELANJA_DAPUR"),
    ("SWALAYAN BAROKAH JAYA 88", "BELANJA_DAPUR"),
]

OOD_RESTO_MERCHANTS = [
    ("WARKOP CAK KUMIS SURABAYA", "MAKAN_JAJAN"),
    ("GUDEG YU DJUM WIJILAN", "MAKAN_JAJAN"),
    ("KEDAI KOPI TUKU CIPETE", "MAKAN_JAJAN"),
    ("SOTO BETAWI HAJI MAMAT", "MAKAN_JAJAN"),
]

OOD_GROCERY_ITEMS = [
    ("KERUPUK UDANG FINNA 200G", 19500),
    ("KOPI KAPAL API SPECIAL 165G", 16000),
    ("MIE SEDAAP SOTO 5PCS", 15500),
    ("SUSU OATIDE BARISTA 1L", 34000),
    ("SAMBAL ABC EKSTRA PEDAS", 14500),
    ("TEPUNG TERIGU SEGITIGA BIRU", 13500),
]

OOD_FOOD_ITEMS = [
    ("NASI GUDEG KRECEK TELUR", 29000),
    ("SOTO BETAWI DAGING SANTAN", 44000),
    ("ES KOPI SUSU TETANGGA", 23000),
    ("MARTABAK MANIS KEJU COKLAT", 55000),
    ("BUBUR AYAM CIANJUR", 18000),
]

OOD_RECIPIENTS = [
    ("PENGURUS RT 05 IURAN IPL", "RUMAH_TAGIHAN"),
    ("DOKTER HEWAN PAWS CLINIC", "KESEHATAN_PERAWATAN"),
    ("WARUNG PECEL LELE LAMONGAN", "MAKAN_JAJAN"),
    ("KANTOR POS KIRIM PAKET", "KELUARGA_SOSIAL"),
]


def fmt_idr(amount: int, rng: random.Random, with_rp: Optional[bool] = None) -> str:
    sep = "." if rng.random() < 0.85 else ","
    s = f"{amount:,}".replace(",", sep)
    if rng.random() < 0.15:
        dec_sep = "," if sep == "." else "."
        s = f"{s}{dec_sep}00"
    use_rp = with_rp if with_rp is not None else (rng.random() < 0.45)
    if use_rp:
        prefix = rng.choice(["Rp", "Rp ", "Rp.", "IDR "])
        return f"{prefix}{s}"
    return s


def fmt_colloquial_idr(amount: int, rng: random.Random) -> str:
    if amount >= 1_000_000 and amount % 100_000 == 0 and rng.random() < 0.75:
        jt = amount / 1_000_000
        num = f"{int(jt)}" if jt.is_integer() else f"{jt:.1f}".replace(".", rng.choice([".", ","]))
        return f"{num}{rng.choice(['jt', ' jt', ' juta', 'juta'])}"
    if amount >= 1000 and amount % 500 == 0 and rng.random() < 0.80:
        rb = amount / 1000
        num = f"{int(rb)}" if rb.is_integer() else f"{rb:.1f}".replace(".", rng.choice([".", ","]))
        return f"{num}{rng.choice(['rb', ' rb', 'k', 'K', ' ribu', 'ribu'])}"
    return fmt_idr(amount, rng, with_rp=(rng.random() < 0.25))


def random_date_time(rng: random.Random) -> Tuple[datetime.date, str, str, str]:
    base = datetime.date(2025, 1, 1)
    d = base + datetime.timedelta(days=rng.randint(0, 729))
    hh = rng.randint(6, 22)
    mm = rng.randint(0, 59)
    fmt = rng.choice(["slash", "dash", "indo", "iso"])
    if fmt == "slash":
        d_str = d.strftime("%d/%m/%Y") if rng.random() < 0.6 else d.strftime("%d/%m/%y")
    elif fmt == "dash":
        d_str = d.strftime("%d-%m-%Y")
    elif fmt == "indo":
        d_str = f"{d.day:02d} {ID_MONTHS[d.month - 1]} {d.year}"
    else:
        d_str = d.strftime("%Y-%m-%d")
    t_str = f"{hh:02d}:{mm:02d}"
    return d, d_str, t_str, d.strftime("%Y-%m-%d")


def _split_entity_tokens(
    text: str,
    entity: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    ocr_conf: float = 0.96,
    no_space_first: bool = False,
) -> List[ByteSpanToken]:
    parts = text.split()
    if not parts:
        return []
    width = max(10, x1 - x0)
    total_chars = max(1, sum(len(p) for p in parts))
    out: List[ByteSpanToken] = []
    cur_x = x0
    for idx, p in enumerate(parts):
        pw = max(6, int(width * len(p) / total_chars))
        nx1 = min(1000, cur_x + pw)
        bbox = (0, 0, 0, 0) if (x0, y0, x1, y1) == (0, 0, 0, 0) else (cur_x, y0, max(cur_x + 2, nx1), y1)
        out.append(
            ByteSpanToken(
                text=p,
                bbox=bbox,
                entity=entity,
                ocr_conf=ocr_conf,
                is_continuation=(idx > 0 and entity != "O"),
                no_space_before=(idx == 0 and no_space_first),
            )
        )
        cur_x = min(995, nx1 + 8)
    return out


@dataclass
class SyntheticReceiptRecord:
    encoded: EncodedByteSample
    doc_type: str
    cashflow_type: str
    category: str
    expected_total: int
    expected_date_iso: str
    expected_merchant: str
    is_ood: bool = False


def generate_physical_receipt(rng: random.Random, ood: bool = False, noisy: bool = True) -> SyntheticReceiptRecord:
    """Generate realistic Indonesian thermal receipt (1-line or 2-line items, discounts, PPN, cash/change distractors)."""
    kind = rng.choices(["minimarket", "resto", "spbu", "apotek"], weights=[0.42, 0.40, 0.10, 0.08])[0]
    if ood:
        kind = rng.choice(["minimarket", "resto"])

    if kind == "minimarket":
        merchant, category = rng.choice(OOD_MINIMARKET_MERCHANTS if ood else MINIMARKET_MERCHANTS)
        catalog = OOD_GROCERY_ITEMS if ood else GROCERY_ITEMS
    elif kind == "resto":
        merchant, category = rng.choice(OOD_RESTO_MERCHANTS if ood else RESTO_MERCHANTS)
        catalog = OOD_FOOD_ITEMS if ood else FOOD_ITEMS
    elif kind == "spbu":
        merchant, category = ("SPBU PERTAMINA 34.12109", "TRANSPORTASI")
        catalog = FUEL_ITEMS
    else:
        merchant, category = ("APOTEK KIMIA FARMA", "KESEHATAN_PERAWATAN")
        catalog = HEALTH_ITEMS

    _, d_str, t_str, d_iso = random_date_time(rng)
    pay_method = rng.choice(["TUNAI", "QRIS", "DEBIT BCA", "GOPAY", "OVO", "SHOPEEPAY"])

    lines: List[List[ByteSpanToken]] = []
    y = 45
    step_y = 34

    # Header merchant + distractor address/phone
    lines.append(_split_entity_tokens(merchant, "MERCHANT", 180, y, 820, y + 26))
    y += step_y
    if rng.random() < 0.7:
        lines.append(_split_entity_tokens("JL. RAYA KEBAYORAN NO. 12 JAKARTA", "O", 140, y, 860, y + 20))
        y += step_y - 4
    if rng.random() < 0.4:
        lines.append(_split_entity_tokens("NPWP: 01.337.994.6-092.000", "O", 200, y, 780, y + 18))
        y += step_y - 6

    # Date & time row + cashier distractor
    dt_line: List[ByteSpanToken] = []
    dt_line.extend(_split_entity_tokens(d_str, "DATE", 50, y, 310, y + 20))
    dt_line.extend(_split_entity_tokens(t_str, "TIME", 330, y, 470, y + 20))
    dt_line.extend(_split_entity_tokens(f"KSR:{rng.choice(['DEWI', 'BUDI', 'RINA'])}", "O", 640, y, 920, y + 20))
    lines.append(dt_line)
    y += step_y

    # Items (1..6 items)
    num_items = 1 if kind == "spbu" else rng.randint(1, min(6, len(catalog)))
    chosen = rng.sample(catalog, k=num_items)
    two_line_style = (kind == "minimarket" and rng.random() < 0.55)
    subtotal = 0

    for item_name, unit_price in chosen:
        if kind == "spbu":
            qty_num = round(rng.uniform(1.5, 5.0), 1)
            qty_str = f"{qty_num}L"
            line_total = int(round(qty_num * unit_price / 100.0)) * 100
        else:
            qty_num = rng.choices([1, 2, 3, 4], weights=[0.55, 0.25, 0.12, 0.08])[0]
            qty_str = str(qty_num)
            line_total = qty_num * unit_price
        subtotal += line_total

        if two_line_style:
            lines.append(_split_entity_tokens(item_name, "ITEM_NAME", 45, y, 740, y + 22))
            y += step_y - 6
            row2: List[ByteSpanToken] = []
            row2.extend(_split_entity_tokens(qty_str, "ITEM_QTY", 120, y, 180, y + 20))
            row2.append(ByteSpanToken("x", (190, y, 220, y + 20), entity="O", ocr_conf=0.95))
            row2.extend(_split_entity_tokens(fmt_idr(unit_price, rng, with_rp=False), "ITEM_UNIT_PRICE", 240, y, 450, y + 20))
            row2.extend(_split_entity_tokens(fmt_idr(line_total, rng, with_rp=False), "ITEM_TOTAL_PRICE", 700, y, 950, y + 20))
            lines.append(row2)
        else:
            row: List[ByteSpanToken] = []
            # Occasionally glue item name and price without space to train byte-level split!
            glue_price = rng.random() < 0.12 and qty_num == 1
            row.extend(_split_entity_tokens(item_name, "ITEM_NAME", 45, y, 520, y + 22))
            if not glue_price:
                row.extend(_split_entity_tokens(qty_str, "ITEM_QTY", 545, y, 600, y + 22))
                if rng.random() < 0.45:
                    row.extend(_split_entity_tokens(fmt_idr(unit_price, rng, with_rp=False), "ITEM_UNIT_PRICE", 615, y, 760, y + 22))
            row.extend(
                _split_entity_tokens(
                    fmt_idr(line_total, rng, with_rp=False),
                    "ITEM_TOTAL_PRICE",
                    780,
                    y,
                    955,
                    y + 22,
                    no_space_first=glue_price,
                )
            )
            lines.append(row)
        y += step_y

    # Discount & Tax/Service
    discount = 0
    if rng.random() < 0.35 and subtotal >= 15000:
        discount = rng.choice([1000, 2000, 3000, 5000])
        if discount >= subtotal:
            discount = 0
    tax = int(round((subtotal - discount) * 0.11 / 100.0)) * 100 if (kind == "resto" and rng.random() < 0.65) else 0
    total = subtotal - discount + tax

    if rng.random() < 0.7:
        sub_line = _split_entity_tokens("SUBTOTAL", "O", 50, y, 320, y + 22)
        sub_line.extend(_split_entity_tokens(fmt_idr(subtotal, rng, with_rp=False), "SUBTOTAL", 720, y, 955, y + 22))
        lines.append(sub_line)
        y += step_y - 4

    if discount > 0:
        disc_line = _split_entity_tokens(rng.choice(["DISKON", "POTONGAN", "VOUCHER"]), "O", 50, y, 320, y + 22)
        disc_line.extend(_split_entity_tokens(f"-{fmt_idr(discount, rng, with_rp=False)}", "DISCOUNT", 710, y, 955, y + 22))
        lines.append(disc_line)
        y += step_y - 4

    if tax > 0:
        tax_line = _split_entity_tokens(rng.choice(["PPN 11%", "PB1", "TAX"]), "O", 50, y, 320, y + 22)
        tax_line.extend(_split_entity_tokens(fmt_idr(tax, rng, with_rp=False), "TAX_ADMIN", 720, y, 955, y + 22))
        lines.append(tax_line)
        y += step_y - 4

    # TOTAL row
    tot_label = rng.choice(["TOTAL", "TOTAL BELANJA", "GRAND TOTAL", "TOTAL BAYAR"])
    tot_line = _split_entity_tokens(tot_label, "O", 50, y, 420, y + 26)
    tot_line.extend(_split_entity_tokens(fmt_idr(total, rng), "TOTAL", 680, y, 955, y + 26))
    lines.append(tot_line)
    y += step_y

    # Payment method + Cash/Change distractors (STRICTLY O!)
    if pay_method == "TUNAI":
        cash_paid = ((total // 50000) + 1) * 50000 if total < 200000 else total + 20000
        change = cash_paid - total
        pm_line = _split_entity_tokens("TUNAI", "PAYMENT_METHOD", 50, y, 250, y + 22)
        pm_line.extend(_split_entity_tokens(fmt_idr(cash_paid, rng, with_rp=False), "O", 720, y, 955, y + 22))
        lines.append(pm_line)
        y += step_y - 4
        ch_line = _split_entity_tokens("KEMBALI", "O", 50, y, 260, y + 22)
        ch_line.extend(_split_entity_tokens(fmt_idr(change, rng, with_rp=False), "O", 720, y, 955, y + 22))
        lines.append(ch_line)
    else:
        pm_line = _split_entity_tokens("BAYAR", "O", 50, y, 200, y + 22)
        pm_line.extend(_split_entity_tokens(pay_method, "PAYMENT_METHOD", 240, y, 520, y + 22))
        pm_line.extend(_split_entity_tokens(fmt_idr(total, rng, with_rp=False), "O", 720, y, 955, y + 22))
        lines.append(pm_line)

    if noisy:
        lines = apply_ocr_augmentation(lines, rng, char_noise_prob=0.02, jitter=9)

    encoded = encode_lines_to_bytes(
        lines,
        doc_type="PHYSICAL_RECEIPT",
        cashflow_type="EXPENSE",
        category=category,
        include_labels=True,
    )
    return SyntheticReceiptRecord(
        encoded=encoded,
        doc_type="PHYSICAL_RECEIPT",
        cashflow_type="EXPENSE",
        category=category,
        expected_total=total,
        expected_date_iso=d_iso,
        expected_merchant=merchant,
        is_ood=ood,
    )


def generate_digital_screenshot(rng: random.Random, ood: bool = False, noisy: bool = True) -> SyntheticReceiptRecord:
    """Generate Indonesian m-Banking / QRIS / e-Wallet screenshot OCR layout with phone status-bar distractors."""
    mode = rng.choices(["qris", "transfer_out", "topup", "income"], weights=[0.42, 0.28, 0.15, 0.15])[0]
    if ood:
        mode = rng.choice(["qris", "transfer_out"])

    app_name, pay_method, default_admin = rng.choice(DIGITAL_BANKS)
    _, d_str, t_str, d_iso = random_date_time(rng)

    lines: List[List[ByteSpanToken]] = []

    # CRITICAL PHONE STATUS-BAR DISTRACTORS (y = 12..34 -> strictly O!)
    phone_clock = f"{rng.randint(7, 23):02d}:{rng.randint(0, 59):02d}"
    battery = f"{rng.randint(15, 100)}%"
    net = rng.choice(["5G", "4G+", "LTE", "WiFi"])
    lines.append(
        [
            ByteSpanToken(phone_clock, (35, 12, 130, 34), entity="O", ocr_conf=0.98),
            ByteSpanToken(net, (740, 12, 815, 34), entity="O", ocr_conf=0.98),
            ByteSpanToken(battery, (845, 12, 955, 34), entity="O", ocr_conf=0.98),
        ]
    )

    y = 95
    if mode == "qris":
        merchant, category = rng.choice(OOD_RESTO_MERCHANTS if ood else (RESTO_MERCHANTS + MINIMARKET_MERCHANTS))
        cashflow = "EXPENSE"
        subtotal = rng.choice([18000, 25000, 36000, 45000, 62500, 88000, 125000, 175000])
        admin = 0
        total = subtotal
        header = f"Pembayaran QRIS Berhasil"
        pm_text = f"QRIS {pay_method}" if rng.random() < 0.6 else "QRIS"
    elif mode == "transfer_out":
        merchant, category = rng.choice(OOD_RECIPIENTS if ood else TRANSFER_RECIPIENTS)
        cashflow = "EXPENSE"
        subtotal = rng.choice([50000, 75000, 120000, 250000, 350000, 500000, 1250000])
        admin = default_admin if rng.random() < 0.7 else 0
        total = subtotal + admin
        header = f"Transfer Berhasil - {app_name}"
        pm_text = pay_method
    elif mode == "topup":
        target_wallet = rng.choice(["GOPAY", "OVO", "DANA", "SHOPEEPAY"])
        merchant = f"TOP UP {target_wallet}"
        category = "TRANSFER_INTERNAL"
        cashflow = "TRANSFER_TOPUP"
        subtotal = rng.choice([100000, 200000, 300000, 500000, 1000000])
        admin = rng.choice([0, 1000, 1500, 2000])
        total = subtotal + admin
        header = f"Top Up Berhasil - {app_name}"
        pm_text = pay_method
    else:
        merchant, category = rng.choice(INCOME_SENDERS)
        cashflow = "INCOME"
        subtotal = rng.choice([500000, 1500000, 4500000, 7500000, 9500000, 12000000])
        admin = 0
        total = subtotal
        header = f"Dana Masuk Berhasil - {app_name}"
        pm_text = pay_method

    lines.append(_split_entity_tokens(header, "O", 120, y, 880, y + 32))
    y += 65

    # Date & time
    dt_row = _split_entity_tokens(d_str, "DATE", 180, y, 470, y + 24)
    dt_row.extend(_split_entity_tokens(t_str, "TIME", 500, y, 640, y + 24))
    dt_row.append(ByteSpanToken("WIB", (660, y, 740, y + 24), entity="O", ocr_conf=0.98))
    lines.append(dt_row)
    y += 55

    # Reference number distractor (O)
    ref_no = f"No. Referensi {rng.randint(100000000000, 999999999999)}"
    lines.append(_split_entity_tokens(ref_no, "O", 80, y, 920, y + 22))
    y += 55

    # Merchant / Penerima / Pengirim
    lbl_target = "Pengirim" if cashflow == "INCOME" else ("Merchant" if mode == "qris" else "Penerima")
    m_row = _split_entity_tokens(lbl_target, "O", 60, y, 280, y + 26)
    m_row.extend(_split_entity_tokens(merchant, "MERCHANT", 340, y, 940, y + 26))
    lines.append(m_row)
    y += 55

    # Payment Method
    pm_row = _split_entity_tokens("Sumber Dana", "O", 60, y, 310, y + 24)
    pm_row.extend(_split_entity_tokens(pm_text, "PAYMENT_METHOD", 460, y, 940, y + 24))
    lines.append(pm_row)
    y += 55

    # Nominal & Admin fee
    if admin > 0:
        nom_row = _split_entity_tokens("Nominal Transfer", "O", 60, y, 380, y + 24)
        nom_row.extend(_split_entity_tokens(fmt_idr(subtotal, rng, with_rp=True), "SUBTOTAL", 580, y, 940, y + 24))
        lines.append(nom_row)
        y += 50

        adm_row = _split_entity_tokens("Biaya Admin", "O", 60, y, 340, y + 24)
        adm_row.extend(_split_entity_tokens(fmt_idr(admin, rng, with_rp=True), "TAX_ADMIN", 620, y, 940, y + 24))
        lines.append(adm_row)
        y += 55

    # Total Transaksi
    tot_row = _split_entity_tokens("Total Transaksi", "O", 60, y, 380, y + 32)
    tot_row.extend(_split_entity_tokens(fmt_idr(total, rng, with_rp=True), "TOTAL", 520, y, 940, y + 32))
    lines.append(tot_row)
    y += 85

    # Footer button distractors
    lines.append(_split_entity_tokens("Bagikan Bukti   Selesai", "O", 180, min(950, y), 820, min(985, y + 30)))

    if noisy:
        lines = apply_ocr_augmentation(lines, rng, char_noise_prob=0.01, jitter=5)

    encoded = encode_lines_to_bytes(
        lines,
        doc_type="DIGITAL_SCREENSHOT",
        cashflow_type=cashflow,
        category=category,
        include_labels=True,
    )
    return SyntheticReceiptRecord(
        encoded=encoded,
        doc_type="DIGITAL_SCREENSHOT",
        cashflow_type=cashflow,
        category=category,
        expected_total=total,
        expected_date_iso=d_iso,
        expected_merchant=merchant,
        is_ood=ood,
    )


def generate_user_text_sample(rng: random.Random, ood: bool = False) -> SyntheticReceiptRecord:
    """Generate direct user text (coords = 0 [NO_LAYOUT]): casual quick-entry, push notifications, & WhatsApp lists."""
    style = rng.choices(["casual_single", "casual_income_topup", "notification", "chat_list"], weights=[0.42, 0.16, 0.22, 0.20])[0]
    if ood:
        style = rng.choice(["casual_single", "chat_list"])

    d_obj, d_str, t_str, d_iso = random_date_time(rng)
    rel_date_choice = rng.choice(["", "hari ini", "kemarin", "tadi siang", "2 hari lalu"])
    lines: List[List[ByteSpanToken]] = []

    if style == "casual_single":
        merchant_raw, category = rng.choice(
            (OOD_RESTO_MERCHANTS + OOD_MINIMARKET_MERCHANTS)
            if ood
            else (RESTO_MERCHANTS + MINIMARKET_MERCHANTS + UTILITY_OTHER_MERCHANTS)
        )
        merchant = merchant_raw.lower() if rng.random() < 0.7 else merchant_raw.title()
        item_pool = (OOD_FOOD_ITEMS + OOD_GROCERY_ITEMS) if ood else (FOOD_ITEMS + GROCERY_ITEMS)
        item_name_raw, unit_p = rng.choice(item_pool)
        item_name = item_name_raw.lower()
        qty = rng.choice([1, 2, 3])
        total = unit_p * qty
        pay = rng.choice(["qris", "tunai", "bca", "gopay", "ovo", "dana", "shopeepay", "mandiri"])
        verb = rng.choice(["beli", "bayar", "makan di", "jajan di", "belanja di"])

        toks: List[ByteSpanToken] = []
        toks.extend(_split_entity_tokens(verb, "O", 0, 0, 0, 0))
        if rng.random() < 0.55:
            toks.extend(_split_entity_tokens(item_name, "ITEM_NAME", 0, 0, 0, 0))
            if qty > 1:
                unit_word = rng.choice(["", " cup", " pcs", " porsi"])
                toks.extend(_split_entity_tokens(f"{qty}{unit_word}", "ITEM_QTY", 0, 0, 0, 0))
            toks.append(ByteSpanToken("di", (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(merchant, "MERCHANT", 0, 0, 0, 0))
        else:
            toks.extend(_split_entity_tokens(merchant, "MERCHANT", 0, 0, 0, 0))
            if qty > 1:
                toks.extend(_split_entity_tokens(f"{qty} cup", "ITEM_QTY", 0, 0, 0, 0))

        # Test glued Rp36rb occasionally!
        amt_str = fmt_colloquial_idr(total, rng)
        if rng.random() < 0.18 and not amt_str.lower().startswith("rp"):
            toks.append(ByteSpanToken("Rp", (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(amt_str, "TOTAL", 0, 0, 0, 0, no_space_first=True))
        else:
            toks.extend(_split_entity_tokens(amt_str, "TOTAL", 0, 0, 0, 0))

        if rng.random() < 0.8:
            toks.append(ByteSpanToken(rng.choice(["pakai", "via", "bayar"]), (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(pay, "PAYMENT_METHOD", 0, 0, 0, 0))
        if rel_date_choice:
            toks.extend(_split_entity_tokens(rel_date_choice, "DATE", 0, 0, 0, 0))

        lines.append(toks)
        cashflow = "EXPENSE"

    elif style == "casual_income_topup":
        if rng.random() < 0.5:
            merchant, category = rng.choice(INCOME_SENDERS)
            total = rng.choice([2500000, 5000000, 8500000, 12000000])
            pay = rng.choice(["bca", "mandiri", "bri", "jago"])
            toks = [ByteSpanToken("gaji masuk", (0, 0, 0, 0), entity="O")]
            toks.extend(_split_entity_tokens(fmt_colloquial_idr(total, rng), "TOTAL", 0, 0, 0, 0))
            toks.append(ByteSpanToken("dari", (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(merchant.lower(), "MERCHANT", 0, 0, 0, 0))
            toks.append(ByteSpanToken("ke", (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(pay, "PAYMENT_METHOD", 0, 0, 0, 0))
            lines.append(toks)
            cashflow = "INCOME"
        else:
            wallet = rng.choice(["gopay", "ovo", "dana", "shopeepay"])
            merchant = f"topup {wallet}"
            category = "TRANSFER_INTERNAL"
            cashflow = "TRANSFER_TOPUP"
            sub = rng.choice([100000, 200000, 250000, 500000])
            admin = rng.choice([1000, 1500, 2000])
            total = sub + admin
            pay = rng.choice(["bca", "mandiri", "bri"])
            toks = [ByteSpanToken("isi", (0, 0, 0, 0), entity="O")]
            toks.extend(_split_entity_tokens(merchant, "MERCHANT", 0, 0, 0, 0))
            toks.extend(_split_entity_tokens(fmt_colloquial_idr(sub, rng), "TOTAL", 0, 0, 0, 0))
            toks.append(ByteSpanToken("dari", (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(pay, "PAYMENT_METHOD", 0, 0, 0, 0))
            toks.append(ByteSpanToken("admin", (0, 0, 0, 0), entity="O"))
            toks.extend(_split_entity_tokens(fmt_colloquial_idr(admin, rng), "TAX_ADMIN", 0, 0, 0, 0))
            lines.append(toks)

    elif style == "notification":
        app_name, pay_method, _ = rng.choice(DIGITAL_BANKS)
        merchant, category = rng.choice(RESTO_MERCHANTS + TRANSFER_RECIPIENTS)
        total = rng.choice([28000, 45000, 67500, 125000, 310000])
        cashflow = "EXPENSE"
        toks = _split_entity_tokens(f"Notifikasi {app_name}: Pembayaran", "O", 0, 0, 0, 0)
        toks.extend(_split_entity_tokens(f"QRIS {pay_method}", "PAYMENT_METHOD", 0, 0, 0, 0))
        toks.extend(_split_entity_tokens(fmt_idr(total, rng, with_rp=True), "TOTAL", 0, 0, 0, 0))
        toks.append(ByteSpanToken("ke", (0, 0, 0, 0), entity="O"))
        toks.extend(_split_entity_tokens(merchant, "MERCHANT", 0, 0, 0, 0))
        toks.append(ByteSpanToken("pada", (0, 0, 0, 0), entity="O"))
        toks.extend(_split_entity_tokens(d_str, "DATE", 0, 0, 0, 0))
        toks.extend(_split_entity_tokens(t_str, "TIME", 0, 0, 0, 0))
        toks.append(ByteSpanToken("berhasil.", (0, 0, 0, 0), entity="O"))
        lines.append(toks)

    else:  # chat_list (multi-line WhatsApp shopping list without explicit Total!)
        merchant = rng.choice(["Pasar Pagi", "Warung Sayur", "Toko Kelontong"] if not ood else ["Pasar Kranggan", "Warung Mbak Yanti"])
        category = "BELANJA_DAPUR"
        cashflow = "EXPENSE"
        catalog = OOD_GROCERY_ITEMS if ood else GROCERY_ITEMS
        chosen = rng.sample(catalog, k=rng.randint(2, 4))

        hdr = _split_entity_tokens("Belanja di", "O", 0, 0, 0, 0)
        hdr.extend(_split_entity_tokens(merchant, "MERCHANT", 0, 0, 0, 0))
        if rel_date_choice:
            hdr.extend(_split_entity_tokens(rel_date_choice, "DATE", 0, 0, 0, 0))
        lines.append(hdr)

        total = 0
        for idx, (iname, price) in enumerate(chosen, start=1):
            qty = rng.choice([1, 2])
            lt = price * qty
            total += lt
            row = [ByteSpanToken(f"{idx}.", (0, 0, 0, 0), entity="O")]
            row.extend(_split_entity_tokens(iname.lower(), "ITEM_NAME", 0, 0, 0, 0))
            if qty > 1:
                row.extend(_split_entity_tokens(f"{qty}x", "ITEM_QTY", 0, 0, 0, 0))
            row.extend(_split_entity_tokens(fmt_colloquial_idr(lt, rng), "ITEM_TOTAL_PRICE", 0, 0, 0, 0))
            lines.append(row)

    encoded = encode_lines_to_bytes(
        lines,
        doc_type="USER_TEXT",
        cashflow_type=cashflow,
        category=category,
        include_labels=True,
    )
    return SyntheticReceiptRecord(
        encoded=encoded,
        doc_type="USER_TEXT",
        cashflow_type=cashflow,
        category=category,
        expected_total=total,
        expected_date_iso=d_iso,
        expected_merchant=merchant,
        is_ood=ood,
    )


def generate_multimodal_dataset(
    num_samples: int = 65000,
    seed: int = 42,
    ood: bool = False,
    noisy: bool = True,
) -> List[SyntheticReceiptRecord]:
    """Generate balanced dataset (25:25:15 ratio for Physical, Digital Screenshot, User Text)."""
    rng = random.Random(seed)
    records: List[SyntheticReceiptRecord] = []
    for _ in range(num_samples):
        r = rng.random()
        if r < (25.0 / 65.0):
            rec = generate_physical_receipt(rng, ood=ood, noisy=noisy)
        elif r < (50.0 / 65.0):
            rec = generate_digital_screenshot(rng, ood=ood, noisy=noisy)
        else:
            rec = generate_user_text_sample(rng, ood=ood)
        records.append(rec)
    return records


class ReceiptByteDataset(Dataset):
    """PyTorch Dataset wrapping EncodedByteSamples with optional 15% Layout Dropout."""

    def __init__(
        self,
        samples: Sequence[EncodedByteSample],
        layout_dropout: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.layout_dropout = layout_dropout
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        s = self.samples[idx]
        coords = s.coords
        if self.layout_dropout > 0.0 and s.doc_type_id != 2:  # Only drop layout on OCR samples
            coords = apply_layout_dropout(coords, self.rng, dropout_prob=self.layout_dropout)
        return {
            "byte_ids": s.byte_ids,
            "coords": coords,
            "attention_mask": s.attention_mask,
            "bio_labels": s.bio_labels,
            "doc_type_id": s.doc_type_id if s.doc_type_id is not None else 0,
            "cashflow_type_id": s.cashflow_type_id if s.cashflow_type_id is not None else 0,
            "category_id": s.category_id if s.category_id is not None else 0,
        }


def collate_byte_batch(batch: Sequence[Dict[str, object]], max_len: int = 2048) -> Dict[str, torch.Tensor]:
    """Pad variable-length byte sequences in a batch to the smallest multiple of 16."""
    raw_max = max(len(item["byte_ids"]) for item in batch)  # type: ignore[arg-type]
    target_len = pad_length_to_multiple(raw_max, PAD_MULTIPLE, max_len)

    bsz = len(batch)
    byte_ids = torch.full((bsz, target_len), PAD_ID, dtype=torch.long)
    coords = torch.zeros((bsz, target_len, 6), dtype=torch.long)
    attention_mask = torch.zeros((bsz, target_len), dtype=torch.long)
    bio_labels = torch.full((bsz, target_len), -100, dtype=torch.long)
    doc_types = torch.zeros(bsz, dtype=torch.long)
    cashflows = torch.zeros(bsz, dtype=torch.long)
    categories = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        b_list: List[int] = item["byte_ids"]  # type: ignore[assignment]
        c_list: List[Tuple[int, int, int, int, int, int]] = item["coords"]  # type: ignore[assignment]
        m_list: List[int] = item["attention_mask"]  # type: ignore[assignment]
        l_list: Optional[List[int]] = item["bio_labels"]  # type: ignore[assignment]

        n = min(len(b_list), target_len)
        byte_ids[i, :n] = torch.tensor(b_list[:n], dtype=torch.long)
        coords[i, :n] = torch.tensor(c_list[:n], dtype=torch.long)
        attention_mask[i, :n] = torch.tensor(m_list[:n], dtype=torch.long)
        if l_list is not None:
            bio_labels[i, :n] = torch.tensor(l_list[:n], dtype=torch.long)
        doc_types[i] = int(item["doc_type_id"])  # type: ignore[arg-type]
        cashflows[i] = int(item["cashflow_type_id"])  # type: ignore[arg-type]
        categories[i] = int(item["category_id"])  # type: ignore[arg-type]

    return {
        "byte_ids": byte_ids,
        "coords": coords,
        "attention_mask": attention_mask,
        "bio_labels": bio_labels,
        "doc_type_ids": doc_types,
        "cashflow_type_ids": cashflows,
        "category_ids": categories,
    }
