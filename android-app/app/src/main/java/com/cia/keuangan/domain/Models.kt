package com.cia.keuangan.domain

import kotlinx.serialization.Serializable
import java.util.UUID

enum class DocType {
    PHYSICAL_RECEIPT,
    DIGITAL_SCREENSHOT,
    USER_TEXT,
    MANUAL
}

enum class CashflowType {
    EXPENSE,
    INCOME,
    TRANSFER_TOPUP
}

enum class CoupleCategory(val displayName: String) {
    MAKAN_JAJAN("Makan & Jajan"),
    BELANJA_DAPUR("Belanja Dapur"),
    RUMAH_TAGIHAN("Rumah & Tagihan"),
    TRANSPORTASI("Transportasi"),
    KESEHATAN_PERAWATAN("Kesehatan & Perawatan"),
    HIBURAN_KENCAN("Hiburan & Kencan"),
    BELANJA_PRIBADI("Belanja Pribadi"),
    KELUARGA_SOSIAL("Keluarga & Sosial"),
    BIAYA_ADMIN("Biaya Admin"),
    PEMASUKAN_GAJI("Pemasukan Gaji"),
    PEMASUKAN_LAIN("Pemasukan Lain"),
    TRANSFER_INTERNAL("Transfer / Top-Up")
}

@Serializable
data class ConfidenceField<T>(
    val value: T,
    val confidence: Float
)

@Serializable
data class MerchantField(
    val rawOcr: String,
    val normalized: String,
    val matchedFromMemory: Boolean,
    val confidence: Float
)

@Serializable
data class CategoryField(
    val value: String,
    val source: String, // "MODEL" or "COUPLE_MEMORY"
    val confidence: Float
)

@Serializable
data class SummaryAmounts(
    val subtotal: ConfidenceField<Long>,
    val diskon: ConfidenceField<Long>,
    val pajakAdmin: ConfidenceField<Long>,
    val totalAkhir: ConfidenceField<Long>
)

@Serializable
data class LineItemDraft(
    val id: String = UUID.randomUUID().toString(),
    val namaItem: String,
    val qty: Double = 1.0,
    val hargaSatuan: Long = 0L,
    val diskonItem: Long = 0L,
    val totalHarga: Long = 0L,
    val confidence: Float = 1.0f,
    val needsReview: Boolean = false
)

enum class ValidationWarningCode {
    LOW_CONFIDENCE,
    MATH_TOTAL_MISMATCH,
    ITEM_CALC_MISMATCH,
    POSSIBLE_DUPLICATE
}

@Serializable
data class ValidationWarning(
    val code: ValidationWarningCode,
    val targetField: String,
    val severity: String, // "WARNING" | "INFO"
    val message: String
)

@Serializable
data class TransactionDraft(
    val draftId: String = UUID.randomUUID().toString(),
    val docType: DocType,
    val cashflowType: ConfidenceField<CashflowType>,
    val merchant: MerchantField,
    val tanggal: ConfidenceField<String>, // ISO YYYY-MM-DD
    val waktu: ConfidenceField<String?>, // HH:mm or null
    val kategori: CategoryField,
    val metodeBayar: ConfidenceField<String>,
    val summaryAmounts: SummaryAmounts,
    val items: List<LineItemDraft>,
    val fingerprintDuplikat: String,
    val validationWarnings: List<ValidationWarning>,
    val catatan: String = ""
)

data class MerchantRule(
    val ocrPattern: String,
    val cleanName: String,
    val defaultCategory: String,
    val updatedBy: String = "Pasangan A",
    val updatedAt: String = ""
)

data class OcrWordElement(
    val text: String,
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
    val confidence: Float
)

data class OcrExtractionResult(
    val words: List<OcrWordElement>,
    val imageWidth: Int,
    val imageHeight: Int
)
