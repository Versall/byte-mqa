package com.cia.keuangan.stage2

import com.cia.keuangan.ai.ByteModelInput
import com.cia.keuangan.ai.LabelMetadata
import com.cia.keuangan.ai.SpatialLineSorterAndByteMapper
import com.cia.keuangan.ai.Stage1RawPrediction
import com.cia.keuangan.domain.CashflowType
import com.cia.keuangan.domain.CategoryField
import com.cia.keuangan.domain.ConfidenceField
import com.cia.keuangan.domain.DocType
import com.cia.keuangan.domain.LineItemDraft
import com.cia.keuangan.domain.MerchantField
import com.cia.keuangan.domain.MerchantRule
import com.cia.keuangan.domain.SummaryAmounts
import com.cia.keuangan.domain.TransactionDraft
import com.cia.keuangan.domain.ValidationWarning
import com.cia.keuangan.domain.ValidationWarningCode
import java.io.ByteArrayOutputStream
import java.time.LocalDate
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToLong
import kotlin.math.sqrt

data class ExtractedSpan(
    val entity: String,
    val text: String,
    val lineIdx: Int,
    val confidence: Float
)

/**
 * Stage 2 Engine (Pure Kotlin, < 5 ms):
 *  - Byte-Span Aggregator (UTF-8 safe, handles glued OCR/text spans like "Rp36rb" & "ROTI18.500")
 *  - 1-line & 2-line Line-Item Grouper + Automatic Total Inference for chat lists
 *  - Couple Merchant Memory Matcher
 *  - Math Validator + Low-Confidence & Couple Duplicate Fingerprinter
 */
class Stage2ValidatorAndFormatter {

    fun buildTransactionDraft(
        input: ByteModelInput,
        prediction: Stage1RawPrediction,
        metadata: LabelMetadata,
        merchantRules: List<MerchantRule> = emptyList(),
        existingFingerprints: Set<String> = emptySet(),
        referenceDate: LocalDate = LocalDate.now()
    ): TransactionDraft {
        val docIdx = argMax(prediction.docTypeProbs)
        val cfIdx = argMax(prediction.cashflowProbs)
        val catIdx = argMax(prediction.categoryProbs)

        val docType = runCatching { DocType.valueOf(metadata.doc_types[docIdx]) }.getOrDefault(
            if (input.isPureUserText) DocType.USER_TEXT else DocType.PHYSICAL_RECEIPT
        )
        val cashflow = runCatching { CashflowType.valueOf(metadata.cashflow_types[cfIdx]) }.getOrDefault(CashflowType.EXPENSE)
        val modelCategory = metadata.couple_categories.getOrElse(catIdx) { "MAKAN_JAJAN" }
        val isOcr = docType != DocType.USER_TEXT && !input.isPureUserText

        val spans = aggregateByteSpans(input, prediction, metadata.bio_labels)
        fun firstSpan(ent: String) = spans.firstOrNull { it.entity == ent }
        fun lastSpan(ent: String) = spans.lastOrNull { it.entity == ent }

        // 1. Merchant & Couple Merchant Memory
        val mSpan = firstSpan("MERCHANT")
        val rawMerchant = mSpan?.text.orEmpty()
        var normMerchant = if (rawMerchant == rawMerchant.lowercase() && rawMerchant.isNotEmpty()) {
            rawMerchant.split(" ").joinToString(" ") { w -> w.replaceFirstChar { it.uppercase() } }
        } else rawMerchant
        var merchantConf = mSpan?.confidence ?: 0.0f
        var matchedMemory = false
        var finalCategory = modelCategory
        var categorySource = "MODEL"
        var categoryConf = prediction.categoryProbs.getOrElse(catIdx) { 0.0f }

        val lowMerchant = rawMerchant.lowercase()
        val matchedRule = merchantRules.firstOrNull { it.ocrPattern.isNotBlank() && lowMerchant.contains(it.ocrPattern.lowercase()) }
        if (matchedRule != null) {
            normMerchant = matchedRule.cleanName
            finalCategory = matchedRule.defaultCategory
            categorySource = "COUPLE_MEMORY"
            matchedMemory = true
            merchantConf = max(merchantConf, 0.95f)
            categoryConf = max(categoryConf, 0.95f)
        }

        // 2. Date & Time
        val dSpan = firstSpan("DATE")
        val (dateIso, dateInferred) = IndonesianNormalizer.resolveIndonesianDate(dSpan?.text, referenceDate)
        val dateConf = if (dateInferred) 0.75f else (dSpan?.confidence ?: 0.75f)
        val tSpan = firstSpan("TIME")
        val timeNorm = IndonesianNormalizer.normalizeTime(tSpan?.text)
        val timeConf = tSpan?.confidence ?: 1.0f

        // 3. Payment Method
        val pmSpan = firstSpan("PAYMENT_METHOD")
        val paymentMethod = pmSpan?.text?.uppercase() ?: "LAINNYA"
        val pmConf = pmSpan?.confidence ?: 0.75f

        // 4. Line Items & Summary Amounts
        val items = buildLineItems(spans, isOcr).toMutableList()
        val subSpan = lastSpan("SUBTOTAL")
        val discSpan = lastSpan("DISCOUNT")
        val taxSpan = lastSpan("TAX_ADMIN")
        val totSpan = lastSpan("TOTAL")

        var subtotalVal = subSpan?.let { IndonesianNormalizer.parseIdrAmount(it.text, isOcr) }
        val discountVal = discSpan?.let { abs(IndonesianNormalizer.parseIdrAmount(it.text, isOcr) ?: 0L) } ?: 0L
        val taxVal = taxSpan?.let { abs(IndonesianNormalizer.parseIdrAmount(it.text, isOcr) ?: 0L) } ?: 0L
        var totalVal = totSpan?.let { IndonesianNormalizer.parseIdrAmount(it.text, isOcr) }

        val itemsSum = items.sumOf { it.totalHarga }
        if (totalVal == null && items.isNotEmpty()) {
            totalVal = max(0L, itemsSum - discountVal + taxVal)
        }
        if (subtotalVal == null) {
            subtotalVal = if (items.isNotEmpty()) itemsSum else max(0L, (totalVal ?: 0L) + discountVal - taxVal)
        }
        val finalTotal = totalVal ?: 0L
        val totalConf = totSpan?.confidence ?: if (items.isNotEmpty()) 0.85f else 0.0f

        // 5. Couple Duplicate Fingerprint
        val merchantPrefix = normMerchant.lowercase().replace(Regex("[^a-z0-9]"), "").take(12).ifEmpty { "unknown" }
        val fingerprint = "$dateIso|$finalTotal|$merchantPrefix"

        // 6. Validation Warnings for Preview Confirmation UI Highlights
        val warnings = mutableListOf<ValidationWarning>()
        if (normMerchant.isBlank() || merchantConf < 0.80f) {
            warnings.add(
                ValidationWarning(
                    code = ValidationWarningCode.LOW_CONFIDENCE,
                    targetField = "merchant",
                    severity = "WARNING",
                    message = "Nama merchant kurang jelas atau belum terbaca, mohon periksa."
                )
            )
        }
        if (finalTotal <= 0L || totalConf < 0.80f) {
            warnings.add(
                ValidationWarning(
                    code = ValidationWarningCode.LOW_CONFIDENCE,
                    targetField = "summary_amounts.total_akhir",
                    severity = "WARNING",
                    message = "Nominal total transaksi perlu dicek kembali."
                )
            )
        }
        if (dateInferred || dateConf < 0.80f) {
            warnings.add(
                ValidationWarning(
                    code = ValidationWarningCode.LOW_CONFIDENCE,
                    targetField = "tanggal",
                    severity = if (dateInferred) "INFO" else "WARNING",
                    message = if (dateInferred) {
                        "Tanggal otomatis diisi hari ini ($dateIso); ubah jika berbeda."
                    } else {
                        "Tanggal kurang jelas, mohon periksa."
                    }
                )
            )
        }

        for (i in items.indices) {
            val it = items[i]
            if (it.needsReview) {
                warnings.add(
                    ValidationWarning(
                        code = ValidationWarningCode.LOW_CONFIDENCE,
                        targetField = "items[$i].nama_item",
                        severity = "WARNING",
                        message = "Tulisan '${it.namaItem}' kurang jelas (${(it.confidence * 100).toInt()}%), mohon cek."
                    )
                )
            }
            val expectedRow = (it.qty * it.hargaSatuan).roundToLong() - it.diskonItem
            if (it.hargaSatuan > 0L && abs(expectedRow - it.totalHarga) > 100L) {
                items[i] = it.copy(needsReview = true)
                warnings.add(
                    ValidationWarning(
                        code = ValidationWarningCode.ITEM_CALC_MISMATCH,
                        targetField = "items[$i].total_harga",
                        severity = "WARNING",
                        message = "Selisih hitung pada '${it.namaItem}' (${it.qty} x ${it.hargaSatuan} != ${it.totalHarga})."
                    )
                )
            }
        }

        if (items.isNotEmpty()) {
            val expectedTotal = itemsSum - discountVal + taxVal
            if (abs(expectedTotal - finalTotal) > 100L) {
                warnings.add(
                    ValidationWarning(
                        code = ValidationWarningCode.MATH_TOTAL_MISMATCH,
                        targetField = "summary_amounts.total_akhir",
                        severity = "WARNING",
                        message = "Selisih total: hasil hitung item Rp $expectedTotal, terbaca Rp $finalTotal."
                    )
                )
            }
        }

        if (fingerprint in existingFingerprints) {
            warnings.add(
                ValidationWarning(
                    code = ValidationWarningCode.POSSIBLE_DUPLICATE,
                    targetField = "fingerprint_duplikat",
                    severity = "WARNING",
                    message = "Transaksi serupa (tanggal, nominal, merchant) sudah pernah dicatat pasangan."
                )
            )
        }

        return TransactionDraft(
            docType = docType,
            cashflowType = ConfidenceField(cashflow, prediction.cashflowProbs.getOrElse(cfIdx) { 1f }),
            merchant = MerchantField(rawMerchant, normMerchant, matchedMemory, merchantConf),
            tanggal = ConfidenceField(dateIso, dateConf),
            waktu = ConfidenceField(timeNorm, timeConf),
            kategori = CategoryField(finalCategory, categorySource, categoryConf),
            metodeBayar = ConfidenceField(paymentMethod, pmConf),
            summaryAmounts = SummaryAmounts(
                subtotal = ConfidenceField(subtotalVal, subSpan?.confidence ?: 0.90f),
                diskon = ConfidenceField(discountVal, discSpan?.confidence ?: 1.0f),
                pajakAdmin = ConfidenceField(taxVal, taxSpan?.confidence ?: 1.0f),
                totalAkhir = ConfidenceField(finalTotal, totalConf)
            ),
            items = items,
            fingerprintDuplikat = fingerprint,
            validationWarnings = warnings
        )
    }

    fun aggregateByteSpans(
        input: ByteModelInput,
        prediction: Stage1RawPrediction,
        bioLabels: List<String>
    ): List<ExtractedSpan> {
        val spans = mutableListOf<ExtractedSpan>()
        var curEntity: String? = null
        val curBytes = ByteArrayOutputStream()
        val curConfs = mutableListOf<Float>()
        var curLine = 0
        var lineIdx = 0

        fun flush() {
            val ent = curEntity
            if (ent != null && curBytes.size() > 0) {
                val txt = curBytes.toByteArray().toString(Charsets.UTF_8).trim()
                if (txt.isNotEmpty()) {
                    val avgConf = if (curConfs.isEmpty()) 0f else curConfs.sum() / curConfs.size
                    spans.add(ExtractedSpan(ent, txt, curLine, avgConf))
                }
            }
            curEntity = null
            curBytes.reset()
            curConfs.clear()
        }

        val len = minOf(input.seqLen, prediction.bioPredIds.size)
        for (i in 0 until len) {
            val mask = input.attentionMask[i]
            val bid = input.byteIds[i]
            if (mask == 0L || bid == SpatialLineSorterAndByteMapper.PAD_ID || bid == SpatialLineSorterAndByteMapper.SEP_ID) {
                flush()
                break
            }
            if (bid == SpatialLineSorterAndByteMapper.LINE_ID) {
                flush()
                lineIdx++
                continue
            }
            if (bid < SpatialLineSorterAndByteMapper.BYTE_OFFSET || bid >= SpatialLineSorterAndByteMapper.VOCAB_SIZE) {
                flush()
                continue
            }

            val lbl = bioLabels.getOrElse(prediction.bioPredIds[i]) { "O" }
            val combinedConf = sqrt(max(0f, input.ocrConfs[i]) * max(0f, prediction.bioProbs[i]))
            val rawByte = (bid - SpatialLineSorterAndByteMapper.BYTE_OFFSET).toInt()

            when {
                lbl == "O" -> flush()
                lbl.startsWith("B-") -> {
                    flush()
                    curEntity = lbl.substring(2)
                    curLine = lineIdx
                    curBytes.write(rawByte)
                    curConfs.add(combinedConf)
                }
                lbl.startsWith("I-") -> {
                    val ent = lbl.substring(2)
                    if (curEntity != ent) {
                        flush()
                        curEntity = ent
                        curLine = lineIdx
                    }
                    curBytes.write(rawByte)
                    curConfs.add(combinedConf)
                }
            }
        }
        flush()
        return spans
    }

    private fun buildLineItems(spans: List<ExtractedSpan>, isOcr: Boolean): List<LineItemDraft> {
        val itemEntities = setOf("ITEM_NAME", "ITEM_QTY", "ITEM_UNIT_PRICE", "ITEM_TOTAL_PRICE")
        val relevant = spans.filter { it.entity in itemEntities }
        if (relevant.isEmpty()) return emptyList()

        val result = mutableListOf<LineItemDraft>()
        var curName = "Item"
        var curQty = 1.0
        var curUnit: Long? = null
        var curTotal: Long? = null
        var curLine = -1
        val curConfs = mutableListOf<Float>()
        var active = false

        fun finalizeItem() {
            if (!active) return
            val tot = curTotal ?: curUnit?.let { (curQty * it).roundToLong() } ?: 0L
            val unit = curUnit ?: if (curQty > 0.0 && tot > 0L) (tot / curQty).roundToLong() else 0L
            val avgConf = if (curConfs.isEmpty()) 1.0f else curConfs.sum() / curConfs.size
            result.add(
                LineItemDraft(
                    namaItem = curName.ifBlank { "Item" },
                    qty = curQty,
                    hargaSatuan = unit,
                    diskonItem = 0L,
                    totalHarga = tot,
                    confidence = avgConf,
                    needsReview = avgConf < 0.80f
                )
            )
            active = false
            curName = "Item"
            curQty = 1.0
            curUnit = null
            curTotal = null
            curConfs.clear()
        }

        for (sp in relevant) {
            if (sp.entity == "ITEM_NAME") {
                finalizeItem()
                active = true
                curName = sp.text
                curLine = sp.lineIdx
                curConfs.add(sp.confidence)
            } else {
                if (!active) {
                    active = true
                    curLine = sp.lineIdx
                } else if (sp.lineIdx - curLine > 1 && curTotal != null) {
                    finalizeItem()
                    active = true
                    curLine = sp.lineIdx
                }
                curConfs.add(sp.confidence)
                when (sp.entity) {
                    "ITEM_QTY" -> curQty = IndonesianNormalizer.parseQty(sp.text)
                    "ITEM_UNIT_PRICE" -> curUnit = IndonesianNormalizer.parseIdrAmount(sp.text, isOcr)
                    "ITEM_TOTAL_PRICE" -> curTotal = IndonesianNormalizer.parseIdrAmount(sp.text, isOcr)
                }
            }
        }
        finalizeItem()
        return result
    }

    private fun argMax(arr: FloatArray): Int {
        var best = 0
        for (i in 1 until arr.size) if (arr[i] > arr[best]) best = i
        return best
    }
}
