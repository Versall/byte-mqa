package com.cia.keuangan.stage2

import java.time.LocalDate
import java.time.format.DateTimeFormatter
import kotlin.math.roundToLong

/**
 * Indonesian Rupiah (formal, OCR-noisy, & colloquial rb/k/jt) + Formal/Relative Date normalizer.
 * Mirrors `ml/keuangan_ml/stage2/validator_formatter.py` 1-to-1.
 */
object IndonesianNormalizer {
    private val ID_MONTHS = mapOf(
        "jan" to 1, "januari" to 1,
        "feb" to 2, "februari" to 2, "peb" to 2,
        "mar" to 3, "maret" to 3,
        "apr" to 4, "april" to 4,
        "mei" to 5, "may" to 5,
        "jun" to 6, "juni" to 6,
        "jul" to 7, "juli" to 7,
        "agu" to 8, "agt" to 8, "agustus" to 8, "aug" to 8,
        "sep" to 9, "sept" to 9, "september" to 9,
        "okt" to 10, "oktober" to 10, "oct" to 10,
        "nov" to 11, "november" to 11,
        "des" to 12, "desember" to 12, "dec" to 12
    )

    private val PREFIX_CURRENCY = Regex("^(?:rp\\.?|pp\\.?|idr)\\s*", RegexOption.IGNORE_CASE)
    private val COLLOQUIAL_JT = Regex("^(\\d+(?:[.,]\\d+)?)\\s*(?:jt|juta)\\b")
    private val COLLOQUIAL_RB = Regex("^(\\d+(?:[.,]\\d+)?)\\s*(?:rb|ribu|k)\\b")
    private val TRAILING_CENTS = Regex("[.,]00$")
    private val NON_DIGITS = Regex("[^\\d]")
    private val QTY_NUMBER = Regex("(\\d+(?:[.,]\\d+)?)")
    private val DAYS_AGO = Regex("(\\d+)\\s*hari\\s*(?:yang\\s*)?lalu")
    private val ISO_DATE = Regex("\\b(20\\d{2})[-/](\\d{1,2})[-/](\\d{1,2})\\b")
    private val DMY_DATE = Regex("\\b(\\d{1,2})[-/.](\\d{1,2})[-/.](\\d{2,4})\\b")
    private val INDO_TEXT_DATE = Regex("\\b(\\d{1,2})\\s+([a-zA-Z]+)\\s+(\\d{2,4})\\b")
    private val TIME_PATTERN = Regex("\\b(\\d{1,2})[:.](\\d{2})\\b")

    private val ISO_FMT: DateTimeFormatter = DateTimeFormatter.ISO_LOCAL_DATE

    fun repairOcrDigits(raw: String): String {
        val sb = StringBuilder(raw.length)
        for (ch in raw) {
            sb.append(
                when (ch) {
                    'O', 'o', 'D' -> '0'
                    'l', 'I' -> '1'
                    'S' -> '5'
                    'B' -> '8'
                    else -> ch
                }
            )
        }
        return sb.toString()
    }

    fun parseIdrAmount(raw: String?, isOcr: Boolean = true): Long? {
        if (raw.isNullOrBlank()) return null
        var s = PREFIX_CURRENCY.replace(raw.trim().lowercase(), "")
            .replace(",-", "")
            .replace(".-", "")
            .trim()
        val isNeg = s.startsWith("-")
        s = s.trimStart('+', '-').trim()

        // Colloquial Indonesian multipliers ("1.5jt", "36rb", "45k")
        COLLOQUIAL_JT.find(s)?.let { m ->
            val num = m.groupValues[1].replace(",", ".").toDoubleOrNull() ?: return null
            val out = (num * 1_000_000.0).roundToLong()
            return if (isNeg) -out else out
        }
        COLLOQUIAL_RB.find(s)?.let { m ->
            val num = m.groupValues[1].replace(",", ".").toDoubleOrNull() ?: return null
            val out = (num * 1_000.0).roundToLong()
            return if (isNeg) -out else out
        }

        // Formal / OCR numeric amount
        var cleaned = if (isOcr) repairOcrDigits(raw.trim()) else raw.trim()
        cleaned = PREFIX_CURRENCY.replace(cleaned, "")
            .replace(",-", "")
            .replace(".-", "")
            .trimStart('+', '-')
            .trim()
        cleaned = TRAILING_CENTS.replace(cleaned, "")
        val digits = NON_DIGITS.replace(cleaned, "")
        if (digits.isEmpty()) return null
        val out = digits.toLongOrNull() ?: return null
        return if (isNeg) -out else out
    }

    fun parseQty(raw: String?): Double {
        if (raw.isNullOrBlank()) return 1.0
        val m = QTY_NUMBER.find(repairOcrDigits(raw)) ?: return 1.0
        val parsed = m.groupValues[1].replace(",", ".").toDoubleOrNull() ?: 1.0
        return if (parsed > 0.0) parsed else 1.0
    }

    /**
     * Resolves formal & relative Indonesian dates to ISO YYYY-MM-DD.
     * Returns Pair(isoDate, wasInferredDefault).
     */
    fun resolveIndonesianDate(
        raw: String?,
        referenceDate: LocalDate = LocalDate.now()
    ): Pair<String, Boolean> {
        if (raw.isNullOrBlank()) return referenceDate.format(ISO_FMT) to true

        val low = raw.trim().lowercase()
        if (low.contains("hari ini") || low.contains("barusan") || low.contains("tadi")) {
            return referenceDate.format(ISO_FMT) to false
        }
        if (low.contains("kemarin lusa") || low.contains("lusa lalu")) {
            return referenceDate.minusDays(2).format(ISO_FMT) to false
        }
        if (low.contains("kemarin")) {
            return referenceDate.minusDays(1).format(ISO_FMT) to false
        }
        DAYS_AGO.find(low)?.let { m ->
            val days = m.groupValues[1].toLongOrNull() ?: 0L
            return referenceDate.minusDays(days).format(ISO_FMT) to false
        }

        val repaired = repairOcrDigits(raw.trim())
        ISO_DATE.find(repaired)?.let { m ->
            runCatching {
                LocalDate.of(m.groupValues[1].toInt(), m.groupValues[2].toInt(), m.groupValues[3].toInt())
            }.getOrNull()?.let { return it.format(ISO_FMT) to false }
        }

        DMY_DATE.find(repaired)?.let { m ->
            val d = m.groupValues[1].toInt()
            val mon = m.groupValues[2].toInt()
            var yr = m.groupValues[3].toInt()
            if (yr < 100) yr += 2000
            runCatching { LocalDate.of(yr, mon, d) }.getOrNull()?.let { return it.format(ISO_FMT) to false }
        }

        INDO_TEXT_DATE.find(raw.trim())?.let { m ->
            val d = m.groupValues[1].toInt()
            val mon = ID_MONTHS[m.groupValues[2].lowercase()]
            var yr = m.groupValues[3].toInt()
            if (yr < 100) yr += 2000
            if (mon != null) {
                runCatching { LocalDate.of(yr, mon, d) }.getOrNull()?.let { return it.format(ISO_FMT) to false }
            }
        }

        return referenceDate.format(ISO_FMT) to true
    }

    fun normalizeTime(raw: String?): String? {
        if (raw.isNullOrBlank()) return null
        val m = TIME_PATTERN.find(repairOcrDigits(raw)) ?: return null
        val hh = m.groupValues[1].toIntOrNull() ?: return null
        val mm = m.groupValues[2].toIntOrNull() ?: return null
        return if (hh in 0..23 && mm in 0..59) "%02d:%02d".format(hh, mm) else null
    }
}
