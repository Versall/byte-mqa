package com.cia.keuangan.ai

import com.cia.keuangan.domain.OcrExtractionResult
import com.cia.keuangan.domain.OcrWordElement
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Model-ready UTF-8 byte input tensors guaranteed to match Python `ml/keuangan_ml/schema.py` 1-to-1.
 * Zero external BPE tokenizer required (vocab = 264: 8 control tokens + 256 raw UTF-8 bytes).
 */
data class ByteModelInput(
    val byteIds: LongArray,         // [L] padded to multiple of 16
    val coords6d: LongArray,        // [L * 6] flattened (x0, y0, x1, y1, w, h) in 0..1000
    val ocrConfs: FloatArray,       // [L]
    val attentionMask: LongArray,   // [L] (1 = valid, 0 = pad)
    val seqLen: Int,
    val isPureUserText: Boolean
)

object SpatialLineSorterAndByteMapper {
    const val PAD_ID = 0L
    const val CLS_ID = 1L
    const val SEP_ID = 2L
    const val LINE_ID = 3L
    const val MASK_ID = 4L
    const val BYTE_OFFSET = 8L
    const val VOCAB_SIZE = 264
    const val MAX_BYTES = 2048
    const val PAD_MULTIPLE = 16

    /**
     * Stage 0 (Image Path): Cluster Y-aligned OCR words into logical left-to-right lines,
     * normalize boxes to 1..1000, and map every UTF-8 byte to inherit its parent word box.
     */
    fun encodeOcrResult(result: OcrExtractionResult): ByteModelInput {
        val normWords = result.words.map { w ->
            val x0 = ((w.left.toFloat() / result.imageWidth) * 1000f).roundToInt().coerceIn(1, 1000)
            val y0 = ((w.top.toFloat() / result.imageHeight) * 1000f).roundToInt().coerceIn(1, 1000)
            val x1 = ((w.right.toFloat() / result.imageWidth) * 1000f).roundToInt().coerceIn(x0, 1000)
            val y1 = ((w.bottom.toFloat() / result.imageHeight) * 1000f).roundToInt().coerceIn(y0, 1000)
            OcrWordElement(w.text, x0, y0, x1, y1, w.confidence)
        }
        val lines = clusterWordsIntoSpatialLines(normWords)
        return encodeLinesToBytes(lines, isPureUserText = false)
    }

    /**
     * Stage 0 Bypass (Direct User Text Path): Encodes casual quick-entry text or pasted chat/notifications
     * directly to UTF-8 bytes with coords = 0 ([NO_LAYOUT]) and ocrConfidence = 1.0f.
     */
    fun encodePureUserText(rawText: String): ByteModelInput {
        val textLines = rawText
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .split("\n")
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .map { line -> listOf(OcrWordElement(line, 0, 0, 0, 0, 1.0f)) }

        return encodeLinesToBytes(
            if (textLines.isEmpty()) listOf(listOf(OcrWordElement("", 0, 0, 0, 0, 1.0f))) else textLines,
            isPureUserText = true
        )
    }

    fun clusterWordsIntoSpatialLines(words: List<OcrWordElement>): List<List<OcrWordElement>> {
        if (words.isEmpty()) return emptyList()
        val sorted = words.sortedWith(compareBy<OcrWordElement> { (it.top + it.bottom) / 2f }.thenBy { it.left })

        val lines = mutableListOf<MutableList<OcrWordElement>>()
        val yCenters = mutableListOf<Float>()
        val heights = mutableListOf<Float>()

        for (w in sorted) {
            val yc = (w.top + w.bottom) / 2f
            val h = max(8f, (w.bottom - w.top).toFloat())
            var placed = false
            for (i in lines.indices.reversed()) {
                val tol = max(10f, 0.45f * max(h, heights[i]))
                if (abs(yc - yCenters[i]) <= tol) {
                    lines[i].add(w)
                    val n = lines[i].size
                    yCenters[i] = (yCenters[i] * (n - 1) + yc) / n
                    heights[i] = (heights[i] * (n - 1) + h) / n
                    placed = true
                    break
                }
            }
            if (!placed) {
                lines.add(mutableListOf(w))
                yCenters.add(yc)
                heights.add(h)
            }
        }
        return lines.map { line -> line.sortedBy { it.left } }
    }

    private fun encodeLinesToBytes(
        lines: List<List<OcrWordElement>>,
        isPureUserText: Boolean
    ): ByteModelInput {
        val byteIds = ArrayList<Long>(512)
        val coords = ArrayList<Long>(512 * 6)
        val confs = ArrayList<Float>(512)

        fun appendToken(tid: Long, x0: Int, y0: Int, x1: Int, y1: Int, conf: Float) {
            byteIds.add(tid)
            if (x0 == 0 && y0 == 0 && x1 == 0 && y1 == 0) {
                repeat(6) { coords.add(0L) }
            } else {
                val cx0 = x0.coerceIn(1, 1000)
                val cy0 = y0.coerceIn(1, 1000)
                val cx1 = max(cx0, x1).coerceIn(1, 1000)
                val cy1 = max(cy0, y1).coerceIn(1, 1000)
                val w = max(1, cx1 - cx0).coerceIn(1, 1000)
                val h = max(1, cy1 - cy0).coerceIn(1, 1000)
                coords.add(cx0.toLong())
                coords.add(cy0.toLong())
                coords.add(cx1.toLong())
                coords.add(cy1.toLong())
                coords.add(w.toLong())
                coords.add(h.toLong())
            }
            confs.add(conf.coerceIn(0f, 1f))
        }

        appendToken(CLS_ID, 0, 0, 0, 0, 1.0f)
        val spaceByteId = BYTE_OFFSET + ' '.code.toLong()

        for ((lineIdx, line) in lines.withIndex()) {
            if (lineIdx > 0) {
                if (byteIds.size >= MAX_BYTES - 1) break
                appendToken(LINE_ID, 0, 0, 0, 0, 1.0f)
            }
            for ((tokIdx, tok) in line.withIndex()) {
                if (tok.text.isEmpty()) continue
                if (tokIdx > 0 && !tok.text.startsWith(" ")) {
                    if (byteIds.size >= MAX_BYTES - 1) break
                    appendToken(spaceByteId, tok.left, tok.top, tok.right, tok.bottom, tok.confidence)
                }
                val utf8 = tok.text.toByteArray(Charsets.UTF_8)
                for (b in utf8) {
                    if (byteIds.size >= MAX_BYTES - 1) break
                    val unsigned = b.toInt() and 0xFF
                    appendToken(BYTE_OFFSET + unsigned.toLong(), tok.left, tok.top, tok.right, tok.bottom, tok.confidence)
                }
            }
        }

        if (byteIds.size < MAX_BYTES) {
            appendToken(SEP_ID, 0, 0, 0, 0, 1.0f)
        }

        val validLen = byteIds.size
        val targetLen = padLengthToMultiple(validLen)
        val mask = LongArray(targetLen) { idx -> if (idx < validLen) 1L else 0L }

        while (byteIds.size < targetLen) {
            appendToken(PAD_ID, 0, 0, 0, 0, 0.0f)
        }

        return ByteModelInput(
            byteIds = byteIds.toLongArray(),
            coords6d = coords.toLongArray(),
            ocrConfs = confs.toFloatArray(),
            attentionMask = mask,
            seqLen = targetLen,
            isPureUserText = isPureUserText
        )
    }

    private fun padLengthToMultiple(length: Int): Int {
        val clamped = min(max(length, PAD_MULTIPLE), MAX_BYTES)
        val rem = clamped % PAD_MULTIPLE
        return if (rem == 0) clamped else min(clamped + (PAD_MULTIPLE - rem), MAX_BYTES)
    }
}
