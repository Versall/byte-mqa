package com.cia.keuangan.ai

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.cia.keuangan.domain.OcrExtractionResult
import com.cia.keuangan.domain.OcrWordElement
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.tasks.await

/**
 * Stage 0: 100% On-Device OCR using Google ML Kit Text Recognition v2 (Mode Bundled ~4.5 MB).
 * Works completely offline from first install with zero cloud network calls.
 */
class MlKitBundledOcrEngine {
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    suspend fun extractFromBitmap(bitmap: Bitmap): OcrExtractionResult {
        val image = InputImage.fromBitmap(bitmap, 0)
        return runRecognition(image, bitmap.width, bitmap.height)
    }

    suspend fun extractFromUri(context: Context, uri: Uri): OcrExtractionResult {
        val image = InputImage.fromFilePath(context, uri)
        return runRecognition(image, image.width, image.height)
    }

    private suspend fun runRecognition(
        image: InputImage,
        imgWidth: Int,
        imgHeight: Int
    ): OcrExtractionResult {
        val visionText = recognizer.process(image).await()
        val words = mutableListOf<OcrWordElement>()

        for (block in visionText.textBlocks) {
            for (line in block.lines) {
                for (el in line.elements) {
                    val box = el.boundingBox ?: continue
                    val txt = el.text.trim()
                    if (txt.isEmpty()) continue
                    val conf = (el.confidence ?: line.confidence ?: 0.90f).coerceIn(0.0f, 1.0f)
                    words.add(
                        OcrWordElement(
                            text = txt,
                            left = box.left,
                            top = box.top,
                            right = box.right,
                            bottom = box.bottom,
                            confidence = conf
                        )
                    )
                }
            }
        }
        return OcrExtractionResult(
            words = words,
            imageWidth = imgWidth.coerceAtLeast(1),
            imageHeight = imgHeight.coerceAtLeast(1)
        )
    }

    fun close() {
        recognizer.close()
    }
}
