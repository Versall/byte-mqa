package com.cia.keuangan.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.LongBuffer
import kotlin.math.exp

@Serializable
data class LabelMetadata(
    val schema_version: String,
    val bio_labels: List<String>,
    val doc_types: List<String>,
    val cashflow_types: List<String>,
    val couple_categories: List<String>
)

data class Stage1RawPrediction(
    val bioPredIds: IntArray,
    val bioProbs: FloatArray,
    val docTypeProbs: FloatArray,
    val cashflowProbs: FloatArray,
    val categoryProbs: FloatArray,
    val inferenceTimeMs: Long
)

/**
 * Stage 1 On-Device Engine: Runs `keuangan_byte_mqa_int8.onnx` (~13.1 MB) in ONNX Runtime Mobile.
 * Zero KV cache (single bidirectional forward pass) + 100% dense MatMulInteger / XNNPACK execution.
 */
class KeuanganByteMqaOnnxEngine(context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val metadata: LabelMetadata

    init {
        val json = Json { ignoreUnknownKeys = true }
        val metaText = context.assets.open("label_metadata.json").bufferedReader().use { it.readText() }
        metadata = json.decodeFromString(metaText)

        // Copy model to cache file once if needed so OrtSession can memory-map it efficiently
        val modelFile = File(context.filesDir, MODEL_ASSET_NAME)
        if (!modelFile.exists()) {
            context.assets.open(MODEL_ASSET_NAME).use { input ->
                modelFile.outputStream().use { output -> input.copyTo(output) }
            }
        }

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelFile.absolutePath, opts)
    }

    fun predict(input: ByteModelInput): Stage1RawPrediction {
        val t0 = System.nanoTime()
        val l = input.seqLen.toLong()

        val byteTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(input.byteIds), longArrayOf(1, l))
        val coordTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(input.coords6d), longArrayOf(1, l, 6))
        val maskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(input.attentionMask), longArrayOf(1, l))

        try {
            val inputs = mapOf(
                "byte_ids" to byteTensor,
                "coords" to coordTensor,
                "attention_mask" to maskTensor
            )
            session.run(inputs).use { results ->
                @Suppress("UNCHECKED_CAST")
                val bioLogits3d = results[0].value as Array<Array<FloatArray>>
                @Suppress("UNCHECKED_CAST")
                val docLogits2d = results[1].value as Array<FloatArray>
                @Suppress("UNCHECKED_CAST")
                val cfLogits2d = results[2].value as Array<FloatArray>
                @Suppress("UNCHECKED_CAST")
                val catLogits2d = results[3].value as Array<FloatArray>

                val seqBio = bioLogits3d[0]
                val bioPredIds = IntArray(seqBio.size)
                val bioProbs = FloatArray(seqBio.size)
                for (i in seqBio.indices) {
                    val probs = softmax(seqBio[i])
                    var bestIdx = 0
                    var bestVal = probs[0]
                    for (c in 1 until probs.size) {
                        if (probs[c] > bestVal) {
                            bestVal = probs[c]
                            bestIdx = c
                        }
                    }
                    bioPredIds[i] = bestIdx
                    bioProbs[i] = bestVal
                }

                val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
                return Stage1RawPrediction(
                    bioPredIds = bioPredIds,
                    bioProbs = bioProbs,
                    docTypeProbs = softmax(docLogits2d[0]),
                    cashflowProbs = softmax(cfLogits2d[0]),
                    categoryProbs = softmax(catLogits2d[0]),
                    inferenceTimeMs = elapsedMs
                )
            }
        } finally {
            byteTensor.close()
            coordTensor.close()
            maskTensor.close()
        }
    }

    private fun softmax(logits: FloatArray): FloatArray {
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > maxVal) maxVal = v
        val exps = FloatArray(logits.size)
        var sum = 0.0
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).toDouble())
            exps[i] = e.toFloat()
            sum += e
        }
        val inv = (1.0 / sum.coerceAtLeast(1e-9)).toFloat()
        for (i in exps.indices) exps[i] *= inv
        return exps
    }

    fun close() {
        session.close()
    }

    companion object {
        const val MODEL_ASSET_NAME = "keuangan_byte_mqa_int8.onnx"
    }
}
