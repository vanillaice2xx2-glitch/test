package com.offline.faceswap.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * ArcFace ONNX face embedding extractor (e.g. w600k_r500.onnx).
 * Input: [1, 3, 112, 112] RGB normalized (pixel - 127.5) / 127.5
 * Output: 512-dim L2-normalized embedding vector.
 */
class FaceRecognizer(
    private val env: OrtEnvironment,
    modelFile: File,
    useNnapi: Boolean = true
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String
    private val inputSize = 112

    init {
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (useNnapi) {
                runCatching { addNnapi() }
            }
        }
        session = env.createSession(modelFile.absolutePath, opts)
        inputName = session.inputNames.first()
    }

    fun extractEmbedding(fullFrame: Bitmap, landmarks5: FloatArray): FloatArray {
        val aligned = FaceAligner.alignFace(fullFrame, landmarks5, inputSize)
        val bmp = aligned.bitmap
        val planeSize = inputSize * inputSize
        val pixels = IntArray(planeSize)
        bmp.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        bmp.recycle()

        val inputData = FloatArray(3 * planeSize)
        for (i in 0 until planeSize) {
            val px = pixels[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            inputData[i] = (r - 127.5f) / 127.5f
            inputData[planeSize + i] = (g - 127.5f) / 127.5f
            inputData[2 * planeSize + i] = (b - 127.5f) / 127.5f
        }

        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inputData),
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        )

        val rawEmbedding = inputTensor.use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                val outTensor = outputs[0] as OnnxTensor
                val fb = outTensor.floatBuffer
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                arr
            }
        }

        return l2Normalize(rawEmbedding)
    }

    companion object {
        fun l2Normalize(vec: FloatArray): FloatArray {
            var sumSq = 0f
            for (v in vec) sumSq += v * v
            val norm = sqrt(sumSq).coerceAtLeast(1e-8f)
            return FloatArray(vec.size) { i -> vec[i] / norm }
        }

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            val len = minOf(a.size, b.size)
            var dot = 0f
            for (i in 0 until len) dot += a[i] * b[i]
            return dot
        }
    }

    override fun close() {
        session.close()
    }
}
