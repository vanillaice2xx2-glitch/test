package com.offline.faceswap.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer

/**
 * BiSeNet Face Parsing ONNX runner (CelebAMask-HQ 19 classes).
 * Class 11 corresponds to the inner mouth cavity (teeth, tongue, open mouth).
 * Returns a [targetSize x targetSize] float mask where 0.0 = preserve original inner mouth
 * and 1.0 = apply swapped face, with soft feathering around the boundary.
 */
class FaceParser(
    private val env: OrtEnvironment,
    modelFile: File,
    useNnapi: Boolean = true
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String
    private val parseSize = 512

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

    fun computeMouthExclusionMask(alignedTargetFace: Bitmap, outputSize: Int): FloatArray {
        val scaledInput = if (alignedTargetFace.width != parseSize || alignedTargetFace.height != parseSize) {
            Bitmap.createScaledBitmap(alignedTargetFace, parseSize, parseSize, true)
        } else {
            alignedTargetFace
        }

        val planeSize = parseSize * parseSize
        val pixels = IntArray(planeSize)
        scaledInput.getPixels(pixels, 0, parseSize, 0, 0, parseSize, parseSize)
        if (scaledInput !== alignedTargetFace) scaledInput.recycle()

        // ImageNet mean/std normalization
        val inputData = FloatArray(3 * planeSize)
        for (i in 0 until planeSize) {
            val px = pixels[i]
            val r = ((px ushr 16) and 0xFF) / 255.0f
            val g = ((px ushr 8) and 0xFF) / 255.0f
            val b = (px and 0xFF) / 255.0f
            inputData[i] = (r - 0.485f) / 0.229f
            inputData[planeSize + i] = (g - 0.456f) / 0.224f
            inputData[2 * planeSize + i] = (b - 0.406f) / 0.225f
        }

        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inputData),
            longArrayOf(1, 3, parseSize.toLong(), parseSize.toLong())
        )

        val mask512 = FloatArray(planeSize) { 1.0f }
        inputTensor.use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                val outTensor = outputs[0] as OnnxTensor
                val shape = outTensor.info.shape // expected [1, 19, 512, 512]
                val numClasses = if (shape.size >= 2) shape[1].toInt() else 19
                val fb = outTensor.floatBuffer
                val logits = FloatArray(fb.remaining())
                fb.get(logits)

                if (logits.size >= numClasses * planeSize) {
                    for (i in 0 until planeSize) {
                        var bestClass = 0
                        var bestVal = Float.NEGATIVE_INFINITY
                        for (c in 0 until numClasses) {
                            val v = logits[c * planeSize + i]
                            if (v > bestVal) {
                                bestVal = v
                                bestClass = c
                            }
                        }
                        // Class 11 = inner mouth (open mouth / teeth / tongue)
                        if (bestClass == 11) {
                            mask512[i] = 0.0f
                        }
                    }
                }
            }
        }

        val feathered512 = featherMask(mask512, parseSize, passes = 3)
        if (outputSize == parseSize) return feathered512

        // Downsample / resample mask to outputSize
        val outMask = FloatArray(outputSize * outputSize)
        val scale = parseSize.toFloat() / outputSize
        for (y in 0 until outputSize) {
            val sy = (y * scale).toInt().coerceIn(0, parseSize - 1)
            for (x in 0 until outputSize) {
                val sx = (x * scale).toInt().coerceIn(0, parseSize - 1)
                outMask[y * outputSize + x] = feathered512[sy * parseSize + sx]
            }
        }
        return outMask
    }

    private fun featherMask(src: FloatArray, size: Int, passes: Int): FloatArray {
        var current = src
        var next = FloatArray(size * size)
        repeat(passes) {
            for (y in 0 until size) {
                for (x in 0 until size) {
                    var sum = 0f
                    var cnt = 0
                    for (dy in -1..1) {
                        val ny = y + dy
                        if (ny < 0 || ny >= size) continue
                        for (dx in -1..1) {
                            val nx = x + dx
                            if (nx < 0 || nx >= size) continue
                            sum += current[ny * size + nx]
                            cnt++
                        }
                    }
                    next[y * size + x] = sum / cnt
                }
            }
            val tmp = current
            current = next
            next = tmp
        }
        return current
    }

    override fun close() {
        session.close()
    }
}
