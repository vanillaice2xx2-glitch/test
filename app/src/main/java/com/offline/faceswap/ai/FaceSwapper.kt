package com.offline.faceswap.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * Runs inswapper_128.onnx, optional gfpgan_1.4.onnx enhancer, and optional BiSeNet face_parser.onnx
 * for precise inner-mouth / teeth / tongue preservation.
 */
class FaceSwapper(
    private val env: OrtEnvironment,
    swapperFile: File,
    enhancerFile: File? = null,
    parserFile: File? = null
) : AutoCloseable {

    private val swapSession: OrtSession
    private val targetInputName: String
    private val sourceInputName: String
    private val emap: FloatArray?
    private val swapSize = 128

    private val enhanceSession: OrtSession?
    private val enhanceInputName: String?
    private val enhanceSize = 512

    private val faceParser: FaceParser?

    private val mask128: FloatArray = buildEllipticalMask(swapSize)
    private val mask512: FloatArray = buildEllipticalMask(enhanceSize)
    private val fallbackMouthMask128: FloatArray = buildGeometricMouthMask(swapSize)
    private val fallbackMouthMask512: FloatArray = buildGeometricMouthMask(enhanceSize)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
            setIntraOpNumThreads(4)
        }
        swapSession = env.createSession(swapperFile.absolutePath, opts)
        val inputNames = swapSession.inputNames.toList()
        targetInputName = inputNames.firstOrNull { it.contains("target", ignoreCase = true) }
            ?: inputNames.getOrElse(0) { "target" }
        sourceInputName = inputNames.firstOrNull { it.contains("source", ignoreCase = true) }
            ?: inputNames.getOrElse(1) { "source" }

        emap = OnnxEmapExtractor.extractEmap(swapperFile)

        if (enhancerFile != null && enhancerFile.exists() && enhancerFile.length() > 1024L) {
            val enhOpts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                setIntraOpNumThreads(4)
            }
            enhanceSession = env.createSession(enhancerFile.absolutePath, enhOpts)
            enhanceInputName = enhanceSession.inputNames.first()
        } else {
            enhanceSession = null
            enhanceInputName = null
        }

        faceParser = if (parserFile != null && parserFile.exists() && parserFile.length() > 1024L) {
            FaceParser(env, parserFile, useNnapi = false)
        } else {
            null
        }
    }

    fun prepareSourceLatent(arcFaceEmbedding: FloatArray): FloatArray {
        val matrix = emap ?: return FaceRecognizer.l2Normalize(arcFaceEmbedding)
        val projected = FloatArray(512)
        for (col in 0 until 512) {
            var sum = 0f
            for (row in 0 until 512) {
                sum += arcFaceEmbedding[row] * matrix[row * 512 + col]
            }
            projected[col] = sum
        }
        return FaceRecognizer.l2Normalize(projected)
    }

    fun swapFaceOnFrame(
        targetFrame: Bitmap,
        targetLandmarks: FloatArray,
        sourceLatent: FloatArray,
        enableEnhancement: Boolean,
        preserveMouth: Boolean
    ): Bitmap {
        var step = "對齊目標臉部"
        try {
            val aligned = FaceAligner.alignFace(targetFrame, targetLandmarks, swapSize)
            val alignedTargetBmp = aligned.bitmap

            step = "InSwapper推論"
            val swapped128 = runSwapInference(alignedTargetBmp, sourceLatent)

            step = "複製輸出畫布"
            val outputBitmap = targetFrame.copy(Bitmap.Config.ARGB_8888, true)
            val canvas = Canvas(outputBitmap)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

            if (enableEnhancement && enhanceSession != null && enhanceInputName != null) {
                step = "對齊512增強畫布"
                val aligned512 = FaceAligner.alignFace(targetFrame, targetLandmarks, enhanceSize)
                val upscaled = Bitmap.createScaledBitmap(swapped128, enhanceSize, enhanceSize, true)
                swapped128.recycle()

                step = "GFPGAN清晰增強"
                val enhanced512 = runEnhanceInference(upscaled)
                upscaled.recycle()

                val finalMask = if (preserveMouth) {
                    step = "FaceParser口腔分割"
                    val mouthMask = faceParser?.computeMouthExclusionMask(aligned512.bitmap, enhanceSize)
                        ?: fallbackMouthMask512
                    combineMasks(mask512, mouthMask)
                } else {
                    mask512
                }

                step = "色彩融合與貼回(512)"
                matchColorAndApplyMask(enhanced512, aligned512.bitmap, finalMask)
                aligned512.bitmap.recycle()
                alignedTargetBmp.recycle()

                canvas.drawBitmap(enhanced512, aligned512.inverseMatrix, paint)
                enhanced512.recycle()
            } else {
                val finalMask = if (preserveMouth) {
                    step = "FaceParser口腔分割(128)"
                    val mouthMask = faceParser?.computeMouthExclusionMask(alignedTargetBmp, swapSize)
                        ?: fallbackMouthMask128
                    combineMasks(mask128, mouthMask)
                } else {
                    mask128
                }

                step = "色彩融合與貼回(128)"
                matchColorAndApplyMask(swapped128, alignedTargetBmp, finalMask)
                alignedTargetBmp.recycle()

                canvas.drawBitmap(swapped128, aligned.inverseMatrix, paint)
                swapped128.recycle()
            }

            return outputBitmap
        } catch (e: Throwable) {
            val loc = e.stackTrace.firstOrNull { it.className.startsWith("com.offline.faceswap") }
                ?.let { "${it.fileName}:${it.lineNumber}" } ?: ""
            throw IllegalStateException("[$step] ${e::class.java.simpleName} ($loc): ${e.message ?: "無訊息"}", e)
        }
    }

    private fun combineMasks(faceMask: FloatArray, mouthMask: FloatArray): FloatArray {
        return FloatArray(faceMask.size) { i -> faceMask[i] * mouthMask[i] }
    }

    private fun runSwapInference(alignedTarget: Bitmap, sourceLatent: FloatArray): Bitmap {
        val planeSize = swapSize * swapSize
        val pixels = IntArray(planeSize)
        alignedTarget.getPixels(pixels, 0, swapSize, 0, 0, swapSize, swapSize)

        val targetData = FloatArray(3 * planeSize)
        for (i in 0 until planeSize) {
            val px = pixels[i]
            targetData[i] = ((px ushr 16) and 0xFF) / 255.0f
            targetData[planeSize + i] = ((px ushr 8) and 0xFF) / 255.0f
            targetData[2 * planeSize + i] = (px and 0xFF) / 255.0f
        }

        val targetTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(targetData),
            longArrayOf(1, 3, swapSize.toLong(), swapSize.toLong())
        )
        val sourceTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(sourceLatent),
            longArrayOf(1, sourceLatent.size.toLong())
        )

        val outPixels = IntArray(planeSize)
        targetTensor.use { tTensor ->
            sourceTensor.use { sTensor ->
                val inputs = mapOf(
                    targetInputName to tTensor,
                    sourceInputName to sTensor
                )
                swapSession.run(inputs).use { results ->
                    val outTensor = results[0] as OnnxTensor
                    val fb = outTensor.floatBuffer
                    val outArr = FloatArray(fb.remaining())
                    fb.get(outArr)

                    for (i in 0 until planeSize) {
                        val r = (outArr[i].coerceIn(0f, 1f) * 255f).toInt()
                        val g = (outArr[planeSize + i].coerceIn(0f, 1f) * 255f).toInt()
                        val b = (outArr[2 * planeSize + i].coerceIn(0f, 1f) * 255f).toInt()
                        outPixels[i] = Color.argb(255, r, g, b)
                    }
                }
            }
        }

        return Bitmap.createBitmap(swapSize, swapSize, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, swapSize, 0, 0, swapSize, swapSize)
        }
    }

    private fun runEnhanceInference(face512: Bitmap): Bitmap {
        val session = enhanceSession ?: return face512
        val inputName = enhanceInputName ?: return face512

        val planeSize = enhanceSize * enhanceSize
        val pixels = IntArray(planeSize)
        face512.getPixels(pixels, 0, enhanceSize, 0, 0, enhanceSize, enhanceSize)

        val inputData = FloatArray(3 * planeSize)
        for (i in 0 until planeSize) {
            val px = pixels[i]
            inputData[i] = (((px ushr 16) and 0xFF) / 255.0f - 0.5f) / 0.5f
            inputData[planeSize + i] = (((px ushr 8) and 0xFF) / 255.0f - 0.5f) / 0.5f
            inputData[2 * planeSize + i] = ((px and 0xFF) / 255.0f - 0.5f) / 0.5f
        }

        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inputData),
            longArrayOf(1, 3, enhanceSize.toLong(), enhanceSize.toLong())
        )

        val outPixels = IntArray(planeSize)
        inputTensor.use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                val outTensor = results[0] as OnnxTensor
                val fb = outTensor.floatBuffer
                val outArr = FloatArray(fb.remaining())
                fb.get(outArr)

                for (i in 0 until planeSize) {
                    val r = ((outArr[i] * 0.5f + 0.5f).coerceIn(0f, 1f) * 255f).toInt()
                    val g = ((outArr[planeSize + i] * 0.5f + 0.5f).coerceIn(0f, 1f) * 255f).toInt()
                    val b = ((outArr[2 * planeSize + i] * 0.5f + 0.5f).coerceIn(0f, 1f) * 255f).toInt()
                    outPixels[i] = Color.argb(255, r, g, b)
                }
            }
        }

        return Bitmap.createBitmap(enhanceSize, enhanceSize, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, enhanceSize, 0, 0, enhanceSize, enhanceSize)
        }
    }

    private fun matchColorAndApplyMask(swapped: Bitmap, target: Bitmap, mask: FloatArray) {
        val w = swapped.width
        val h = swapped.height
        val total = w * h
        val sPix = IntArray(total)
        val tPix = IntArray(total)
        swapped.getPixels(sPix, 0, w, 0, 0, w, h)
        target.getPixels(tPix, 0, w, 0, 0, w, h)

        var sR = 0.0; var sG = 0.0; var sB = 0.0
        var tR = 0.0; var tG = 0.0; var tB = 0.0
        var count = 0

        val minCoord = (w * 0.25f).toInt()
        val maxCoord = (w * 0.75f).toInt()
        for (y in minCoord until maxCoord) {
            for (x in minCoord until maxCoord) {
                val idx = y * w + x
                val sp = sPix[idx]
                val tp = tPix[idx]
                sR += (sp ushr 16) and 0xFF
                sG += (sp ushr 8) and 0xFF
                sB += sp and 0xFF
                tR += (tp ushr 16) and 0xFF
                tG += (tp ushr 8) and 0xFF
                tB += tp and 0xFF
                count++
            }
        }

        val shiftR = if (count > 0) ((tR - sR) / count).toFloat() * 0.45f else 0f
        val shiftG = if (count > 0) ((tG - sG) / count).toFloat() * 0.45f else 0f
        val shiftB = if (count > 0) ((tB - sB) / count).toFloat() * 0.45f else 0f

        for (i in 0 until total) {
            val px = sPix[i]
            val r = (((px ushr 16) and 0xFF) + shiftR).toInt().coerceIn(0, 255)
            val g = (((px ushr 8) and 0xFF) + shiftG).toInt().coerceIn(0, 255)
            val b = ((px and 0xFF) + shiftB).toInt().coerceIn(0, 255)
            val a = (mask[i] * 255f).toInt().coerceIn(0, 255)
            sPix[i] = Color.argb(a, r, g, b)
        }

        swapped.setPixels(sPix, 0, w, 0, 0, w, h)
    }

    private fun buildEllipticalMask(size: Int): FloatArray {
        val mask = FloatArray(size * size)
        val cx = size * 0.5f
        val cy = size * 0.52f
        val rx = size * 0.39f
        val ry = size * 0.43f

        for (y in 0 until size) {
            for (x in 0 until size) {
                val nx = (x - cx) / rx
                val ny = (y - cy) / ry
                val dist = sqrt(nx * nx + ny * ny)
                val alpha = when {
                    dist <= 0.68f -> 1.0f
                    dist >= 1.0f -> 0.0f
                    else -> {
                        val t = (dist - 0.68f) / 0.32f
                        1.0f - (t * t * (3f - 2f * t))
                    }
                }
                mask[y * size + x] = alpha
            }
        }
        return mask
    }

    private fun buildGeometricMouthMask(size: Int): FloatArray {
        val mask = FloatArray(size * size)
        val cx = size * 0.50f
        val cy = size * (92.3f / 112.0f)
        val rx = size * 0.14f
        val ry = size * 0.075f

        for (y in 0 until size) {
            for (x in 0 until size) {
                val nx = (x - cx) / rx
                val ny = (y - cy) / ry
                val dist = sqrt(nx * nx + ny * ny)
                val alpha = when {
                    dist <= 0.45f -> 0.15f
                    dist >= 1.0f -> 1.0f
                    else -> {
                        val t = (dist - 0.45f) / 0.55f
                        0.15f + 0.85f * (t * t * (3f - 2f * t))
                    }
                }
                mask[y * size + x] = alpha
            }
        }
        return mask
    }

    override fun close() {
        swapSession.close()
        enhanceSession?.close()
        faceParser?.close()
    }
}
