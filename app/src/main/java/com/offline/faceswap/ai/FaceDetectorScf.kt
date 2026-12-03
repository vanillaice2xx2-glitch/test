package com.offline.faceswap.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class DetectedFace(
    val rect: RectF,
    val score: Float,
    val landmarks: FloatArray // 10 floats: (x0,y0)...(x4,y4)
)

/**
 * SCRFD ONNX face detector (e.g. det_10g.onnx / scrfd_10g_bnkps.onnx).
 * Input: [1, 3, 640, 640] RGB normalized (pixel - 127.5) / 128.0
 */
class FaceDetectorScf(
    private val env: OrtEnvironment,
    modelFile: File,
    useNnapi: Boolean = true
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String
    private val inputSize = 640
    private val strides = intArrayOf(8, 16, 32)
    private val numAnchors = 2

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

    fun detect(
        bitmap: Bitmap,
        scoreThreshold: Float = 0.45f,
        iouThreshold: Float = 0.40f
    ): List<DetectedFace> {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val scale = min(inputSize.toFloat() / srcW, inputSize.toFloat() / srcH)
        val newW = (srcW * scale).toInt().coerceAtLeast(1)
        val newH = (srcH * scale).toInt().coerceAtLeast(1)

        val resized = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
        val letterbox = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letterbox)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(resized, 0f, 0f, null)
        if (resized !== bitmap) resized.recycle()

        val pixels = IntArray(inputSize * inputSize)
        letterbox.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        letterbox.recycle()

        val planeSize = inputSize * inputSize
        val inputData = FloatArray(3 * planeSize)
        for (i in 0 until planeSize) {
            val px = pixels[i]
            val r = ((px ushr 16) and 0xFF)
            val g = ((px ushr 8) and 0xFF)
            val b = (px and 0xFF)
            inputData[i] = (r - 127.5f) / 128.0f
            inputData[planeSize + i] = (g - 127.5f) / 128.0f
            inputData[2 * planeSize + i] = (b - 127.5f) / 128.0f
        }

        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inputData),
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        )

        val candidates = mutableListOf<DetectedFace>()
        inputTensor.use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                val fmc = strides.size
                // SCRFD outputs: [score_s8, score_s16, score_s32, bbox_s8, bbox_s16, bbox_s32, kps_s8, kps_s16, kps_s32]
                if (outputs.size() < fmc * 3) return emptyList()

                for (idx in strides.indices) {
                    val stride = strides[idx]
                    val scoreTensor = outputs[idx] as OnnxTensor
                    val bboxTensor = outputs[idx + fmc] as OnnxTensor
                    val kpsTensor = outputs[idx + fmc * 2] as OnnxTensor

                    val scores = readFloatArray(scoreTensor)
                    val bboxes = readFloatArray(bboxTensor)
                    val kps = readFloatArray(kpsTensor)

                    val gridW = inputSize / stride
                    val gridH = inputSize / stride
                    val totalAnchors = gridH * gridW * numAnchors

                    val count = min(scores.size, totalAnchors)
                    for (a in 0 until count) {
                        val score = scores[a]
                        if (score < scoreThreshold) continue

                        val cellIdx = a / numAnchors
                        val gx = (cellIdx % gridW) * stride.toFloat()
                        val gy = (cellIdx / gridW) * stride.toFloat()

                        val bBase = a * 4
                        val x1 = (gx - bboxes[bBase] * stride) / scale
                        val y1 = (gy - bboxes[bBase + 1] * stride) / scale
                        val x2 = (gx + bboxes[bBase + 2] * stride) / scale
                        val y2 = (gy + bboxes[bBase + 3] * stride) / scale

                        val kBase = a * 10
                        val landmarks = FloatArray(10)
                        for (k in 0 until 5) {
                            landmarks[k * 2] = (gx + kps[kBase + k * 2] * stride) / scale
                            landmarks[k * 2 + 1] = (gy + kps[kBase + k * 2 + 1] * stride) / scale
                        }

                        candidates.add(
                            DetectedFace(
                                rect = RectF(
                                    x1.coerceIn(0f, srcW.toFloat()),
                                    y1.coerceIn(0f, srcH.toFloat()),
                                    x2.coerceIn(0f, srcW.toFloat()),
                                    y2.coerceIn(0f, srcH.toFloat())
                                ),
                                score = score,
                                landmarks = landmarks
                            )
                        )
                    }
                }
            }
        }

        return nms(candidates, iouThreshold)
    }

    private fun readFloatArray(tensor: OnnxTensor): FloatArray {
        val fb = tensor.floatBuffer
        val arr = FloatArray(fb.remaining())
        fb.get(arr)
        return arr
    }

    private fun nms(faces: List<DetectedFace>, iouThreshold: Float): List<DetectedFace> {
        if (faces.isEmpty()) return emptyList()
        val sorted = faces.sortedByDescending { it.score }
        val kept = mutableListOf<DetectedFace>()
        val suppressed = BooleanArray(sorted.size)

        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val current = sorted[i]
            kept.add(current)
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                if (iou(current.rect, sorted[j].rect) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val areaA = max(0f, a.width()) * max(0f, a.height())
        val areaB = max(0f, b.width()) * max(0f, b.height())
        val union = areaA + areaB - interArea
        return if (union > 1e-6f) interArea / union else 0f
    }

    override fun close() {
        session.close()
    }
}
