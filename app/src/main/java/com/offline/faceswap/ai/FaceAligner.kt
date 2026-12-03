package com.offline.faceswap.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.hypot

/**
 * Computes 2D similarity transformation (rotation, uniform scale, translation)
 * from 5 detected facial landmarks to the standard InsightFace template.
 */
object FaceAligner {

    // Standard InsightFace 112x112 5-point landmarks:
    // Left eye, Right eye, Nose tip, Left mouth corner, Right mouth corner
    private val TEMPLATE_112 = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    data class AlignedResult(
        val bitmap: Bitmap,
        val forwardMatrix: Matrix,
        val inverseMatrix: Matrix
    )

    fun alignFace(source: Bitmap, landmarks5: FloatArray, targetSize: Int): AlignedResult {
        val scaleFactor = targetSize / 112.0f
        val dst = FloatArray(10) { i -> TEMPLATE_112[i] * scaleFactor }

        val forward = estimateSimilarityMatrix(landmarks5, dst)
        val inverse = Matrix()
        forward.invert(inverse)

        val aligned = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(aligned)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(source, forward, paint)

        return AlignedResult(
            bitmap = aligned,
            forwardMatrix = forward,
            inverseMatrix = inverse
        )
    }

    /**
     * Closed-form 2D similarity transform (Umeyama 4-DOF) mapping src (5 pts) -> dst (5 pts).
     */
    private fun estimateSimilarityMatrix(src: FloatArray, dst: FloatArray): Matrix {
        val n = 5
        var srcMeanX = 0f
        var srcMeanY = 0f
        var dstMeanX = 0f
        var dstMeanY = 0f
        for (i in 0 until n) {
            srcMeanX += src[i * 2]
            srcMeanY += src[i * 2 + 1]
            dstMeanX += dst[i * 2]
            dstMeanY += dst[i * 2 + 1]
        }
        srcMeanX /= n
        srcMeanY /= n
        dstMeanX /= n
        dstMeanY /= n

        var srcVar = 0f
        var a = 0f
        var b = 0f
        for (i in 0 until n) {
            val sx = src[i * 2] - srcMeanX
            val sy = src[i * 2 + 1] - srcMeanY
            val dx = dst[i * 2] - dstMeanX
            val dy = dst[i * 2 + 1] - dstMeanY
            srcVar += sx * sx + sy * sy
            a += dx * sx + dy * sy
            b += dy * sx - dx * sy
        }

        val scale = if (srcVar > 1e-6f) hypot(a, b) / srcVar else 1f
        val norm = hypot(a, b)
        val cosTheta = if (norm > 1e-6f) a / norm else 1f
        val sinTheta = if (norm > 1e-6f) b / norm else 0f

        val m00 = scale * cosTheta
        val m01 = -scale * sinTheta
        val m10 = scale * sinTheta
        val m11 = scale * cosTheta

        val tx = dstMeanX - (m00 * srcMeanX + m01 * srcMeanY)
        val ty = dstMeanY - (m10 * srcMeanX + m11 * srcMeanY)

        return Matrix().apply {
            setValues(
                floatArrayOf(
                    m00, m01, tx,
                    m10, m11, ty,
                    0f, 0f, 1f
                )
            )
        }
    }
}
