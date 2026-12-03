package com.offline.faceswap.video

import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.Image
import java.nio.ByteBuffer

/**
 * Converts MediaCodec YUV_420_888 Image frames into upright ARGB_8888 Bitmaps.
 */
object YuvToRgbConverter {

    fun imageToBitmap(image: Image, rotationDegrees: Int): Bitmap {
        val width = image.width
        val height = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuffer: ByteBuffer = yPlane.buffer
        val uBuffer: ByteBuffer = uPlane.buffer
        val vBuffer: ByteBuffer = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride

        val argb = IntArray(width * height)

        for (y in 0 until height) {
            val yRowOffset = y * yRowStride
            val uvRowOffset = (y shr 1) * uvRowStride
            val outRowOffset = y * width

            for (x in 0 until width) {
                val yIdx = yRowOffset + x * yPixelStride
                val uvIdx = uvRowOffset + (x shr 1) * uvPixelStride

                val yVal = (yBuffer.get(yIdx).toInt() and 0xFF) - 16
                val uVal = (uBuffer.get(uvIdx).toInt() and 0xFF) - 128
                val vVal = (vBuffer.get(uvIdx).toInt() and 0xFF) - 128

                val yScaled = if (yVal < 0) 0 else yVal * 1192
                var r = (yScaled + 1634 * vVal) shr 10
                var g = (yScaled - 833 * vVal - 400 * uVal) shr 10
                var b = (yScaled + 2066 * uVal) shr 10

                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255

                argb[outRowOffset + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val rawBitmap = Bitmap.createBitmap(argb, width, height, Bitmap.Config.ARGB_8888)
        if (rotationDegrees == 0) return rawBitmap

        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        val rotated = Bitmap.createBitmap(rawBitmap, 0, 0, width, height, matrix, true)
        if (rotated !== rawBitmap) rawBitmap.recycle()
        return rotated
    }
}
