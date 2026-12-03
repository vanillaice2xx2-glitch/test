package com.offline.faceswap.ai

import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Kotlin ONNX protobuf scanner that extracts the [512, 512] float32 `emap`
 * initializer matrix embedded inside inswapper_128.onnx.
 */
object OnnxEmapExtractor {

    private const val EXPECTED_DIM = 512
    private const val EXPECTED_ELEMENTS = EXPECTED_DIM * EXPECTED_DIM

    fun extractEmap(onnxFile: File): FloatArray? {
        return runCatching {
            BufferedInputStream(FileInputStream(onnxFile), 1024 * 1024).use { stream ->
                val reader = ProtoStreamReader(stream)
                while (!reader.isEof()) {
                    val tag = reader.readVarint() ?: break
                    val fieldNumber = (tag ushr 3).toInt()
                    val wireType = (tag and 0x07L).toInt()
                    if (fieldNumber == 7 && wireType == 2) {
                        // ModelProto.graph (field 7)
                        val graphLen = reader.readVarint()?.toInt() ?: break
                        val emap = scanGraphForEmap(reader, graphLen)
                        if (emap != null) return@runCatching emap
                    } else {
                        reader.skipField(wireType)
                    }
                }
                null
            }
        }.getOrNull()
    }

    private fun scanGraphForEmap(reader: ProtoStreamReader, graphLen: Int): FloatArray? {
        val endOffset = reader.position + graphLen
        while (reader.position < endOffset) {
            val tag = reader.readVarint() ?: break
            val fieldNumber = (tag ushr 3).toInt()
            val wireType = (tag and 0x07L).toInt()
            if (fieldNumber == 5 && wireType == 2) {
                // GraphProto.initializer (field 5, TensorProto)
                val tensorLen = reader.readVarint()?.toInt() ?: break
                val emap = parseTensorIf512x512Float(reader, tensorLen)
                if (emap != null) return emap
            } else {
                reader.skipField(wireType)
            }
        }
        return null
    }

    private fun parseTensorIf512x512Float(reader: ProtoStreamReader, tensorLen: Int): FloatArray? {
        val endOffset = reader.position + tensorLen
        val dims = mutableListOf<Long>()
        var dataType = 0
        var rawBytes: ByteArray? = null
        var floatList: FloatArray? = null

        // Fast-skip if tensor is smaller than 512*512*4 bytes
        if (tensorLen < EXPECTED_ELEMENTS * 4) {
            reader.skipBytes(tensorLen.toLong())
            return null
        }

        while (reader.position < endOffset) {
            val tag = reader.readVarint() ?: break
            val fieldNumber = (tag ushr 3).toInt()
            val wireType = (tag and 0x07L).toInt()
            when {
                fieldNumber == 1 && wireType == 0 -> {
                    dims.add(reader.readVarint() ?: 0L)
                }
                fieldNumber == 1 && wireType == 2 -> {
                    val len = reader.readVarint()?.toInt() ?: 0
                    val endDims = reader.position + len
                    while (reader.position < endDims) {
                        dims.add(reader.readVarint() ?: 0L)
                    }
                }
                fieldNumber == 2 && wireType == 0 -> {
                    dataType = reader.readVarint()?.toInt() ?: 0
                }
                fieldNumber == 4 && wireType == 2 -> {
                    val len = reader.readVarint()?.toInt() ?: 0
                    if (len == EXPECTED_ELEMENTS * 4) {
                        val buf = reader.readBytes(len)
                        floatList = FloatArray(EXPECTED_ELEMENTS)
                        ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(floatList)
                    } else {
                        reader.skipBytes(len.toLong())
                    }
                }
                fieldNumber == 9 && wireType == 2 -> {
                    val len = reader.readVarint()?.toInt() ?: 0
                    if (len == EXPECTED_ELEMENTS * 4) {
                        rawBytes = reader.readBytes(len)
                    } else {
                        reader.skipBytes(len.toLong())
                    }
                }
                else -> reader.skipField(wireType)
            }
        }

        val is512x512 = dims.size == 2 && dims[0] == 512L && dims[1] == 512L
        if (!is512x512 || dataType != 1) return null

        if (floatList != null) return floatList
        if (rawBytes != null) {
            val result = FloatArray(EXPECTED_ELEMENTS)
            ByteBuffer.wrap(rawBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(result)
            return result
        }
        return null
    }

    private class ProtoStreamReader(private val input: BufferedInputStream) {
        var position: Long = 0L
            private set

        fun isEof(): Boolean {
            input.mark(1)
            val b = input.read()
            if (b == -1) return true
            input.reset()
            return false
        }

        fun readVarint(): Long? {
            var result = 0L
            var shift = 0
            while (shift < 64) {
                val b = input.read()
                if (b == -1) return null
                position++
                result = result or ((b.toLong() and 0x7FL) shl shift)
                if ((b and 0x80) == 0) return result
                shift += 7
            }
            return result
        }

        fun readBytes(count: Int): ByteArray {
            val buf = ByteArray(count)
            var offset = 0
            while (offset < count) {
                val r = input.read(buf, offset, count - offset)
                if (r <= 0) break
                offset += r
                position += r
            }
            return buf
        }

        fun skipBytes(count: Long) {
            var remaining = count
            while (remaining > 0) {
                val skipped = input.skip(remaining)
                if (skipped > 0) {
                    remaining -= skipped
                    position += skipped
                } else {
                    val b = input.read()
                    if (b == -1) break
                    remaining--
                    position++
                }
            }
        }

        fun skipField(wireType: Int) {
            when (wireType) {
                0 -> readVarint()
                1 -> skipBytes(8)
                2 -> {
                    val len = readVarint() ?: 0L
                    skipBytes(len)
                }
                5 -> skipBytes(4)
                else -> Unit
            }
        }
    }
}
