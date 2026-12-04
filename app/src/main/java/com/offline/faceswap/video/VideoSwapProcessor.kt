package com.offline.faceswap.video

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import com.offline.faceswap.ai.DetectedFace
import com.offline.faceswap.ai.FaceDetectorScf
import com.offline.faceswap.ai.FaceRecognizer
import com.offline.faceswap.ai.FaceSwapper
import com.offline.faceswap.model.ModelManager
import com.offline.faceswap.model.ModelType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.min

data class FaceCandidate(
    val id: Int,
    val thumbnail: Bitmap,
    val embedding: FloatArray,
    val rect: RectF
)

data class SwapProgress(
    val currentFrame: Int,
    val totalFrames: Int,
    val percentage: Float,
    val etaSeconds: Long,
    val statusText: String
)

class VideoSwapProcessor(
    private val context: Context,
    private val modelManager: ModelManager
) {

    suspend fun detectFacesInPhoto(photoUri: Uri): List<FaceCandidate> = withContext(Dispatchers.Default) {
        val bitmap = loadOrientedBitmap(photoUri, maxDim = 1280)
            ?: error("無法讀取來源照片")
        try {
            extractCandidates(bitmap)
        } finally {
            bitmap.recycle()
        }
    }

    suspend fun detectFacesInVideo(videoUri: Uri): List<FaceCandidate> = withContext(Dispatchers.Default) {
        val retriever = MediaMetadataRetriever()
        var frameBitmap: Bitmap? = null
        try {
            retriever.setDataSource(context, videoUri)
            val rawFrame = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: retriever.frameAtTime
                ?: error("無法讀取影片首幀畫面")
            frameBitmap = scaleDownToMax(rawFrame, 1280)
            if (frameBitmap !== rawFrame) rawFrame.recycle()
            extractCandidates(frameBitmap)
        } finally {
            frameBitmap?.recycle()
            runCatching { retriever.release() }
        }
    }

    private fun extractCandidates(bitmap: Bitmap): List<FaceCandidate> {
        val env = OrtEnvironment.getEnvironment()
        FaceDetectorScf(env, modelManager.getModelFile(ModelType.DETECTOR), useNnapi = false).use { detector ->
            FaceRecognizer(env, modelManager.getModelFile(ModelType.RECOGNIZER), useNnapi = false).use { recognizer ->
                val detected = detector.detect(bitmap)
                return detected.mapIndexed { index, face ->
                    val thumb = cropThumbnail(bitmap, face.rect)
                    val emb = recognizer.extractEmbedding(bitmap, face.landmarks)
                    FaceCandidate(
                        id = index,
                        thumbnail = thumb,
                        embedding = emb,
                        rect = face.rect
                    )
                }
            }
        }
    }

    suspend fun processVideo(
        videoUri: Uri,
        sourceEmbedding: FloatArray,
        targetVideoEmbedding: FloatArray,
        enableEnhancement: Boolean,
        preserveMouth: Boolean,
        outputFile: File,
        onProgress: (SwapProgress) -> Unit
    ): File = withContext(Dispatchers.Default) {
        var initStage = "準備環境"
        try {
            val env = OrtEnvironment.getEnvironment()
            val enhancerFile = if (enableEnhancement && modelManager.isEnhancerReady()) {
                modelManager.getModelFile(ModelType.ENHANCER)
            } else {
                null
            }
            val parserFile = if (preserveMouth && modelManager.isParserReady()) {
                modelManager.getModelFile(ModelType.PARSER)
            } else {
                null
            }

            onProgress(SwapProgress(0, 1, 0f, 0L, "正在載入 AI 模型..."))

            initStage = "載入人臉偵測模型"
            FaceDetectorScf(env, modelManager.getModelFile(ModelType.DETECTOR), useNnapi = false).use { detector ->
                initStage = "載入人臉特徵模型"
                FaceRecognizer(env, modelManager.getModelFile(ModelType.RECOGNIZER), useNnapi = false).use { recognizer ->
                    initStage = "載入換臉/增強/分割模型"
                    FaceSwapper(
                        env = env,
                        swapperFile = modelManager.getModelFile(ModelType.SWAPPER),
                        enhancerFile = enhancerFile,
                        parserFile = parserFile
                    ).use { swapper ->
                        initStage = "計算來源特徵"
                        val sourceLatent = swapper.prepareSourceLatent(sourceEmbedding)
                        initStage = "執行影片轉檔"
                        transcodeAndSwap(
                            videoUri = videoUri,
                            outputFile = outputFile,
                            detector = detector,
                            recognizer = recognizer,
                            swapper = swapper,
                            sourceLatent = sourceLatent,
                            targetRefEmbedding = targetVideoEmbedding,
                            enableEnhancement = enableEnhancement,
                            preserveMouth = preserveMouth,
                            onProgress = onProgress
                        )
                    }
                }
            }
            outputFile
        } catch (e: Throwable) {
            if (e.message?.startsWith("[") == true) throw e
            throw IllegalStateException("[$initStage] ${e::class.java.simpleName}: ${e.message ?: "無訊息"}", e)
        }
    }

    private suspend fun transcodeAndSwap(
        videoUri: Uri,
        outputFile: File,
        detector: FaceDetectorScf,
        recognizer: FaceRecognizer,
        swapper: FaceSwapper,
        sourceLatent: FloatArray,
        targetRefEmbedding: FloatArray,
        enableEnhancement: Boolean,
        preserveMouth: Boolean,
        onProgress: (SwapProgress) -> Unit
    ) {
        if (outputFile.exists()) outputFile.delete()
        var stage = "初始化讀取影片"

        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        try {
            extractor.setDataSource(context, videoUri, null)

            var videoTrackIndex = -1
            var audioTrackIndex = -1
            var inputVideoFormat: MediaFormat? = null
            var inputAudioFormat: MediaFormat? = null

            for (i in 0 until extractor.trackCount) {
                val format = extractor.getTrackFormat(i)
                val mime = format.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/") && videoTrackIndex == -1) {
                    videoTrackIndex = i
                    inputVideoFormat = format
                } else if (mime.startsWith("audio/") && audioTrackIndex == -1) {
                    audioTrackIndex = i
                    inputAudioFormat = format
                }
            }

            val vFormat = inputVideoFormat ?: error("影片中找不到視訊軌")
            val videoMime = vFormat.getString(MediaFormat.KEY_MIME) ?: "video/avc"
            val srcWidth = vFormat.getInteger(MediaFormat.KEY_WIDTH)
            val srcHeight = vFormat.getInteger(MediaFormat.KEY_HEIGHT)

            val rotation = readVideoRotation(videoUri, vFormat)
            val durationUs = if (vFormat.containsKey(MediaFormat.KEY_DURATION)) {
                vFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            val fps = if (vFormat.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                vFormat.getInteger(MediaFormat.KEY_FRAME_RATE).coerceIn(15, 60)
            } else 30
            val estimatedTotalFrames = if (durationUs > 0) {
                ((durationUs / 1_000_000.0) * fps).toInt().coerceAtLeast(1)
            } else 300

            val uprightW = if (rotation == 90 || rotation == 270) srcHeight else srcWidth
            val uprightH = if (rotation == 90 || rotation == 270) srcWidth else srcHeight

            val scale = min(1.0f, 1280.0f / max(uprightW, uprightH))
            val outWidth = (((uprightW * scale).toInt()) / 16).coerceAtLeast(1) * 16
            val outHeight = (((uprightH * scale).toInt()) / 16).coerceAtLeast(1) * 16

            stage = "設定解碼器($videoMime)"
            decoder = MediaCodec.createDecoderByType(videoMime)
            decoder.configure(vFormat, null, null, 0)
            decoder.start()

            stage = "設定編碼器(${outWidth}x${outHeight})"
            val (encoderName, colorFormat) = selectAvcEncoderAndColorFormat()
            val encodeFormat = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outWidth, outHeight).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat)
                setInteger(MediaFormat.KEY_BIT_RATE, outWidth * outHeight * 4)
                setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            encoder = if (encoderName != null) {
                MediaCodec.createByCodecName(encoderName)
            } else {
                MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            }
            encoder.configure(encodeFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            encoder.start()

            stage = "初始化 Muxer"
            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var muxerVideoTrack = -1
            var muxerAudioTrack = -1

            extractor.selectTrack(videoTrackIndex)

            val decInfo = MediaCodec.BufferInfo()
            val encInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var decodeDone = false
            var encodeDone = false
            var processedFrames = 0
            val startTimeMs = System.currentTimeMillis()
            var lastFaceCenter: Pair<Float, Float>? = null

            onProgress(SwapProgress(0, estimatedTotalFrames, 0f, 0L, "正在處理第 1 幀..."))

            while (!encodeDone) {
                coroutineContext.ensureActive()

                if (!inputDone) {
                    stage = "解碼輸入"
                    val inIdx = decoder.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val buf = decoder.getInputBuffer(inIdx)
                        if (buf != null) {
                            val sampleSize = extractor.readSampleData(buf, 0)
                            if (sampleSize < 0) {
                                decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                decoder.queueInputBuffer(inIdx, 0, sampleSize, extractor.sampleTime, 0)
                                extractor.advance()
                            }
                        }
                    }
                }

                if (!decodeDone) {
                    stage = "解碼輸出與換臉"
                    val outIdx = decoder.dequeueOutputBuffer(decInfo, 10_000)
                    if (outIdx >= 0) {
                        val isEos = (decInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        if (decInfo.size > 0) {
                            val image = decoder.getOutputImage(outIdx)
                            if (image != null) {
                                val uprightBmp = YuvToRgbConverter.imageToBitmap(image, rotation)
                                image.close()

                                val scaledBmp = if (uprightBmp.width != outWidth || uprightBmp.height != outHeight) {
                                    Bitmap.createScaledBitmap(uprightBmp, outWidth, outHeight, true).also {
                                        uprightBmp.recycle()
                                    }
                                } else uprightBmp

                                stage = "AI 換臉推論(第${processedFrames + 1}幀)"
                                val swappedBmp = processSingleFrame(
                                    frame = scaledBmp,
                                    detector = detector,
                                    recognizer = recognizer,
                                    swapper = swapper,
                                    sourceLatent = sourceLatent,
                                    targetRefEmbedding = targetRefEmbedding,
                                    enableEnhancement = enableEnhancement,
                                    preserveMouth = preserveMouth,
                                    lastCenter = lastFaceCenter
                                ) { newCenter -> lastFaceCenter = newCenter }

                                if (swappedBmp !== scaledBmp) scaledBmp.recycle()

                                stage = "編碼輸入"
                                val yuvBytes = bitmapToYuv420(swappedBmp, colorFormat)
                                swappedBmp.recycle()

                                queueToEncoderSafely(encoder, yuvBytes, decInfo.presentationTimeUs, 0)

                                processedFrames++
                                val elapsedSec = max(1L, (System.currentTimeMillis() - startTimeMs) / 1000L)
                                val total = max(estimatedTotalFrames, processedFrames)
                                val pct = (processedFrames.toFloat() / total).coerceIn(0f, 0.99f)
                                val eta = if (processedFrames > 2) {
                                    ((total - processedFrames) * (elapsedSec.toFloat() / processedFrames)).toLong()
                                } else 0L

                                onProgress(
                                    SwapProgress(
                                        currentFrame = processedFrames,
                                        totalFrames = total,
                                        percentage = pct,
                                        etaSeconds = eta,
                                        statusText = "正在處理第 $processedFrames / $total 幀..."
                                    )
                                )
                            }
                        }
                        decoder.releaseOutputBuffer(outIdx, false)

                        if (isEos) {
                            decodeDone = true
                            queueToEncoderSafely(encoder, ByteArray(0), 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        }
                    }
                }

                stage = "編碼輸出與寫入"
                while (true) {
                    val encOutIdx = encoder.dequeueOutputBuffer(encInfo, 5_000)
                    when {
                        encOutIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> break
                        encOutIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (!muxerStarted) {
                                muxerVideoTrack = muxer.addTrack(encoder.outputFormat)
                                if (audioTrackIndex != -1 && inputAudioFormat != null) {
                                    runCatching {
                                        muxerAudioTrack = muxer.addTrack(inputAudioFormat)
                                    }
                                }
                                muxer.start()
                                muxerStarted = true
                            }
                        }
                        encOutIdx >= 0 -> {
                            val encodedData = encoder.getOutputBuffer(encOutIdx)
                            if (encodedData != null) {
                                if ((encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                                    encInfo.size = 0
                                }
                                if (encInfo.size > 0 && muxerStarted) {
                                    encodedData.position(encInfo.offset)
                                    encodedData.limit(encInfo.offset + encInfo.size)
                                    muxer.writeSampleData(muxerVideoTrack, encodedData, encInfo)
                                }
                            }
                            encoder.releaseOutputBuffer(encOutIdx, false)
                            if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                encodeDone = true
                                break
                            }
                        }
                    }
                }
            }

            if (audioTrackIndex != -1 && muxerStarted && muxerAudioTrack != -1) {
                stage = "合併音訊"
                onProgress(SwapProgress(processedFrames, processedFrames, 0.99f, 0L, "正在合併原始音訊..."))
                runCatching {
                    extractor.unselectTrack(videoTrackIndex)
                    extractor.selectTrack(audioTrackIndex)
                    extractor.seekTo(0, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
                    val audioBuf = ByteBuffer.allocate(512 * 1024)
                    val audioInfo = MediaCodec.BufferInfo()
                    while (true) {
                        coroutineContext.ensureActive()
                        val size = extractor.readSampleData(audioBuf, 0)
                        if (size < 0) break
                        audioInfo.offset = 0
                        audioInfo.size = size
                        audioInfo.presentationTimeUs = extractor.sampleTime
                        audioInfo.flags = extractor.sampleFlags
                        muxer.writeSampleData(muxerAudioTrack, audioBuf, audioInfo)
                        extractor.advance()
                    }
                }
            }

            onProgress(SwapProgress(processedFrames, processedFrames, 1.0f, 0L, "處理完成！"))
        } catch (e: Throwable) {
            throw IllegalStateException("[$stage] ${e::class.java.simpleName}: ${e.message ?: "無詳細訊息"}", e)
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { if (muxerStarted) muxer?.stop() }
            runCatching { muxer?.release() }
            runCatching { extractor.release() }
        }
    }

    private fun queueToEncoderSafely(
        encoder: MediaCodec,
        data: ByteArray,
        ptsUs: Long,
        flags: Int
    ) {
        var retries = 0
        while (retries < 10) {
            val encInIdx = encoder.dequeueInputBuffer(20_000)
            if (encInIdx >= 0) {
                val encBuf = encoder.getInputBuffer(encInIdx)
                if (encBuf != null) {
                    encBuf.clear()
                    val writeLen = min(data.size, encBuf.remaining())
                    if (writeLen > 0) {
                        encBuf.put(data, 0, writeLen)
                    }
                    encoder.queueInputBuffer(encInIdx, 0, writeLen, ptsUs, flags)
                }
                return
            }
            retries++
        }
    }

    private fun readVideoRotation(videoUri: Uri, format: MediaFormat): Int {
        if (format.containsKey(MediaFormat.KEY_ROTATION)) {
            return format.getInteger(MediaFormat.KEY_ROTATION)
        }
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, videoUri)
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
        } catch (_: Throwable) {
            0
        } finally {
            runCatching { retriever.release() }
        }
    }

    private fun processSingleFrame(
        frame: Bitmap,
        detector: FaceDetectorScf,
        recognizer: FaceRecognizer,
        swapper: FaceSwapper,
        sourceLatent: FloatArray,
        targetRefEmbedding: FloatArray,
        enableEnhancement: Boolean,
        preserveMouth: Boolean,
        lastCenter: Pair<Float, Float>?,
        onCenterUpdated: (Pair<Float, Float>) -> Unit
    ): Bitmap {
        val faces = detector.detect(frame)
        if (faces.isEmpty()) return frame

        val bestFace: DetectedFace = if (faces.size == 1) {
            val single = faces[0]
            val emb = recognizer.extractEmbedding(frame, single.landmarks)
            if (FaceRecognizer.cosineSimilarity(emb, targetRefEmbedding) < 0.25f) return frame
            single
        } else {
            var chosen: DetectedFace? = null
            var bestScore = Float.NEGATIVE_INFINITY
            for (face in faces) {
                val emb = recognizer.extractEmbedding(frame, face.landmarks)
                val sim = FaceRecognizer.cosineSimilarity(emb, targetRefEmbedding)
                if (sim < 0.28f) continue
                var score = sim
                if (lastCenter != null) {
                    val cx = face.rect.centerX()
                    val cy = face.rect.centerY()
                    val distNorm = kotlin.math.hypot(cx - lastCenter.first, cy - lastCenter.second) /
                        max(frame.width, frame.height).toFloat()
                    score -= distNorm * 0.15f
                }
                if (score > bestScore) {
                    bestScore = score
                    chosen = face
                }
            }
            chosen ?: return frame
        }

        onCenterUpdated(Pair(bestFace.rect.centerX(), bestFace.rect.centerY()))
        return swapper.swapFaceOnFrame(
            targetFrame = frame,
            targetLandmarks = bestFace.landmarks,
            sourceLatent = sourceLatent,
            enableEnhancement = enableEnhancement,
            preserveMouth = preserveMouth
        )
    }

    private fun selectAvcEncoderAndColorFormat(): Pair<String?, Int> {
        val list = MediaCodecList(MediaCodecList.REGULAR_CODECS)
        for (info in list.codecInfos) {
            if (!info.isEncoder) continue
            if (!info.supportedTypes.any { it.equals(MediaFormat.MIMETYPE_VIDEO_AVC, ignoreCase = true) }) continue
            val caps = info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
            if (caps.colorFormats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)) {
                return Pair(info.name, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)
            }
            if (caps.colorFormats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar)) {
                return Pair(info.name, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar)
            }
        }
        return Pair(null, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)
    }

    private fun bitmapToYuv420(bitmap: Bitmap, colorFormat: Int): ByteArray {
        val w = bitmap.width
        val h = bitmap.height
        val argb = IntArray(w * h)
        bitmap.getPixels(argb, 0, w, 0, 0, w, h)

        val frameSize = w * h
        val yuv = ByteArray(frameSize * 3 / 2)
        val isSemiPlanar = (colorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)

        var yIndex = 0
        var uvIndex = frameSize
        val uStart = frameSize
        val vStart = frameSize + frameSize / 4

        for (j in 0 until h) {
            for (i in 0 until w) {
                val px = argb[j * w + i]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF

                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                yuv[yIndex++] = y.coerceIn(0, 255).toByte()

                if ((j and 1) == 0 && (i and 1) == 0) {
                    val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                    val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                    if (isSemiPlanar) {
                        yuv[uvIndex++] = u.coerceIn(0, 255).toByte()
                        yuv[uvIndex++] = v.coerceIn(0, 255).toByte()
                    } else {
                        val chromaIdx = (j shr 1) * (w shr 1) + (i shr 1)
                        yuv[uStart + chromaIdx] = u.coerceIn(0, 255).toByte()
                        yuv[vStart + chromaIdx] = v.coerceIn(0, 255).toByte()
                    }
                }
            }
        }
        return yuv
    }

    private fun cropThumbnail(source: Bitmap, rect: RectF): Bitmap {
        val padW = rect.width() * 0.2f
        val padH = rect.height() * 0.2f
        val left = (rect.left - padW).toInt().coerceIn(0, source.width - 1)
        val top = (rect.top - padH).toInt().coerceIn(0, source.height - 1)
        val right = (rect.right + padW).toInt().coerceIn(left + 1, source.width)
        val bottom = (rect.bottom + padH).toInt().coerceIn(top + 1, source.height)
        val cropped = Bitmap.createBitmap(source, left, top, right - left, bottom - top)
        val scaled = Bitmap.createScaledBitmap(cropped, 160, 160, true)
        if (scaled !== cropped) cropped.recycle()
        return scaled
    }

    private fun loadOrientedBitmap(uri: Uri, maxDim: Int): Bitmap? {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
        val maxSide = max(opts.outWidth, opts.outHeight)
        var sampleSize = 1
        while (maxSide / sampleSize > maxDim * 2) sampleSize *= 2

        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        val bmp = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: return null

        val scaled = scaleDownToMax(bmp, maxDim)
        if (scaled !== bmp) bmp.recycle()
        return scaled
    }

    private fun scaleDownToMax(bitmap: Bitmap, maxDim: Int): Bitmap {
        val w = bitmap.width
        val h = bitmap.height
        val maxSide = max(w, h)
        if (maxSide <= maxDim) return bitmap
        val ratio = maxDim.toFloat() / maxSide
        return Bitmap.createScaledBitmap(
            bitmap,
            (w * ratio).toInt().coerceAtLeast(1),
            (h * ratio).toInt().coerceAtLeast(1),
            true
        )
    }
}
