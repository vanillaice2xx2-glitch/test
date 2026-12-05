package com.offline.faceswap.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.IBinder
import android.os.PowerManager
import android.provider.MediaStore
import androidx.core.app.NotificationCompat
import com.offline.faceswap.MainActivity
import com.offline.faceswap.model.ModelManager
import com.offline.faceswap.video.SwapProgress
import com.offline.faceswap.video.VideoSwapProcessor
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileInputStream
import kotlin.coroutines.cancellation.CancellationException

data class SwapTaskRequest(
    val videoUri: Uri,
    val sourceEmbedding: FloatArray,
    val targetVideoEmbedding: FloatArray,
    val enableEnhancement: Boolean,
    val preserveMouth: Boolean
)

data class SwapServiceState(
    val isProcessing: Boolean = false,
    val progress: SwapProgress? = null,
    val outputVideoFile: File? = null,
    val eventMessage: String? = null
)

object SwapSessionRepository {
    @Volatile
    var pendingRequest: SwapTaskRequest? = null

    private val _state = MutableStateFlow(SwapServiceState())
    val state: StateFlow<SwapServiceState> = _state.asStateFlow()

    fun updateState(transform: (SwapServiceState) -> SwapServiceState) {
        _state.update(transform)
    }

    fun clearEventMessage() {
        _state.update { it.copy(eventMessage = null) }
    }
}

class FaceSwapService : Service() {

    companion object {
        const val ACTION_START = "com.offline.faceswap.action.START"
        const val ACTION_CANCEL = "com.offline.faceswap.action.CANCEL"
        private const val CHANNEL_ID = "faceswap_progress_channel"
        private const val NOTIF_ID = 1001
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var currentJob: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_CANCEL -> {
                currentJob?.cancel()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                val request = SwapSessionRepository.pendingRequest
                if (request == null) {
                    stopSelf()
                    return START_NOT_STICKY
                }
                startForegroundWithNotification("準備開始背景換臉...", 0, true)
                runSwapTask(request)
            }
        }
        return START_NOT_STICKY
    }

    private fun runSwapTask(request: SwapTaskRequest) {
        currentJob?.cancel()
        acquireWakeLock()

        val modelManager = ModelManager(applicationContext)
        val processor = VideoSwapProcessor(applicationContext, modelManager)
        val outDir = File(cacheDir, "outputs").apply { mkdirs() }
        val outFile = File(outDir, "faceswap_${System.currentTimeMillis()}.mp4")

        SwapSessionRepository.updateState {
            it.copy(
                isProcessing = true,
                outputVideoFile = null,
                progress = SwapProgress(0, 1, 0f, 0L, "正在背景初始化 AI 模型..."),
                eventMessage = null
            )
        }

        currentJob = serviceScope.launch {
            var lastNotifPct = -1
            try {
                processor.processVideo(
                    videoUri = request.videoUri,
                    sourceEmbedding = request.sourceEmbedding,
                    targetVideoEmbedding = request.targetVideoEmbedding,
                    enableEnhancement = request.enableEnhancement,
                    preserveMouth = request.preserveMouth,
                    outputFile = outFile,
                    onProgress = { prog ->
                        SwapSessionRepository.updateState { it.copy(progress = prog) }
                        val pctInt = (prog.percentage * 100).toInt()
                        if (pctInt != lastNotifPct) {
                            lastNotifPct = pctInt
                            updateNotification(prog.statusText, pctInt, false)
                        }
                    }
                )

                val savedName = saveToGallery(outFile)
                val msg = if (savedName != null) {
                    "換臉完成！已自動儲存至相簿 (Movies/FaceSwapOffline/$savedName)"
                } else {
                    "換臉影片製作完成！"
                }

                SwapSessionRepository.updateState {
                    it.copy(
                        isProcessing = false,
                        outputVideoFile = outFile,
                        eventMessage = msg
                    )
                }
                postCompletionNotification("換臉完成！", "已自動儲存至手機相簿 Movies/FaceSwapOffline")
            } catch (_: CancellationException) {
                outFile.delete()
                SwapSessionRepository.updateState {
                    it.copy(
                        isProcessing = false,
                        progress = null,
                        eventMessage = "已取消處理"
                    )
                }
            } catch (e: Throwable) {
                outFile.delete()
                val detail = e.message?.takeIf { it.isNotBlank() }
                    ?: e.cause?.message?.takeIf { it.isNotBlank() }
                    ?: e.stackTrace.firstOrNull { it.className.startsWith("com.offline.faceswap") }
                        ?.let { "${it.fileName}:${it.lineNumber}" }
                    ?: "未知錯誤"
                val errMsg = "處理失敗 (${e::class.java.simpleName})：$detail"
                SwapSessionRepository.updateState {
                    it.copy(
                        isProcessing = false,
                        progress = null,
                        eventMessage = errMsg
                    )
                }
                postCompletionNotification("換臉處理失敗", detail)
            } finally {
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
    }

    private fun saveToGallery(file: File): String? {
        if (!file.exists()) return null
        return runCatching {
            val fileName = "FaceSwap_${System.currentTimeMillis()}.mp4"
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/FaceSwapOffline")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
            }
            val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            } else {
                MediaStore.Video.Media.EXTERNAL_CONTENT_URI
            }
            val itemUri = contentResolver.insert(collection, values) ?: return null
            contentResolver.openOutputStream(itemUri)?.use { out ->
                FileInputStream(file).use { input ->
                    input.copyTo(out, 64 * 1024)
                }
            } ?: return null
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                contentResolver.update(itemUri, values, null, null)
            }
            fileName
        }.getOrNull()
    }

    private fun acquireWakeLock() {
        runCatching {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "FaceSwapOffline::SwapWakeLock").apply {
                acquire(30 * 60 * 1000L) // max 30 min safety timeout
            }
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
            wakeLock = null
        }
    }

    private fun createNotificationChannel() {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "離線換臉背景處理進度",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "顯示背景換臉處理進度"
        }
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(text: String, progress: Int, indeterminate: Boolean): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("離線 AI 換臉背景運算中")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .setProgress(100, progress.coerceIn(0, 100), indeterminate)
            .build()
    }

    private fun startForegroundWithNotification(text: String, progress: Int, indeterminate: Boolean) {
        val notif = buildNotification(text, progress, indeterminate)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun updateNotification(text: String, progress: Int, indeterminate: Boolean) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIF_ID, buildNotification(text, progress, indeterminate))
    }

    private fun postCompletionNotification(title: String, text: String) {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notif = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(title)
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_download_done)
            .setAutoCancel(true)
            .setContentIntent(openIntent)
            .build()
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIF_ID + 1, notif)
    }

    override fun onDestroy() {
        releaseWakeLock()
        serviceScope.cancel()
        super.onDestroy()
    }
}
