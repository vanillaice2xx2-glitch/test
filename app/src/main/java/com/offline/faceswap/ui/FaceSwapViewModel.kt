package com.offline.faceswap.ui

import android.app.Application
import android.content.ContentValues
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.offline.faceswap.model.ModelManager
import com.offline.faceswap.model.ModelStatus
import com.offline.faceswap.model.ModelType
import com.offline.faceswap.video.FaceCandidate
import com.offline.faceswap.video.SwapProgress
import com.offline.faceswap.video.VideoSwapProcessor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import kotlin.coroutines.cancellation.CancellationException

data class MainUiState(
    val modelStatuses: Map<ModelType, ModelStatus> = emptyMap(),
    val requiredModelsReady: Boolean = false,
    val enhancerReady: Boolean = false,
    val parserReady: Boolean = false,
    val importingModelType: ModelType? = null,

    val sourcePhotoUri: Uri? = null,
    val sourceFaces: List<FaceCandidate> = emptyList(),
    val selectedSourceFaceId: Int? = null,
    val isDetectingSource: Boolean = false,

    val targetVideoUri: Uri? = null,
    val videoFaces: List<FaceCandidate> = emptyList(),
    val selectedVideoFaceId: Int? = null,
    val isDetectingVideo: Boolean = false,

    val enableEnhancement: Boolean = true,
    val preserveMouth: Boolean = true,

    val isProcessing: Boolean = false,
    val progress: SwapProgress? = null,
    val outputVideoFile: File? = null,
    val isSavingToGallery: Boolean = false,
    val message: String? = null
)

class FaceSwapViewModel(application: Application) : AndroidViewModel(application) {

    private val modelManager = ModelManager(application)
    private val processor = VideoSwapProcessor(application, modelManager)

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var swapJob: Job? = null

    init {
        viewModelScope.launch {
            modelManager.statuses.collect { map ->
                _uiState.update {
                    it.copy(
                        modelStatuses = map,
                        requiredModelsReady = modelManager.areRequiredModelsReady(),
                        enhancerReady = modelManager.isEnhancerReady(),
                        parserReady = modelManager.isParserReady()
                    )
                }
            }
        }
    }

    fun clearMessage() {
        _uiState.update { it.copy(message = null) }
    }

    fun importModel(type: ModelType, uri: Uri) {
        viewModelScope.launch {
            _uiState.update { it.copy(importingModelType = type, message = null) }
            val res = modelManager.importModel(type, uri)
            _uiState.update { state ->
                state.copy(
                    importingModelType = null,
                    message = res.fold(
                        onSuccess = { "${type.displayName} 匯入成功 (${String.format("%.1f", it.sizeMb)} MB)" },
                        onFailure = { "匯入失敗：${it.message ?: it::class.java.simpleName}" }
                    )
                )
            }
        }
    }

    fun deleteModel(type: ModelType) {
        modelManager.deleteModel(type)
        _uiState.update { it.copy(message = "已移除 ${type.displayName}") }
    }

    fun selectSourcePhoto(uri: Uri) {
        if (!modelManager.areRequiredModelsReady()) {
            _uiState.update { it.copy(message = "請先至「模型管理」匯入 3 個必要 .onnx 模型") }
            return
        }
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    sourcePhotoUri = uri,
                    sourceFaces = emptyList(),
                    selectedSourceFaceId = null,
                    isDetectingSource = true,
                    message = null
                )
            }
            runCatching { processor.detectFacesInPhoto(uri) }
                .onSuccess { faces ->
                    _uiState.update {
                        it.copy(
                            sourceFaces = faces,
                            selectedSourceFaceId = faces.firstOrNull()?.id,
                            isDetectingSource = false,
                            message = if (faces.isEmpty()) "照片中未偵測到人臉，請換一張正面清晰的照片" else null
                        )
                    }
                }
                .onFailure { err ->
                    _uiState.update {
                        it.copy(
                            isDetectingSource = false,
                            message = "解析照片人臉失敗：${err.message ?: err::class.java.simpleName}"
                        )
                    }
                }
        }
    }

    fun selectTargetVideo(uri: Uri) {
        if (!modelManager.areRequiredModelsReady()) {
            _uiState.update { it.copy(message = "請先至「模型管理」匯入 3 個必要 .onnx 模型") }
            return
        }
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    targetVideoUri = uri,
                    videoFaces = emptyList(),
                    selectedVideoFaceId = null,
                    isDetectingVideo = true,
                    outputVideoFile = null,
                    message = null
                )
            }
            runCatching { processor.detectFacesInVideo(uri) }
                .onSuccess { faces ->
                    _uiState.update {
                        it.copy(
                            videoFaces = faces,
                            selectedVideoFaceId = faces.firstOrNull()?.id,
                            isDetectingVideo = false,
                            message = if (faces.isEmpty()) "影片開頭未偵測到人臉" else null
                        )
                    }
                }
                .onFailure { err ->
                    _uiState.update {
                        it.copy(
                            isDetectingVideo = false,
                            message = "解析影片人臉失敗：${err.message ?: err::class.java.simpleName}"
                        )
                    }
                }
        }
    }

    fun selectSourceFace(faceId: Int) {
        _uiState.update { it.copy(selectedSourceFaceId = faceId) }
    }

    fun selectVideoFace(faceId: Int) {
        _uiState.update { it.copy(selectedVideoFaceId = faceId) }
    }

    fun setEnableEnhancement(enabled: Boolean) {
        _uiState.update { it.copy(enableEnhancement = enabled) }
    }

    fun setPreserveMouth(enabled: Boolean) {
        _uiState.update { it.copy(preserveMouth = enabled) }
    }

    fun startSwap() {
        val state = _uiState.value
        val videoUri = state.targetVideoUri ?: return
        val sourceFace = state.sourceFaces.firstOrNull { it.id == state.selectedSourceFaceId } ?: return
        val targetFace = state.videoFaces.firstOrNull { it.id == state.selectedVideoFaceId } ?: return

        swapJob?.cancel()
        swapJob = viewModelScope.launch {
            val outDir = File(getApplication<Application>().cacheDir, "outputs").apply { mkdirs() }
            val outFile = File(outDir, "faceswap_${System.currentTimeMillis()}.mp4")

            _uiState.update {
                it.copy(
                    isProcessing = true,
                    outputVideoFile = null,
                    progress = SwapProgress(0, 1, 0f, 0L, "準備中..."),
                    message = null
                )
            }

            try {
                processor.processVideo(
                    videoUri = videoUri,
                    sourceEmbedding = sourceFace.embedding,
                    targetVideoEmbedding = targetFace.embedding,
                    enableEnhancement = state.enableEnhancement,
                    preserveMouth = state.preserveMouth,
                    outputFile = outFile,
                    onProgress = { prog ->
                        _uiState.update { it.copy(progress = prog) }
                    }
                )
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        outputVideoFile = outFile,
                        message = "換臉影片製作完成！"
                    )
                }
            } catch (_: CancellationException) {
                outFile.delete()
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        progress = null,
                        message = "已取消處理"
                    )
                }
            } catch (e: Throwable) {
                outFile.delete()
                val detail = e.message?.takeIf { it.isNotBlank() }
                    ?: e.cause?.message?.takeIf { it.isNotBlank() }
                    ?: e.stackTrace.firstOrNull()?.let { "${it.className.substringAfterLast('.')}:${it.lineNumber}" }
                    ?: "未知錯誤"
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        progress = null,
                        message = "處理失敗 (${e::class.java.simpleName})：$detail"
                    )
                }
            }
        }
    }

    fun cancelSwap() {
        swapJob?.cancel()
    }

    fun saveOutputToGallery() {
        val file = _uiState.value.outputVideoFile ?: return
        if (!file.exists()) return

        viewModelScope.launch {
            _uiState.update { it.copy(isSavingToGallery = true) }
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val context = getApplication<Application>()
                    val fileName = "FaceSwap_${System.currentTimeMillis()}.mp4"
                    val values = ContentValues().apply {
                        put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
                        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(
                                MediaStore.Video.Media.RELATIVE_PATH,
                                "${Environment.DIRECTORY_MOVIES}/FaceSwapOffline"
                            )
                            put(MediaStore.Video.Media.IS_PENDING, 1)
                        }
                    }

                    val resolver = context.contentResolver
                    val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
                    } else {
                        MediaStore.Video.Media.EXTERNAL_CONTENT_URI
                    }

                    val itemUri = resolver.insert(collection, values)
                        ?: error("無法建立相簿檔案")

                    resolver.openOutputStream(itemUri)?.use { out ->
                        FileInputStream(file).use { input ->
                            input.copyTo(out, 64 * 1024)
                        }
                    } ?: error("無法寫入相簿")

                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        values.clear()
                        values.put(MediaStore.Video.Media.IS_PENDING, 0)
                        resolver.update(itemUri, values, null, null)
                    }
                    fileName
                }
            }

            _uiState.update { state ->
                state.copy(
                    isSavingToGallery = false,
                    message = result.fold(
                        onSuccess = { "已儲存至相簿 (Movies/FaceSwapOffline/$it)" },
                        onFailure = { "儲存失敗：${it.message}" }
                    )
                )
            }
        }
    }
}
