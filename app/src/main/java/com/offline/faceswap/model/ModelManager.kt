package com.offline.faceswap.model

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

enum class ModelType(
    val fileName: String,
    val displayName: String,
    val hintFileName: String,
    val isRequired: Boolean,
    val description: String
) {
    DETECTOR(
        fileName = "detector.onnx",
        displayName = "人臉偵測與關鍵點模型",
        hintFileName = "det_10g.onnx / scrfd_10g_bnkps.onnx",
        isRequired = true,
        description = "找出照片與影片中的人臉位置與五官座標"
    ),
    RECOGNIZER(
        fileName = "recognizer.onnx",
        displayName = "人臉特徵提取模型",
        hintFileName = "w600k_r500.onnx / arcface.onnx",
        isRequired = true,
        description = "提取人臉特徵向量，用於換臉與多臉指定追蹤"
    ),
    SWAPPER(
        fileName = "swapper.onnx",
        displayName = "人臉替換模型",
        hintFileName = "inswapper_128.onnx",
        isRequired = true,
        description = "核心換臉推論模型"
    ),
    ENHANCER(
        fileName = "enhancer.onnx",
        displayName = "臉部畫質增強模型（選配）",
        hintFileName = "gfpgan_1.4.onnx",
        isRequired = false,
        description = "修復換臉後的臉部細節，讓手機觀看更清晰"
    ),
    PARSER(
        fileName = "face_parser.onnx",
        displayName = "人臉語意分割模型（選配）",
        hintFileName = "bisenet / face_parser.onnx",
        isRequired = false,
        description = "精準保留原影片的口腔內部、牙齒與舌頭動作"
    )
}

data class ModelStatus(
    val type: ModelType,
    val isImported: Boolean,
    val sizeMb: Float,
    val filePath: String
)

class ModelManager(private val context: Context) {

    private val modelsDir: File = File(context.filesDir, "models").apply {
        if (!exists()) mkdirs()
    }

    private val _statuses = MutableStateFlow<Map<ModelType, ModelStatus>>(emptyMap())
    val statuses: StateFlow<Map<ModelType, ModelStatus>> = _statuses.asStateFlow()

    init {
        refreshStatuses()
    }

    fun refreshStatuses() {
        val map = ModelType.entries.associateWith { type ->
            val file = getModelFile(type)
            val exists = file.exists() && file.length() > 1024L
            ModelStatus(
                type = type,
                isImported = exists,
                sizeMb = if (exists) file.length() / (1024f * 1024f) else 0f,
                filePath = file.absolutePath
            )
        }
        _statuses.value = map
    }

    fun getModelFile(type: ModelType): File = File(modelsDir, type.fileName)

    fun areRequiredModelsReady(): Boolean {
        return ModelType.entries
            .filter { it.isRequired }
            .all { getModelFile(it).let { f -> f.exists() && f.length() > 1024L } }
    }

    fun isEnhancerReady(): Boolean {
        val f = getModelFile(ModelType.ENHANCER)
        return f.exists() && f.length() > 1024L
    }

    fun isParserReady(): Boolean {
        val f = getModelFile(ModelType.PARSER)
        return f.exists() && f.length() > 1024L
    }

    suspend fun importModel(type: ModelType, uri: Uri): Result<ModelStatus> = withContext(Dispatchers.IO) {
        runCatching {
            val targetFile = getModelFile(type)
            val tempFile = File(modelsDir, "${type.fileName}.tmp")
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tempFile).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var read: Int
                    while (input.read(buffer).also { read = it } != -1) {
                        output.write(buffer, 0, read)
                    }
                    output.flush()
                }
            } ?: error("無法讀取選擇的檔案")

            if (tempFile.length() < 1024L) {
                tempFile.delete()
                error("檔案過小，請確認是否為有效的 .onnx 模型")
            }

            if (targetFile.exists()) targetFile.delete()
            if (!tempFile.renameTo(targetFile)) {
                tempFile.copyTo(targetFile, overwrite = true)
                tempFile.delete()
            }

            refreshStatuses()
            _statuses.value[type]!!
        }
    }

    fun deleteModel(type: ModelType) {
        val file = getModelFile(type)
        if (file.exists()) file.delete()
        refreshStatuses()
    }
}
