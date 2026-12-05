package com.offline.faceswap.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.VideoLibrary
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.offline.faceswap.model.ModelStatus
import com.offline.faceswap.model.ModelType
import com.offline.faceswap.video.FaceCandidate
import java.io.File

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(viewModel: FaceSwapViewModel) {
    val state by viewModel.uiState.collectAsState()
    var selectedTab by remember { mutableIntStateOf(if (state.requiredModelsReady) 0 else 1) }
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.message) {
        state.message?.let { msg ->
            snackbarHostState.showSnackbar(msg)
            viewModel.clearMessage()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("離線 AI 換臉工作室 v8", fontWeight = FontWeight.Bold) }
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) },
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    icon = { Icon(Icons.Default.Face, contentDescription = null) },
                    label = { Text("換臉製作") }
                )
                NavigationBarItem(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    icon = { Icon(Icons.Default.Settings, contentDescription = null) },
                    label = { Text("模型管理") }
                )
            }
        }
    ) { padding ->
        Box(modifier = Modifier.padding(padding).fillMaxSize()) {
            if (selectedTab == 0) {
                SwapWorkspaceTab(
                    state = state,
                    onPickPhoto = { viewModel.selectSourcePhoto(it) },
                    onPickVideo = { viewModel.selectTargetVideo(it) },
                    onSelectSourceFace = { viewModel.selectSourceFace(it) },
                    onSelectVideoFace = { viewModel.selectVideoFace(it) },
                    onToggleEnhancement = { viewModel.setEnableEnhancement(it) },
                    onTogglePreserveMouth = { viewModel.setPreserveMouth(it) },
                    onStartSwap = { viewModel.startSwap() },
                    onCancelSwap = { viewModel.cancelSwap() },
                    onSaveToGallery = { viewModel.saveOutputToGallery() },
                    onGoToModels = { selectedTab = 1 }
                )
            } else {
                ModelsTab(
                    state = state,
                    onImportModel = { type, uri -> viewModel.importModel(type, uri) },
                    onDeleteModel = { viewModel.deleteModel(it) }
                )
            }
        }
    }
}

@Composable
private fun SwapWorkspaceTab(
    state: MainUiState,
    onPickPhoto: (Uri) -> Unit,
    onPickVideo: (Uri) -> Unit,
    onSelectSourceFace: (Int) -> Unit,
    onSelectVideoFace: (Int) -> Unit,
    onToggleEnhancement: (Boolean) -> Unit,
    onTogglePreserveMouth: (Boolean) -> Unit,
    onStartSwap: () -> Unit,
    onCancelSwap: () -> Unit,
    onSaveToGallery: () -> Unit,
    onGoToModels: () -> Unit
) {
    val photoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri -> uri?.let(onPickPhoto) }

    val videoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri -> uri?.let(onPickVideo) }

    val scrollState = rememberScrollState()
    val view = androidx.compose.ui.platform.LocalView.current
    DisposableEffect(state.isProcessing) {
        view.keepScreenOn = state.isProcessing
        onDispose { view.keepScreenOn = false }
    }
    LaunchedEffect(state.outputVideoFile) {
        if (state.outputVideoFile != null) {
            scrollState.animateScrollTo(scrollState.maxValue)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        if (!state.requiredModelsReady) {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text(
                        "尚未匯入必要 AI 模型",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )
                    Spacer(Modifier.height(4.dp))
                    Text("請先至「模型管理」匯入人臉偵測、特徵提取與換臉共 3 個 .onnx 模型即可開始使用。")
                    Spacer(Modifier.height(8.dp))
                    Button(onClick = onGoToModels) {
                        Text("前往匯入模型")
                    }
                }
            }
        }

        // 1. Source Photo & Face Selection
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("1. 選擇來源照片（要換上去的臉）", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                OutlinedButton(
                    onClick = {
                        photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                    enabled = !state.isProcessing
                ) {
                    Icon(Icons.Default.PhotoLibrary, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (state.sourcePhotoUri == null) "從相簿挑選照片" else "更換來源照片")
                }

                if (state.isDetectingSource) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                        Text("正在偵測照片人臉...")
                    }
                } else if (state.sourceFaces.isNotEmpty()) {
                    Text("點擊指定照片中的人臉：", style = MaterialTheme.typography.bodySmall)
                    FaceCandidateRow(
                        faces = state.sourceFaces,
                        selectedId = state.selectedSourceFaceId,
                        onSelect = onSelectSourceFace
                    )
                }
            }
        }

        // 2. Reference Video & Face Selection
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("2. 選擇參考影片（10～20 秒效果最佳）", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                OutlinedButton(
                    onClick = {
                        videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                    },
                    enabled = !state.isProcessing
                ) {
                    Icon(Icons.Default.VideoLibrary, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (state.targetVideoUri == null) "從相簿挑選影片" else "更換參考影片")
                }

                if (state.isDetectingVideo) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                        Text("正在掃描影片中的人臉...")
                    }
                } else if (state.videoFaces.isNotEmpty()) {
                    Text("點擊指定要被替換的影片人臉：", style = MaterialTheme.typography.bodySmall)
                    FaceCandidateRow(
                        faces = state.videoFaces,
                        selectedId = state.selectedVideoFaceId,
                        onSelect = onSelectVideoFace
                    )
                }
            }
        }

        // 3. Quality & Mouth Preservation Options
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("3. 畫質與自然度設定", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("清晰畫質增強", fontWeight = FontWeight.Medium)
                        Text(
                            if (state.enhancerReady) "已載入增強模型，將修復臉部清晰度" else "尚未匯入增強模型（將使用標準畫質）",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(
                        checked = state.enableEnhancement,
                        onCheckedChange = onToggleEnhancement,
                        enabled = !state.isProcessing
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("張嘴／舌頭精準保留", fontWeight = FontWeight.Medium)
                        Text(
                            if (state.parserReady) "已載入 Face Parsing 模型，精準保留原口腔與舌頭" else "未匯入分割模型（改用基礎嘴部柔和保留）",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(
                        checked = state.preserveMouth,
                        onCheckedChange = onTogglePreserveMouth,
                        enabled = !state.isProcessing
                    )
                }
            }
        }

        // 4. Start Button or Progress Card
        if (state.isProcessing) {
            val prog = state.progress
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(prog?.statusText ?: "處理中...", fontWeight = FontWeight.SemiBold)
                    LinearProgressIndicator(
                        progress = { prog?.percentage ?: 0f },
                        modifier = Modifier.fillMaxWidth().height(8.dp)
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("${((prog?.percentage ?: 0f) * 100).toInt()}%")
                        if ((prog?.etaSeconds ?: 0L) > 0L) {
                            Text("預估剩餘：${prog?.etaSeconds} 秒")
                        }
                    }
                    OutlinedButton(
                        onClick = onCancelSwap,
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text("取消處理")
                    }
                }
            }
        } else {
            val canStart = state.requiredModelsReady &&
                state.selectedSourceFaceId != null &&
                state.selectedVideoFaceId != null &&
                state.targetVideoUri != null

            val notifLauncher = rememberLauncherForActivityResult(
                ActivityResultContracts.RequestPermission()
            ) { _ -> onStartSwap() }

            Button(
                onClick = {
                    if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.TIRAMISU) {
                        notifLauncher.launch(android.Manifest.permission.POST_NOTIFICATIONS)
                    } else {
                        onStartSwap()
                    }
                },
                enabled = canStart,
                modifier = Modifier.fillMaxWidth().height(52.dp)
            ) {
                Icon(Icons.Default.PlayArrow, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text("開始離線換臉", style = MaterialTheme.typography.titleMedium)
            }
        }

        // 5. Video Preview & Save to Gallery
        state.outputVideoFile?.let { file ->
            if (file.exists()) {
                VideoPreviewCard(
                    videoFile = file,
                    isSaving = state.isSavingToGallery,
                    onSaveToGallery = onSaveToGallery
                )
            }
        }
    }
}

@Composable
private fun FaceCandidateRow(
    faces: List<FaceCandidate>,
    selectedId: Int?,
    onSelect: (Int) -> Unit
) {
    LazyRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        items(faces, key = { it.id }) { face ->
            val isSelected = face.id == selectedId
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .clip(RoundedCornerShape(12.dp))
                    .border(
                        width = if (isSelected) 3.dp else 1.dp,
                        color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
                        shape = RoundedCornerShape(12.dp)
                    )
                    .clickable { onSelect(face.id) }
                    .padding(4.dp)
            ) {
                Image(
                    bitmap = face.thumbnail.asImageBitmap(),
                    contentDescription = "Face ${face.id + 1}",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.size(72.dp).clip(RoundedCornerShape(8.dp))
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    if (isSelected) "已選擇 #${face.id + 1}" else "臉部 #${face.id + 1}",
                    style = MaterialTheme.typography.labelSmall,
                    color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
                )
            }
        }
    }
}

@Composable
private fun VideoPreviewCard(
    videoFile: File,
    isSaving: Boolean,
    onSaveToGallery: () -> Unit
) {
    val context = LocalContext.current
    val exoPlayer = remember(videoFile.absolutePath) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(Uri.fromFile(videoFile)))
            prepare()
            playWhenReady = false
        }
    }

    DisposableEffect(exoPlayer) {
        onDispose { exoPlayer.release() }
    }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("換臉結果預覽", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            AndroidView(
                factory = { ctx ->
                    PlayerView(ctx).apply {
                        player = exoPlayer
                        useController = true
                    }
                },
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(16f / 9f)
                    .clip(RoundedCornerShape(12.dp))
            )
            Button(
                onClick = onSaveToGallery,
                enabled = !isSaving,
                modifier = Modifier.fillMaxWidth().height(48.dp)
            ) {
                if (isSaving) {
                    CircularProgressIndicator(modifier = Modifier.size(20.dp), color = Color.White, strokeWidth = 2.dp)
                } else {
                    Icon(Icons.Default.SaveAlt, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("儲存到手機相簿")
                }
            }
        }
    }
}

@Composable
private fun ModelsTab(
    state: MainUiState,
    onImportModel: (ModelType, Uri) -> Unit,
    onDeleteModel: (ModelType) -> Unit
) {
    var pendingModelType by remember { mutableStateOf<ModelType?>(null) }
    val filePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        val type = pendingModelType
        if (uri != null && type != null) {
            onImportModel(type, uri)
        }
        pendingModelType = null
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            "請從手機本機資料夾匯入 .onnx 模型檔（匯入後會永久保存於 App 內，可完全離線使用）：",
            style = MaterialTheme.typography.bodyMedium
        )

        ModelType.entries.forEach { type ->
            val status: ModelStatus? = state.modelStatuses[type]
            val isImporting = state.importingModelType == type

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(type.displayName, fontWeight = FontWeight.Bold)
                            Text(
                                "建議檔名：${type.hintFileName}",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                        if (status?.isImported == true) {
                            Icon(
                                Icons.Default.CheckCircle,
                                contentDescription = "已就緒",
                                tint = Color(0xFF2E7D32)
                            )
                        }
                    }

                    Text(type.description, style = MaterialTheme.typography.bodySmall)

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            if (status?.isImported == true) {
                                "狀態：已就緒 (${String.format("%.1f", status.sizeMb)} MB)"
                            } else {
                                if (type.isRequired) "狀態：未匯入（必要）" else "狀態：未匯入（選配）"
                            },
                            style = MaterialTheme.typography.labelMedium
                        )

                        Row(verticalAlignment = Alignment.CenterVertically) {
                            if (status?.isImported == true) {
                                IconButton(onClick = { onDeleteModel(type) }, enabled = !isImporting) {
                                    Icon(Icons.Default.Delete, contentDescription = "移除")
                                }
                            }
                            Button(
                                onClick = {
                                    pendingModelType = type
                                    filePicker.launch(arrayOf("*/*"))
                                },
                                enabled = !isImporting && !state.isProcessing
                            ) {
                                if (isImporting) {
                                    CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                                } else {
                                    Icon(Icons.Default.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(if (status?.isImported == true) "更換" else "匯入")
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
