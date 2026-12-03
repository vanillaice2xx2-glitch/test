# 離線 AI 換臉 Android App（FaceSwapOffline）

完全離線於 Android 手機端執行的 AI 影片換臉應用程式（Kotlin + Jetpack Compose + ONNX Runtime Mobile + MediaCodec + Media3 ExoPlayer）。

## 功能特色
- **100% 離線執行**：所有模型皆從手機本機匯入，無需網路即可運算。
- **指定人臉替換與追蹤**：自動偵測照片與影片中的多張人臉，點擊縮圖即可指定要替換哪一張臉，並在逐幀運算時透過特徵向量追蹤防跳臉。
- **高畫質與自然口腔保留**：支援匯入臉部增強模型（`gfpgan_1.4.onnx`）與人臉語意分割模型（`face_parser.onnx` / BiSeNet），精準保留原影片的張嘴、牙齒與舌頭動作。
- **即時進度與預覽存檔**：支援顯示幀數進度、預估剩餘時間、中途取消，處理後可直接播放預覽並儲存至手機相簿（`Movies/FaceSwapOffline`）。

## 如何在 GitHub Actions 自動編譯出 APK
1. 在 GitHub 建立一個新的儲存庫（Repository）。
2. 將本壓縮檔解壓縮後的所有檔案與資料夾（包含隱藏的 `.github` 資料夾）上傳到該儲存庫的 `main` 分支。
3. 上傳完成後，點進 GitHub 儲存庫上方的 **Actions** 分頁，等待 `Build Android APK` 執行完成（約 2～5 分鐘）。
4. 點進完成的任務頁面，在最下方 **Artifacts** 區塊下載 `FaceSwapOffline-debug-apk`，解壓縮即可取得 `app-debug.apk` 安裝到手機。

## 需要匯入手機的 `.onnx` 模型清單
開啟 App 後請切換到「模型管理」分頁，從手機匯入以下檔案：
1. **人臉偵測模型（必要）**：`det_10g.onnx` 或 `scrfd_10g_bnkps.onnx`（InsightFace `buffalo_l` 內附）
2. **人臉特徵提取模型（必要）**：`w600k_r500.onnx`（InsightFace `buffalo_l` 內附）
3. **人臉替換模型（必要）**：`inswapper_128.onnx`（App 會自動從檔案內讀取 `emap` 矩陣）
4. **臉部畫質增強模型（選配）**：`gfpgan_1.4.onnx`
5. **人臉語意分割模型（選配）**：BiSeNet CelebAMask-HQ `face_parser.onnx`（用於精準保留張嘴與舌頭）
