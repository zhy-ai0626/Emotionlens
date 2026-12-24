[English](README.md) · [简体中文](README.zh-CN.md) · **繁體中文**

<div align="center">

# EmotionLens

**在瀏覽器裡即時辨識人臉表情：一個情緒模型，接多個應用場景**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-vanilla%20ES%20modules-F7DF1E?logo=javascript&logoColor=black)

</div>

AIT202《深度學習方法與應用》第 10 組期末專題。

一個 EfficientNet-B0 表情模型，上面接若干個應用（lens）。瀏覽器把攝影機畫面傳給本機的 FastAPI 服務；伺服器逐幀偵測人臉、分成 7 類表情、跨幀追蹤同一個人，結果即時顯示為單人讀數和群體讀數。

7 類表情：neutral（中性）· happiness（開心）· surprise（驚訝）· sadness（悲傷）· anger（憤怒）· disgust（厭惡）· fear（恐懼）。

## 能做什麼

| 入口 | 檢視 | 顯示什麼 | 後端 lens |
|---|---|---|---|
| 主導覽 | **即時分析** | 人臉準星框、單人或全體平均讀數、7 條情緒通道、帶「主導情緒切換」標記的時間軸 | m3 |
| 主導覽 | **工作階段紀錄** | 開始 / 結束一次紀錄，最後給出結論（正面 / 中性 / 負面占比、滿意度），可切換「單人」和「全體」 | m1 / m6 |
| More tools 選單 | 演講教練 | 計時練習（10 秒 – 3 分鐘），結束後給出指標和建議（設定了 LLM 就由 AI 撰寫，否則用內建規則） | m4 |
| More tools 選單 | Code Red | 現場有人憤怒、厭惡或恐懼突然升高、或持續偏高時警示 | m2 |
| More tools 選單 | 表情模仿遊戲 | 在倒數時間內做出目標表情 | m5 |
| More tools 選單 | 模型比較 | 通用模型和個人化模型看同一張臉的結果 | m7 |
| 工具列和設定 | 模型、中性基線、效能、分享 | 選擇模型（紀錄進行中會鎖定）、校準某一個人的平靜表情、查看每秒結果數和來回延遲 | — |

點一張臉就只看這個人；點空白處回到全體。`http://localhost:8000/#session` 這樣的連結可以直接開啟某個檢視。

## 快速開始

需要：攝影機；Python 3.10 或 3.11；Chrome、Edge 或 Safari。建議有 NVIDIA 顯示卡或 Apple 晶片（MPS）。CPU 速度取決於裝置。

```bash
conda create -n emotion-demo python=3.11 -y
conda activate emotion-demo
# 依機器選 PyTorch 版本。NVIDIA 顯示卡用 CUDA 12.8（RTX 50 系列必須 12.8 或更新）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**模型權重**（`*.pt`）：儲存庫裡只有舊的 v1 權重（`final_outputs/*.pt`）。預設使用的 v7 權重（`final_outputs/v7_kd/*.pt`，每個約 16 MB）不在 git 裡，需要從小組的共用雲端硬碟把這個資料夾複製過來。沒有它時依序退回 v2（`final_outputs/v2/`，也不在 git 裡）和 v1。

```bash
python main.py
```

瀏覽器會開啟 <http://localhost:8000>，點選 **Start camera** 並允許使用攝影機。按 Ctrl+C 停止。

| 參數 | 作用 |
|---|---|
| `--port 8000` | 服務埠號 |
| `--no-browser` | 不自動開啟瀏覽器 |
| `--share` | 另外開一個 `localtunnel` 公開連結（需要 Node.js / `npx`）。**這個連結沒有登入機制**，拿到連結的人都能使用，只在需要時開啟 |
| `EMO_DEVICE=cpu` | 強制指定分類模型的裝置（預設順序 cuda → mps → cpu） |
| `EMO_MODEL=user3` | 新連線預設使用的模型（預設 `best`） |
| `EMO_CPU_THREADS=1` | 伺服器 PyTorch CPU 執行緒數。macOS 未設定 OMP_NUM_THREADS 時預設為 1 |
| `EMO_LOG_LEVEL=DEBUG` | 輸出更多後端日誌（stderr） |

演講教練的 AI 建議：設定環境變數 `EMO_LLM_API_KEY`，再在專案根目錄的 `config.local.json` 裡寫 `base_url` 和 `model`（相容 OpenAI 介面的對話服務）。這個檔案已被 git 忽略。

隱私：畫面只在記憶體裡分析，不會寫入磁碟。

## 模型與準確率

| 標題旁的模型選擇器 | 檔案 |
|---|---|
| General v7，預設（EfficientNet-B0，由 v4 和 v6 蒸餾而來） | `final_outputs/v7_kd/best.pt` |
| Personalized user1 … user6 | `final_outputs/v7_kd/personalized_user*.pt`（在 v7 基礎上為某一個人微調） |
| General v2（ResNet-18）、v4、v6（DINOv2，較慢），選用，用於對照 | `final_outputs/v2/`、`v4/`、`v6_dinov2/` |
| General v1，舊版，用於對照 | `final_outputs/best.pt` |

General v7 的測試結果（來自 `final_outputs/v7_kd/history.json`，括號裡是 v2）：

| 測試集 | 準確率 | Macro-F1 | 圖片數 |
|---|---|---|---|
| RAF-DB 官方測試集 | 87.6%（83.1%） | 0.80（0.76） | 3068 |
| FER+ 官方測試集 | 82.7%（82.0%） | 0.70（0.69） | 3536 |
| 自行收集的攝影機資料，沒參與訓練的人（user5） | 51.8%（40.0%） | 0.49（0.35） | 110 |
| …同上，只分正面 / 中性 / 負面三類 | 53.6%（62.7%） | — | 110 |

如何解讀這些數字：

- 在公開照片資料集上表現不錯；但對**鏡頭前一個新的人，效果明顯變差**。悲傷和厭惡一次都沒辨識出來（各 0/15）。測試圖片只有 110 張，52% 的 95% 信賴區間大約是 43%–61%。
- **換一個新的人：我們的小規模測試裡是 49%–64%，平均 56%。** 對 6 個人做留一人交叉驗證（v4 的訓練配方，每個人都由沒見過他的模型來測）：準確率 56.4% ± 4.8（標準差；平均值的 95% 信賴區間 51%–61%），macro-F1 0.47 ± 0.07（95% 信賴區間 0.39 … 0.55），只分正面 / 中性 / 負面是 70.9%（每人 58%–95%）。1112 張照片合在一起算（user1 佔 40%），高興（召回率 94%）和驚訝（90%）認得好，恐懼（37%）、憤怒（27%）、厭惡（18%）、悲傷（13%）認得差。照片都是擺拍，只跑了一個隨機種子，配方也是看著 user1 和 user5 的成績定的。v7 不能直接這樣測，因為它的教師模型見過這些人。資料在 `final_outputs/loso_v4/summary.json`。
- **在訓練過的人身上的分數參考價值很小**：v4 在它訓練過的 4 個人上是 89%，把這 4 個人留出來再測只有 57%。
- **v7 並不是對每個人都更好。** 依 app 實際的推論流程評估（`scripts/eval_loso.py --compare`，按連拍分組 bootstrap）：user5 的 macro-F1 上升（0.31 → 0.53，差值 95% 信賴區間 +0.10 … +0.33），驗證用的 user1 下降（0.48 → 0.35，−0.20 … −0.05）。每個版本都拿 user5 比較過，所以它已經不是完全獨立的測試。
- **試過的公開模型裡，沒有一個能證明更好。** 我們用同樣 1112 張照片測了 23 個（EmotiEffLib、ViT、BEiT、ConvNeXt、CLIP、SigLIP2，以及最大 31B 的圖文大模型）。6 人平均 macro-F1 最高 0.43，我們的留一人模型是 0.47；只有 6 個人，這個差距在誤差範圍內，而且我們的模型練過同一批採集的照片。在 user1 上，這些模型直接拿來用，沒有一個超過 v7 的幅度大於誤差；有幾個準確率更高，主要是因為更愛答「中性」。修正表情偏差後有兩個在 user1 上超過 v7，但在 user5 上差很多。不需要照片和權重就能重算：`python scripts/compare_public_models.py`（需要 `requirements-dev.txt`）。
- 信心值在以公開照片為主的驗證資料上校準過（在同樣以公開照片為主的測試集上，期望校準誤差 0.010）。但在攝影機前面對新的人時原本偏高：留一人測試裡，模型顯示的把握平均比實際正確率高 19 個百分點。**現在 app 會把通用模型的信心值調低**（`backend/config.py` 裡的 `WEBCAM_TEMPERATURE`），平均偏差降到約 0，但具體到某一個人仍可能偏高或偏低約 10 個百分點。這不會讓辨識更準。個人化模型不調，只適合給對應的那個人用，用在別人身上會過度自信。低於 35%（沒調低的模型是 45%）的判斷顯示為 Uncertain（不確定）：通用模型在留一人測試裡，這些判斷大約 5 次對 1 次，其餘的 10 次對 6 次。
- 個人化的收益不穩定：在本人保留的照片上，user1 62% → 75%，user5 59% → 68%，其餘四人沒有提升（每人 15–93 張）。這是微調腳本自己的數字；依 app 的實際流程算是 65% → 73% 和 59% → 73%。
- 瓶頸在自行收集的資料：只有 6 個人，都是擺拍、表情幅度小。詳細分析和下一步見 [改进方案.md](改进方案.md)（簡體中文）。

## 運作原理

```
瀏覽器攝影機 ── JPEG 影格（二進位 WebSocket，背壓：最多 2 幀在途）
  → YuNet 偵測人臉 → 依五個關鍵點對齊，和訓練時一致 → 224×224
  → EfficientNet-B0（原圖 + 鏡像取平均）→ 校準後的 7 類 softmax
    （對照用的 v1 / v2：MTCNN + 各自的裁臉規則 + ResNet-18）
  → 每個連線獨立的追蹤器（IoU 配對 + 指數平滑，編號穩定）
  → 目前的 lens（m1 … m7）產生輸出；長時間軸只傳增量
  → 瀏覽器繪製準星框、讀數和圖表（每個動畫影格最多畫一次）
```

每個瀏覽器分頁在伺服器端都有自己的追蹤器、模型選擇、關注對象和 lens 狀態，多人同時使用互不干擾。模型推論在獨立的工作執行緒中執行，事件迴圈不會被卡住。

## 目錄結構

```
main.py                   啟動入口（--share / --port / --no-browser）
backend/
  config.py               唯一的設定來源：類別、裁臉和校準常數、模型註冊表、lens 定義
  engine_fer.py           人臉偵測、分類、中性表情校準
  tracker.py              每個連線一個的人臉追蹤器
  server.py               FastAPI：GET /config、GET /models、WebSocket /ws
  delta.py                時間軸增量編碼
  advice.py               演講教練建議（LLM 或規則）
  lenses/                 每個 lens 一個類別（m1 … m7）
frontend/                 原生 ES 模組，不需要建置
  index.html, styles.css  頁面骨架和全部樣式
  main.js                 入口：狀態、伺服器訊息、繪製迴圈
  js/                     傳輸、攝影機、準星層、關注對象、側欄、圖表、模型、圖示、設定
  js/lenses/              每個 lens 一個面板元件 + index.js（檢視表）
  DESIGN.md               設計規範：色彩字型、元件、版面、模組相依
  app.js                  給快取了舊頁面的瀏覽器用的重新整理腳本
training/                 資料收集、資料集合併、訓練、Colab 筆記本
                          （見 training/README_training.md）
scripts/                  模型比較和自行收集資料的評估
tests/                    pytest 測試 + 前端單元測試（Node）
final_outputs/            權重（只有 v1 在 git 裡）和訓練紀錄
```

`training/raw/` 和 `training/raw_face*/` 是真人的人臉照片，永遠不提交。

## 測試

```bash
pip install -r requirements-dev.txt
python -m pytest tests
node --test tests/frontend/*.test.mjs   # 前端邏輯；安裝了 Node 18+ 時 pytest 也會一併執行
```

WebSocket 測試需要模型權重，裁臉一致性測試需要 `facenet-pytorch`，缺少時會自動略過。

## 延伸閱讀

- [frontend/DESIGN.md](frontend/DESIGN.md)：介面設計規範、功能分層、模組相依（簡體中文）
- [改进方案.md](改进方案.md)：專案健檢、已修正的問題、實測結果和下一步（簡體中文）
- [training/README_training.md](training/README_training.md)、[training/README_capture.md](training/README_capture.md)：訓練和資料收集（英文）
- [README_DEMO.md](README_DEMO.md)：展示機部署和 2 分鐘展示腳本（簡體中文）

## 授權

[MIT](LICENSE) © 2026 zhy-ai0626。訓練用的公開資料集（FER+、RAF-DB）有各自的授權；自行收集的人臉照片不公開。
