[English](README.md) · [简体中文](README.zh-CN.md) · **繁體中文**

<div align="center">

# EmotionLens

**即時人臉表情辨識 Web 應用：一條情緒辨識流水線，接 6 個應用場景**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## 簡介

EmotionLens 在瀏覽器裡開啟攝影機，後端逐幀檢測人臉、辨識 7 類表情（neutral / happiness / surprise / sadness / anger / disgust / fear），再把同一條情緒資料流交給不同的 **Lens（應用場景）** 做聚合和展示，例如群體觀眾反應曲線、演講教練、表情模仿小遊戲。

專案還包含模型訓練與個性化微調：通用模型在 FER+、RAF-DB 和自採資料上訓練，再為每位組員單獨微調一個個性化模型，演示時可在介面上一鍵切換對比。

## 功能

| Lens | 名稱 | 做什麼 |
|---|---|---|
| m0 | Live | 即時顯示每張臉的 7 類表情機率 |
| m1 | Dining Single | 單人用餐情緒時間線，結束後給出評價 |
| m2 | CODE RED | 多人場景下按負面情緒與喚醒度計算風險，持續偏高時報警 |
| m3 | Audience Reactions | 觀眾群體情緒的圓餅圖 + 時間軸，可點選關注某個人 |
| m4 | Speech Coach | 計時演講，結束後由 LLM 生成表情管理建議（未配置 API 時用規則生成） |
| m5 | Mimic Game | 隨機給出目標表情，模仿得分的小遊戲 |
| m6 | Dining Group | 多人用餐：每人每時間桶一票，彙總成群體情緒 |
| m7 | Model Compare | 通用模型與個性化模型對比 |

其他特性：

- **7 個模型預載入**：通用模型 + 6 個個性化模型啟動時全部載入視訊記憶體，介面下拉即可切換
- **多人跟蹤**：IoU 匹配 + EMA 平滑，給每張臉分配穩定的 `track_id`，點選人臉框可鎖定關注物件
- **前端繪製**：後端只推送框和機率（JSON），由前端 Canvas 繪製，單幀資料量約 1 KB
- **推理校準**：針對訓練時過取樣的類別做 logit 調整，並用溫度縮放讓錯誤預測顯示為「不確定」而不是「高置信錯誤」
- **區域網 / 公網訪問**：啟動時列印本機、區域網地址，可選通過 localtunnel 生成公網連結

## 模型結果

| 模型 | 評估集 | 準確率 |
|---|---|---|
| 通用模型 `best.pt`（ResNet18，30 epoch） | 測試集 6,729 張（FER+ / RAF-DB / 自採） | **82.5%** |
| 通用模型 | 某位組員本人的 22 張照片 | 9.1% |
| 個性化模型（在該組員 88 張照片上微調 5 epoch） | 同上 22 張 | **59.1%** |

> 個性化評估樣本很小（22 張），數字只說明「針對個人微調有明顯幫助」，不代表一般效能。完整日誌見 `final_outputs/train.log`、`final_outputs/finetune.log`。

## 技術棧

- **模型**：PyTorch、torchvision ResNet18；訓練使用 label smoothing、mixup、TTA；`distill_hsemotion.ipynb` 嘗試了用 HSEmotion 做知識蒸餾
- **人臉檢測**：MTCNN（facenet-pytorch），裁剪時留 20 px 邊距，與訓練流程保持一致
- **後端**：FastAPI + Uvicorn，WebSocket 雙向通訊
- **前端**：原生 HTML / CSS / JavaScript，Canvas 繪製

## 快速開始

### 環境要求

- Python 3.11
- 推薦 NVIDIA GPU + CUDA（CPU 也能跑，幀率較低）
- 攝影機、Chrome 瀏覽器

### 安裝與執行

```bash
git clone https://github.com/zhy-ai0626/Emotionlens.git
cd Emotionlens

conda create -n emotion python=3.11 -y
conda activate emotion

# 有 NVIDIA 顯示卡時先裝 CUDA 版 PyTorch（以 CUDA 12.4 為例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python main.py
```

啟動後瀏覽器會自動開啟 <http://localhost:8000>。啟動日誌出現 `MTCNN ready (device=cuda)` 說明 GPU 已生效。

### 可選：Speech Coach 的 LLM 建議

在環境變數裡設定 `EMO_LLM_API_KEY`，並在專案根目錄新建 `config.local.json` 寫入 `base_url` 和 `model`（該檔案已被 Git 忽略）。不配置時自動改用規則生成的建議。

演示流程、現場故障排查和演示前檢查清單見 [README_DEMO.md](README_DEMO.md)。

## 專案結構

```text
Emotionlens/
├── main.py                  # 啟動入口：列印訪問地址、可選公網隧道、啟動 Uvicorn
├── backend/
│   ├── server.py            # FastAPI 應用與 /ws WebSocket
│   ├── engine_fer.py        # 檢測 → 裁剪 → 分類 → 跟蹤 的推理引擎
│   ├── config.py            # 模型登錄檔、Lens 登錄檔、各 Lens 參數
│   ├── advice.py            # Speech Coach 的 LLM / 規則建議
│   └── lenses/              # 每個應用場景一個檔案，繼承 BaseLens
├── frontend/                # index.html / app.js / styles.css
├── final_outputs/           # 訓練好的權重（best.pt、personalized_user1–6.pt）與日誌
├── distill_hsemotion.ipynb  # 知識蒸餾實驗
├── test_compare.py          # 模型對比指令碼
└── tests/
```

### 新增一個 Lens

1. 在 `backend/lenses/` 新建檔案，繼承 `BaseLens`，實現 `get_output()`
2. 在 `backend/config.py` 的 `LENS_DEFS` 註冊 id、標題和圖示
3. 在前端 `app.js` 的 `LENS_DEFS` 中加入對應的渲染邏輯

## 致謝

- 資料集：[FER+](https://github.com/microsoft/FERPlus)、[RAF-DB](http://www.whdeng.cn/raf/model1.html)
- 人臉檢測：[facenet-pytorch](https://github.com/timesler/facenet-pytorch)
- 對比模型：[HSEmotion](https://github.com/av-savchenko/hsemotion)

## 授權條款

程式碼採用 MIT 授權條款，見 [LICENSE](LICENSE)。訓練資料集有各自的使用條款（例如 RAF-DB 僅限非商業研究），複用 `final_outputs/` 中的模型權重前請先確認。
