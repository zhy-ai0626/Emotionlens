[English](README.md) · **简体中文** · [繁體中文](README.zh-TW.md)

<div align="center">

# EmotionLens

**实时人脸表情识别 Web 应用：一条情绪识别流水线，接 6 个应用场景**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## 简介

EmotionLens 在浏览器里打开摄像头，后端逐帧检测人脸、识别 7 类表情（neutral / happiness / surprise / sadness / anger / disgust / fear），再把同一条情绪数据流交给不同的 **Lens（应用场景）** 做聚合和展示，例如群体观众反应曲线、演讲教练、表情模仿小游戏。

项目还包含模型训练与个性化微调：通用模型在 FER+、RAF-DB 和自采数据上训练，再为每位组员单独微调一个个性化模型，演示时可在界面上一键切换对比。

## 功能

| Lens | 名称 | 做什么 |
|---|---|---|
| m0 | Live | 实时显示每张脸的 7 类表情概率 |
| m1 | Dining Single | 单人用餐情绪时间线，结束后给出评价 |
| m2 | CODE RED | 多人场景下按负面情绪与唤醒度计算风险，持续偏高时报警 |
| m3 | Audience Reactions | 观众群体情绪的饼图 + 时间轴，可点选关注某个人 |
| m4 | Speech Coach | 计时演讲，结束后由 LLM 生成表情管理建议（未配置 API 时用规则生成） |
| m5 | Mimic Game | 随机给出目标表情，模仿得分的小游戏 |
| m6 | Dining Group | 多人用餐：每人每时间桶一票，汇总成群体情绪 |
| m7 | Model Compare | 通用模型与个性化模型对比 |

其他特性：

- **7 个模型预加载**：通用模型 + 6 个个性化模型启动时全部载入显存，界面下拉即可切换
- **多人跟踪**：IoU 匹配 + EMA 平滑，给每张脸分配稳定的 `track_id`，点击人脸框可锁定关注对象
- **前端绘制**：后端只推送框和概率（JSON），由前端 Canvas 绘制，单帧数据量约 1 KB
- **推理校准**：针对训练时过采样的类别做 logit 调整，并用温度缩放让错误预测显示为“不确定”而不是“高置信错误”
- **局域网 / 公网访问**：启动时打印本机、局域网地址，可选通过 localtunnel 生成公网链接

## 模型结果

| 模型 | 评估集 | 准确率 |
|---|---|---|
| 通用模型 `best.pt`（ResNet18，30 epoch） | 测试集 6,729 张（FER+ / RAF-DB / 自采） | **82.5%** |
| 通用模型 | 某位组员本人的 22 张照片 | 9.1% |
| 个性化模型（在该组员 88 张照片上微调 5 epoch） | 同上 22 张 | **59.1%** |

> 个性化评估样本很小（22 张），数字只说明“针对个人微调有明显帮助”，不代表一般性能。完整日志见 `final_outputs/train.log`、`final_outputs/finetune.log`。

## 技术栈

- **模型**：PyTorch、torchvision ResNet18；训练使用 label smoothing、mixup、TTA；`distill_hsemotion.ipynb` 尝试了用 HSEmotion 做知识蒸馏
- **人脸检测**：MTCNN（facenet-pytorch），裁剪时留 20 px 边距，与训练流程保持一致
- **后端**：FastAPI + Uvicorn，WebSocket 双向通信
- **前端**：原生 HTML / CSS / JavaScript，Canvas 绘制

## 快速开始

### 环境要求

- Python 3.11
- 推荐 NVIDIA GPU + CUDA（CPU 也能跑，帧率较低）
- 摄像头、Chrome 浏览器

### 安装与运行

```bash
git clone https://github.com/zhy-ai0626/Emotionlens.git
cd Emotionlens

conda create -n emotion python=3.11 -y
conda activate emotion

# 有 NVIDIA 显卡时先装 CUDA 版 PyTorch（以 CUDA 12.4 为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python main.py
```

启动后浏览器会自动打开 <http://localhost:8000>。启动日志出现 `MTCNN ready (device=cuda)` 说明 GPU 已生效。

### 可选：Speech Coach 的 LLM 建议

在环境变量里设置 `EMO_LLM_API_KEY`，并在项目根目录新建 `config.local.json` 写入 `base_url` 和 `model`（该文件已被 Git 忽略）。不配置时自动改用规则生成的建议。

演示流程、现场故障排查和演示前检查清单见 [README_DEMO.md](README_DEMO.md)。

## 项目结构

```text
Emotionlens/
├── main.py                  # 启动入口：打印访问地址、可选公网隧道、启动 Uvicorn
├── backend/
│   ├── server.py            # FastAPI 应用与 /ws WebSocket
│   ├── engine_fer.py        # 检测 → 裁剪 → 分类 → 跟踪 的推理引擎
│   ├── config.py            # 模型注册表、Lens 注册表、各 Lens 参数
│   ├── advice.py            # Speech Coach 的 LLM / 规则建议
│   └── lenses/              # 每个应用场景一个文件，继承 BaseLens
├── frontend/                # index.html / app.js / styles.css
├── final_outputs/           # 训练好的权重（best.pt、personalized_user1–6.pt）与日志
├── distill_hsemotion.ipynb  # 知识蒸馏实验
├── test_compare.py          # 模型对比脚本
└── tests/
```

### 新增一个 Lens

1. 在 `backend/lenses/` 新建文件，继承 `BaseLens`，实现 `get_output()`
2. 在 `backend/config.py` 的 `LENS_DEFS` 注册 id、标题和图标
3. 在前端 `app.js` 的 `LENS_DEFS` 中加入对应的渲染逻辑

## 致谢

- 数据集：[FER+](https://github.com/microsoft/FERPlus)、[RAF-DB](http://www.whdeng.cn/raf/model1.html)
- 人脸检测：[facenet-pytorch](https://github.com/timesler/facenet-pytorch)
- 对比模型：[HSEmotion](https://github.com/av-savchenko/hsemotion)

## 许可证

代码采用 MIT 许可证，见 [LICENSE](LICENSE)。训练数据集有各自的使用条款（例如 RAF-DB 仅限非商业研究），复用 `final_outputs/` 中的模型权重前请先确认。
