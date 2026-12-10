[English](README.md) · **简体中文** · [繁體中文](README.zh-TW.md)

<div align="center">

# EmotionLens

**在浏览器里实时识别人脸表情：一个情绪模型，接多个应用场景**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-vanilla%20ES%20modules-F7DF1E?logo=javascript&logoColor=black)

</div>

AIT202《深度学习方法与应用》第 10 组期末项目。

一个 ResNet-18 表情模型，上面接若干个应用（lens）。浏览器把摄像头画面发给本机的 FastAPI 服务；服务端逐帧检测人脸、分成 7 类表情、跨帧跟踪同一个人，结果实时显示为单人读数和群体读数。

7 类表情：neutral（中性）· happiness（高兴）· surprise（惊讶）· sadness（悲伤）· anger（愤怒）· disgust（厌恶）· fear（恐惧）。

## 能做什么

| 入口 | 视图 | 显示什么 | 后端 lens |
|---|---|---|---|
| 主导航 | **实时分析** | 人脸准星框、单人或全体平均读数、7 条情绪通道、带「主导情绪切换」标记的时间线 | m3 |
| 主导航 | **会话记录** | 开始 / 结束一次记录，最后给出结论（正面 / 中性 / 负面占比、满意度），可切换「单人」和「全体」 | m1 / m6 |
| More 菜单 | 演讲教练 | 计时练习（10 秒 – 3 分钟），结束后给出指标和建议（配置了 LLM 就用 AI 写，否则用内置规则） | m4 |
| More 菜单 | Code Red | 现场有人愤怒或紧张突然升高、或持续偏高时报警 | m2 |
| More 菜单 | 表情模仿游戏 | 在倒计时内做出目标表情 | m5 |
| More 菜单 | 模型对比 | 通用模型和个性化模型看同一张脸的结果 | m7 |
| 设置（右上角） | 模型、性能、分享 | 选择模型（会话记录进行中会锁定）、查看每秒结果数和往返延迟 | — |

点击一张脸就只看这个人；点击空白处回到全体。`http://localhost:8000/#session` 这样的链接可以直接打开某个视图。

## 快速开始

需要：摄像头；Python 3.10 或 3.11；Chrome、Edge 或 Safari。建议有 NVIDIA 显卡或 Apple 芯片（MPS）；只用 CPU 时每秒不到 5 个结果。

```bash
conda create -n emotion-demo python=3.11 -y
conda activate emotion-demo
# 按机器选 PyTorch 版本，例如 NVIDIA CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**模型权重**（`*.pt`，每个约 45 MB）：仓库里只有旧的 v1 权重（`final_outputs/*.pt`）。默认使用的 v2 权重（`final_outputs/v2/*.pt`）不在 git 里，需要从小组的共享网盘把这个文件夹拷过来。没有它也能启动，只是会用 v1 模型。

```bash
python main.py
```

浏览器会打开 <http://localhost:8000>，允许使用摄像头即可。按 Ctrl+C 停止。

| 参数 | 作用 |
|---|---|
| `--port 8000` | 服务端口 |
| `--no-browser` | 不自动打开浏览器 |
| `--share` | 另外开一个 `localtunnel` 公网链接（需要 Node.js / `npx`）。**这个链接没有登录**，拿到链接的人都能用，只在需要时打开 |
| `EMO_DEVICE=cpu` | 强制指定分类模型的设备（默认顺序 cuda → mps → cpu） |
| `EMO_MODEL=user3` | 新连接默认使用的模型（默认 `best`） |
| `EMO_LOG_LEVEL=DEBUG` | 输出更多后端日志（stderr） |

演讲教练的 AI 建议：设置环境变量 `EMO_LLM_API_KEY`，再在项目根目录的 `config.local.json` 里写 `base_url` 和 `model`（兼容 OpenAI 接口的对话服务）。这个文件已被 git 忽略。

隐私：画面只在内存里分析，不会写到磁盘。

## 模型与准确率

| 模型（设置 → Emotion model） | 文件 |
|---|---|
| General v2，默认 | `final_outputs/v2/best.pt` |
| Personalized user1 … user6 | `final_outputs/v2/personalized_user*.pt`（在 v2 基础上为某一个人微调） |
| General v1，旧版，用于对照 | `final_outputs/best.pt` |

General v2 的测试结果（来自 `final_outputs/v2/history.json`）：

| 测试集 | 准确率 | Macro-F1 | 图片数 |
|---|---|---|---|
| RAF-DB 官方测试集 | 83.1% | 0.76 | 3068 |
| FER+ 官方测试集 | 82.0% | 0.69 | 3536 |
| 自采摄像头数据，没参与训练的人（user5） | 40.0% | 0.35 | 110 |
| …同上，只分正面 / 中性 / 负面三类 | 62.7% | — | 110 |

怎么看这些数字：

- 在公开照片数据集上表现不错；但对**镜头前一个新的人，效果明显变差**。悲伤（召回 0%）和愤怒（7%）几乎认不出来。测试图片只有 110 张，40% 的 95% 置信区间大约是 31%–49%。
- 按 app 实际的推理流程评估（`scripts/compare_models.py`）：v2 在验证用的那个人身上显著好于 v1，但在完全没见过的人身上，提升**不显著**（macro-F1 0.239 → 0.262，95% 置信区间 −0.074 … +0.122）。
- 置信度经过校准（期望校准误差 0.016）：界面显示「60%」时，大约六成是对的。
- 个性化模型对它针对的那个人有帮助（在该人预留的照片上，user1 57% → 69%，user5 41% → 68%；样本很小）。
- 瓶颈在自采数据：只有 6 个人，都是摆拍、表情幅度小。详细分析和下一步见 [改进方案.md](改进方案.md)。

## 工作原理

```
浏览器摄像头 ── JPEG 帧（二进制 WebSocket，背压：最多 2 帧在途）
  → MTCNN 检测人脸 → 按模型自带的裁脸规则裁剪 → 224×224
  → ResNet-18 → 校准后的 7 类 softmax
  → 每个连接独立的跟踪器（IoU 匹配 + 指数平滑，编号稳定）
  → 当前 lens（m1 … m7）生成输出；长时间线只发增量
  → 浏览器画准星框、读数和图表（每个动画帧最多画一次）
```

每个浏览器标签页在服务端都有自己的跟踪器、模型选择、关注对象和 lens 状态，多人同时用互不干扰。模型推理在单独的工作线程里跑，事件循环不会被卡住。

## 目录结构

```
main.py                   启动入口（--share / --port / --no-browser）
backend/
  config.py               唯一的配置来源：类别、裁脸和校准常量、模型注册表、lens 定义
  engine_fer.py           MTCNN + ResNet-18 推理（共享、只读）
  tracker.py              每个连接一个的人脸跟踪器
  server.py               FastAPI：GET /config、GET /models、WebSocket /ws
  delta.py                时间线增量编码
  advice.py               演讲教练建议（LLM 或规则）
  lenses/                 每个 lens 一个类（m1 … m7）
frontend/                 原生 ES 模块，不需要构建
  index.html, styles.css  页面骨架和全部样式
  main.js                 入口：状态、服务器消息、渲染循环
  js/                     传输、摄像头、准星层、关注对象、侧栏、图表、模型、图标、配置
  js/lenses/              每个 lens 一个面板组件 + index.js（视图表）
  DESIGN.md               设计规范：颜色字体、组件、布局、模块依赖
  app.js                  给缓存了旧页面的浏览器用的刷新脚本
training/                 数据采集、数据集合并、训练、Colab 笔记本
                          （见 training/README_training.md）
scripts/                  模型对比和自采数据评估
tests/                    pytest 测试 + 前端单元测试（Node）
final_outputs/            权重（v2 不在 git 里）和训练记录
```

`training/raw/` 和 `training/raw_face/` 是真人的人脸照片，永远不提交。

## 测试

```bash
pip install -r requirements-dev.txt
python -m pytest tests
node --test tests/frontend/*.test.mjs   # 前端逻辑；装了 Node 18+ 时 pytest 也会顺带跑
```

WebSocket 和裁脸一致性测试需要模型权重和 `facenet-pytorch`，缺少时会自动跳过。

## 延伸阅读

- [frontend/DESIGN.md](frontend/DESIGN.md)：界面设计规范、功能分层、模块依赖
- [改进方案.md](改进方案.md)：项目体检、已修复的问题、实测结果和下一步
- [training/README_training.md](training/README_training.md)、[training/README_capture.md](training/README_capture.md)：训练和数据采集
- [README_DEMO.md](README_DEMO.md)：演示机部署和 2 分钟演示脚本

## 许可证

[MIT](LICENSE) © 2026 zhy-ai0626。训练用的公开数据集（FER+、RAF-DB）有各自的许可；自采的人脸照片不公开。
