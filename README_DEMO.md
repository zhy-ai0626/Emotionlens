# EmotionLens 演示指南

演示机（例：i9-275HX / RTX 5070 Ti / 32 GB）上的部署步骤、2 分钟演示脚本和现场排错。功能和原理见 [README.zh-CN.md](README.zh-CN.md)。

---

## 1. 首次安装（约 10 分钟）

```bash
conda create -n emotion-demo python=3.11 -y
conda activate emotion-demo
# RTX 50 系列必须用 CUDA 12.8 或更新的 wheel（12.4 / 12.6 的版本不支持这代显卡）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

确认显卡可用：

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print(torch.ones(2, device='cuda') * 2)"
# 应输出 CUDA: True、显卡型号和 tensor([2., 2.], device='cuda:0')
# 如果提示 "no kernel image is available"，说明 CUDA 版本太旧，重装上面的 cu128 版
```

默认模型 v7 用仓库自带的 YuNet 检测人脸。`requirements.txt` 里的 `facenet-pytorch`（MTCNN）只给对照用的 v1、v2 模型使用，版本固定为 2.5.3，不要升级：2.6.0 要求 torch 低于 2.3。

## 2. 必须到位的文件

```
emotionlens/
├── main.py
├── backend/ …
├── frontend/ …
└── final_outputs/
    ├── best.pt                      # v1，仓库里自带，对照用
    ├── v7_kd/                       # 不在 git 里，从网盘拷过来
    │   ├── best.pt                  # 默认模型
    │   └── personalized_user1.pt … personalized_user6.pt
    └── v2/best.pt                   # 可选，对照用（v4、v6_dinov2 同理）
```

缺 `v7_kd/` 时自动退回 v2；两个都没有就只加载 v1，演示效果会差一截。

## 3. 启动

```bash
python main.py
```

日志里应能看到这几行（括号里是要核对的内容）：

```
classifier device: cuda                      （不是 cpu）
preloaded 11 models: {...}                   （v7 的 7 个是 yunet_align5_224；没拷 v2 / v4 / v6 时数量会少）
YuNet detector ready (face_detection_yunet.onnx)
engine ready (default model best, TTA=True)
[server] Starting uvicorn on 0.0.0.0:8000 …
```

- 显示 `classifier device: cpu`：装成了 CPU 版 torch，按第 1 步重装 CUDA 版。
- 显示 `model … skipped (missing …)`：对应的权重文件没拷全。

浏览器会自动打开 <http://localhost:8000>。点击 **Start camera** 并授权摄像头。

## 4. 2 分钟演示脚本

### 第 1 段（60 秒）：一个人，通用模型 vs 个性化模型

1. 只有你在镜头前，停在「实时分析」。
2. 依次做 7 个表情，每个停 3–5 秒：中性 → 高兴 → 惊讶 → 悲伤 → 愤怒 → 厌恶 → 恐惧。查看「Emotion profile」里的主导表情和七类概率。
3. 在标题旁的模型选择器切换到自己的 `Personalized · userN`，再做一遍。
4. 想并排看：顶部 **More tools → Model compare**，脸上会同时显示两个模型的判断，下方表格逐类对比。

口播要点：「同一张脸、同样的表情，通用模型会认错几类；换成为我微调过的模型就贴合得多。」实测 v7 在 user1 照片上从 62% 提到 75%，user5 从 59% 提到 68%（样本小，只说明趋势；其他组员基本没有变化）。user1 的提升主要是中性脸不再被误判，愤怒两个模型都认不出；user5 的提升来自悲伤。通用模型对新面孔的悲伤和厌恶基本认不出，群体演示以高兴和惊讶为主，个人对比前先自己试一遍。

别拿两个模型显示的百分比直接比：通用模型的把握特意调低过（对新的人原来偏高 19 个百分点），个性化模型没有调，所以后者的数字本来就更高。要比就比**谁认对了**。

### 第 2 段（60 秒）：多人，实时分析 + 会话记录

1. 4–5 个组员一起入镜，停在「实时分析」，先点时间线右上角的重置按钮 清掉旧的时间线。
2. 喊「大家一起笑」→ 时间线上 happiness 上升，饼图偏向高兴；换一种表情时，时间线顶部会出现切换标记。
3. 点某个组员的脸 → 他的框外多一圈虚线，侧栏只显示他；点空白处回到全体。
4. 切到「会话记录」，选 **Everyone**，按 Start，十几秒后按 Stop → 出现整桌的结论卡。

口播要点：「同一条情绪数据流，既能看每个人，也能聚合成整个房间的情绪；会话结束给出一个可读的结论。」

### 结束语

「流程是：YuNet 检测人脸 → 按五个关键点对齐，和训练时一致 → EfficientNet-B0 分类并校准置信度 → IoU 加平滑做多人跟踪 → 不同的 lens 各自聚合 → 通过 WebSocket 推到浏览器绘制。所有模型启动时就加载进显存，切换模型是瞬时的。」

## 5. 现场排错

| 现象 | 原因 | 处理 |
|---|---|---|
| 右上角状态是「Reconnecting…」 | 后端停了或网络断了 | 看终端有没有报错；后端恢复后页面会自动重连（最长 10 秒一次）。正在进行的记录会丢失，需要重新开始 |
| 摄像头区域显示权限说明和 Retry | 浏览器没给摄像头权限 | 地址栏左侧允许摄像头，再点 Retry |
| 提示摄像头被占用 | Zoom、Teams 或另一个标签页在用 | 关掉它们，点 Retry |
| 一直没有人脸框 | 光线太暗、脸太小或太偏 | 看启动日志；开灯、正对镜头 |
| 标题旁的模型选不了 | 会话记录正在进行 | 先按 Stop |
| 设置里「Results per second」低于 10 | 用的是 CPU 版 torch | 按第 1 步检查 `torch.cuda.is_available()` |
| 演讲教练只给出规则建议 | 没配置 LLM | 不影响演示；需要时按 README 配置 `EMO_LLM_API_KEY` 和 `config.local.json` |
| 时间线很乱 | 上一段的数据还在 | 点时间线右上角的重置按钮 |
| 页面样子不对或报错 | 浏览器缓存了旧页面 | Shift + 刷新 |

## 6. 演示前 30 分钟检查清单

- [ ] 启动日志：v7 的 7 个模型都加载，设备是 cuda，默认模型是 best
- [ ] 摄像头画面正常，设置中显示分辨率（640×480 或更高）
- [ ] 设置里 Results per second 稳定在 15 以上
- [ ] 单人：通用模型 → 自己的个性化模型，效果对得上
- [ ] 多人入镜，所有人都有框；点选某个人，侧栏跟着切换
- [ ] 实时分析里重置之后时间线是干净的
- [ ] 会话记录：Everyone → Start → Stop，结论卡正常出现

改动历史和实测数据见 [改进方案.md](改进方案.md)。
