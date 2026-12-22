# EmotionLens 前端设计规范

> 2026-12-10。改界面前先读这一份；样式只通过下面的 token 写，新组件先查第 4 节有没有现成的。

## 1. 设计主题：光学测量仪

把应用当成一台**表情测量仪**：摄像头是传感器和准星，7 种情绪是 7 条校准过的通道。

- **唯一的视觉记忆点**是摄像头 HUD：四角准星、上/左两条刻度尺、摄像头启动时扫过一次的校准线、人脸的角标准星框。其他地方保持安静。
- **颜色分工**：数据颜色只来自 7 条情绪通道；强调色（离子青）只表示「你在哪、选中了谁」；红色只表示警报。
- 不再使用任何 Pokémon 元素（精灵球、属性名 ELECTRIC/WATER…、黄青卡通配色、emoji 图标）。

## 2. Token（`styles.css` 第 1 节）

### 颜色

| token | 值 | 用途 |
|---|---|---|
| `--bg` | `#070B12` | 页面底色（深蓝黑，不用中性 #111） |
| `--panel` | `#0C1320` | 面板 |
| `--raised` | `#111B2B` | 悬停、进度条轨道 |
| `--rule` / `--rule-strong` | `#1E2A3D` / `#2C3B54` | 分隔线、边框 |
| `--text` / `--text-dim` / `--text-faint` | `#DCE6F2` / `#8798B0` / `#5B6B83` | 正文 / 次要（对 panel 对比度约 6.4:1）/ 仅装饰 |
| `--accent` | `#67E8F9` | 当前标签、选中人、焦点框、主按钮 |
| `--alert` | `#FF4D6D` | CODE RED、停止按钮、错误 |
| `--ok` / `--warn` | `#4ADE80` / `#FBBF24` | 已连接 / 人暂时离开画面 |

情绪通道 `--c-<emotion>`：neutral `#94A3B8`、happiness `#FACC15`、surprise `#F472B6`、sadness `#60A5FA`、anger `#FB923C`、disgust `#A3E635`、fear `#A78BFA`。
**这是唯一来源**：`js/config.js` 的 `loadThemeColors()` 在启动时读这些变量，侧栏、画布准星、图表用的是同一组值。

### 字体

| token | 字体 | 用途 |
|---|---|---|
| `--font-display` | Chakra Petch 600 | 标题、主读数名称（方正、机械感） |
| `--font-body` | IBM Plex Sans | 正文、按钮 |
| `--font-mono` | IBM Plex Mono | **只用于数字读数**（百分比、计时、fps），等宽数字不跳动 |

字号阶梯（根 14 px，手机 15 px）：`--fs-xs` 11 · `--fs-sm` 12 · `--fs-md` 14 · `--fs-lg` 16 · `--fs-xl` 22 · `--fs-2xl` 30。
文案一律句首大写（sentence case），不用全大写标签。

### 形状与间距

`--r-sm` 4 px（控件）、`--r-md` 8 px（面板）；间距以 4 的倍数为主（8 / 12 / 16 / 20 / 24）。不用投影区分层级，用 1 px 边框；只有弹出层（More 菜单、警报横幅）有投影。

## 3. 信息架构（功能整合）

| 入口 | 视图 | 后端 lens | 说明 |
|---|---|---|---|
| 主导航 | **Live analysis** | m3 | 合并了原 Live（m0）和 Audience（m3）：准星框、单人/群体读数、情绪通道、时间线、累计分布 |
| 主导航 | **Session record** | m1 / m6 | 合并了原 Dining·1 和 Dining·Group：同一套 开始→图表→结论 流程，用「One person / Everyone」切换；录制中锁定切换 |
| More 菜单 | Speech coach | m4 | 计时练习 + 建议 |
| More 菜单 | Code Red | m2 | 群体负面情绪警报 |
| More 菜单 | Mimic game | m5 | 模仿表情小游戏 |
| More 菜单 | Model compare | m7 | 通用模型 vs 个性化模型（研究/调试用） |
| 设置抽屉 | 模型选择、中性表情校准、fps/延迟、分享说明、隐私说明 | — | 原来挤在顶栏 |

后端 7 个 lens 全部保留（`backend/` 未改）；后端的 m0（不跑 lens）不再在界面出现。旧链接 `#m1`…`#m7` 仍可用，会跳到对应视图。

**加一个功能**：写 `js/lenses/<name>.js`（接口见 `js/lenses/shared.js` 顶部注释）→ 在 `js/lenses/index.js` 的 `LENSES` 和 `VIEWS` 登记（`tier: 'core' | 'more'`）→ 在 `index.html` 加对应入口。CSS 里不需要写 mode id。

## 4. 组件

| 组件 | class | 规则 |
|---|---|---|
| 面板 | `.panel` + `.panel__head` / `.panel__title` | 标题用 `--text-dim` 小字，句首大写 |
| 按钮 | `.btn`（主）/ `.btn--ghost`（次）/ `.btn--danger`（停止） | 一个面板最多一个主按钮；文案写动作本身（Start / Stop / New session） |
| 分段切换 | `.segmented` + `.segmented__opt[aria-pressed]` | 同一功能的变体（Session 的单人/全体） |
| 时长药丸 | `.dur-pill[aria-pressed]` | 运行中禁用 |
| 会话控制条 | `createSessionControls()` | 时长 + 计时 + Start/Stop，m1/m4/m6 共用 |
| 结论卡 | `createVerdictCard()` | m1/m6 共用；正/中/负三条比例 |
| 图例 | `createLegend()` | 图表自身不画图例，每个面板一份共享图例 |
| 图表 | `.chart-box--pie` / `--line` / `--grow` | 只通过 `js/charts.js` 创建；重绘节流 250 ms；Chart.js 加载失败时显示说明 |
| 圆环 | `createRing()` | 0–1 的进度 |
| 情绪图标 | `emotionGlyph()` / `setGlyph()` | 精灵图 `#emo-<emotion>`，颜色 = 通道色 |
| 界面图标 | `icon('i-…')` / `<svg class="icon"><use href="#i-…"/>` | 24×24，描边 1.75，`currentColor` |
| 中性校准 | `js/calibration.js` | 主按钮在采集中变成 Cancel（始终可退出）；录制中锁定；显示内容由纯函数 `calibrationView()` 决定 |
| 状态胶囊 | `.status-chip(.connected)` | 连接状态 |
| 准星 | `js/overlay.js` | 角标 + 淡框；选中人加虚线强调色外框；标签 = 深色底 + 通道色左条 + 等宽字 |

## 5. 布局与响应式

```
≥ 961 px                                   ≤ 960 px            ≤ 640 px
┌ brand ───────────── status · settings ┐  单列：             顶栏紧凑；
├ Live | Session ················ More ▾┤  传感器在上，       More 变底部抽屉；
│ ┌ sensor (sticky) ┐ ┌ readouts ──────┐│  读数在下。         ≤ 400 px 未选中标签
│ │ HUD + reticles  │ │ title / meta   ││  摄像头高度留出     只显示图标（名字仍
│ │                 │ │ dominant       ││  180 px 看到读数。  保留给读屏）。
│ └─────────────────┘ │ channels       ││
│                     │ lens panel     ││
│                     └────────────────┘│
```

- 文字左对齐；数字右对齐（等宽）。
- 摄像头框按真实宽高比（`--cam-ar`）显示，并按视口高度限宽，整帧始终能看全，准星与画面对齐。
- 桌面端摄像头 `position: sticky`，右侧长面板滚动时画面不离开视线。
- 已验证：375 × 812、768 × 1024、1280 × 720/800、1440 × 860，无横向溢出。

## 6. 动效

只做两类：**回应操作**（切换视图 0.2 s 淡入、抽屉滑入、按钮按下、读数变化时图标轻微放大一次）和**状态信号**（连接点、REC 点 2 s 一闪、警报 ≤ 1 次/秒）。
装饰性动效只有一个：摄像头启动时的校准扫描线，只扫一次。
`prefers-reduced-motion: reduce` 时全部关闭（扫描线隐藏，警报边框常亮不闪）。

## 7. 可访问性底线

- 所有可交互元素有可见焦点（`:focus-visible` 2 px 强调色）。
- 图标按钮有文字名（`.sr-only`）；窄屏隐藏的标签用视觉隐藏，不用 `display: none`。
- More 菜单：原生 Popover（Esc / 点外部关闭）+ 方向键切换；设置用原生 `<dialog>`（焦点锁定、Esc）。
- 颜色不是唯一信息：情绪同时有名字和图标，正/负情绪有文字标签。

## 8. 模块依赖（无循环）

```
config ← dom ← icons
  ↑       ↑      ↑
  ├── transport, delta, camera, focus, models, calibration, charts, overlay, sidebar
  │                                       ↑
  └── lenses/shared ← lenses/*.js ← lenses/index (VIEWS) ← main.js
```

- `main.js` 是唯一的装配点：持有状态、收消息、每帧渲染一次。
- lens 组件只通过 `ctx`（send / control / focus / faces / store / requestRender）和外界交流，不直接碰 WebSocket 和别的面板。
- 纯逻辑（delta、focus、命中测试、采集尺寸、视图表、校准状态）有单元测试：`node --test tests/frontend/*.test.mjs`。
