# RoboCheck

[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-10b981.svg)](https://wangshilei23.github.io/RoboCheck/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-38bdf8.svg)](pyproject.toml)
[![Zero-Dep Core](https://img.shields.io/badge/Core-Zero%20Dependencies-0ea5e9.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-58%20Passed-22c55e.svg)](tests/)
[![Frontend](https://img.shields.io/badge/App-Desktop%20%2B%20Three.js%20%2B%20Pages-a855f7.svg)](web/)

**面向具身智能多模态数据（UMI / Ego / ROS2 MCAP / LeRobot v2 & v3 / 纯视频）的本地只读 3D 轨迹质检、纯视频第一级硬质检与图像-轨迹一致性校验桌面工作台。**

*Zero-dependency core, 100% local read-only Embodied AI data QA desktop/web workbench: 3D trajectory diagnostics (UMI / Ego / ROS2 `.mcap` / LeRobot v2 & v3), pure-video Level-1 hard QA, sensor mounting orientation alignment, and FFmpeg/FFprobe visual-pose cross-verification.*

> **🌐 免安装在线交互体验（GitHub Pages）**：[https://wangshilei23.github.io/RoboCheck/](https://wangshilei23.github.io/RoboCheck/)（内置 3 组合成轨迹与同步视频 + 100 条模拟批量质检队列）

---

## 界面预览

### 1. 单条 3D 复核：双臂 200Hz 轨迹 + 定位器朝向自动对齐 + 图像-轨迹一致性校验（视频已脱敏）
![RoboCheck 3D Inspector](docs/assets/demo_inspector_3d.png)

### 2. 批量质检队列：100 条安全上限 + 随时暂停/断点续检 + 坏片自动置顶（内置合成队列）
![RoboCheck Batch QA Queue](docs/assets/demo_batch_queue.png)

---

## 核心工程原则

1. **100% 本地只读，绝不污染原数据目录**：所有断点状态（含源文件修改时间 `mtime_ns` 与阈值配置指纹）、质检报告、设备 3D 模型配置与 FFmpeg 浏览器转码缓存全部独立存放在外部 `.robocheck_cache/`；本地 POST 接口内置本机 `Origin` 与 `application/json` CSRF 防护。
2. **桌面独立窗口 + GitHub Pages 双形态同源**：本地支持通过 `robocheck app` 一键拉起无地址栏独立桌面窗口（带自定义品牌图标与一键创建桌面快捷方式），Three.js 采用**按需渲染**（待机或切在批量队列页时 0% GPU 占用）；纯静态 `web/` 同时可直接托管至 GitHub Pages 免安装体验。
3. **零重型第三方依赖核心，离线工控机与普通核显本开箱即跑**：核心体检引擎、Horn/Umeyama SE(3) 配准、相对旋转朝向对齐、纯 Python ROS2 `.mcap` 二进制解析（支持无压缩/`zlib`）、TUM/CSV/JSONL 解析、纯视频第一级硬质检（依赖系统 `ffmpeg/ffprobe`）与多线程 HTTP 服务全部基于 Python 3.9+ 标准库实现（仅 `HDF5` / `LeRobot Parquet` / `zstd MCAP` 按需可选 `h5py` / `pyarrow` / `zstandard`）。

---

## 核心功能一览

| 模块 | 解决的真实数采痛点 | 核心实现能力 |
| :--- | :--- | :--- |
| **📦 多格式统一发现与装配** | 现场原始包（MCAP / TUM / UMI）、训练数据（LeRobot / HDF5）与纯视频分散在不同工具中 | 原生支持 **ROS2 `.mcap`**（纯标准库解析 `PoseStamped / Pose / Odometry / TFMessage / JointState / Float64` 与 JSON 通道，自动识别单/双臂）、**完整 LeRobot v2 / v3**（自动读取 `meta/info.json` 与 `episodes.*`，支持 v3 多条合并分块按 `episode_index` 拆分并自动配对 `videos/` 双路视频）、**TUM / CSV / JSON / JSONL** 及可选 `HDF5`，自动合并左右手双臂会话并过滤 `.tmp.` 残片 |
| **🎬 纯视频第一级硬质检（L1）与大屏自动切换** | 无位姿的纯视频预训练/采集片段里混杂黑屏、卡死、失焦、过曝或全程静置废片，直接喂 VLM 又慢又贵 | 同一队列自动发现未绑定轨迹的独立视频与双路纯视频，单趟 `ffprobe` 容器头校验 + `64×36` 灰度抽帧（实测 1280×960@40fps 单条 **~370 ms**），检出**无法解码、时长过短、帧率/分辨率不足、黑帧遮挡、画面卡死冻结、持续模糊失焦（Laplacian）、严重过曝、闪帧跳切、静滞无效占比**及 `timestamps.csv` 偏差；点开「视频复核」时自动休眠 3D 画布并切为**大屏视频舞台 + 运动能量 MAD / 清晰度曲线 + 可点击故障时间轴** |
| **📊 批量流式质检队列与脱敏评测** | 批量数据逐条回放看不过来，长路径挤出操作按钮、改阈值重跑与统计口径繁琐 | 默认 **100 条安全上限**，支持**随时暂停 & 配置指纹/`mtime_ns` 自动失效续检**、`SYSTEM` 工具异常与数据故障隔离、`FAIL → WARN → PASS` 自动置顶、长路径省略 + 右侧操作列吸边固定、窄屏自适应、人工复核打标（放行/待修片/剔除）与**一键导出纯脱敏评测统计（精确率/召回率/误报率/耗时）** |
| **🤖 多类真机与纯视频自适应** | 机械臂、手持 UMI、无夹爪 Ego 相机与纯视频混测时容易互相误报 | 自动识别**固定底座机械臂、手持单/双臂 UMI、无夹爪自由空间 Ego 相机、纯视频**四类数据，动态开关底座围栏与夹爪检测并在报告中显式列出 `SKIP` 规则清单；自动匹配世界坐标系朝上轴（真机裸轨 `Y↑`、标准轨/机械臂 `Z↑`），无夹爪模式自动切换角速度曲线与双面相机 3D 造型 |
| **🧭 定位器安装朝向自动对齐 & 同目录复用** | 裸轨保留了真实双手间距，但定位器安装存在固定旋转偏差；静置会话因缺少转动导致单条解不出朝向 | 纯标准库求解同源双轨相对旋转方程（$\vec{\omega}_{\text{raw}} = R_{\text{ext}}\,\vec{\omega}_{\text{merged}}$），按时间戳配对反推 3-DoF 固定安装旋转 $R_{\text{ext}}$；新增**同目录固定安装朝向缓存与兄弟会话自动复用**，静置或少转动会话自动复用同批动态会话求得的硬件朝向 |
| **🔍 细粒度物理体检 + 图像-轨迹一致性校验** | 光学小毛刺、持续掉帧、缺单侧视频与视位时间偏移难以靠肉眼定位 | 结合**局部线性预测残差（7~50 mm）+ 非物理加速度尖峰（>28 m/s²，含抖动防误报）**检出微跳变，覆盖**整段采样丢帧率**与**缺失视频**拦截；优先按 `timestamps.csv`（无表时用帧差-角速互相关）对齐视频与轨迹时间偏移，再结合 FFmpeg 帧差辅助区分疑似定位毛刺、画面同步动作与静止停顿 |
| **📐 双轨 SE(3) 精度评估** | 视觉定位与动捕真值坐标系未对齐，无法量化毫米级漂移 | 纯标准库实现 **Horn 单位四元数 + 4×4 Jacobi 特征值** SE(3) 刚体配准（`det(R)=+1`，1-to-1 原帧号索引对齐防错位），输出 `ATE RMSE / Median / P95 / Max` 与 `RPE` 毫米指标，并在 3D 视图中渲染误差热力轨 |
| **🖥️ 轻量桌面 App 壳 + 按需渲染 3D 沙盘** | 普通浏览器标签页易误关，持续 60FPS WebGL 渲染在轻薄本不插电时发热卡顿 | `robocheck app` 无黑窗拉起独立桌面窗口（自动复用/启动后台、支持一键创建桌面快捷方式）；Three.js 采用**按需渲染**（静止/切回队列页 0% GPU）+ 超长轨保留故障点显示抽稀，支持自定义 `.glb/.stl/.obj` 3D 模型持久化导入与 FFmpeg 按需 H.264 转码缓存（完整 RFC 9110 `Range` 拖拽） |

---

## 系统数据流架构

```mermaid
flowchart LR
    A["本地数据目录 (100% 只读)<br/>ROS2 MCAP / LeRobot v2-v3 / TUM / CSV / JSONL / 纯 MP4"] --> B["多模态发现与装配<br/>左右手合并 · LeRobot 分块拆分 · 跨节点配视频 · 独立纯视频发现"]
    B --> C{"模态分流"}
    C -->|3D 轨迹数据| D["几何对齐与物理体检<br/>Horn SE(3) · 旋转朝向对齐/同目录复用 · 跳变/毛刺/丢帧/视位校验"]
    C -->|无位姿纯视频| E["纯视频 L1 硬质检<br/>FFprobe 容器头 · 黑帧/卡死/模糊/过曝/闪帧/静滞占比"]
    D --> F["断点续检批量队列<br/>.robocheck_cache 原子持久化 + 配置指纹"]
    E --> F
    F --> G["独立桌面窗口 / Web 复核台<br/>3D 按需渲染沙盘 ↔ 纯视频大屏舞台自动切换"]
    F --> H["验收清单 & 脱敏评测导出<br/>batch_manifest / benchmark.json"]
```

---

## 快速开始

### 1. 以独立桌面 App 窗口启动（推荐）

```bash
# 创建桌面快捷方式（Windows 生成带品牌图标的 RoboCheck.lnk，无黑窗双击即开）
python -m robocheck app --install-shortcut

# 或命令行直接以无地址栏独立桌面窗口启动（自动复用或静默拉起后台服务）
python -m robocheck app --port 8790
```

### 2. 启动本地 Web 服务或后台永久常驻

```bash
# 方式 A：前台启动（按 Ctrl+C 安全退出）
python -m robocheck serve --port 8790

# 方式 B：后台永久常驻 + 开机自启（关闭终端 / 重启电脑后依然在后台无黑框运行）
python -m robocheck service start --port 8790 --autostart
python -m robocheck service status
python -m robocheck service stop

# 启动时直接预扫描指定原始数据目录（默认安全上限 100 条，原目录严格只读）
python -m robocheck serve /path/to/your/dataset_root --limit 100 --port 8790
```

### 3. 命令行无头批量体检（适合产线脚本 / CI 质量门禁）

```bash
python -m robocheck check /path/to/your/dataset_root --limit 100 --out batch_manifest.json
```

### 4. 免改源码适配任意自定义列名 / 单位

如果待检目录的 CSV 列名或时间单位较特殊，只需复制 [profile.example.json](profile.example.json) 为 `profile.local.json` 放到数据根目录（已被 `.gitignore` 自动忽略），指定字段映射与单位（`s / ms / us / ns`、`m / mm`、`coord_mode`）即可无缝扫描。

---

## 实测性能与测试覆盖

> 实测环境：Windows 11 · Python 3.9.12（纯标准库，未启用 NumPy 加速）

| 基准项 | 实测结果 |
| :--- | :--- |
| 单条 **10,000 帧**轨迹全规则体检（跳变 + 小毛刺 + 冻结 + 丢帧率 + 围栏） | **< 200 ms**（本机实测中位数 `~185 ms`） |
| 单条 **1280×960 @ 40 FPS** 真机纯视频全片 L1 硬质检（FFprobe + 灰度抽帧） | **~370 ms** |
| **480 帧**合成双轨 Horn/Umeyama SE(3) 配准与 ATE/RPE 评估 | **~2.0 ms**（合成偏置 `97.7mm` → 配准后 `6.58mm` RMSE） |
| 合成双轨相对旋转朝向对齐恢复残差（Python & JS 双端一致） | **< 0.01°**（纯旋转子问题，支持同目录静置会话自动复用） |
| **100 条**嵌套目录批量全量质检（24,000 帧 + 逐条原子落盘） | **~1.05 s** |
| 自动化测试套件（核心算法 + 纯视频 L1 + MCAP/LeRobot v2-v3 + 桌面壳 + 后台守护 + HTTP/CSRF） | **58 / 58 PASS**（CI 云端含 FFmpeg 全量实跑） |

运行全部测试：

```bash
python -m unittest discover -s tests -v
```

---

## 项目结构

```text
RoboCheck/
├── robocheck/
│   ├── schema.py            # 统一只读 Episode / Frame / Workspace / device_mode 数据结构
│   ├── alignment.py         # 纯标准库 Horn/Umeyama SE(3) 配准 + 相对旋转朝向对齐
│   ├── analyzer.py          # 定位跳变、小毛刺、丢帧率、冻结、围栏、双臂与 SKIP/SYSTEM 分层体检引擎
│   ├── visual_verify.py     # FFprobe 容器校验 + timestamps.csv/互相关时间偏移对齐 + FFmpeg 视位校验
│   ├── video_qa.py          # 纯视频第一级硬质检引擎（黑帧、卡死、模糊、过曝、闪帧、静滞占比）
│   ├── batch.py             # 100条安全上限 + 配置指纹断点续检 + 并发代际隔离 + 脱敏评测统计导出
│   ├── device_rig.py        # 持久化 3D 设备模型（内置 UMI / Ego 相机 / 自定义网格）与朝向配置
│   ├── server.py            # ThreadingHTTPServer + 批量/评测 API + RFC 9110 Range + 本地 CSRF 防护
│   ├── service.py           # 跨平台无黑框后台守护与免管理员开机自启（start / stop / status）
│   ├── desktop.py           # 轻量独立桌面 App 窗口启动壳与跨平台桌面快捷方式管理（robocheck app）
│   ├── cli.py               # 命令行入口：app / serve / service / check / mock
│   ├── mock_gen.py          # 纯标准库合成轨迹与同步 H.264 测试视频生成器
│   └── loaders/
│       ├── discovery.py     # 递归多模态发现、左右手合并、同目录外参复用、跨节点视频与纯视频发现
│       ├── mcap_loader.py   # 纯标准库 ROS2 .mcap (MCAP v0 + CDR1/JSON) 单/双臂解析器
│       ├── lerobot_loader.py# 完整 LeRobot v2/v3（meta/info.json + v3 分块拆分 + 双路视频配对）
│       └── parsers.py       # TUM / CSV / JSON / JSONL / 夹爪插值（HDF5/Parquet 可选依赖）
├── web/                     # 零编译纯静态前端（独立桌面窗口 & GitHub Pages 同源）
│   ├── index.html           # 批量质检队列 ↔ 单条 3D / 纯视频大屏自动切换复核工作台
│   ├── manifest.json        # 独立 App 窗口清单
│   ├── assets/              # 矢量与多分辨率品牌图标（.svg / .ico / .png）
│   ├── css/style.css        # 深色工业遥测风界面（固定操作列 + 窄屏适配）
│   ├── js/                  # diagnostics.js / viewer3d.js（按需渲染）/ charts.js / batch_ui.js / app.js
│   └── demos/               # 3 组内置合成演示样例（JSON + 轻量 H.264 MP4）
├── docs/assets/             # 脱敏界面预览截图（用于 README）
├── tests/                   # 58 项全链路单测（含纯视频 L1、MCAP、LeRobot v2/v3、桌面壳与 HTTP/CSRF）
├── .github/workflows/ci.yml # Ubuntu + FFmpeg + Python 3.12/3.13 + Node 22 CI & GitHub Pages 自动部署
└── profile.example.json     # 自定义列名与时间单位映射模板
```

## License

[MIT](LICENSE)
