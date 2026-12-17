# RoboCheck

[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-10b981.svg)](https://wangshilei23.github.io/RoboCheck/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-38bdf8.svg)](pyproject.toml)
[![Zero-Dep Core](https://img.shields.io/badge/Core-Zero%20Dependencies-0ea5e9.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-45%20Passed-22c55e.svg)](tests/)
[![Frontend](https://img.shields.io/badge/Web-Three.js%20%2B%20GitHub%20Pages-a855f7.svg)](web/)

**面向具身智能数据采集（UMI / Ego / 机械臂遥操）的本地只读 3D 轨迹批量质检、传感器朝向对齐与视位交叉验证工作台。**

*Zero-dependency core, 100% local read-only 3D trajectory batch QA, `AX=XB` SO(3) mounting orientation alignment, and FFmpeg/FFprobe visual-pose cross-verification workbench for Embodied AI data pipelines.*

> **🌐 免安装在线交互体验（GitHub Pages）**：[https://wangshilei23.github.io/RoboCheck/](https://wangshilei23.github.io/RoboCheck/)（内置 3 组合成轨迹与同步视频 + 100 条模拟产线批量质检队列）

---

## 界面预览

### 1. 单条 3D 复核：双臂 200Hz 加粗 `Line2` 裸轨 + `AX=XB` 旋转朝向对齐 + 视位交叉验证（视频画面已脱敏）
![RoboCheck 3D Inspector](docs/assets/demo_inspector_3d.png)

### 2. 批量质检队列：100 条安全上限 + 随时暂停/断点续检 + 坏片自动置顶（内置合成队列）
![RoboCheck Batch QA Queue](docs/assets/demo_batch_queue.png)

---

## 核心工程原则

1. **100% 本地只读，绝不污染原数据目录**：所有断点状态（含修改时间 `mtime_ns` 与阈值配置指纹）、质检报告、设备 3D 模型配置与 FFmpeg 浏览器转码缓存全部独立存放在外部 `.robocheck_cache/`，中途随时暂停或中断均不会写入原数据盘；本地 POST 接口内置本机 `Origin` 与 `application/json` CSRF 防护。
2. **双形态同源引擎**：纯静态 `web/` 可直接部署至 **GitHub Pages** 免安装在线体验（内置 3 组合成样例 + 100 条模拟队列，纯 JS 诊断算法与 Python 引擎同源一致）；本地运行 `robocheck serve` 解锁递归扫描本地大目录、多节点视频配对、断点续检、可选 `HDF5 / LeRobot` 适配器与 FFmpeg/FFprobe 视位校验。
3. **零重型第三方依赖核心，离线工控机开箱即跑**：核心体检引擎、Horn/Umeyama SE(3) 配准、`AX=XB` 旋转朝向对齐、TUM/CSV/JSONL 解析与多线程 HTTP 服务全部基于 Python 3.9+ 标准库实现（仅 `HDF5` / `LeRobot Parquet` 分别按需可选 `h5py` / `pyarrow`）。

---

## 核心功能一览

| 模块 | 解决的真实数采痛点 | 核心实现能力 |
| :--- | :--- | :--- |
| **📊 批量流式质检队列与脱敏评测** | 产线批量数据肉眼逐条回放看不过来，且改阈值重跑、异常复核统计繁琐 | 递归扫描自动发现 `TUM .txt / CSV / JSON / JSONL`（及可选 `HDF5 / LeRobot`），自动合并左右手双臂会话、跨同会话兄弟相机节点配对视频并跳过 `.tmp.` 残片；默认 **100 条安全上限**，支持**随时暂停 & 配置指纹/mtime 自动失效续检**、`SYSTEM` 工具异常隔离、`FAIL → WARN → PASS` 自动置顶、人工复核打标与**一键导出纯脱敏评测统计（精确率/召回率/误报率/耗时）** |
| **🤖 三类设备形态自适应** | 机械臂、手持 UMI 与无夹爪 Ego 相机混测时容易误报越界/夹爪异常 | 自动识别 **`robot_arm`（固定底座机械臂）**、**`handheld_umi`（单/双臂手持 UMI）**、**`ego_camera`（无夹爪自由空间 6DoF 相机）**，动态开关底座围栏与夹爪检测并在报告中显式记录 `SKIP` 规则清单，无夹爪模式自动切换角速度遥测曲线与双面相机 3D 造型 |
| **🧭 `AX=XB` 旋转安装朝向对齐（$SO(3)$）** | 裸轨保留了真实世界坐标和双手间距，但 Tracker 安装朝向与夹爪坐标系存在固定旋转偏差 | 纯标准库实现多跨度本体相对旋转子方程求解（$\vec{\omega}_{\text{raw}} = R_{\text{ext}}\,\vec{\omega}_{\text{merged}}$），按时间戳配对同源双轨反推固定 3-DoF 安装旋转 $R_{\text{ext}}$（不解杆臂平移），保留裸轨真实双手间距的同时自动摆正 3D 模型朝向，亦可在设备工作室手动选用安装预设 |
| **🔍 细粒度物理体检 + FFmpeg/FFprobe 视位校验** | 光学小毛刺、持续掉帧、漏传视频残片与音画时间偏移难以靠肉眼发现 | 结合 **局部线性预测残差（7~50mm）+ 非物理加速度尖峰（>28 m/s²）** 检出微跳变（含时间抖动防误报门槛），新增**整段采样率与累计丢帧率（`drop_rate`）**及**缺失视频（`missing_video`）**拦截；本地模式下通过 `ffprobe` 校验视频容器/帧数一致性，优先读取 `timestamps.csv`（无表时用帧差-角速互相关）对齐视位时间偏移，再以可配置 MAD 阈值辅助判别「疑似定位毛刺 / 疑似同步动作 / 疑似静止停顿」及黑帧/卡死 |
| **📐 双轨 SE(3) 精度评估** | 视觉定位与动捕真值坐标系未对齐，无法量化毫米级误差与漂移段 | 纯标准库实现 **Horn 单位四元数 + 4×4 Jacobi 特征值** 刚体配准（`det(R)=+1`，1-to-1 原帧号索引对齐，兼容中间 `NaN` 与局部缺真值帧），输出 `ATE RMSE / Median / P95 / Max` 与 `RPE` 毫米指标，并在 3D 视图中渲染绿→黄→红误差热力轨 |
| **🧊 Three.js 3D 沙盘与设备工作室** | 2D 画面难以察觉三维超臂展、压桌面、姿态反转或双臂空间错位 | Three.js 加粗 `Line2` 全程/已走进度轨 + 双路同步鱼眼视频 + 同步遥测曲线锁定回放；支持实时拖动安全围栏滑块联动重算，支持导入自定义 `.glb / .gltf / .stl / .obj` 3D 模型与 2 张参考图并持久化保存 |
| **🎬 只读 FFmpeg 转码缓存** | 采集端 MJPG / `mp4v` 视频在浏览器 `<video>` 无法播放或无法拖拽 | 后端按需探测编码，不兼容时自动转码为 H.264 `yuv420p` + `faststart` 落入独立缓存，支持完整 RFC 9110 HTTP `206`（含后缀 `bytes=-N`）分段拖拽 |

---

## 系统数据流架构

```mermaid
flowchart LR
    A["本地数据目录 (100% 只读)<br/>TUM / CSV / JSONL (+可选 HDF5/LeRobot) + MP4"] --> B["多模态发现与装配<br/>左右手合并 · 跨节点配视频 · 夹爪插值"]
    B --> C["设备形态识别与几何对齐<br/>robot_arm / handheld_umi / ego_camera<br/>AX=XB 旋转朝向对齐 + Horn SE(3)"]
    C --> D["物理规则体检 + FFmpeg/FFprobe 视位校验<br/>跳变 · 小毛刺 · 丢帧率 · 冻结 · 时间偏移对齐"]
    D --> E["断点续检批量队列<br/>.robocheck_cache 原子持久化 + 配置指纹"]
    D --> F["Web 3D 复核工作台<br/>Three.js Line2 · 同步视频 · 遥测曲线"]
    E --> G["验收清单 & 脱敏评测导出<br/>batch_manifest / benchmark.json"]
```

---

## 快速开始

### 1. 启动本地 3D 与批量质检工作台（推荐）

```bash
# 方式 A：前台启动（适合临时调试，按 Ctrl+C 退出）
python -m robocheck serve --port 8790

# 方式 B：后台永久常驻 + 开机自启（关闭终端 / 关机重启后依然在后台无黑框运行）
python -m robocheck service start --port 8790 --autostart

# 查看后台运行状态 / 彻底停止并取消开机自启
python -m robocheck service status
python -m robocheck service stop

# 或启动时直接预扫描指定原始数据目录（默认安全上限 100 条，原目录严格只读）
python -m robocheck serve /path/to/your/dataset_root --limit 100 --port 8790
```

浏览器打开 `http://127.0.0.1:8790` 即可使用。

### 2. 命令行无头批量体检（适合产线脚本 / CI 质量门禁）

```bash
python -m robocheck check /path/to/your/dataset_root --limit 100 --out batch_manifest.json
```

### 3. 免改源码适配任意自定义列名 / 单位

如果待检目录的 CSV 列名或时间单位较特殊，只需复制 [profile.example.json](profile.example.json) 为 `profile.local.json` 放到数据根目录（已被 `.gitignore` 自动忽略），指定字段映射与单位（`s / ms / us / ns`、`m / mm`、`coord_mode`）即可无缝扫描。

### 4. 重新生成内置合成样例与同步测试视频

```bash
python -m robocheck mock --out web/demos
```

---

## 实测性能与测试覆盖

> 实测环境：Windows 11 · Python 3.9.12（纯标准库，未启用 NumPy 加速）

| 基准项 | 实测结果（合成基准） |
| :--- | :--- |
| 单条 **10,000 帧**全规则体检（跳变 + 小毛刺 + 冻结 + 丢帧率 + 围栏） | **< 200 ms**（Py 3.9 本机实测中位数 `~185 ms`） |
| **480 帧**合成双轨 Horn/Umeyama SE(3) 配准与 ATE/RPE 评估 | **~2.0 ms**（合成偏置 `97.7mm` → 配准后 `6.58mm` RMSE） |
| 合成双轨 **`AX=XB` SO(3) 旋转对齐**恢复残差（Python & JS 双端一致） | **< 0.01°**（纯旋转子问题，独立于第 0 帧姿态与房间朝向） |
| **100 条**嵌套目录批量全量质检（24,000 帧 + 逐条原子落盘） | **~1.05 s** |
| 自动化测试套件（核心算法 + 边界回归 + 后台守护 + FFmpeg/FFprobe 对齐 + HTTP Range/CSRF + JS 一致性） | **45 / 45 PASS**（纯 `unittest` 零依赖可跑） |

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
│   ├── alignment.py         # 纯标准库 Horn/Umeyama SE(3) 配准 + AX=XB SO(3) 旋转朝向对齐
│   ├── analyzer.py          # 定位跳变、小毛刺、丢帧率、冻结、围栏、双臂与 SKIP/SYSTEM 分层体检引擎
│   ├── visual_verify.py     # FFprobe 容器校验 + timestamps.csv/互相关时间偏移对齐 + FFmpeg 视位校验
│   ├── batch.py             # 100条安全上限 + 配置指纹断点续检 + 并发代际隔离 + 脱敏评测统计导出
│   ├── device_rig.py        # 持久化 3D 设备模型（内置 UMI / Ego 相机 / 自定义网格）与朝向配置
│   ├── server.py            # ThreadingHTTPServer + 批量/评测 API + RFC 9110 Range + 本地 CSRF 防护
│   ├── service.py           # 跨平台无黑框后台守护与免管理员开机自启（start / stop / status）
│   ├── cli.py               # 命令行入口：serve / service / check / mock
│   ├── mock_gen.py          # 纯标准库合成轨迹与同步 H.264 测试视频生成器
│   └── loaders/             # 多模态目录发现、左右手合并、跨节点视频配对与多格式解析（HDF5/LeRobot 可选依赖）
├── web/                     # 零编译纯静态前端（本地托管 & GitHub Pages 同源）
│   ├── index.html           # 批量质检队列 ↔ 单条 3D 复核双视图工作台
│   ├── css/style.css        # 深色工业遥测风界面
│   ├── js/                  # diagnostics.js / viewer3d.js / charts.js / batch_ui.js / app.js
│   └── demos/               # 3 组内置合成演示样例（JSON + 轻量 H.264 MP4）
├── docs/assets/             # 脱敏界面预览截图（用于 README）
├── tests/                   # 45 项单元测试、v1.1 边界回归、后台守护、视位对齐与 HTTP/CSRF 全链路测试
├── .github/workflows/ci.yml # Python 3.12/3.13 + Node 22 JS 一致性 CI & GitHub Pages 自动部署
└── profile.example.json     # 自定义列名与时间单位映射模板
```

## License

[MIT](LICENSE)
