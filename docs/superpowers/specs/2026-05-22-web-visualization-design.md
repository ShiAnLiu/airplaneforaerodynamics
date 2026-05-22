# Web 版 CFD 可视化多样化设计文档

日期: 2026-05-22

## 1. 概述

### 1.1 目标
将现有的 PyVista 桌面 CFD 可视化迁移到 Web 端，基于 Three.js 实现多样化可视化展示，并支持用户自由调节风参数。

### 1.2 范围
- 删除 `src/aerodynamics/visualizer.py`（PyVista 桌面版）
- 保留 `stl_reader.py`、`panel_solver.py`、`flow_field.py` 作为后端计算核心
- 扩展 Flask Web 端（`web/app.py`），新增多个数据 API 端点
- 使用 Three.js 重新实现浏览器端 3D 可视化

## 2. 系统架构

```
浏览器 (Three.js)
├── 3D 场景渲染 (scene.js)
├── 6 种可视化模式 (visualizations/)
├── 参数控制面板 (controls.js)
└── API 请求封装 (api.js)
        │
        │ REST API (JSON)
        ▼
Flask 后端 (web/app.py)
├── /api/solve             → 面板法求解
├── /api/streamlines       → 流线数据
├── /api/vector_field      → 矢量场数据
├── /api/pressure_slice    → 压力切片
└── /api/contour           → 等值面数据
        │
        ▼
Python 计算核心
├── stl_reader.py      (STL 网格加载)
├── panel_solver.py    (Hess-Smith 面板法)
└── flow_field.py      (流场后处理)
```

### 2.1 删除模块
- `src/aerodynamics/visualizer.py` — 整个文件删除
- `examples/simple_fly.py` — 标记废弃

## 3. 后端 API 设计

| API | 方法 | 输入 | 输出 |
|-----|------|------|------|
| `/api/solve` | POST | `velocity` (3元组), `density` (float), `aoa` (deg), `sideslip` (deg) | `pressure_coefficients`, `cl`, `cd`, `panel_strengths` |
| `/api/streamlines` | POST | `velocity`, `seed_position`, `num_lines` | `lines: [[x,y,z,...]]` |
| `/api/vector_field` | POST | `velocity`, `resolution` | `vectors`, `positions`, `magnitudes` |
| `/api/pressure_slice` | POST | `axis` (xy/xz/yz), `position` | `points`, `values` |
| `/api/contour` | POST | `levels` (int) | `contours: [{level, points}]` |

## 4. 前端 Three.js 可视化

### 4.1 文件组织
```
web/
├── static/
│   ├── css/style.css
│   └── js/
│       ├── main.js              # 入口：初始化场景、绑定事件
│       ├── scene.js             # Three.js 场景管理（相机、光照、轨道控制）
│       ├── controls.js          # 参数面板状态管理
│       ├── api.js               # API 请求封装
│       └── visualizations/
│           ├── surface_pressure.js  # 表面压力云图
│           ├── streamlines.js       # 流线追踪
│           ├── vector_field.js      # 矢量箭头图
│           ├── pressure_slice.js    # 压力切片
│           ├── particles.js         # 动态粒子动画
│           └── contour.js           # 等值面/等高线
└── templates/
    └── index.html              # 主页面
```

### 4.2 可视化类型

#### 4.2.1 表面压力云图 (surface_pressure)
- 从 `/api/solve` 获取网格顶点和压力系数
- 使用 Three.js `BufferGeometry` 构建三角形网格
- 根据 Cp 值对顶点着色，支持多种颜色映射表切换
- 支持线框模式切换

#### 4.2.2 流线追踪 (streamlines)
- 从 `/api/streamlines` 获取多条流线的点序列
- 使用 `CatmullRomCurve3` 生成平滑曲线
- 每条流线用 `Line` 渲染，颜色渐变表示速度

#### 4.2.3 矢量箭头图 (vector_field)
- 从 `/api/vector_field` 获取空间网格点的速度矢量
- 使用 `ArrowHelper` 渲染箭头
- 箭头长度和颜色映射速度大小

#### 4.2.4 压力切片 (pressure_slice)
- 从 `/api/pressure_slice` 获取切片面上的压力数据
- 使用 `PlaneGeometry` 或 `BufferGeometry` + 纹理颜色映射
- 支持 xy/xz/yz 三个方向的切片位置调节

#### 4.2.5 动态粒子 (particles)
- 前端本地计算粒子轨迹（减少 API 请求）
- 使用 `Points` + `PointsMaterial` 渲染
- 粒子从风源位置发射，沿速度方向运动
- 到达边界后循环回到起点

#### 4.2.6 等值面 (contour)
- 从 `/api/contour` 获取等压线/等压面数据
- 使用 `LineLoop` 或 `Mesh` 渲染等值线
- 支持调节等值层级数

### 4.3 参数控制面板

| 参数 | 类型 | 范围 | 默认值 |
|------|------|------|--------|
| 风速 | slider | 1~300 m/s | 50 |
| 攻角 | slider | -30~30° | 0 |
| 侧滑角 | slider | -30~30° | 0 |
| 空气密度 | slider | 0.1~2.0 kg/m³ | 1.225 |
| 风源位置 X | slider | -10~0 | -2.0 |
| Vx/Vy/Vz | number | 任意 | 50/0/0 |
| 马赫数 | slider | 0.01~1.0 | 0.15 |

### 4.4 页面布局
- 左侧：340px 宽控制面板（可滚动）
- 右侧：Three.js 3D 场景（弹性填充）
- 右下角：颜色图例
- 底部状态栏：连接状态、面片数、FPS

## 5. 数据流

```
用户拖拽滑块
    ↓
controls.js 更新参数状态
    ↓
api.js 发送 POST 请求到对应 API
    ↓
Flask 后端调用 PanelSolver / FlowField 计算
    ↓
返回 JSON 数据
    ↓
对应 visualization 模块更新场景
    ↓
renderer.render()
```

- 自动更新模式：滑块拖拽时防抖 150ms 后自动触发
- 手动模式：点击「立即计算」触发
- 多种可视化模式可同时开启，叠加显示

## 6. 错误处理

- API 请求失败时显示错误状态条（3秒自动消失）
- 加载网格时显示 loading 动画
- 长耗时计算（面板法）在后台线程执行，不阻塞 UI

## 7. 测试策略

- 后端 API 可复用现有 `tests/test_panel_solver.py`
- 前端测试通过手动验证：每种可视化模式单独测试
- 参数边界测试：最大/最小值、极端攻角