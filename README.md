# Airplane Aerodynamics - CFD Visualization Tool

实时计算传入STL文件的气动特性，基于面板法的CFD求解器。

## 功能特性

- STL文件加载与可视化
- 基于面板法的实时气动计算
- 可调节气流参数（风速、攻角、侧滑角）
- 多种可视化模式：压力分布、流线、粒子轨迹、切片
- PyVista 3D交互界面

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
python examples/simple_fly.py
```

## 项目结构

```
airplaneforaerodynamics/
├── src/aerodynamics/         # 核心模块
│   ├── stl_reader.py         # STL文件读取
│   ├── panel_solver.py       # 面板法求解器
│   ├── flow_field.py         # 流场计算
│   └── visualizer.py         # 可视化
└── examples/
    └── simple_fly.py         # 示例程序
```

## 技术栈

- PyVista (VTK) - BSD
- NumPy, SciPy - BSD
- trimesh - MIT

## 许可证

BSD-3-Clause