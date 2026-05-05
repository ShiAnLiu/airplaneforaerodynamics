# AGENTS.md

## 项目概述

实时CFD气动计算可视化工具，处理STL文件并计算气流参数。

## 技术栈

- **可视化**: PyVista (VTK) - BSD
- **数值计算**: NumPy, SciPy - BSD
- **STL读取**: trimesh - MIT
- **JIT加速**: numba - BSD

## 核心模块

| 模块 | 说明 |
|------|------|
| `stl_reader.py` | STL文件加载与三角网格处理 |
| `panel_solver.py` | Hess-Smith面板法CFD求解器 |
| `flow_field.py` | 流场计算与后处理 |
| `visualizer.py` | PyVista 3D可视化与交互 |

## 算法要点

面板法求解流程：
1. 读取STL → 三角面片集合
2. 每个面片中心放置偶极子奇点
3. 构建N×N影响系数矩阵
4. 求解线性系统得到面片强度
5. 计算法向速度 → 压力系数 Cp

## 开发命令

```bash
pip install -r requirements.txt
python examples/simple_fly.py
pytest tests/
```

## 注意事项

- STL文件面片数影响计算性能（建议<20000）
- 面板法适用于小到中等迎角，高迎角需其他方法
- 坐标系：X轴前进方向，Y轴正上方，Z轴右手系