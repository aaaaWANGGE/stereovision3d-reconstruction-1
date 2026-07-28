# Spot 双目视觉 · 不规则土堆体积测量

> Webots R2025a + OpenCV StereoSGBM + Open3D 点云处理

**最终结果：真值 11.428 L，估计 11.309 L，相对误差 1.045%**

<p align="center">
  <img src="output/spot_project_hero.png" width="700" alt="Spot Project Hero">
</p>

<p align="center">
  <img src="output/github_assets/demo_pointcloud_rotate.gif" width="360" alt="Point Cloud Rotation">
  <img src="output/github_assets/demo_pipeline.gif" width="360" alt="Pipeline Animation">
</p>

---

## 1. 项目概述

Boston Dynamics Spot 机器狗搭载前置双目相机，从四个正交方向采集图像，通过立体匹配、多视角点云融合、地面分割、目标聚类和体素积分，实现不规则土堆体积的非接触测量。

### 技术链路

```
StereoSGBM → 视差/深度 → 相机投影 → 四视角世界坐标融合
→ RANSAC 地面去除 → DBSCAN 聚类 → 高度场 → 体素积分 → 体积
```

### 关键设计决策

| 决策点 | 方案 | 原因 |
|---|---|---|
| 体积方法 | 高度场 + 占具体素 | OBB 对不规则物体误差可达 350% |
| 高度共识 | 中位数（非最大值） | 避免单个 SGBM 离群点抬高整列 |
| 相机外参 | $T_{WC} = T_{WB} \cdot T_{BC}$ | 机身位姿 ≠ 相机光心位姿 |
| 一致性滤波 | 仅用于融合统计，不用于目标输出 | 保留土堆稀疏缓坡边界 |
| 多视角 | 4 正交方向（前/右/后/左） | 消除自体遮挡和盲区 |

---

## 2. 核心结果

| 指标 | 数值 |
|---|---|
| 真值体积 | 11.428 L |
| 估计体积 | 11.309 L |
| 相对误差 | **1.045%** |
| 体素尺寸 | 5 mm |
| 占据体素数 | 90,470 |
| 四视角有效视差率 | 64.7% – 80.9% |

### 主要图片证据

<p align="center">
  <img src="output/github_assets/04_height_field_result.png" width="700" alt="Height Field & Result">
</p>

<p align="center">
  <img src="output/github_assets/02_stereo_depth_combo.png" width="700" alt="Stereo Depth Combo">
</p>

<p align="center">
  <img src="output/github_assets/03_four_view_fusion.png" width="700" alt="Four-View Fusion">
</p>

<p align="center">
  <img src="output/github_assets/05_camera_coordinate.png" width="700" alt="Camera Coordinate">
</p>

<p align="center">
  <img src="output/github_assets/06_failure_fix_comparison.png" width="700" alt="Failure Fix Comparison">
</p>

---

## 3. 快速复现

### 环境

```bash
pip install -r requirements.txt
```

主要依赖：`opencv-python` `open3d` `numpy` `scipy` `scikit-image` `matplotlib`

### 一键运行

```bash
# 1. 在 Webots R2025a 中打开世界文件
#    worlds/spot_stereo_soil_pile.wbt

# 2. 运行仿真（控制器自动采集四视角数据）

# 3. 离线处理
python multiview_fusion.py          # 四视角点云融合 + RANSAC + DBSCAN
python irregular_volume.py          # 高度场 + 体素积分 + 网格输出
python generate_github_assets.py    # 生成展示用组合图
```

### 分阶段实验

| 阶段 | 世界文件 | 说明 |
|---|---|---|
| 1. 单视角箱子 | `stereo_box.wbt` | 验证双目深度精度 |
| 2. 四视角箱子 | `stereo_box_multiview.wbt` | 验证多视角融合 |
| 3. 四视角不规则物体 | `stereo_irregular_multiview.wbt` | 验证不规则形状 |
| 4. 四视角土堆 | `stereo_soil_pile_multiview.wbt` | 验证土堆场景 |
| 5. **Spot + 土堆** | `spot_stereo_soil_pile.wbt` | **最终方案** |

---

## 4. 仓库结构

```
├── controllers/                # Webots 控制器
│   ├── stereo_capture/         #   固定单视角采集
│   ├── multiview_capture/      #   固定四视角采集
│   └── spot_stereo_capture/    #   Spot 四视角采集（最终）
├── worlds/                     # Webots 世界文件
├── textures/                   # 纹理贴图
├── output/                     # 运行输出
│   ├── github_assets/          #   展示用组合图（GitHub/PPT）
│   ├── multiview/              #   四视角原始数据
│   │   ├── view_00_front/      #     前视角
│   │   ├── view_01_right/      #     右视角
│   │   ├── view_02_back/       #     后视角
│   │   └── view_03_left/       #     左视角
│   └── pdf/                    #   完整学习报告 PDF
├── docs/                       # 项目文档
├── *.py                        # 处理脚本
├── requirements.txt
└── README.md
```

---

## 5. 文档

- [完整学习报告 (Markdown)](机器狗双目视觉体积测量完整学习报告.md)
- [完整学习报告 (PDF)](output/pdf/机器狗双目视觉体积测量完整学习报告.pdf)
- [双目算法面试讲解](双目算法面试讲解.md)
- [项目资产审计清单](docs/项目资产审计清单.md)

---

## 6. 当前局限与后续方向

- **Watertight 网格**：当前 marching cubes 生成的网格尚未通过严格封闭性检查，真实部署需采用 TSDF 融合
- **在线采集**：当前为四固定位置采集，下一步可在行走中连续采集
- **真实实验**：当前全部基于 Webots 仿真，需迁移至真实 Spot + 双目相机 + 真实土堆
- **动态场景**：土堆在施工场景中可能发生变化，需支持增量更新

---

*项目作者：HUST · 2026*
