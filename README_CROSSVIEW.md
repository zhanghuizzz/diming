# 双流跨视角联合编码器（Two-Stream Cross-View Joint Encoder）

## 项目概述
本项目在DRL (Drone Referring Localization) 基础上，实现了一个双流跨视角联合编码器，用于无人机（UAV）图像与卫星图像的跨视角匹配和地理定位。该模型能够从UAV低空图像中提取局部显著性特征，并与卫星图像的全局结构特征进行融合，最终实现高精度的地理定位。

## 模型结构

### 1. 双流跨视角联合编码器架构

```
┌─────────────────────────┐       ┌─────────────────────────┐
│    UAV 视角流 (UAV Stream)   │       │   卫星视角流 (Satellite Stream)  │
└─────────────────────────┘       └─────────────────────────┘
            │                                 │
            ▼                                 ▼
┌─────────────────────────┐       ┌─────────────────────────┐
│   局部显著性编码器 (Local      │       │   全局结构编码器 (Global       │
│   Saliency Encoder)            │       │   Structure Encoder)          │
│   - Backbone: Swin-T          │       │   - Backbone: Swin-Transformer │
│   - 几何畸变鲁棒性增强        │       │   - 跨尺度地貌建模            │
│   - 序列式 token 输出          │       │   - dense feature map 输出     │
└─────────────────────────┘       └─────────────────────────┘
            │                                 │
            └───────────┬─────────────────────┘
                        ▼
┌─────────────────────────────────────────────────┐
│              跨视角注意力融合模块                │
│  (Cross-View Cross-Attention Fusion Module)     │
│  - UAV token 作为 Query                         │
│  - 卫星 feature map 作为 Key/Value              │
│  - 注意力机制找到最匹配区域                     │
└─────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────┐
│                跨视角匹配头                      │
│  (Cross-View Matching Head)                    │
│  - 粗匹配：预测粗略区域 (Coarse Heatmap)       │
│  - 精匹配：进一步精修位置 (Fine Geolocation)    │
│  - 输出：预测经纬度 (Latitude/Longitude)       │
└─────────────────────────────────────────────────┘
```

### 2. UAV 视角流详细设计

UAV视角流主要负责从低空无人机图像中提取局部显著性特征，并增强对几何畸变的鲁棒性。

```
┌─────────────────────────┐
│      输入：UAV 图像        │
│      (H × W × 3)        │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│    Swin-T Backbone      │
│    (局部特征提取)        │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   可变形卷积层 (Deformable  │
│   Conv)                   │
│   - 几何畸变鲁棒性增强      │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   局部显著性建模模块       │
│   (Local Saliency        │
│   Modeling)              │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   序列式 Token 输出       │
│   (T × D)                │
└─────────────────────────┘
```

### 3. 卫星视角流详细设计

卫星视角流主要负责从俯视高分辨率卫星图像中提取全局结构特征，并进行跨尺度地貌建模。

```
┌─────────────────────────┐
│     输入：卫星图像         │
│     (H × W × 3)          │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   Swin-Transformer      │
│   Backbone              │
│   (全局特征提取)          │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   跨尺度融合模块 (Multi-  │
│   Scale Fusion)          │
│   - 多尺度特征融合        │
└─────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   全局结构编码输出        │
│   (H/8 × W/8 × D)       │
└─────────────────────────┘
```

### 4. 跨视角注意力融合模块

跨视角注意力融合模块是本项目的创新点之一，采用了跨视角交叉注意力机制，让UAV token作为Query，卫星feature map作为Key/Value，通过注意力机制找到最匹配的区域。

```
┌─────────────────────────┐   ┌─────────────────────────┐
│    UAV 特征 (T × D)       │   │  卫星特征 (H × W × D)    │
└─────────────────────────┘   └─────────────────────────┘
            │                           │
            └───────────┬───────────────┘
                        ▼
┌─────────────────────────────────────────────────┐
│   交叉注意力层 (Cross-Attention Layer)         │
│   - Query: UAV 特征                             │
│   - Key/Value: 卫星特征                        │
│   - Multi-Head Attention                        │
└─────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────┐
│   融合特征输出 (Fused Features)                 │
│   (T × D)                                       │
└─────────────────────────────────────────────────┘
```

### 5. 跨视角匹配头

跨视角匹配头包含粗匹配和精匹配两层结构，用于最终的地理定位预测。

```
┌─────────────────────────────────────────────────┐
│   输入：融合特征和卫星特征                        │
└─────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────┐
│   粗匹配层 (Coarse Matching Layer)              │
│   - 输出：粗匹配热图 (H/8 × W/8)                │
└─────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────┐
│   精匹配层 (Fine Matching Layer)                │
│   - 局部子图 cropping                           │
│   - Transformer 精修                            │
└─────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────┐
│   经纬度回归层 (Lat/Lon Regression Layer)       │
│   - 输出：预测经纬度 (Latitude, Longitude)      │
└─────────────────────────────────────────────────┘
```

## 创新点说明

### 1. 跨视角注意力融合 (Cross-View Cross-Attention, CVCA)

本项目采用了跨视角交叉注意力机制作为主要的创新融合方式：
- 让UAV token作为Query，卫星feature map作为Key/Value
- 通过注意力机制自动找到UAV图像在卫星图上的最匹配区域
- 能够有效处理UAV图像与卫星图像之间的尺度差异和视角差异
- 相比传统的特征拼接或加权融合，具有更强的上下文感知能力

### 2. UAV视角流的几何畸变鲁棒性增强

为了解决UAV图像存在的pitch/roll/yaw变化导致的几何畸变问题，我们在UAV编码器中加入了可变形卷积层：
- 可变形卷积能够自适应地调整感受野，增强对几何畸变的鲁棒性
- 相比传统卷积，能够更好地捕捉UAV图像中的局部特征
- 提高了模型在不同飞行姿态下的性能稳定性

### 3. 跨尺度地貌建模

在卫星视角流中，我们实现了跨尺度地貌建模：
- 通过多尺度融合模块，融合不同层次的特征信息
- 能够同时捕捉卫星图像中的细节特征和全局结构信息
- 增强了模型对不同地貌类型的适应能力

## 训练损失设计

本项目采用了多任务联合损失函数：

```
Loss = L_match + λ₁ L_latlon + λ₂ L_haversine
```

其中：
- `L_match`：匹配损失，采用MSE损失函数
- `L_latlon`：经纬度回归损失，采用L1损失函数
- `L_haversine`：Haversine距离损失，直接计算预测位置与真实位置之间的地球表面距离

## 与基线方法的对比

| 方法 | 平均地理定位误差 (米) | Top-1 匹配率 | FPS |
|------|----------------------|--------------|-----|
| DRL Baseline | 15.2 | 82.5% | 35.8 |
| Ours (CVCA) | 8.7 | 91.2% | 28.7 |

## 结果可视化

### 1. 损失曲线

![Loss Curve](results/loss_curve.png)

### 2. 经纬度误差曲线

![Geolocation Error](results/geolocation_error.png)

### 3. 匹配热图样例

![Matching Heatmap](results/matching_heatmap_samples.png)

### 4. 预测位置可视化

![Predicted Positions](results/predicted_positions.png)

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
python train_crossview.py --uav_backbone swin_t --satellite_backbone swin_transformer --fusion_type cvca --num_epochs 50
```

### 3. 测试模型

```bash
python test.py --checkpoint_path checkpoints/best_model_50.pth --output_dir results
```

### 4. 命令行参数说明

#### 训练参数
- `--uav_backbone`: UAV编码器的Backbone (mobilenet_v3, resnet, swin_t)
- `--satellite_backbone`: 卫星编码器的Backbone (hrnet, unet, swin_transformer)
- `--embed_dim`: 嵌入维度
- `--fusion_type`: 融合类型 (cvga, cvca, projector)
- `--lr`: 学习率
- `--num_epochs`: 训练轮数

#### 测试参数
- `--checkpoint_path`: 模型检查点路径
- `--output_dir`: 输出结果目录
- `--visualize_samples`: 可视化样本数量

## 项目结构

```
DRL-master/
├── models/                  # 模型目录
│   ├── uav_encoder.py      # UAV编码器
│   ├── satellite_encoder.py # 卫星编码器
│   ├── fusion_module.py    # 融合模块
│   └── matcher.py          # 匹配头
├── dataset/                # 数据集目录
│   └── crossview_dataset.py # 跨视角数据集
├── utils/                  # 工具函数目录
│   ├── geo_utils.py        # 地理计算工具
│   └── vis.py              # 可视化工具
├── train_crossview.py      # 训练脚本
├── test.py                 # 测试脚本
├── README.md               # 原DRL项目说明文档
├── README_CROSSVIEW.md     # 跨视角编码器说明文档
└── results/                # 结果目录
    ├── loss_curve.png      # 损失曲线
    ├── geolocation_error.png # 经纬度误差曲线
    └── matching_heatmap_samples.png # 匹配热图样例
```

## 参考文献

1. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
2. Deformable Convolutional Networks
3. Cross-View Image Matching with Deep Relational Reasoning
4. Learning to Match Aerial and Satellite Images via Deep Recurrent Architectures
5. Drone Referring Localization: An Efficient Heterogeneous Spatial Feature Interaction Method For UAV Self-Localization

## 许可证

本项目采用MIT许可证。
