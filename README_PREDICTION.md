# 模型预测使用指南

本指南将帮助您使用训练好的 `net_best.pth` 模型进行无人机（UAV）与卫星图像的匹配预测。

## 准备工作

1. **确保您已经完成模型训练**：
   - 训练好的模型文件位于：`checkpoints/university_release_train/output/net_best.pth`
   - 配置文件位于：`configs/University-Release_config.py`

2. **准备预测数据**：
   - UAV 图像：无人机拍摄的地面图像
   - 卫星图像：包含对应地面区域的卫星图像

## 使用方法

### 1. 使用命令行工具进行预测

我们提供了一个便捷的预测脚本 `predict.py`，可以直接通过命令行使用：

```bash
python predict.py \
    --config configs/University-Release_config.py \
    --model_path checkpoints/university_release_train/output/net_best.pth \
    --uav_image <path_to_uav_image> \
    --satellite_image <path_to_satellite_image> \
    --output_dir <output_directory>
```

#### 参数说明：

- `--config`：配置文件路径（默认：`configs/University-Release_config.py`）
- `--model_path`：训练好的模型文件路径（默认：`checkpoints/university_release_train/output/net_best.pth`）
- `--uav_image`：无人机图像路径（必填）
- `--satellite_image`：卫星图像路径（必填）
- `--output_dir`：输出结果目录（默认：`output/prediction`）

### 2. 示例命令

```bash
python predict.py \
    --uav_image datasets/University-Release/test/4K_drone/000000.JPG \
    --satellite_image datasets/University-Release/test/gallery_drone/000000.jpg \
    --output_dir output/my_prediction
```

## 预测结果

执行预测后，您将在指定的输出目录中得到以下结果：

1. **`uav_image.jpg`**：输入的无人机图像
2. **`satellite_image_prediction.jpg`**：卫星图像，其中蓝色圆圈标记了模型预测的无人机位置
3. **`response_map.jpg`**：响应图，显示模型对卫星图像各位置的匹配置信度

## 结果解释

- **响应图（response_map.jpg）**：颜色越红表示模型对该位置的匹配置信度越高
- **卫星图像预测（satellite_image_prediction.jpg）**：蓝色圆圈表示模型预测的无人机在卫星图像中的位置

## 高级选项

如果您想调整预测参数，可以编辑配置文件 `configs/University-Release_config.py`：

- **`test_config.filterR`**：Hanning 滤波半径，用于平滑响应图（默认：1，表示不使用滤波）
- **`data_config.UAVhw`**：UAV 图像预处理尺寸
- **`data_config.Satellitehw`**：卫星图像预处理尺寸

## 注意事项

1. 确保输入的 UAV 图像和卫星图像包含对应区域
2. 预测结果的准确性取决于模型训练的质量和数据的相似度
3. 对于大规模预测，可以修改脚本以支持批量处理

如果您有任何问题，请随时查看代码或联系项目维护者。
