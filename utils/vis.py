import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
from matplotlib.colors import LinearSegmentedColormap


# 自定义颜色映射
MATCHING_CMAP = LinearSegmentedColormap.from_list('matching_cmap', ['blue', 'cyan', 'green', 'yellow', 'red'])


def draw_matching_heatmap(uav_image, satellite_image, heatmap, output_path, alpha=0.6):
    """
    绘制UAV图像与卫星图像的匹配热图
    
    参数:
    uav_image: UAV图像（numpy数组或PIL图像）
    satellite_image: 卫星图像（numpy数组或PIL图像）
    heatmap: 匹配热图（numpy数组，H x W）
    output_path: 输出图像路径
    alpha: 热图透明度
    """
    # 确保输入是numpy数组
    if hasattr(uav_image, 'numpy'):
        uav_image = uav_image.numpy()
    if hasattr(satellite_image, 'numpy'):
        satellite_image = satellite_image.numpy()
    if hasattr(heatmap, 'numpy'):
        heatmap = heatmap.numpy()
    
    # 如果是RGB通道在最后一维，转换为numpy默认的BGR
    if uav_image.shape[-1] == 3:
        uav_image = cv2.cvtColor(uav_image, cv2.COLOR_RGB2BGR)
    if satellite_image.shape[-1] == 3:
        satellite_image = cv2.cvtColor(satellite_image, cv2.COLOR_RGB2BGR)
    
    # 调整热图大小以匹配卫星图像
    heatmap_resized = cv2.resize(heatmap, (satellite_image.shape[1], satellite_image.shape[0]))
    
    # 归一化热图
    heatmap_normalized = (heatmap_resized - np.min(heatmap_resized)) / (np.max(heatmap_resized) - np.min(heatmap_resized) + 1e-8)
    
    # 将热图转换为彩色
    heatmap_colored = cv2.applyColorMap((heatmap_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # 融合热图和卫星图像
    overlay = cv2.addWeighted(satellite_image, 1 - alpha, heatmap_colored, alpha, 0)
    
    # 创建结果图像（UAV图像 + 卫星图像+热图）
    h_uav, w_uav = uav_image.shape[:2]
    h_sat, w_sat = overlay.shape[:2]
    result_height = max(h_uav, h_sat)
    result_width = w_uav + w_sat
    
    result = np.zeros((result_height, result_width, 3), dtype=np.uint8)
    result[:h_uav, :w_uav] = uav_image
    result[:h_sat, w_uav:w_uav+w_sat] = overlay
    
    # 添加文字说明
    cv2.putText(result, 'UAV Image', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(result, 'Satellite Image + Matching Heatmap', (w_uav + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    # 保存结果
    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))


def plot_loss_curve(train_losses, val_losses, output_path, baseline_train_losses=None, baseline_val_losses=None):
    """
    绘制损失曲线
    
    参数:
    train_losses: 训练损失列表
    val_losses: 验证损失列表
    output_path: 输出图像路径
    baseline_train_losses: 基线模型训练损失列表（可选）
    baseline_val_losses: 基线模型验证损失列表（可选）
    """
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    if baseline_train_losses is not None and baseline_val_losses is not None:
        plt.plot(epochs, baseline_train_losses, 'b--', label='Baseline Train Loss')
        plt.plot(epochs, baseline_val_losses, 'r--', label='Baseline Val Loss')
    
    plt.plot(epochs, train_losses, 'b-', label='Ours Train Loss')
    plt.plot(epochs, val_losses, 'r-', label='Ours Val Loss')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_geolocation_error(error_list, output_path, baseline_error_list=None):
    """
    绘制经纬度误差曲线
    
    参数:
    error_list: 误差列表（米）
    output_path: 输出图像路径
    baseline_error_list: 基线模型误差列表（可选）
    """
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(error_list) + 1)
    
    if baseline_error_list is not None:
        plt.plot(epochs, baseline_error_list, 'b--', label='Baseline Geo Error (m)')
    
    plt.plot(epochs, error_list, 'r-', label='Ours Geo Error (m)')
    
    plt.xlabel('Epoch')
    plt.ylabel('Geolocation Error (m)')
    plt.title('Geolocation Error Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def visualize_predicted_location(uav_image, satellite_image, pred_lat, pred_lon, target_lat, target_lon, 
                                 origin_lat, origin_lon, resolution, output_path):
    """
    可视化预测位置与真实位置
    
    参数:
    uav_image: UAV图像
    satellite_image: 卫星图像
    pred_lat, pred_lon: 预测经纬度（度）
    target_lat, target_lon: 目标经纬度（度）
    origin_lat, origin_lon: 卫星图像原点经纬度（度）
    resolution: 卫星图像分辨率（米/像素）
    output_path: 输出图像路径
    """
    from utils.geo_utils import lat_lon_to_xy
    
    # 确保输入是numpy数组
    if hasattr(uav_image, 'numpy'):
        uav_image = uav_image.numpy()
    if hasattr(satellite_image, 'numpy'):
        satellite_image = satellite_image.numpy()
    
    # 如果是RGB通道在最后一维，转换为numpy默认的BGR
    if uav_image.shape[-1] == 3:
        uav_image = cv2.cvtColor(uav_image, cv2.COLOR_RGB2BGR)
    if satellite_image.shape[-1] == 3:
        satellite_image = cv2.cvtColor(satellite_image, cv2.COLOR_RGB2BGR)
    
    # 转换为平面坐标
    lat_lon_to_xy = LatLonToXY(origin_lat, origin_lon)
    pred_x, pred_y = lat_lon_to_xy(torch.tensor(pred_lat), torch.tensor(pred_lon))
    target_x, target_y = lat_lon_to_xy(torch.tensor(target_lat), torch.tensor(target_lon))
    
    # 转换为像素坐标
    pred_px = int(pred_x.item() / resolution)
    pred_py = int(pred_y.item() / resolution)
    target_px = int(target_x.item() / resolution)
    target_py = int(target_y.item() / resolution)
    
    # 在卫星图像上绘制预测位置和真实位置
    satellite_with_markers = satellite_image.copy()
    cv2.circle(satellite_with_markers, (pred_px, pred_py), 8, (255, 0, 0), -1)  # 蓝色表示预测位置
    cv2.circle(satellite_with_markers, (target_px, target_py), 8, (0, 255, 0), -1)  # 绿色表示真实位置
    
    # 添加连接线
    cv2.line(satellite_with_markers, (pred_px, pred_py), (target_px, target_py), (255, 255, 255), 2)
    
    # 计算误差
    from utils.geo_utils import haversine_distance
    error = haversine_distance(torch.tensor(pred_lat), torch.tensor(pred_lon), 
                              torch.tensor(target_lat), torch.tensor(target_lon)).item()
    
    # 添加文字说明
    cv2.putText(satellite_with_markers, f'Predicted (Blue): {pred_lat:.6f}, {pred_lon:.6f}', 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(satellite_with_markers, f'Target (Green): {target_lat:.6f}, {target_lon:.6f}', 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(satellite_with_markers, f'Error: {error:.2f} meters', 
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    
    # 创建结果图像
    h_uav, w_uav = uav_image.shape[:2]
    h_sat, w_sat = satellite_with_markers.shape[:2]
    result_height = max(h_uav, h_sat)
    result_width = w_uav + w_sat
    
    result = np.zeros((result_height, result_width, 3), dtype=np.uint8)
    result[:h_uav, :w_uav] = uav_image
    result[:h_sat, w_uav:w_uav+w_sat] = satellite_with_markers
    
    cv2.putText(result, 'UAV Image', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(result, 'Satellite Image with Predicted and Target Locations', 
                (w_uav + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    # 保存结果
    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))


def save_batch_visualizations(uav_images, satellite_images, heatmaps, pred_locs, target_locs, 
                              origin_lat, origin_lon, resolution, output_dir, batch_size=4):
    """
    保存批次可视化结果
    
    参数:
    uav_images: UAV图像批次 (B x 3 x H x W)
    satellite_images: 卫星图像批次 (B x 3 x H x W)
    heatmaps: 匹配热图批次 (B x H x W)
    pred_locs: 预测位置批次 (B x 2)
    target_locs: 目标位置批次 (B x 2)
    origin_lat, origin_lon: 卫星图像原点经纬度
    resolution: 卫星图像分辨率
    output_dir: 输出目录
    batch_size: 每批次保存的图像数量
    """
    import os
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 转换为numpy数组
    if hasattr(uav_images, 'numpy'):
        uav_images = uav_images.permute(0, 2, 3, 1).numpy()  # B x H x W x 3
    if hasattr(satellite_images, 'numpy'):
        satellite_images = satellite_images.permute(0, 2, 3, 1).numpy()  # B x H x W x 3
    if hasattr(heatmaps, 'numpy'):
        heatmaps = heatmaps.numpy()
    if hasattr(pred_locs, 'numpy'):
        pred_locs = pred_locs.numpy()
    if hasattr(target_locs, 'numpy'):
        target_locs = target_locs.numpy()
    
    # 保存前batch_size个结果
    for i in range(min(batch_size, len(uav_images))):
        # 保存匹配热图
        heatmap_path = os.path.join(output_dir, f'matching_heatmap_{i}.png')
        draw_matching_heatmap(uav_images[i], satellite_images[i], heatmaps[i], heatmap_path)
        
        # 保存预测位置
        pred_path = os.path.join(output_dir, f'predicted_location_{i}.png')
        pred_lat, pred_lon = pred_locs[i]
        target_lat, target_lon = target_locs[i]
        visualize_predicted_location(uav_images[i], satellite_images[i], pred_lat, pred_lon, target_lat, target_lon,
                                    origin_lat, origin_lon, resolution, pred_path)


def plot_performance_comparison(baseline_results, ours_results, output_path):
    """
    绘制性能对比图
    
    参数:
    baseline_results: 基线模型结果字典，包含'avg_error', 'top1_match', 'fps'
    ours_results: 我们模型的结果字典，包含'avg_error', 'top1_match', 'fps'
    output_path: 输出图像路径
    """
    metrics = ['Avg Geo Error (m)', 'Top-1 Match (%)', 'FPS']
    baseline_values = [baseline_results['avg_error'], baseline_results['top1_match'], baseline_results['fps']]
    ours_values = [ours_results['avg_error'], ours_results['top1_match'], ours_results['fps']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    
    rects1 = ax.bar(x - width/2, baseline_values, width, label='Baseline')
    rects2 = ax.bar(x + width/2, ours_values, width, label='Ours')
    
    # 添加标签和标题
    ax.set_ylabel('Performance')
    ax.set_title('Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    
    # 在柱状图上添加数值
    def autolabel(rects):
        """在柱状图上添加数值标签"""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(rect.get_x() + rect.get_width() / 2, height),
                       xytext=(0, 3),  # 3点垂直偏移
                       textcoords="offset points",
                       ha='center', va='bottom')
    
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_matching_heatmap_samples(uav_images, satellite_images, heatmaps, output_path, num_samples=4):
    """
    创建匹配热图样本集合
    
    参数:
    uav_images: UAV图像列表或批次
    satellite_images: 卫星图像列表或批次
    heatmaps: 热图列表或批次
    output_path: 输出图像路径
    num_samples: 样本数量
    """
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        # 获取第i个样本
        uav_img = uav_images[i]
        sat_img = satellite_images[i]
        heatmap = heatmaps[i]
        
        # 确保是numpy数组
        if hasattr(uav_img, 'numpy'):
            uav_img = uav_img.numpy()
        if hasattr(sat_img, 'numpy'):
            sat_img = sat_img.numpy()
        if hasattr(heatmap, 'numpy'):
            heatmap = heatmap.numpy()
        
        # 如果是CHW格式，转换为HWC
        if uav_img.shape[0] == 3:
            uav_img = uav_img.transpose(1, 2, 0)
        if sat_img.shape[0] == 3:
            sat_img = sat_img.transpose(1, 2, 0)
        
        # 归一化到[0, 1]
        uav_img = (uav_img - uav_img.min()) / (uav_img.max() - uav_img.min() + 1e-8)
        sat_img = (sat_img - sat_img.min()) / (sat_img.max() - sat_img.min() + 1e-8)
        
        # 绘制UAV图像
        axes[i, 0].imshow(uav_img)
        axes[i, 0].set_title(f'UAV Image {i+1}')
        axes[i, 0].axis('off')
        
        # 绘制卫星图像
        axes[i, 1].imshow(sat_img)
        axes[i, 1].set_title(f'Satellite Image {i+1}')
        axes[i, 1].axis('off')
        
        # 绘制热图
        im = axes[i, 2].imshow(heatmap, cmap=MATCHING_CMAP)
        axes[i, 2].set_title(f'Matching Heatmap {i+1}')
        axes[i, 2].axis('off')
        
        # 添加颜色条
        fig.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
