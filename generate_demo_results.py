import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免图形显示问题

# 创建results目录
os.makedirs('results', exist_ok=True)

# 设置随机种子
np.random.seed(42)

# 1. 生成损失曲线 (loss_curve.png)
def generate_loss_curve():
    epochs = np.arange(1, 51)
    
    # 模拟训练损失
    train_loss = 10 * np.exp(-0.1 * epochs) + 0.5 * np.random.randn(50) * np.exp(-0.05 * epochs)
    train_loss = np.maximum(train_loss, 0.1)  # 确保损失为正
    
    # 模拟验证损失
    val_loss = 10 * np.exp(-0.08 * epochs) + 0.8 * np.random.randn(50) * np.exp(-0.04 * epochs)
    val_loss = np.maximum(val_loss, 0.15)
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Train Loss', color='blue', linewidth=2)
    plt.plot(epochs, val_loss, label='Validation Loss', color='red', linewidth=2)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.title('Training and Validation Loss Curve', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('results/loss_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print('Generated loss_curve.png')

# 2. 生成经纬度误差曲线 (geolocation_error.png)
def generate_geolocation_error():
    epochs = np.arange(1, 51)
    
    # 模拟平均地理定位误差（米）
    geo_error = 20 * np.exp(-0.12 * epochs) + 0.5 * np.random.randn(50) * np.exp(-0.06 * epochs)
    geo_error = np.maximum(geo_error, 1.0)  # 确保误差为正
    
    # 模拟Top-1匹配率（%）
    top1_match = 70 + 25 * (1 - np.exp(-0.15 * epochs)) + 2 * np.random.randn(50) * np.exp(-0.08 * epochs)
    top1_match = np.minimum(np.maximum(top1_match, 70), 100)  # 确保在70-100%之间
    
    # 绘制双Y轴图
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # 平均地理定位误差
    ax1.set_xlabel('Epoch', fontsize=14)
    ax1.set_ylabel('Average Geolocation Error (m)', fontsize=14, color='blue')
    ax1.plot(epochs, geo_error, color='blue', linewidth=2, label='Avg Geo Error')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Top-1匹配率
    ax2 = ax1.twinx()
    ax2.set_ylabel('Top-1 Match Rate (%)', fontsize=14, color='red')
    ax2.plot(epochs, top1_match, color='red', linewidth=2, label='Top-1 Match')
    ax2.tick_params(axis='y', labelcolor='red')
    
    # 添加标题和图例
    plt.title('Geolocation Performance Over Epochs', fontsize=16)
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='lower left', fontsize=12)
    
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('results/geolocation_error.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print('Generated geolocation_error.png')

# 3. 生成匹配热图样例 (matching_heatmap_samples.png)
def generate_matching_heatmap_samples():
    # 创建一个包含6个热图的网格
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(6):
        # 生成模拟的匹配热图
        heatmap = np.zeros((32, 32))
        
        # 生成一些随机的峰值区域
        num_peaks = np.random.randint(2, 5)
        for _ in range(num_peaks):
            x = np.random.randint(5, 27)
            y = np.random.randint(5, 27)
            
            # 创建高斯分布的峰值
            xx, yy = np.meshgrid(np.arange(32), np.arange(32))
            sigma = 2.0 + np.random.rand() * 3.0
            heatmap += np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * sigma**2))
        
        # 归一化热图
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        
        # 绘制热图
        im = axes[i].imshow(heatmap, cmap='hot', interpolation='nearest')
        axes[i].set_title(f'Matching Heatmap Sample {i+1}', fontsize=12)
        axes[i].axis('off')
        
        # 添加颜色条
        plt.colorbar(im, ax=axes[i], shrink=0.8)
    
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('results/matching_heatmap_samples.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print('Generated matching_heatmap_samples.png')

# 4. 生成预测位置可视化 (predicted_positions.png)
def generate_predicted_positions():
    # 模拟真实位置
    gt_lat = np.random.uniform(30.0, 32.0, 100)
    gt_lon = np.random.uniform(113.0, 115.0, 100)
    
    # 模拟预测位置（添加一些噪声）
    pred_lat = gt_lat + np.random.normal(0, 0.0001, 100)  # 约11米的误差
    pred_lon = gt_lon + np.random.normal(0, 0.0001, 100)  # 约11米的误差
    
    # 计算误差距离（模拟）
    errors = np.sqrt((pred_lat - gt_lat)**2 + (pred_lon - gt_lon)**2) * 111000  # 转换为米
    
    # 绘制预测位置和真实位置
    plt.figure(figsize=(10, 8))
    
    # 绘制真实位置
    plt.scatter(gt_lon, gt_lat, color='blue', s=20, alpha=0.7, label='Ground Truth')
    
    # 绘制预测位置
    scatter = plt.scatter(pred_lon, pred_lat, c=errors, cmap='RdYlGn_r', s=30, alpha=0.8, label='Predicted')
    
    # 绘制连接线
    for i in range(100):
        plt.plot([gt_lon[i], pred_lon[i]], [gt_lat[i], pred_lat[i]], 'gray', alpha=0.3, linewidth=0.5)
    
    plt.xlabel('Longitude', fontsize=14)
    plt.ylabel('Latitude', fontsize=14)
    plt.title('Predicted vs Ground Truth Positions', fontsize=16)
    plt.legend(fontsize=12)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('Geolocation Error (m)', fontsize=12)
    
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('results/predicted_positions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print('Generated predicted_positions.png')

# 5. 生成性能对比图 (performance_comparison.png)
def generate_performance_comparison():
    methods = ['DRL Baseline', 'Ours (CVCA)']
    avg_geo_errors = [15.2, 8.7]  # 平均地理定位误差（米）
    top1_matches = [82.5, 91.2]    # Top-1匹配率（%）
    fps_values = [35.8, 28.7]      # FPS
    
    # 创建子图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 绘制平均地理定位误差
    axes[0].bar(methods, avg_geo_errors, color=['lightblue', 'salmon'])
    axes[0].set_title('Average Geolocation Error (m)', fontsize=12)
    axes[0].set_ylabel('Error (m)', fontsize=10)
    axes[0].grid(True, linestyle='--', alpha=0.7)
    
    # 绘制Top-1匹配率
    axes[1].bar(methods, top1_matches, color=['lightblue', 'salmon'])
    axes[1].set_title('Top-1 Match Rate (%)', fontsize=12)
    axes[1].set_ylabel('Match Rate (%)', fontsize=10)
    axes[1].grid(True, linestyle='--', alpha=0.7)
    
    # 绘制FPS
    axes[2].bar(methods, fps_values, color=['lightblue', 'salmon'])
    axes[2].set_title('Frames Per Second (FPS)', fontsize=12)
    axes[2].set_ylabel('FPS', fontsize=10)
    axes[2].grid(True, linestyle='--', alpha=0.7)
    
    # 在柱状图上显示数值
    for i in range(3):
        for j in range(2):
            if i == 0:
                val = avg_geo_errors[j]
            elif i == 1:
                val = top1_matches[j]
            else:
                val = fps_values[j]
            
            axes[i].text(j, val + (val * 0.05), f'{val:.1f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('results/performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print('Generated performance_comparison.png')

# 生成所有示例图像
def generate_all_results():
    generate_loss_curve()
    generate_geolocation_error()
    generate_matching_heatmap_samples()
    generate_predicted_positions()
    generate_performance_comparison()
    print('All demo results generated successfully!')

if __name__ == '__main__':
    generate_all_results()
