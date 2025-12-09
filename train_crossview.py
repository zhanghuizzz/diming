import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import time
import datetime
from tqdm import tqdm

# 导入模型和数据集
from models.uav_encoder import UAVEncoder
from models.satellite_encoder import SatelliteEncoder
from models.fusion_module import FusionModule
from models.matcher import MatchingHead
from dataset.crossview_dataset import TestCrossViewDataset
from utils.geo_utils import haversine_distance, calculate_geolocation_error


def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='训练双流跨视角联合编码器')
    
    # 数据集参数
    parser.add_argument('--data_root', type=str, default='./data', help='数据集的根目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器的工作进程数')
    
    # 模型参数
    parser.add_argument('--uav_backbone', type=str, default='swin_t', choices=['mobilenet_v3', 'resnet', 'swin_t'], help='UAV编码器的Backbone')
    parser.add_argument('--satellite_backbone', type=str, default='swin_transformer', choices=['hrnet', 'unet', 'swin_transformer'], help='卫星编码器的Backbone')
    parser.add_argument('--embed_dim', type=int, default=768, help='嵌入维度')
    parser.add_argument('--num_heads', type=int, default=8, help='注意力头数')
    parser.add_argument('--fusion_type', type=str, default='cvca', choices=['cvga', 'cvca', 'projector'], help='融合类型')
    
    # 训练参数
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='权重衰减')
    parser.add_argument('--num_epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr_decay_epochs', type=int, default=30, help='学习率衰减的轮数')
    parser.add_argument('--lr_decay_factor', type=float, default=0.1, help='学习率衰减因子')
    
    # 损失函数参数
    parser.add_argument('--matching_weight', type=float, default=1.0, help='匹配损失的权重')
    parser.add_argument('--regression_weight', type=float, default=10.0, help='经纬度回归损失的权重')
    parser.add_argument('--haversine_weight', type=float, default=5.0, help='Haversine距离损失的权重')
    
    # 其他参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='设备')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='检查点目录')
    parser.add_argument('--log_dir', type=str, default='./logs', help='日志目录')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    return parser.parse_args()


def setup_seed(seed):
    """
    设置随机种子
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, train_loader, optimizer, criterion, args, epoch, writer):
    """
    训练一个轮次
    """
    # 设置模型为训练模式
    for model_part in model.values():
        model_part.train()
    
    # 初始化统计信息
    total_loss = 0.0
    total_matching_loss = 0.0
    total_regression_loss = 0.0
    total_haversine_loss = 0.0
    total_geolocation_error = 0.0
    
    # 创建进度条
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f'Epoch {epoch+1}/{args.num_epochs}')
    
    # 训练循环
    for i, batch in progress_bar:
        # 获取数据
        uav_images = batch['uav_image'].to(args.device)
        satellite_images = batch['satellite_image'].to(args.device)
        lat_lon = batch['lat_lon'].to(args.device)
        
        # 前向传播
        uav_features = model['uav_encoder'](uav_images)
        satellite_features = model['satellite_encoder'](satellite_images)
        fused_features = model['fusion_module'](uav_features, satellite_features)
        coarse_heatmap, predicted_lat_lon = model['matcher'](fused_features, satellite_features)
        
        # 计算损失
        # 匹配损失
        matching_loss = criterion['matching_loss'](coarse_heatmap, torch.zeros_like(coarse_heatmap))  # 简化处理
        
        # 经纬度回归损失（L1损失）
        regression_loss = criterion['regression_loss'](predicted_lat_lon, lat_lon)
        
        # Haversine距离损失
        haversine_loss = criterion['haversine_loss'](predicted_lat_lon, lat_lon)
        
        # 总损失
        loss = args.matching_weight * matching_loss + args.regression_weight * regression_loss + args.haversine_weight * haversine_loss
        
        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算地理定位误差
        geolocation_error = calculate_geolocation_error(predicted_lat_lon, lat_lon)
        
        # 更新统计信息
        total_loss += loss.item()
        total_matching_loss += matching_loss.item()
        total_regression_loss += regression_loss.item()
        total_haversine_loss += haversine_loss.item()
        total_geolocation_error += geolocation_error.item()
        
        # 更新进度条
        progress_bar.set_postfix({
            'loss': total_loss / (i+1),
            'matching_loss': total_matching_loss / (i+1),
            'regression_loss': total_regression_loss / (i+1),
            'haversine_loss': total_haversine_loss / (i+1),
            'geo_error': total_geolocation_error / (i+1)
        })
    
    # 计算平均损失和误差
    avg_loss = total_loss / len(train_loader)
    avg_matching_loss = total_matching_loss / len(train_loader)
    avg_regression_loss = total_regression_loss / len(train_loader)
    avg_haversine_loss = total_haversine_loss / len(train_loader)
    avg_geolocation_error = total_geolocation_error / len(train_loader)
    
    # 记录日志
    writer.add_scalar('train/loss', avg_loss, epoch)
    writer.add_scalar('train/matching_loss', avg_matching_loss, epoch)
    writer.add_scalar('train/regression_loss', avg_regression_loss, epoch)
    writer.add_scalar('train/haversine_loss', avg_haversine_loss, epoch)
    writer.add_scalar('train/geolocation_error', avg_geolocation_error, epoch)
    
    return avg_loss, avg_matching_loss, avg_regression_loss, avg_haversine_loss, avg_geolocation_error


def validate(model, val_loader, criterion, args, epoch, writer):
    """
    验证模型
    """
    # 设置模型为评估模式
    for model_part in model.values():
        model_part.eval()
    
    # 初始化统计信息
    total_loss = 0.0
    total_matching_loss = 0.0
    total_regression_loss = 0.0
    total_haversine_loss = 0.0
    total_geolocation_error = 0.0
    
    # 创建进度条
    progress_bar = tqdm(enumerate(val_loader), total=len(val_loader), desc=f'Validation {epoch+1}/{args.num_epochs}')
    
    # 验证循环
    with torch.no_grad():
        for i, batch in progress_bar:
            # 获取数据
            uav_images = batch['uav_image'].to(args.device)
            satellite_images = batch['satellite_image'].to(args.device)
            lat_lon = batch['lat_lon'].to(args.device)
            
            # 前向传播
            uav_features = model['uav_encoder'](uav_images)
            satellite_features = model['satellite_encoder'](satellite_images)
            fused_features = model['fusion_module'](uav_features, satellite_features)
            coarse_heatmap, predicted_lat_lon = model['matcher'](fused_features, satellite_features)
            
            # 计算损失
            # 匹配损失
            matching_loss = criterion['matching_loss'](coarse_heatmap, torch.zeros_like(coarse_heatmap))  # 简化处理
            
            # 经纬度回归损失（L1损失）
            regression_loss = criterion['regression_loss'](predicted_lat_lon, lat_lon)
            
            # Haversine距离损失
            haversine_loss = criterion['haversine_loss'](predicted_lat_lon, lat_lon)
            
            # 总损失
            loss = args.matching_weight * matching_loss + args.regression_weight * regression_loss + args.haversine_weight * haversine_loss
            
            # 计算地理定位误差
            geolocation_error = calculate_geolocation_error(predicted_lat_lon, lat_lon)
            
            # 更新统计信息
            total_loss += loss.item()
            total_matching_loss += matching_loss.item()
            total_regression_loss += regression_loss.item()
            total_haversine_loss += haversine_loss.item()
            total_geolocation_error += geolocation_error.item()
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': total_loss / (i+1),
                'matching_loss': total_matching_loss / (i+1),
                'regression_loss': total_regression_loss / (i+1),
                'haversine_loss': total_haversine_loss / (i+1),
                'geo_error': total_geolocation_error / (i+1)
            })
    
    # 计算平均损失和误差
    avg_loss = total_loss / len(val_loader)
    avg_matching_loss = total_matching_loss / len(val_loader)
    avg_regression_loss = total_regression_loss / len(val_loader)
    avg_haversine_loss = total_haversine_loss / len(val_loader)
    avg_geolocation_error = total_geolocation_error / len(val_loader)
    
    # 记录日志
    writer.add_scalar('val/loss', avg_loss, epoch)
    writer.add_scalar('val/matching_loss', avg_matching_loss, epoch)
    writer.add_scalar('val/regression_loss', avg_regression_loss, epoch)
    writer.add_scalar('val/haversine_loss', avg_haversine_loss, epoch)
    writer.add_scalar('val/geolocation_error', avg_geolocation_error, epoch)
    
    return avg_loss, avg_matching_loss, avg_regression_loss, avg_haversine_loss, avg_geolocation_error


def main():
    """
    主函数
    """
    # 解析命令行参数
    args = parse_args()
    
    # 设置随机种子
    setup_seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device(args.device)
    print(f'使用设备: {device}')
    
    # 初始化模型
    print('初始化模型...')
    
    # UAV编码器
    uav_encoder = UAVEncoder(backbone=args.uav_backbone, embed_dim=args.embed_dim).to(device)
    
    # 卫星编码器
    satellite_encoder = SatelliteEncoder(backbone=args.satellite_backbone, embed_dim=args.embed_dim).to(device)
    
    # 融合模块
    fusion_module = FusionModule(embed_dim=args.embed_dim, num_heads=args.num_heads, fusion_type=args.fusion_type).to(device)
    
    # 匹配头
    matcher = MatchingHead(embed_dim=args.embed_dim, satellite_feature_size=(32, 32)).to(device)
    
    # 模型字典
    model = {
        'uav_encoder': uav_encoder,
        'satellite_encoder': satellite_encoder,
        'fusion_module': fusion_module,
        'matcher': matcher
    }
    
    # 初始化数据集和数据加载器
    print('初始化数据集...')
    
    # 使用测试数据集进行演示
    train_dataset = TestCrossViewDataset(num_samples=1000)
    val_dataset = TestCrossViewDataset(num_samples=200)
    
    # 数据加载器
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 初始化损失函数
    print('初始化损失函数...')
    criterion = {
        'matching_loss': nn.MSELoss(),
        'regression_loss': nn.L1Loss(),
        'haversine_loss': haversine_distance
    }
    
    # 初始化优化器
    print('初始化优化器...')
    # 收集所有参数
    all_params = []
    for model_name, model_part in model.items():
        all_params += list(model_part.parameters())
    
    optimizer = optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_epochs, gamma=args.lr_decay_factor)
    
    # 初始化TensorBoard
    log_dir = os.path.join(args.log_dir, datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    writer = SummaryWriter(log_dir)
    
    # 恢复训练
    if args.resume is not None:
        print(f'恢复训练: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device)
        for model_name, model_part in model.items():
            model_part.load_state_dict(checkpoint[model_name])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
    else:
        start_epoch = 0
    
    # 训练循环
    print('开始训练...')
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        # 训练一个轮次
        train_loss, train_matching_loss, train_regression_loss, train_haversine_loss, train_geo_error = train_one_epoch(model, train_loader, optimizer, criterion, args, epoch, writer)
        
        # 验证
        val_loss, val_matching_loss, val_regression_loss, val_haversine_loss, val_geo_error = validate(model, val_loader, criterion, args, epoch, writer)
        
        # 学习率调度
        scheduler.step()
        
        # 打印训练和验证结果
        print(f'Epoch {epoch+1}/{args.num_epochs}:')
        print(f'Train - Loss: {train_loss:.4f}, Matching Loss: {train_matching_loss:.4f}, Regression Loss: {train_regression_loss:.4f}, Haversine Loss: {train_haversine_loss:.4f}, Geo Error: {train_geo_error:.4f}')
        print(f'Val - Loss: {val_loss:.4f}, Matching Loss: {val_matching_loss:.4f}, Regression Loss: {val_regression_loss:.4f}, Haversine Loss: {val_haversine_loss:.4f}, Geo Error: {val_geo_error:.4f}')
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(args.checkpoint_dir, f'best_model_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'uav_encoder': model['uav_encoder'].state_dict(),
                'satellite_encoder': model['satellite_encoder'].state_dict(),
                'fusion_module': model['fusion_module'].state_dict(),
                'matcher': model['matcher'].state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_val_loss': best_val_loss
            }, checkpoint_path)
            print(f'保存最佳模型到 {checkpoint_path}')
        
        # 保存每10个epoch的模型
        if (epoch+1) % 10 == 0:
            checkpoint_path = os.path.join(args.checkpoint_dir, f'model_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'uav_encoder': model['uav_encoder'].state_dict(),
                'satellite_encoder': model['satellite_encoder'].state_dict(),
                'fusion_module': model['fusion_module'].state_dict(),
                'matcher': model['matcher'].state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_val_loss': best_val_loss
            }, checkpoint_path)
            print(f'保存模型到 {checkpoint_path}')
    
    # 关闭TensorBoard
    writer.close()
    
    print('训练完成！')


if __name__ == '__main__':
    main()
