import torch
import torch.nn as nn
import torch.nn.functional as F


class CoarseMatchingHead(nn.Module):
    """
    粗匹配头，用于从卫星图上预测一个粗略区域（H/8 × W/8 grid）
    """
    def __init__(self, embed_dim, satellite_feature_size=(32, 32), coarse_grid_size=(4, 4)):
        super(CoarseMatchingHead, self).__init__()
        
        self.embed_dim = embed_dim
        self.satellite_feature_size = satellite_feature_size
        self.coarse_grid_size = coarse_grid_size
        
        # 计算粗匹配的步长
        self.stride_h = satellite_feature_size[0] // coarse_grid_size[0]
        self.stride_w = satellite_feature_size[1] // coarse_grid_size[1]
        
        # 确保步长是整数
        assert satellite_feature_size[0] % coarse_grid_size[0] == 0, "satellite_feature_size[0] must be divisible by coarse_grid_size[0]"
        assert satellite_feature_size[1] % coarse_grid_size[1] == 0, "satellite_feature_size[1] must be divisible by coarse_grid_size[1]"
        
        # 粗匹配的投影层
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, embed_dim // 4)
        )
        
        # 粗匹配的注意力层
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim // 4,
            num_heads=8,
            dropout=0.1
        )
        
        # 粗匹配的输出层
        self.output_layer = nn.Sequential(
            nn.Linear(embed_dim // 4, coarse_grid_size[0] * coarse_grid_size[1]),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, fused_features, satellite_features):
        """
        前向传播
        
        参数:
        fused_features: 融合后的特征 (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        粗匹配的heatmap (B x H_coarse x W_coarse)
        """
        B, T, D = fused_features.shape
        
        # 调整卫星特征的形状以进行粗匹配
        # 首先进行下采样到粗网格大小
        satellite_coarse = F.avg_pool2d(
            satellite_features,
            kernel_size=(self.stride_h, self.stride_w),
            stride=(self.stride_h, self.stride_w)
        )  # B x D x H_coarse x W_coarse
        
        # 将卫星粗特征转换为序列形式
        H_coarse, W_coarse = satellite_coarse.shape[2:]
        satellite_coarse_seq = satellite_coarse.flatten(2).transpose(1, 2)  # B x (H_coarse*W_coarse) x D
        
        # 投影融合特征和卫星粗特征
        fused_proj = self.projection(fused_features)  # B x T x D'
        satellite_proj = self.projection(satellite_coarse_seq)  # B x (H_coarse*W_coarse) x D'
        
        # 计算注意力
        # MultiheadAttention要求输入是 (seq_len, batch_size, embed_dim)
        fused_proj = fused_proj.transpose(0, 1)  # T x B x D'
        satellite_proj = satellite_proj.transpose(0, 1)  # (H_coarse*W_coarse) x B x D'
        
        attn_output, _ = self.attention(
            query=fused_proj,
            key=satellite_proj,
            value=satellite_proj
        )  # T x B x D'
        
        # 转换回 (batch_size, seq_len, embed_dim)
        attn_output = attn_output.transpose(0, 1)  # B x T x D'
        
        # 平均池化得到最终的粗匹配特征
        attn_avg = attn_output.mean(dim=1)  # B x D'
        
        # 生成粗匹配heatmap
        coarse_heatmap = self.output_layer(attn_avg)  # B x (H_coarse*W_coarse)
        coarse_heatmap = coarse_heatmap.view(B, H_coarse, W_coarse)  # B x H_coarse x W_coarse
        
        return coarse_heatmap


class FineMatchingHead(nn.Module):
    """
    精匹配头，在粗位置周围进一步精修
    """
    def __init__(self, embed_dim, satellite_feature_size=(32, 32), patch_size=3):
        super(FineMatchingHead, self).__init__()
        
        self.embed_dim = embed_dim
        self.satellite_feature_size = satellite_feature_size
        self.patch_size = patch_size
        
        # 精匹配的特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=patch_size, stride=1, padding=patch_size//2),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim // 4, kernel_size=patch_size, stride=1, padding=patch_size//2),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        # 精匹配的MLP层
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim // 4 + embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.LayerNorm(embed_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 4, 2)  # 输出经纬度偏移
        )
    
    def forward(self, fused_features, satellite_features, coarse_heatmap):
        """
        前向传播
        
        参数:
        fused_features: 融合后的特征 (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        coarse_heatmap: 粗匹配的heatmap (B x H_coarse x W_coarse)
        
        返回:
        精匹配的经纬度坐标 (B x 2)
        """
        B, T, D = fused_features.shape
        H_sat, W_sat = satellite_features.shape[2:]
        H_coarse, W_coarse = coarse_heatmap.shape[2:]
        
        # 计算粗匹配的步长
        stride_h = H_sat // H_coarse
        stride_w = W_sat // W_coarse
        
        # 获取粗匹配的中心位置
        # 找到粗匹配heatmap中的最大值位置
        coarse_max = coarse_heatmap.view(B, -1).argmax(dim=1)  # B
        coarse_y = (coarse_max // W_coarse) * stride_h + stride_h // 2  # B
        coarse_x = (coarse_max % W_coarse) * stride_w + stride_w // 2  # B
        
        # 提取粗匹配中心周围的卫星特征
        # 创建网格坐标
        y_grid, x_grid = torch.meshgrid(
            torch.arange(B, device=fused_features.device),
            torch.arange(self.patch_size, device=fused_features.device),
            torch.arange(self.patch_size, device=fused_features.device),
            indexing='ij'
        )  # B x patch_size x patch_size
        
        # 计算相对于粗匹配中心的偏移
        y_offset = y_grid - self.patch_size // 2
        x_offset = x_grid - self.patch_size // 2
        
        # 计算最终的坐标
        y_coords = y_coords.view(B, 1, 1) + y_offset  # B x patch_size x patch_size
        x_coords = x_coords.view(B, 1, 1) + x_offset  # B x patch_size x patch_size
        
        # 将坐标归一化到[-1, 1]
        y_coords_normalized = (y_coords.float() / (H_sat - 1) * 2 - 1)
        x_coords_normalized = (x_coords.float() / (W_sat - 1) * 2 - 1)
        
        # 堆叠坐标
        coords = torch.stack([x_coords_normalized, y_coords_normalized], dim=-1)  # B x patch_size x patch_size x 2
        
        # 使用grid_sample提取特征
        satellite_features = satellite_features.unsqueeze(1)  # B x 1 x D x H x W
        sampled_features = F.grid_sample(
            satellite_features.view(B * 1, D, H_sat, W_sat),
            coords.view(B * 1, -1, 1, 2),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )  # B x D x 1 x (patch_size*patch_size)
        
        sampled_features = sampled_features.view(B, D, -1).mean(dim=2)  # B x D
        
        # 融合特征
        fused_avg = fused_features.mean(dim=1)  # B x D
        concat_features = torch.cat([fused_avg, sampled_features], dim=1)  # B x 2D
        
        # 预测经纬度偏移
        lat_lon_offset = self.mlp(concat_features)  # B x 2
        
        # 将粗匹配的中心位置转换为经纬度坐标（这里简化处理，实际应该基于卫星图像的经纬度范围进行转换）
        # 假设卫星图像的经纬度范围是[-90, 90]和[-180, 180]
        lat_center = (y_coords.float() / (H_sat - 1) - 0.5) * 180  # B
        lon_center = (x_coords.float() / (W_sat - 1) - 0.5) * 360  # B
        
        # 添加偏移
        lat = lat_center + lat_lon_offset[:, 0]
        lon = lon_center + lat_lon_offset[:, 1]
        
        # 确保经纬度在合理范围内
        lat = torch.clamp(lat, -90, 90)
        lon = torch.clamp(lon, -180, 180)
        
        # 合并经纬度
        lat_lon = torch.stack([lat, lon], dim=1)  # B x 2
        
        return lat_lon


class MatchingHead(nn.Module):
    """
    匹配头，包含粗匹配和精匹配两层
    """
    def __init__(self, embed_dim, satellite_feature_size=(32, 32), coarse_grid_size=(4, 4), patch_size=3):
        super(MatchingHead, self).__init__()
        
        # 粗匹配头
        self.coarse_matching = CoarseMatchingHead(
            embed_dim=embed_dim,
            satellite_feature_size=satellite_feature_size,
            coarse_grid_size=coarse_grid_size
        )
        
        # 精匹配头
        self.fine_matching = FineMatchingHead(
            embed_dim=embed_dim,
            satellite_feature_size=satellite_feature_size,
            patch_size=patch_size
        )
    
    def forward(self, fused_features, satellite_features):
        """
        前向传播
        
        参数:
        fused_features: 融合后的特征 (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        粗匹配的heatmap (B x H_coarse x W_coarse), 精匹配的经纬度坐标 (B x 2)
        """
        # 粗匹配
        coarse_heatmap = self.coarse_matching(fused_features, satellite_features)
        
        # 精匹配
        lat_lon = self.fine_matching(fused_features, satellite_features, coarse_heatmap)
        
        return coarse_heatmap, lat_lon


class LatLonRegressionHead(nn.Module):
    """
    经纬度回归头，用于直接回归经纬度坐标
    """
    def __init__(self, embed_dim, hidden_dim=512):
        super(LatLonRegressionHead, self).__init__()
        
        # 回归头的MLP层
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)  # 输出经纬度坐标
        )
    
    def forward(self, fused_features):
        """
        前向传播
        
        参数:
        fused_features: 融合后的特征 (B x T x D)
        
        返回:
        经纬度坐标 (B x 2)
        """
        # 平均池化融合特征
        fused_avg = fused_features.mean(dim=1)  # B x D
        
        # 回归经纬度
        lat_lon = self.mlp(fused_avg)  # B x 2
        
        # 确保经纬度在合理范围内
        lat = torch.clamp(lat_lon[:, 0], -90, 90)
        lon = torch.clamp(lat_lon[:, 1], -180, 180)
        
        return torch.stack([lat, lon], dim=1)  # B x 2


class MultiTaskMatchingHead(nn.Module):
    """
    多任务匹配头，同时进行粗匹配、精匹配和经纬度回归
    """
    def __init__(self, embed_dim, satellite_feature_size=(32, 32), coarse_grid_size=(4, 4), patch_size=3, hidden_dim=512):
        super(MultiTaskMatchingHead, self).__init__()
        
        # 粗匹配头
        self.coarse_matching = CoarseMatchingHead(
            embed_dim=embed_dim,
            satellite_feature_size=satellite_feature_size,
            coarse_grid_size=coarse_grid_size
        )
        
        # 精匹配头
        self.fine_matching = FineMatchingHead(
            embed_dim=embed_dim,
            satellite_feature_size=satellite_feature_size,
            patch_size=patch_size
        )
        
        # 经纬度回归头
        self.lat_lon_regression = LatLonRegressionHead(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim
        )
    
    def forward(self, fused_features, satellite_features):
        """
        前向传播
        
        参数:
        fused_features: 融合后的特征 (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        粗匹配的heatmap (B x H_coarse x W_coarse), 精匹配的经纬度坐标 (B x 2), 回归的经纬度坐标 (B x 2)
        """
        # 粗匹配
        coarse_heatmap = self.coarse_matching(fused_features, satellite_features)
        
        # 精匹配
        lat_lon_fine = self.fine_matching(fused_features, satellite_features, coarse_heatmap)
        
        # 经纬度回归
        lat_lon_reg = self.lat_lon_regression(fused_features)
        
        return coarse_heatmap, lat_lon_fine, lat_lon_reg


# 测试代码
if __name__ == "__main__":
    # 创建模型
    embed_dim = 768
    satellite_feature_size = (32, 32)
    model = MatchingHead(embed_dim=embed_dim, satellite_feature_size=satellite_feature_size)
    
    # 创建随机输入
    fused_features = torch.randn(2, 49, embed_dim)  # B x T x D
    satellite_features = torch.randn(2, embed_dim, satellite_feature_size[0], satellite_feature_size[1])  # B x D x H x W
    
    # 前向传播
    coarse_heatmap, lat_lon = model(fused_features, satellite_features)
    
    # 打印输出形状
    print(f"融合特征形状: {fused_features.shape}")
    print(f"卫星特征形状: {satellite_features.shape}")
    print(f"粗匹配heatmap形状: {coarse_heatmap.shape}")
    print(f"精匹配经纬度形状: {lat_lon.shape}")
    print(f"经纬度值范围: lat [{lat_lon[:, 0].min():.4f}, {lat_lon[:, 0].max():.4f}], lon [{lat_lon[:, 1].min():.4f}, {lat_lon[:, 1].max():.4f}]")
    
    # 测试多任务匹配头
    multi_task_model = MultiTaskMatchingHead(embed_dim=embed_dim, satellite_feature_size=satellite_feature_size)
    coarse_heatmap_multi, lat_lon_fine_multi, lat_lon_reg_multi = multi_task_model(fused_features, satellite_features)
    print(f"多任务匹配头的粗匹配heatmap形状: {coarse_heatmap_multi.shape}")
    print(f"多任务匹配头的精匹配经纬度形状: {lat_lon_fine_multi.shape}")
    print(f"多任务匹配头的回归经纬度形状: {lat_lon_reg_multi.shape}")
