import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import swin_t, swin_s


class MultiScaleFusion(nn.Module):
    """
    多尺度融合模块，用于处理跨尺度地貌建模
    """
    def __init__(self, in_channels_list, out_channels):
        super(MultiScaleFusion, self).__init__()
        
        # 特征投影层，将不同尺度的特征投影到相同的通道数
        self.projections = nn.ModuleList()
        for in_channels in in_channels_list:
            self.projections.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        # 融合卷积层
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list), out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.out_channels = out_channels
    
    def forward(self, features_list):
        """
        前向传播
        
        参数:
        features_list: 不同尺度的特征图列表，按分辨率从高到低排列
        
        返回:
        融合后的特征图
        """
        # 确保特征列表不为空
        assert len(features_list) > 0
        
        # 获取目标分辨率（最高分辨率特征图的大小）
        target_size = features_list[0].shape[2:]
        
        # 投影和调整不同尺度的特征图
        projected_features = []
        for i, (features, projection) in enumerate(zip(features_list, self.projections)):
            # 投影到相同的通道数
            projected = projection(features)
            
            # 如果不是最高分辨率，进行上采样
            if i > 0:
                projected = F.interpolate(projected, size=target_size, mode='bilinear', align_corners=False)
            
            projected_features.append(projected)
        
        # 拼接所有特征图
        concatenated = torch.cat(projected_features, dim=1)
        
        # 融合特征
        fused = self.fusion_conv(concatenated)
        
        return fused


class GlobalStructureEncoder(nn.Module):
    """
    全局结构编码器，用于表达道路网络、城市块面形状、地表大结构
    """
    def __init__(self, in_channels=3, out_channels=768):
        super(GlobalStructureEncoder, self).__init__()
        
        # 使用Swin-S作为Backbone（比Swin-T具有更强的全局建模能力）
        self.backbone = swin_s(pretrained=True)
        
        # 获取Backbone的各层
        self.patch_embed = self.backbone.patch_embed
        self.layers = self.backbone.layers
        
        # 多尺度融合模块
        # Swin-S的各层输出通道数分别为：96, 192, 384, 768
        self.multi_scale_fusion = MultiScaleFusion([96, 192, 384, 768], out_channels)
        
        # 输出投影
        self.output_projection = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入卫星图像 (B x 3 x H x W)
        
        返回:
        全局结构特征 (B x C x H' x W')
        """
        # 提取多尺度特征
        features_list = []
        
        # Patch Embedding
        x = self.patch_embed(x)
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        features_list.append(x.transpose(1, 2).view(B, C, H, W))  # 添加第一层输出
        
        # 第一层
        x = self.layers[0](x)
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        features_list.append(x.transpose(1, 2).view(B, C, H, W))  # 添加第二层输出
        
        # 第二层
        x = self.layers[1](x)
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        features_list.append(x.transpose(1, 2).view(B, C, H, W))  # 添加第三层输出
        
        # 第三层
        x = self.layers[2](x)
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        features_list.append(x.transpose(1, 2).view(B, C, H, W))  # 添加第四层输出
        
        # 多尺度融合（从高分辨率到低分辨率）
        fused_features = self.multi_scale_fusion(features_list[::-1])
        
        # 输出投影
        output_features = self.output_projection(fused_features)
        
        return output_features


class SatelliteEncoder(nn.Module):
    """
    卫星视角流编码器
    
    功能:
    1. 全局结构编码：能表达道路网络、城市块面形状、地表大结构
    2. 跨尺度地貌建模：包含Multi-Scale Fusion（MSF），特别针对大比例尺差异
    3. 输出：一个dense feature map（H × W × D）用于UAV token与卫星区域对齐
    """
    def __init__(self, in_channels=3, embed_dim=768, output_size=(32, 32)):
        super(SatelliteEncoder, self).__init__()
        
        # 全局结构编码器
        self.structure_encoder = GlobalStructureEncoder(in_channels=in_channels, out_channels=embed_dim)
        
        # 特征调整层
        self.feature_adjust = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # 输出大小
        self.output_size = output_size
        self.embed_dim = embed_dim
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入卫星图像 (B x 3 x H x W)
        
        返回:
        dense feature map (B x D x H x W)
        """
        # 提取全局结构特征
        x = self.structure_encoder(x)
        
        # 调整特征
        x = self.feature_adjust(x)
        
        # 调整输出大小
        if x.shape[2:] != self.output_size:
            x = F.interpolate(x, size=self.output_size, mode='bilinear', align_corners=False)
        
        return x


class SatelliteEncoderWithPyramid(nn.Module):
    """
    带有金字塔结构的卫星编码器（可选增强版本）
    """
    def __init__(self, in_channels=3, embed_dim=768, output_size=(32, 32)):
        super(SatelliteEncoderWithPyramid, self).__init__()
        
        # 基础卫星编码器
        self.satellite_encoder = SatelliteEncoder(in_channels=in_channels, embed_dim=embed_dim, output_size=output_size)
        
        # 金字塔池化模块
        self.pyramid_pool = nn.ModuleList()
        pool_sizes = [1, 2, 4, 8]
        for pool_size in pool_sizes:
            self.pyramid_pool.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_size),
                    nn.Conv2d(embed_dim, embed_dim // len(pool_sizes), kernel_size=1, stride=1, padding=0),
                    nn.BatchNorm2d(embed_dim // len(pool_sizes)),
                    nn.ReLU(inplace=True)
                )
            )
        
        # 金字塔特征融合
        self.pyramid_fusion = nn.Sequential(
            nn.Conv2d(embed_dim + embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入卫星图像 (B x 3 x H x W)
        
        返回:
        增强的dense feature map (B x D x H x W)
        """
        # 获取基础特征
        base_features = self.satellite_encoder(x)
        
        # 金字塔池化
        pyramid_features = []
        for pool_layer in self.pyramid_pool:
            pool_out = pool_layer(base_features)
            # 上采样到基础特征大小
            pool_out = F.interpolate(pool_out, size=base_features.shape[2:], mode='bilinear', align_corners=False)
            pyramid_features.append(pool_out)
        
        # 拼接金字塔特征
        pyramid_concat = torch.cat(pyramid_features, dim=1)
        
        # 融合基础特征和金字塔特征
        fused_features = self.pyramid_fusion(torch.cat([base_features, pyramid_concat], dim=1))
        
        return fused_features


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = SatelliteEncoder(in_channels=3, embed_dim=768, output_size=(32, 32))
    
    # 创建随机输入
    x = torch.randn(2, 3, 224, 224)
    
    # 前向传播
    output = model(x)
    
    # 打印输出形状
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试带有金字塔结构的版本
    model_with_pyramid = SatelliteEncoderWithPyramid(in_channels=3, embed_dim=768, output_size=(32, 32))
    output_with_pyramid = model_with_pyramid(x)
    print(f"带有金字塔结构的输出形状: {output_with_pyramid.shape}")
