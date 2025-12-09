import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import swin_t
from mmcv.ops import DeformConv2dPack


class DeformableConvBlock(nn.Module):
    """
    可变形卷积块，用于增强几何畸变鲁棒性
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DeformableConvBlock, self).__init__()
        
        # 可变形卷积层
        self.deform_conv = DeformConv2dPack(in_channels, out_channels, kernel_size=kernel_size, 
                                          stride=stride, padding=padding)
        
        # BN和激活函数
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入特征图 (B x C x H x W)
        
        返回:
        输出特征图 (B x C' x H' x W')
        """
        x = self.deform_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class LocalSaliencyEncoder(nn.Module):
    """
    局部显著性编码器，用于提取道路纹理、建筑边缘、林地特征、交叉口形状等
    """
    def __init__(self, in_channels=3, out_channels=768):
        super(LocalSaliencyEncoder, self).__init__()
        
        # 使用Swin-T作为Backbone
        self.backbone = swin_t(pretrained=True)
        
        # 获取Backbone的各层
        self.patch_embed = self.backbone.patch_embed
        self.layers = self.backbone.layers
        
        # 添加可变形卷积来增强几何畸变鲁棒性
        self.deform_conv1 = DeformableConvBlock(96, 96)
        self.deform_conv2 = DeformableConvBlock(192, 192)
        self.deform_conv3 = DeformableConvBlock(384, 384)
        
        # 输出投影
        self.projection = nn.Linear(768, out_channels)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入UAV图像 (B x 3 x H x W)
        
        返回:
        局部显著性特征 (B x T x D)
        """
        # Patch Embedding
        x = self.patch_embed(x)
        
        # 第一层
        x = self.layers[0](x)
        # 应用可变形卷积（需要将特征图转换为H x W x C格式）
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.deform_conv1(x)
        x = x.view(B, C, T).transpose(1, 2)
        
        # 第二层
        x = self.layers[1](x)
        # 应用可变形卷积
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.deform_conv2(x)
        x = x.view(B, C, T).transpose(1, 2)
        
        # 第三层
        x = self.layers[2](x)
        # 应用可变形卷积
        B, T, C = x.shape
        H = W = int(T ** 0.5)
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.deform_conv3(x)
        x = x.view(B, C, T).transpose(1, 2)
        
        # 第四层
        x = self.layers[3](x)
        
        # 投影到输出维度
        x = self.projection(x)
        
        return x


class UAVEncoder(nn.Module):
    """
    UAV视角流编码器
    
    功能:
    1. 局部显著性建模：提取道路纹理、建筑边缘、林地特征、交叉口形状等
    2. 几何畸变鲁棒性增强：使用可变形卷积处理pitch/roll/yaw变化
    3. 序列式token输出：用于与卫星图对齐
    """
    def __init__(self, in_channels=3, embed_dim=768, num_tokens=49):
        super(UAVEncoder, self).__init__()
        
        # 局部显著性编码器
        self.saliency_encoder = LocalSaliencyEncoder(in_channels=in_channels, out_channels=embed_dim)
        
        # 特征调整层
        self.feature_adjust = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # 序列式token输出投影
        self.token_projection = nn.Linear(embed_dim, embed_dim)
        
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入UAV图像 (B x 3 x H x W)
        
        返回:
        序列式token输出 (B x T x D)
        """
        # 提取局部显著性特征
        x = self.saliency_encoder(x)
        
        # 调整特征
        x = self.feature_adjust(x)
        
        # 生成序列式token输出
        tokens = self.token_projection(x)
        
        # 确保输出的token数量正确
        B, T, D = tokens.shape
        if T > self.num_tokens:
            # 如果token数量过多，进行采样
            indices = torch.linspace(0, T-1, self.num_tokens, dtype=torch.long, device=x.device)
            tokens = tokens[:, indices, :]
        elif T < self.num_tokens:
            # 如果token数量不足，进行补零
            padding = torch.zeros(B, self.num_tokens - T, D, device=x.device)
            tokens = torch.cat([tokens, padding], dim=1)
        
        return tokens


class UAVEncoderWithAttention(nn.Module):
    """
    带有注意力机制的UAV编码器（可选增强版本）
    """
    def __init__(self, in_channels=3, embed_dim=768, num_tokens=49):
        super(UAVEncoderWithAttention, self).__init__()
        
        # 基础UAV编码器
        self.uav_encoder = UAVEncoder(in_channels=in_channels, embed_dim=embed_dim, num_tokens=num_tokens)
        
        # 自注意力机制，用于增强局部特征之间的关系
        self.self_attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, dropout=0.1)
        
        # 注意力层的层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim * 4, embed_dim)
        )
    
    def forward(self, x):
        """
        前向传播
        
        参数:
        x: 输入UAV图像 (B x 3 x H x W)
        
        返回:
        增强的序列式token输出 (B x T x D)
        """
        # 获取基础token
        tokens = self.uav_encoder(x)
        
        # 应用自注意力
        tokens = tokens.permute(1, 0, 2)  # 转换为T x B x D格式，这是MultiheadAttention所需的格式
        attn_output, _ = self.self_attention(tokens, tokens, tokens)
        tokens = tokens + attn_output
        tokens = self.norm1(tokens)
        
        # 应用前馈网络
        ff_output = self.feed_forward(tokens)
        tokens = tokens + ff_output
        tokens = self.norm2(tokens)
        
        # 转换回B x T x D格式
        tokens = tokens.permute(1, 0, 2)
        
        return tokens


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = UAVEncoder(in_channels=3, embed_dim=768, num_tokens=49)
    
    # 创建随机输入
    x = torch.randn(2, 3, 224, 224)
    
    # 前向传播
    output = model(x)
    
    # 打印输出形状
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试带有注意力的版本
    model_with_attn = UAVEncoderWithAttention(in_channels=3, embed_dim=768, num_tokens=49)
    output_with_attn = model_with_attn(x)
    print(f"带有注意力的输出形状: {output_with_attn.shape}")
