import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossViewCrossAttention(nn.Module):
    """
    跨视角注意力融合模块（Cross-View Cross-Attention，CVCA）
    让UAV token作为Query，卫星feature map作为Key/Value，通过注意力找到最匹配区域
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super(CrossViewCrossAttention, self).__init__()
        
        # 注意力参数
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # 确保head_dim是整数
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # 线性投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # 输出投影层
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(dropout)
        
        # 注意力缩放因子
        self.scale = self.head_dim ** -0.5
    
    def forward(self, uav_tokens, satellite_features):
        """
        前向传播
        
        参数:
        uav_tokens: UAV的序列式token (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        融合后的特征 (B x T x D)
        """
        B, T, D = uav_tokens.shape
        _, D_sat, H, W = satellite_features.shape
        
        # 确保UAV和卫星的特征维度一致
        assert D == D_sat, "UAV and satellite feature dimensions must match"
        
        # 将卫星特征图转换为序列形式
        satellite_seq = satellite_features.flatten(2).transpose(1, 2)  # B x (H*W) x D
        
        # 线性投影
        q = self.q_proj(uav_tokens)  # B x T x D
        k = self.k_proj(satellite_seq)  # B x (H*W) x D
        v = self.v_proj(satellite_seq)  # B x (H*W) x D
        
        # 重塑为多头注意力形式
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # B x num_heads x T x head_dim
        k = k.view(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)  # B x num_heads x (H*W) x head_dim
        v = v.view(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)  # B x num_heads x (H*W) x head_dim
        
        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # B x num_heads x T x (H*W)
        
        # 注意力归一化
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)
        
        # 应用注意力
        attn_output = torch.matmul(attn_probs, v)  # B x num_heads x T x head_dim
        
        # 重塑为原始形状
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)  # B x T x D
        
        # 输出投影
        output = self.out_proj(attn_output)
        output = self.dropout(output)
        
        # 添加残差连接
        output = output + uav_tokens
        
        return output, attn_probs


class FusionModule(nn.Module):
    """
    融合模块，整合UAV和卫星特征
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super(FusionModule, self).__init__()
        
        # 跨视角注意力融合模块
        self.cross_view_attention = CrossViewCrossAttention(embed_dim, num_heads, dropout)
        
        # 特征调整层
        self.feature_adjust = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # 卫星特征调整层
        self.satellite_adjust = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        self.embed_dim = embed_dim
    
    def forward(self, uav_tokens, satellite_features):
        """
        前向传播
        
        参数:
        uav_tokens: UAV的序列式token (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        融合后的特征 (B x T x D), 注意力图 (B x num_heads x T x (H*W))
        """
        # 调整卫星特征
        satellite_features = self.satellite_adjust(satellite_features)
        
        # 跨视角注意力融合
        fused_features, attn_probs = self.cross_view_attention(uav_tokens, satellite_features)
        
        # 调整融合特征
        fused_features = self.feature_adjust(fused_features)
        
        return fused_features, attn_probs


class FusionModuleWithGeometryAlignment(nn.Module):
    """
    带有几何对齐的融合模块（可选增强版本）
    结合了跨视角注意力融合和几何对齐
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super(FusionModuleWithGeometryAlignment, self).__init__()
        
        # 跨视角注意力融合模块
        self.cross_view_attention = CrossViewCrossAttention(embed_dim, num_heads, dropout)
        
        # 几何对齐模块
        self.geometry_alignment = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 4)  # 预测4个透视变换参数
        )
        
        # 特征调整层
        self.feature_adjust = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # 卫星特征调整层
        self.satellite_adjust = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        self.embed_dim = embed_dim
    
    def forward(self, uav_tokens, satellite_features):
        """
        前向传播
        
        参数:
        uav_tokens: UAV的序列式token (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        融合后的特征 (B x T x D), 注意力图 (B x num_heads x T x (H*W)), 几何变换参数
        """
        # 调整卫星特征
        satellite_features = self.satellite_adjust(satellite_features)
        
        # 跨视角注意力融合
        fused_features, attn_probs = self.cross_view_attention(uav_tokens, satellite_features)
        
        # 预测几何变换参数
        B, T, D = uav_tokens.shape
        uav_feat_avg = uav_tokens.mean(dim=1)  # B x D
        satellite_feat_avg = satellite_features.mean(dim=[2, 3])  # B x D
        concat_feat = torch.cat([uav_feat_avg, satellite_feat_avg], dim=1)  # B x 2D
        geometry_params = self.geometry_alignment(concat_feat)  # B x 4
        
        # 调整融合特征
        fused_features = self.feature_adjust(fused_features)
        
        return fused_features, attn_probs, geometry_params


class CrossViewFusionWithTransformer(nn.Module):
    """
    使用Transformer的跨视角融合模块（可选增强版本）
    """
    def __init__(self, embed_dim, num_heads=8, num_layers=2, dropout=0.1):
        super(CrossViewFusionWithTransformer, self).__init__()
        
        # 跨视角注意力融合模块
        self.cross_view_attention = CrossViewCrossAttention(embed_dim, num_heads, dropout)
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 特征调整层
        self.feature_adjust = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # 卫星特征调整层
        self.satellite_adjust = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        self.embed_dim = embed_dim
    
    def forward(self, uav_tokens, satellite_features):
        """
        前向传播
        
        参数:
        uav_tokens: UAV的序列式token (B x T x D)
        satellite_features: 卫星的dense feature map (B x D x H x W)
        
        返回:
        融合后的特征 (B x T x D), 注意力图 (B x num_heads x T x (H*W))
        """
        # 调整卫星特征
        satellite_features = self.satellite_adjust(satellite_features)
        
        # 跨视角注意力融合
        fused_features, attn_probs = self.cross_view_attention(uav_tokens, satellite_features)
        
        # 使用Transformer编码器进一步融合特征
        # Transformer编码器要求输入是 (seq_len, batch_size, embed_dim)
        fused_features = fused_features.transpose(0, 1)  # T x B x D
        fused_features = self.transformer_encoder(fused_features)
        fused_features = fused_features.transpose(0, 1)  # B x T x D
        
        # 调整融合特征
        fused_features = self.feature_adjust(fused_features)
        
        return fused_features, attn_probs


# 测试代码
if __name__ == "__main__":
    # 创建模型
    embed_dim = 768
    model = FusionModule(embed_dim=embed_dim, num_heads=8, dropout=0.1)
    
    # 创建随机输入
    uav_tokens = torch.randn(2, 49, embed_dim)  # B x T x D
    satellite_features = torch.randn(2, embed_dim, 32, 32)  # B x D x H x W
    
    # 前向传播
    fused_features, attn_probs = model(uav_tokens, satellite_features)
    
    # 打印输出形状
    print(f"UAV tokens形状: {uav_tokens.shape}")
    print(f"卫星特征图形状: {satellite_features.shape}")
    print(f"融合后特征形状: {fused_features.shape}")
    print(f"注意力图形状: {attn_probs.shape}")
    
    # 测试带有几何对齐的版本
    model_with_geo = FusionModuleWithGeometryAlignment(embed_dim=embed_dim, num_heads=8, dropout=0.1)
    fused_features_geo, attn_probs_geo, geometry_params = model_with_geo(uav_tokens, satellite_features)
    print(f"带有几何对齐的融合后特征形状: {fused_features_geo.shape}")
    print(f"几何变换参数形状: {geometry_params.shape}")
    
    # 测试带有Transformer的版本
    model_with_transformer = CrossViewFusionWithTransformer(embed_dim=embed_dim, num_heads=8, num_layers=2, dropout=0.1)
    fused_features_transformer, attn_probs_transformer = model_with_transformer(uav_tokens, satellite_features)
    print(f"带有Transformer的融合后特征形状: {fused_features_transformer.shape}")
