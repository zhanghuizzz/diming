import torch
import math
import numpy as np


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    计算两个经纬度点之间的Haversine距离（球面距离）
    
    参数:
    lat1, lon1: 第一个点的纬度和经度（弧度或度）
    lat2, lon2: 第二个点的纬度和经度（弧度或度）
    
    返回:
    两点之间的距离（米）
    """
    # 确保输入是弧度
    if torch.max(lat1) < 2 * math.pi and torch.max(lat2) < 2 * math.pi:
        # 输入已经是弧度
        lat1_rad = lat1
        lon1_rad = lon1
        lat2_rad = lat2
        lon2_rad = lon2
    else:
        # 转换为弧度
        lat1_rad = torch.deg2rad(lat1)
        lon1_rad = torch.deg2rad(lon1)
        lat2_rad = torch.deg2rad(lat2)
        lon2_rad = torch.deg2rad(lon2)
    
    # Haversine公式
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1_rad) * torch.cos(lat2_rad) * torch.sin(dlon / 2) ** 2
    c = 2 * torch.arcsin(torch.sqrt(a))
    
    # 地球平均半径（米）
    r = 6371000
    
    return c * r


class HaversineLoss(torch.nn.Module):
    """
    Haversine距离损失函数，用于经纬度回归任务
    """
    def __init__(self, reduction='mean'):
        super(HaversineLoss, self).__init__()
        self.reduction = reduction
    
    def forward(self, pred_lat, pred_lon, target_lat, target_lon):
        """
        计算预测经纬度与目标经纬度之间的Haversine距离损失
        
        参数:
        pred_lat, pred_lon: 预测的纬度和经度（度）
        target_lat, target_lon: 目标的纬度和经度（度）
        
        返回:
        损失值
        """
        distance = haversine_distance(pred_lat, pred_lon, target_lat, target_lon)
        
        if self.reduction == 'mean':
            return torch.mean(distance)
        elif self.reduction == 'sum':
            return torch.sum(distance)
        else:
            return distance


class LatLonToXY(torch.nn.Module):
    """
    将经纬度转换为平面坐标（UTM投影）
    注：这是一个简化版本，实际应用中可能需要更精确的投影
    """
    def __init__(self, origin_lat, origin_lon):
        super(LatLonToXY, self).__init__()
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.earth_radius = 6371000  # 地球半径（米）
    
    def forward(self, lat, lon):
        """
        将经纬度转换为以原点为中心的平面坐标
        
        参数:
        lat, lon: 纬度和经度（度）
        
        返回:
        x, y: 平面坐标（米）
        """
        # 转换为弧度
        lat_rad = torch.deg2rad(lat)
        lon_rad = torch.deg2rad(lon)
        origin_lat_rad = torch.deg2rad(self.origin_lat)
        origin_lon_rad = torch.deg2rad(self.origin_lon)
        
        # 计算距离
        delta_lat = lat_rad - origin_lat_rad
        delta_lon = lon_rad - origin_lon_rad
        
        # 计算x和y坐标
        x = self.earth_radius * delta_lon * torch.cos(origin_lat_rad)
        y = self.earth_radius * delta_lat
        
        return x, y


class XYToLatLon(torch.nn.Module):
    """
    将平面坐标转换为经纬度
    注：这是一个简化版本，实际应用中可能需要更精确的投影
    """
    def __init__(self, origin_lat, origin_lon):
        super(XYToLatLon, self).__init__()
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.earth_radius = 6371000  # 地球半径（米）
    
    def forward(self, x, y):
        """
        将平面坐标转换为经纬度
        
        参数:
        x, y: 平面坐标（米）
        
        返回:
        lat, lon: 纬度和经度（度）
        """
        # 转换为弧度
        origin_lat_rad = torch.deg2rad(self.origin_lat)
        origin_lon_rad = torch.deg2rad(self.origin_lon)
        
        # 计算经纬度偏移
        delta_lat_rad = y / self.earth_radius
        delta_lon_rad = x / (self.earth_radius * torch.cos(origin_lat_rad))
        
        # 计算目标经纬度
        lat_rad = origin_lat_rad + delta_lat_rad
        lon_rad = origin_lon_rad + delta_lon_rad
        
        # 转换为度
        lat = torch.rad2deg(lat_rad)
        lon = torch.rad2deg(lon_rad)
        
        return lat, lon


def geo_to_grid(lat, lon, grid_size, origin_lat, origin_lon, resolution):
    """
    将经纬度转换为网格坐标
    
    参数:
    lat, lon: 纬度和经度（度）
    grid_size: 网格大小（H, W）
    origin_lat, origin_lon: 网格原点的经纬度（度）
    resolution: 分辨率（米/像素）
    
    返回:
    grid_y, grid_x: 网格坐标
    """
    # 使用简化的UTM投影转换为平面坐标
    lat_lon_to_xy = LatLonToXY(origin_lat, origin_lon)
    x, y = lat_lon_to_xy(lat, lon)
    
    # 转换为网格坐标
    grid_x = x / resolution
    grid_y = y / resolution
    
    # 确保在网格范围内
    grid_x = torch.clamp(grid_x, 0, grid_size[1] - 1)
    grid_y = torch.clamp(grid_y, 0, grid_size[0] - 1)
    
    return grid_y, grid_x


def grid_to_geo(grid_y, grid_x, origin_lat, origin_lon, resolution):
    """
    将网格坐标转换为经纬度
    
    参数:
    grid_y, grid_x: 网格坐标
    origin_lat, origin_lon: 网格原点的经纬度（度）
    resolution: 分辨率（米/像素）
    
    返回:
    lat, lon: 纬度和经度（度）
    """
    # 将网格坐标转换为平面坐标
    x = grid_x * resolution
    y = grid_y * resolution
    
    # 使用简化的UTM投影转换为经纬度
    xy_to_lat_lon = XYToLatLon(origin_lat, origin_lon)
    lat, lon = xy_to_lat_lon(x, y)
    
    return lat, lon


def normalize_lat_lon(lat, lon, min_lat=-90, max_lat=90, min_lon=-180, max_lon=180):
    """
    归一化经纬度到[-1, 1]范围
    
    参数:
    lat, lon: 纬度和经度（度）
    min_lat, max_lat: 纬度的最小和最大值
    min_lon, max_lon: 经度的最小和最大值
    
    返回:
    归一化后的经纬度
    """
    normalized_lat = 2 * (lat - min_lat) / (max_lat - min_lat) - 1
    normalized_lon = 2 * (lon - min_lon) / (max_lon - min_lon) - 1
    
    return normalized_lat, normalized_lon


def denormalize_lat_lon(normalized_lat, normalized_lon, min_lat=-90, max_lat=90, min_lon=-180, max_lon=180):
    """
    将归一化的经纬度转换回原始范围
    
    参数:
    normalized_lat, normalized_lon: 归一化的纬度和经度
    min_lat, max_lat: 纬度的最小和最大值
    min_lon, max_lon: 经度的最小和最大值
    
    返回:
    原始范围的经纬度
    """
    lat = (normalized_lat + 1) * (max_lat - min_lat) / 2 + min_lat
    lon = (normalized_lon + 1) * (max_lon - min_lon) / 2 + min_lon
    
    return lat, lon
