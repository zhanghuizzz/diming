import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageFilter
import random


class CrossViewDataset(Dataset):
    """
    跨视角数据集类，用于加载UAV和卫星的图像数据，以及对应的经纬度标签
    """
    def __init__(self, data_root, split='train', image_size=(256, 256), uav_size=(224, 224), satellite_size=(512, 512)):
        """
        初始化数据集
        
        参数:
        data_root: 数据集的根目录
        split: 数据集的分割（train或test）
        image_size: 统一的图像大小
        uav_size: UAV图像的调整大小
        satellite_size: 卫星图像的调整大小
        """
        self.data_root = data_root
        self.split = split
        self.image_size = image_size
        self.uav_size = uav_size
        self.satellite_size = satellite_size
        
        # 数据路径
        self.uav_images_dir = os.path.join(data_root, 'uav_images')
        self.satellite_images_dir = os.path.join(data_root, 'satellite_images')
        self.annotations_file = os.path.join(data_root, f'{split}_annotations.csv')
        
        # 检查数据路径是否存在
        assert os.path.exists(self.uav_images_dir), f"UAV图像目录不存在: {self.uav_images_dir}"
        assert os.path.exists(self.satellite_images_dir), f"卫星图像目录不存在: {self.satellite_images_dir}"
        assert os.path.exists(self.annotations_file), f"标注文件不存在: {self.annotations_file}"
        
        # 加载标注数据
        self.annotations = self._load_annotations()
        
        # 图像变换
        self.uav_transforms = self._get_transforms(is_uav=True)
        self.satellite_transforms = self._get_transforms(is_uav=False)
    
    def _load_annotations(self):
        """
        加载标注数据
        
        返回:
        标注数据列表，每个元素包含UAV图像路径、卫星图像路径和经纬度坐标
        """
        annotations = []
        
        with open(self.annotations_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                uav_image = row['uav_image']
                satellite_image = row['satellite_image']
                lat = float(row['lat'])
                lon = float(row['lon'])
                
                # 构建完整的图像路径
                uav_image_path = os.path.join(self.uav_images_dir, uav_image)
                satellite_image_path = os.path.join(self.satellite_images_dir, satellite_image)
                
                # 检查图像文件是否存在
                assert os.path.exists(uav_image_path), f"UAV图像不存在: {uav_image_path}"
                assert os.path.exists(satellite_image_path), f"卫星图像不存在: {satellite_image_path}"
                
                annotations.append({
                    'uav_image_path': uav_image_path,
                    'satellite_image_path': satellite_image_path,
                    'lat': lat,
                    'lon': lon
                })
        
        return annotations
    
    def _get_transforms(self, is_uav=False):
        """
        获取图像变换
        
        参数:
        is_uav: 是否是UAV图像
        
        返回:
        图像变换组合
        """
        if is_uav:
            # UAV图像变换
            if self.split == 'train':
                # 训练集的变换
                return transforms.Compose([
                    transforms.Resize(self.uav_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                # 测试集的变换
                return transforms.Compose([
                    transforms.Resize(self.uav_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
        else:
            # 卫星图像变换
            if self.split == 'train':
                # 训练集的变换
                return transforms.Compose([
                    transforms.Resize(self.satellite_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                # 测试集的变换
                return transforms.Compose([
                    transforms.Resize(self.satellite_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
    
    def __len__(self):
        """
        返回数据集的大小
        """
        return len(self.annotations)
    
    def __getitem__(self, idx):
        """
        获取数据集中的一个样本
        
        参数:
        idx: 样本的索引
        
        返回:
        UAV图像、卫星图像和经纬度坐标
        """
        annotation = self.annotations[idx]
        
        # 加载UAV图像
        uav_image = Image.open(annotation['uav_image_path']).convert('RGB')
        
        # 加载卫星图像
        satellite_image = Image.open(annotation['satellite_image_path']).convert('RGB')
        
        # 应用变换
        uav_image = self.uav_transforms(uav_image)
        satellite_image = self.satellite_transforms(satellite_image)
        
        # 加载经纬度坐标
        lat = annotation['lat']
        lon = annotation['lon']
        
        # 转换为张量
        lat_lon = torch.tensor([lat, lon], dtype=torch.float32)
        
        return {
            'uav_image': uav_image,
            'satellite_image': satellite_image,
            'lat_lon': lat_lon,
            'uav_image_path': annotation['uav_image_path'],
            'satellite_image_path': annotation['satellite_image_path']
        }


class CrossViewDatasetWithAugmentation(Dataset):
    """
    带有增强功能的跨视角数据集类
    """
    def __init__(self, data_root, split='train', uav_size=(224, 224), satellite_size=(512, 512)):
        """
        初始化数据集
        
        参数:
        data_root: 数据集的根目录
        split: 数据集的分割（train或test）
        uav_size: UAV图像的调整大小
        satellite_size: 卫星图像的调整大小
        """
        self.data_root = data_root
        self.split = split
        self.uav_size = uav_size
        self.satellite_size = satellite_size
        
        # 数据路径
        self.uav_images_dir = os.path.join(data_root, 'uav_images')
        self.satellite_images_dir = os.path.join(data_root, 'satellite_images')
        self.annotations_file = os.path.join(data_root, f'{split}_annotations.csv')
        
        # 检查数据路径是否存在
        assert os.path.exists(self.uav_images_dir), f"UAV图像目录不存在: {self.uav_images_dir}"
        assert os.path.exists(self.satellite_images_dir), f"卫星图像目录不存在: {self.satellite_images_dir}"
        assert os.path.exists(self.annotations_file), f"标注文件不存在: {self.annotations_file}"
        
        # 加载标注数据
        self.annotations = self._load_annotations()
    
    def _load_annotations(self):
        """
        加载标注数据
        
        返回:
        标注数据列表，每个元素包含UAV图像路径、卫星图像路径和经纬度坐标
        """
        annotations = []
        
        with open(self.annotations_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                uav_image = row['uav_image']
                satellite_image = row['satellite_image']
                lat = float(row['lat'])
                lon = float(row['lon'])
                
                # 构建完整的图像路径
                uav_image_path = os.path.join(self.uav_images_dir, uav_image)
                satellite_image_path = os.path.join(self.satellite_images_dir, satellite_image)
                
                # 检查图像文件是否存在
                assert os.path.exists(uav_image_path), f"UAV图像不存在: {uav_image_path}"
                assert os.path.exists(satellite_image_path), f"卫星图像不存在: {satellite_image_path}"
                
                annotations.append({
                    'uav_image_path': uav_image_path,
                    'satellite_image_path': satellite_image_path,
                    'lat': lat,
                    'lon': lon
                })
        
        return annotations
    
    def _augment_uav_image(self, image):
        """
        增强UAV图像
        
        参数:
        image: UAV图像
        
        返回:
        增强后的UAV图像
        """
        if self.split != 'train':
            return image
        
        # 随机增强
        augmented = image.copy()
        
        # 随机翻转
        if random.random() > 0.5:
            augmented = augmented.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() > 0.5:
            augmented = augmented.transpose(Image.FLIP_TOP_BOTTOM)
        
        # 随机旋转
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            augmented = augmented.rotate(angle, resample=Image.BICUBIC)
        
        # 随机缩放
        if random.random() > 0.5:
            scale = random.uniform(0.8, 1.2)
            new_width = int(augmented.width * scale)
            new_height = int(augmented.height * scale)
            augmented = augmented.resize((new_width, new_height), resample=Image.BICUBIC)
            
            # 随机裁剪回原大小
            left = random.randint(0, max(0, new_width - image.width))
            top = random.randint(0, max(0, new_height - image.height))
            augmented = augmented.crop((left, top, left + image.width, top + image.height))
        
        # 随机亮度、对比度和饱和度调整
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            contrast_factor = random.uniform(0.8, 1.2)
            saturation_factor = random.uniform(0.8, 1.2)
            
            # 亮度调整
            enhancer = ImageEnhance.Brightness(augmented)
            augmented = enhancer.enhance(brightness_factor)
            
            # 对比度调整
            enhancer = ImageEnhance.Contrast(augmented)
            augmented = enhancer.enhance(contrast_factor)
            
            # 饱和度调整
            enhancer = ImageEnhance.Color(augmented)
            augmented = enhancer.enhance(saturation_factor)
        
        # 随机模糊
        if random.random() > 0.8:
            blur_radius = random.uniform(0.5, 2.0)
            augmented = augmented.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        return augmented
    
    def _augment_satellite_image(self, image):
        """
        增强卫星图像
        
        参数:
        image: 卫星图像
        
        返回:
        增强后的卫星图像
        """
        if self.split != 'train':
            return image
        
        # 随机增强
        augmented = image.copy()
        
        # 随机翻转
        if random.random() > 0.5:
            augmented = augmented.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() > 0.5:
            augmented = augmented.transpose(Image.FLIP_TOP_BOTTOM)
        
        # 随机亮度、对比度和饱和度调整
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            contrast_factor = random.uniform(0.8, 1.2)
            saturation_factor = random.uniform(0.8, 1.2)
            
            # 亮度调整
            enhancer = ImageEnhance.Brightness(augmented)
            augmented = enhancer.enhance(brightness_factor)
            
            # 对比度调整
            enhancer = ImageEnhance.Contrast(augmented)
            augmented = enhancer.enhance(contrast_factor)
            
            # 饱和度调整
            enhancer = ImageEnhance.Color(augmented)
            augmented = enhancer.enhance(saturation_factor)
        
        return augmented
    
    def __len__(self):
        """
        返回数据集的大小
        """
        return len(self.annotations)
    
    def __getitem__(self, idx):
        """
        获取数据集中的一个样本
        
        参数:
        idx: 样本的索引
        
        返回:
        UAV图像、卫星图像和经纬度坐标
        """
        annotation = self.annotations[idx]
        
        # 加载UAV图像
        uav_image = Image.open(annotation['uav_image_path']).convert('RGB')
        uav_image = uav_image.resize(self.uav_size, resample=Image.BICUBIC)
        
        # 加载卫星图像
        satellite_image = Image.open(annotation['satellite_image_path']).convert('RGB')
        satellite_image = satellite_image.resize(self.satellite_size, resample=Image.BICUBIC)
        
        # 应用增强
        uav_image = self._augment_uav_image(uav_image)
        satellite_image = self._augment_satellite_image(satellite_image)
        
        # 转换为张量
        uav_image = transforms.ToTensor()(uav_image)
        satellite_image = transforms.ToTensor()(satellite_image)
        
        # 归一化
        uav_image = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(uav_image)
        satellite_image = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(satellite_image)
        
        # 加载经纬度坐标
        lat = annotation['lat']
        lon = annotation['lon']
        
        # 转换为张量
        lat_lon = torch.tensor([lat, lon], dtype=torch.float32)
        
        return {
            'uav_image': uav_image,
            'satellite_image': satellite_image,
            'lat_lon': lat_lon,
            'uav_image_path': annotation['uav_image_path'],
            'satellite_image_path': annotation['satellite_image_path']
        }


class TestCrossViewDataset(Dataset):
    """
    测试用的跨视角数据集类，用于快速验证模型
    """
    def __init__(self, uav_size=(224, 224), satellite_size=(512, 512), num_samples=100):
        """
        初始化测试数据集
        
        参数:
        uav_size: UAV图像的大小
        satellite_size: 卫星图像的大小
        num_samples: 样本数量
        """
        self.uav_size = uav_size
        self.satellite_size = satellite_size
        self.num_samples = num_samples
        
        # 生成随机经纬度坐标
        self.latitudes = np.random.uniform(low=-90, high=90, size=num_samples)
        self.longitudes = np.random.uniform(low=-180, high=180, size=num_samples)
        
        # 图像变换
        self.uav_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.satellite_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        """
        返回数据集的大小
        """
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        获取数据集中的一个样本
        
        参数:
        idx: 样本的索引
        
        返回:
        UAV图像、卫星图像和经纬度坐标
        """
        # 生成随机UAV图像
        uav_image = np.random.randint(low=0, high=255, size=(self.uav_size[0], self.uav_size[1], 3), dtype=np.uint8)
        uav_image = Image.fromarray(uav_image).convert('RGB')
        
        # 生成随机卫星图像
        satellite_image = np.random.randint(low=0, high=255, size=(self.satellite_size[0], self.satellite_size[1], 3), dtype=np.uint8)
        satellite_image = Image.fromarray(satellite_image).convert('RGB')
        
        # 应用变换
        uav_image = self.uav_transforms(uav_image)
        satellite_image = self.satellite_transforms(satellite_image)
        
        # 加载经纬度坐标
        lat = self.latitudes[idx]
        lon = self.longitudes[idx]
        
        # 转换为张量
        lat_lon = torch.tensor([lat, lon], dtype=torch.float32)
        
        return {
            'uav_image': uav_image,
            'satellite_image': satellite_image,
            'lat_lon': lat_lon,
            'uav_image_path': f'test_uav_{idx}.jpg',
            'satellite_image_path': f'test_satellite_{idx}.jpg'
        }


# 测试代码
if __name__ == "__main__":
    # 测试CrossViewDataset
    print("测试CrossViewDataset...")
    try:
        # 由于我们没有实际的数据集，这里使用TestCrossViewDataset进行测试
        dataset = TestCrossViewDataset(num_samples=10)
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)
        
        for i, batch in enumerate(data_loader):
            uav_images = batch['uav_image']
            satellite_images = batch['satellite_image']
            lat_lon = batch['lat_lon']
            
            print(f"批次 {i+1}:")
            print(f"UAV图像形状: {uav_images.shape}")
            print(f"卫星图像形状: {satellite_images.shape}")
            print(f"经纬度形状: {lat_lon.shape}")
            print(f"经纬度值: {lat_lon}")
            
            if i == 2:
                break
    except Exception as e:
        print(f"测试失败: {e}")
    
    print("\n测试完成！")
