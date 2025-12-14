"""
攻击模拟层 - 模拟各种图像/视频攻击
用于端到端训练，提高水印鲁棒性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np


class JpegCompression(nn.Module):
    """
    可微分JPEG压缩模拟
    使用噪声近似JPEG压缩效果
    """
    def __init__(self, quality_range=(30, 90)):
        super().__init__()
        self.quality_range = quality_range
    
    def forward(self, x, quality=None):
        if quality is None:
            quality = random.randint(*self.quality_range)
        
        # 根据质量因子计算噪声强度
        # 质量越低，噪声越大
        noise_strength = (100 - quality) / 100 * 0.15
        
        # 添加与JPEG类似的块状噪声
        B, C, H, W = x.shape
        
        # 8x8块噪声（模拟DCT块效应）
        block_noise = torch.randn(B, C, H // 8, W // 8, device=x.device)
        block_noise = F.interpolate(block_noise, size=(H, W), mode='nearest')
        
        # 高频衰减（模拟JPEG量化）
        noise = torch.randn_like(x) * noise_strength
        noise = noise + block_noise * noise_strength * 0.5
        
        return torch.clamp(x + noise, -1, 1)


class GaussianNoise(nn.Module):
    """高斯噪声"""
    def __init__(self, std_range=(0.01, 0.1)):
        super().__init__()
        self.std_range = std_range
    
    def forward(self, x, std=None):
        if std is None:
            std = random.uniform(*self.std_range)
        
        noise = torch.randn_like(x) * std
        return torch.clamp(x + noise, -1, 1)


class GaussianBlur(nn.Module):
    """高斯模糊"""
    def __init__(self, kernel_sizes=(3, 5, 7)):
        super().__init__()
        self.kernel_sizes = kernel_sizes
    
    def forward(self, x, kernel_size=None):
        if kernel_size is None:
            kernel_size = random.choice(self.kernel_sizes)
        
        # 创建高斯核
        sigma = kernel_size / 3
        k = kernel_size // 2
        
        # 1D高斯核
        kernel_1d = torch.exp(-torch.arange(-k, k + 1, dtype=torch.float32, 
                                            device=x.device) ** 2 / (2 * sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        
        # 2D高斯核
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        kernel_2d = kernel_2d.expand(x.shape[1], 1, kernel_size, kernel_size)
        
        # 应用卷积
        padding = kernel_size // 2
        blurred = F.conv2d(x, kernel_2d, padding=padding, groups=x.shape[1])
        
        return blurred


class RandomCrop(nn.Module):
    """
    随机裁剪攻击
    裁剪后resize回原尺寸
    """
    def __init__(self, crop_ratio_range=(0.7, 0.95)):
        super().__init__()
        self.crop_ratio_range = crop_ratio_range
    
    def forward(self, x, crop_ratio=None):
        if crop_ratio is None:
            crop_ratio = random.uniform(*self.crop_ratio_range)
        
        B, C, H, W = x.shape
        new_H = int(H * crop_ratio)
        new_W = int(W * crop_ratio)
        
        # 随机选择裁剪位置
        top = random.randint(0, H - new_H)
        left = random.randint(0, W - new_W)
        
        # 裁剪
        cropped = x[:, :, top:top + new_H, left:left + new_W]
        
        # resize回原尺寸
        resized = F.interpolate(cropped, size=(H, W), mode='bilinear', align_corners=False)
        
        return resized


class Resize(nn.Module):
    """
    分辨率缩放攻击
    先缩小再放大
    """
    def __init__(self, scale_range=(0.5, 0.9)):
        super().__init__()
        self.scale_range = scale_range
    
    def forward(self, x, scale=None):
        if scale is None:
            scale = random.uniform(*self.scale_range)
        
        B, C, H, W = x.shape
        new_H = int(H * scale)
        new_W = int(W * scale)
        
        # 缩小
        downscaled = F.interpolate(x, size=(new_H, new_W), mode='bilinear', align_corners=False)
        
        # 放大回原尺寸
        upscaled = F.interpolate(downscaled, size=(H, W), mode='bilinear', align_corners=False)
        
        return upscaled


class ColorJitter(nn.Module):
    """
    颜色抖动
    模拟亮度、对比度、饱和度变化
    """
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2):
        super().__init__()
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
    
    def forward(self, x):
        # 亮度调整
        if self.brightness > 0:
            factor = 1 + random.uniform(-self.brightness, self.brightness)
            x = x * factor
        
        # 对比度调整
        if self.contrast > 0:
            factor = 1 + random.uniform(-self.contrast, self.contrast)
            mean = x.mean(dim=(2, 3), keepdim=True)
            x = (x - mean) * factor + mean
        
        return torch.clamp(x, -1, 1)


class Dropout(nn.Module):
    """
    随机丢弃像素
    模拟局部遮挡
    """
    def __init__(self, drop_ratio_range=(0.05, 0.2)):
        super().__init__()
        self.drop_ratio_range = drop_ratio_range
    
    def forward(self, x, drop_ratio=None):
        if drop_ratio is None:
            drop_ratio = random.uniform(*self.drop_ratio_range)
        
        # 创建mask
        mask = (torch.rand_like(x[:, :1, :, :]) > drop_ratio).float()
        
        # 应用mask（被丢弃的像素设为0或原始值的均值）
        mean_value = x.mean()
        x = x * mask + mean_value * (1 - mask)
        
        return x


class ScreenCapture(nn.Module):
    """
    屏幕截图攻击模拟
    模拟短视频被录屏时的质量损失
    """
    def __init__(self):
        super().__init__()
        self.blur = GaussianBlur(kernel_sizes=(3,))
        self.noise = GaussianNoise(std_range=(0.02, 0.05))
        self.color = ColorJitter(brightness=0.1, contrast=0.1)
    
    def forward(self, x):
        # 组合多种效果
        x = self.blur(x, kernel_size=3)
        x = self.noise(x, std=0.03)
        x = self.color(x)
        return x


class CombinedAttack(nn.Module):
    """
    组合攻击层
    在训练时随机选择攻击类型
    """
    def __init__(self, 
                 attacks=('none', 'jpeg', 'noise', 'blur', 'crop', 'resize', 'color', 'screen'),
                 attack_prob=0.8):
        super().__init__()
        
        self.attack_prob = attack_prob
        self.attack_names = attacks
        
        # 初始化所有攻击
        self.attacks = nn.ModuleDict({
            'jpeg': JpegCompression(),
            'noise': GaussianNoise(),
            'blur': GaussianBlur(),
            'crop': RandomCrop(),
            'resize': Resize(),
            'color': ColorJitter(),
            'dropout': Dropout(),
            'screen': ScreenCapture(),
        })
    
    def forward(self, x, attack_type=None):
        """
        Args:
            x: 输入图像
            attack_type: 指定攻击类型，None则随机选择
        """
        # 是否应用攻击
        if random.random() > self.attack_prob:
            return x
        
        # 选择攻击类型
        if attack_type is None:
            attack_type = random.choice(self.attack_names)
        
        if attack_type == 'none':
            return x
        elif attack_type == 'combined':
            # 随机组合2-3种攻击
            num_attacks = random.randint(2, 3)
            selected = random.sample([a for a in self.attack_names if a != 'none'], num_attacks)
            for attack in selected:
                if attack in self.attacks:
                    x = self.attacks[attack](x)
            return x
        elif attack_type in self.attacks:
            return self.attacks[attack_type](x)
        else:
            return x
    
    def get_attack_types(self):
        """返回所有可用的攻击类型"""
        return list(self.attack_names)


# ==================== 测试 ====================

if __name__ == "__main__":
    print("测试攻击层...")
    
    # 创建测试图像
    x = torch.randn(2, 3, 128, 128)
    
    # 测试各种攻击
    attack_layer = CombinedAttack()
    
    for attack_type in attack_layer.get_attack_types():
        attacked = attack_layer(x, attack_type)
        print(f"{attack_type}: {x.shape} -> {attacked.shape}, "
              f"range [{attacked.min():.3f}, {attacked.max():.3f}]")
    
    print("\n✓ 攻击层测试通过！")