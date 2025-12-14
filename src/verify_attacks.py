"""
验证攻击强度是否足够
"""
import torch
import matplotlib.pyplot as plt
from models.network import VideoWatermarkSystem
from attacks.attack_layer import *
from utils.dataset import get_dataloader
import numpy as np

def test_attack_strength():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = VideoWatermarkSystem(message_length=32).to(device)
    checkpoint = torch.load('./checkpoints/best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 加载数据
    dataloader = get_dataloader('./data/val2017', batch_size=4, shuffle=False)
    images, messages = next(iter(dataloader))
    images = images.to(device)
    messages = messages.to(device)
    
    # 编码
    encoded = model.encode(images, messages)
    
    # 测试不同强度的JPEG压缩
    print("\n=== JPEG压缩强度测试 ===")
    jpeg = JpegCompression().to(device)
    for quality in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
        attacked = jpeg(encoded, quality=quality)
        decoded = model.decode(attacked)
        pred = (decoded > 0.5).float()
        acc = (pred == messages).float().mean().item() * 100
        print(f"Quality {quality:2d}: Accuracy = {acc:.2f}%")
    
    # 测试不同强度的噪声
    print("\n=== 高斯噪声强度测试 ===")
    noise = GaussianNoise().to(device)
    for std in [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]:
        attacked = noise(encoded, std=std)
        decoded = model.decode(attacked)
        pred = (decoded > 0.5).float()
        acc = (pred == messages).float().mean().item() * 100
        print(f"Std {std:.2f}: Accuracy = {acc:.2f}%")
    
    # 测试不同强度的裁剪
    print("\n=== 裁剪强度测试 ===")
    crop = RandomCrop().to(device)
    for ratio in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]:
        attacked = crop(encoded, crop_ratio=ratio)
        decoded = model.decode(attacked)
        pred = (decoded > 0.5).float()
        acc = (pred == messages).float().mean().item() * 100
        print(f"Crop {ratio:.1f}: Accuracy = {acc:.2f}%")

if __name__ == '__main__':
    test_attack_strength()