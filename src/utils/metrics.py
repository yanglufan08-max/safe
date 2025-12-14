"""
评估指标计算
"""

import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
import math


def calculate_psnr(original, encoded):
    """
    计算峰值信噪比 (PSNR)
    
    Args:
        original: 原始图像 [B, C, H, W], 范围 [-1, 1]
        encoded: 编码图像 [B, C, H, W], 范围 [-1, 1]
    
    Returns:
        PSNR值 (dB)
    """
    # 转换到 [0, 1] 范围
    original = (original + 1) / 2
    encoded = (encoded + 1) / 2
    
    # 计算MSE
    mse = torch.mean((original - encoded) ** 2).item()
    
    if mse < 1e-10:
        return 100.0  # 完全相同
    
    # PSNR
    psnr = 10 * math.log10(1.0 / mse)
    
    return psnr


def calculate_ssim(original, encoded):
    """
    计算结构相似性 (SSIM)
    
    Args:
        original: 原始图像 [B, C, H, W]
        encoded: 编码图像 [B, C, H, W]
    
    Returns:
        平均SSIM值
    """
    # 转换为numpy
    original = original.detach().cpu().numpy()
    encoded = encoded.detach().cpu().numpy()
    
    # 转换到 [0, 1]
    original = (original + 1) / 2
    encoded = (encoded + 1) / 2
    
    ssim_values = []
    batch_size = original.shape[0]
    
    for i in range(batch_size):
        # 转换为 [H, W, C]
        orig_img = np.transpose(original[i], (1, 2, 0))
        enc_img = np.transpose(encoded[i], (1, 2, 0))
        
        # 计算SSIM
        ssim_val = ssim(orig_img, enc_img, 
                       data_range=1.0,
                       channel_axis=2)
        ssim_values.append(ssim_val)
    
    return np.mean(ssim_values)


def calculate_ber(original_message, decoded_message):
    """
    计算误比特率 (BER)
    
    Args:
        original_message: 原始消息 [B, L], 二进制
        decoded_message: 解码消息 [B, L], 概率值
    
    Returns:
        BER值 (0-1)
    """
    # 二值化解码消息
    pred_message = (decoded_message > 0.5).float()
    
    # 计算错误比特数
    errors = torch.abs(original_message - pred_message).sum()
    total_bits = original_message.numel()
    
    ber = (errors / total_bits).item()
    
    return ber


def calculate_accuracy(original_message, decoded_message):
    """
    计算消息提取准确率
    
    Returns:
        准确率 (0-1)
    """
    pred_message = (decoded_message > 0.5).float()
    accuracy = (pred_message == original_message).float().mean().item()
    return accuracy


def calculate_all_metrics(original_image, encoded_image, 
                          original_message, decoded_message):
    """
    计算所有指标
    """
    return {
        'psnr': calculate_psnr(original_image, encoded_image),
        'ssim': calculate_ssim(original_image, encoded_image),
        'ber': calculate_ber(original_message, decoded_message),
        'accuracy': calculate_accuracy(original_message, decoded_message)
    }


# 测试
if __name__ == "__main__":
    # 模拟数据
    original = torch.randn(4, 3, 128, 128)
    encoded = original + torch.randn_like(original) * 0.01  # 添加微小噪声
    
    message = torch.randint(0, 2, (4, 32)).float()
    decoded = torch.sigmoid(torch.randn(4, 32))  # 模拟解码输出
    
    print("测试评估指标...")
    print(f"PSNR: {calculate_psnr(original, encoded):.2f} dB")
    print(f"SSIM: {calculate_ssim(original, encoded):.4f}")
    print(f"BER: {calculate_ber(message, decoded):.4f}")
    print(f"Accuracy: {calculate_accuracy(message, decoded)*100:.2f}%")