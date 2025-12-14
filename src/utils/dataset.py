"""
数据集加载与预处理
"""
import os
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class WatermarkDataset(Dataset):
    """
    水印训练数据集
    """
    def __init__(self, image_dir, image_size=128, message_length=32):
        """
        Args:
            image_dir: 图像目录路径
            image_size: 图像大小（正方形）
            message_length: 水印信息长度（比特）
        """
        self.image_dir = image_dir
        self.message_length = message_length
        
        # 获取所有图像文件
        self.image_files = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        for f in os.listdir(image_dir):
            if os.path.splitext(f)[1].lower() in valid_extensions:
                self.image_files.append(os.path.join(image_dir, f))
        
        print(f"[Dataset] 找到 {len(self.image_files)} 张图像")
        
        # 图像变换
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        # 生成随机水印信息（二进制）
        message = torch.randint(0, 2, (self.message_length,), dtype=torch.float32)
        
        return image, message


class VideoDataset(Dataset):
    """
    视频数据集（用于测试）
    """
    def __init__(self, video_dir, frame_size=128, frames_per_video=16):
        self.video_dir = video_dir
        self.frame_size = frame_size
        self.frames_per_video = frames_per_video
        
        # 获取视频文件
        self.video_files = []
        valid_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        for f in os.listdir(video_dir):
            if os.path.splitext(f)[1].lower() in valid_extensions:
                self.video_files.append(os.path.join(video_dir, f))
        
        print(f"[VideoDataset] 找到 {len(self.video_files)} 个视频")
    
    def extract_frames(self, video_path):
        """从视频中提取帧"""
        import cv2
        
        cap = cv2.VideoCapture(video_path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 均匀采样
        indices = np.linspace(0, total_frames - 1, self.frames_per_video, dtype=int)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.frame_size, self.frame_size))
                frames.append(frame)
        
        cap.release()
        return np.array(frames)
    
    def __len__(self):
        return len(self.video_files)
    
    def __getitem__(self, idx):
        video_path = self.video_files[idx]
        frames = self.extract_frames(video_path)
        
        # 转换为tensor
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        frames = frames * 2 - 1  # 归一化到[-1, 1]
        
        return frames, video_path


def get_dataloader(image_dir, batch_size=32, image_size=128, 
                   message_length=32, num_workers=4, shuffle=True):
    """
    获取数据加载器
    """
    dataset = WatermarkDataset(image_dir, image_size, message_length)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    return dataloader


# 测试
if __name__ == "__main__":
    import torch
    import numpy as np
    
    # 测试图像数据集
    dataset = WatermarkDataset("../data/train2017", image_size=128)
    image, message = dataset[0]
    print(f"Image shape: {image.shape}")  # [3, 128, 128]
    print(f"Message shape: {message.shape}")  # [32]
    print(f"Message: {message}")