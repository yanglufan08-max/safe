"""
视频水印处理核心模块
功能：视频读取、帧处理、水印嵌入/提取、视频重建
"""

import os
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as transforms
from typing import List, Tuple, Optional
import json
from datetime import datetime


class VideoWatermarkProcessor:
    """
    视频水印处理器
    """
    def __init__(self, model, device, image_size=128, message_length=32):
        """
        Args:
            model: 训练好的水印模型
            device: 计算设备
            image_size: 模型输入图像大小
            message_length: 水印消息长度
        """
        self.model = model
        self.device = device
        self.image_size = image_size
        self.message_length = message_length
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        
        # 逆变换（用于保存）
        self.inv_normalize = transforms.Normalize(
            mean=[-1, -1, -1],
            std=[2, 2, 2]
        )
        
        self.model.eval()
    
    def read_video(self, video_path: str) -> Tuple[List[np.ndarray], dict]:
        """
        读取视频，返回帧列表和视频信息
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        # 获取视频信息
        video_info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        print(f"视频信息: {video_info['width']}x{video_info['height']}, "
              f"{video_info['fps']:.1f}fps, {video_info['duration']:.1f}秒, "
              f"{video_info['total_frames']}帧")
        
        # 读取所有帧
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        print(f"成功读取 {len(frames)} 帧")
        
        return frames, video_info
    
    def frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """
        将帧转换为模型输入tensor
        保存原始尺寸用于后续恢复
        """
        # numpy -> PIL
        pil_image = Image.fromarray(frame)
        # 应用变换
        tensor = self.transform(pil_image)
        return tensor.unsqueeze(0).to(self.device)
    
    def tensor_to_frame(self, tensor: torch.Tensor, original_size: Tuple[int, int]) -> np.ndarray:
        """
        将模型输出tensor转换回帧
        
        Args:
            tensor: [1, 3, H, W] 范围 [-1, 1]
            original_size: (width, height) 原始尺寸
        """
        # 反归一化
        tensor = self.inv_normalize(tensor.squeeze(0))
        # 裁剪到 [0, 1]
        tensor = torch.clamp(tensor, 0, 1)
        # tensor -> numpy
        frame = tensor.permute(1, 2, 0).cpu().numpy()
        frame = (frame * 255).astype(np.uint8)
        # 恢复原始尺寸
        frame = cv2.resize(frame, original_size, interpolation=cv2.INTER_LINEAR)
        return frame
    
    def embed_watermark_video(self, 
                              video_path: str, 
                              message: List[int],
                              output_path: str,
                              skip_frames: int = 1) -> dict:
        """
        为视频嵌入水印
        
        Args:
            video_path: 输入视频路径
            message: 水印消息（二进制列表）
            output_path: 输出视频路径
            skip_frames: 每隔几帧嵌入一次（1=每帧都嵌入）
        
        Returns:
            处理信息字典
        """
        print(f"\n{'='*60}")
        print(f"开始视频水印嵌入")
        print(f"{'='*60}")
        
        # 读取视频
        frames, video_info = self.read_video(video_path)
        original_size = (video_info['width'], video_info['height'])
        
        # 准备消息tensor
        message_tensor = torch.tensor(message, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # 处理每一帧
        encoded_frames = []
        psnr_values = []
        
        print(f"\n嵌入水印中...")
        with torch.no_grad():
            for i, frame in enumerate(tqdm(frames, desc="处理帧")):
                # 转换为tensor
                frame_tensor = self.frame_to_tensor(frame)
                
                # 嵌入水印
                if i % skip_frames == 0:
                    encoded_tensor = self.model.encode(frame_tensor, message_tensor)
                    
                    # 计算PSNR
                    mse = torch.mean((frame_tensor - encoded_tensor) ** 2).item()
                    psnr = 10 * np.log10(4.0 / (mse + 1e-10))  # 范围是[-1,1]
                    psnr_values.append(psnr)
                else:
                    encoded_tensor = frame_tensor
                
                # 转换回帧
                encoded_frame = self.tensor_to_frame(encoded_tensor, original_size)
                encoded_frames.append(encoded_frame)
        
        # 保存视频
        self._save_video(encoded_frames, output_path, video_info)
        
        # 统计信息
        result = {
            'input_video': video_path,
            'output_video': output_path,
            'total_frames': len(frames),
            'encoded_frames': len(frames) // skip_frames,
            'message': ''.join(map(str, message)),
            'avg_psnr': np.mean(psnr_values),
            'min_psnr': np.min(psnr_values),
            'max_psnr': np.max(psnr_values)
        }
        
        print(f"\n✓ 嵌入完成!")
        print(f"  平均PSNR: {result['avg_psnr']:.2f} dB")
        print(f"  输出视频: {output_path}")
        
        return result
    
    def extract_watermark_video(self, 
                                video_path: str,
                                original_message: Optional[List[int]] = None,
                                sample_frames: int = -1) -> dict:
        """
        从视频中提取水印
        
        Args:
            video_path: 视频路径
            original_message: 原始消息（用于计算准确率）
            sample_frames: 采样帧数（-1=全部）
        
        Returns:
            提取结果字典
        """
        print(f"\n{'='*60}")
        print(f"开始视频水印提取")
        print(f"{'='*60}")
        
        # 读取视频
        frames, video_info = self.read_video(video_path)
        
        # 确定采样帧
        if sample_frames > 0 and sample_frames < len(frames):
            indices = np.linspace(0, len(frames)-1, sample_frames, dtype=int)
            frames = [frames[i] for i in indices]
            print(f"采样 {sample_frames} 帧进行提取")
        
        # 提取每帧的水印
        all_decoded = []
        
        print(f"\n提取水印中...")
        with torch.no_grad():
            for frame in tqdm(frames, desc="提取"):
                frame_tensor = self.frame_to_tensor(frame)
                decoded = self.model.decode(frame_tensor)
                all_decoded.append(decoded.cpu().numpy())
        
        # 合并所有帧的结果（多数投票）
        all_decoded = np.concatenate(all_decoded, axis=0)  # [N, message_length]
        
        # 方法1: 平均后二值化
        avg_decoded = np.mean(all_decoded, axis=0)
        final_message_avg = (avg_decoded > 0.5).astype(int)
        
        # 方法2: 每bit多数投票
        binary_decoded = (all_decoded > 0.5).astype(int)
        final_message_vote = (np.mean(binary_decoded, axis=0) > 0.5).astype(int)
        
        # 计算各帧的一致性
        frame_consistency = np.mean(binary_decoded == final_message_vote, axis=1)
        
        result = {
            'video_path': video_path,
            'total_frames': video_info['total_frames'],
            'sampled_frames': len(frames),
            'extracted_message_avg': ''.join(map(str, final_message_avg)),
            'extracted_message_vote': ''.join(map(str, final_message_vote)),
            'frame_consistency_mean': float(np.mean(frame_consistency)),
            'frame_consistency_std': float(np.std(frame_consistency)),
            'confidence': float(np.mean(np.abs(avg_decoded - 0.5) * 2))  # 置信度
        }
        
        # 如果提供了原始消息，计算准确率
        if original_message is not None:
            original = np.array(original_message)
            result['accuracy_avg'] = float(np.mean(final_message_avg == original))
            result['accuracy_vote'] = float(np.mean(final_message_vote == original))
            result['ber_avg'] = float(np.mean(final_message_avg != original))
            result['ber_vote'] = float(np.mean(final_message_vote != original))
            
            print(f"\n✓ 提取完成!")
            print(f"  准确率(平均法): {result['accuracy_avg']*100:.2f}%")
            print(f"  准确率(投票法): {result['accuracy_vote']*100:.2f}%")
            print(f"  帧一致性: {result['frame_consistency_mean']*100:.2f}% ± {result['frame_consistency_std']*100:.2f}%")
        else:
            print(f"\n✓ 提取完成!")
            print(f"  提取消息: {result['extracted_message_vote']}")
        
        return result
    
    def _save_video(self, frames: List[np.ndarray], output_path: str, video_info: dict):
        """
        保存视频
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            video_info['fps'],
            (video_info['width'], video_info['height'])
        )
        
        for frame in frames:
            # RGB -> BGR
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
        print(f"视频已保存: {output_path}")


class VideoAttackSimulator:
    """
    视频攻击模拟器
    模拟短视频平台的各种处理
    """
    
    @staticmethod
    def compress_video(input_path: str, output_path: str, 
                       crf: int = 28, resolution: str = None) -> str:
        """
        使用FFmpeg压缩视频
        
        Args:
            input_path: 输入视频
            output_path: 输出视频
            crf: 压缩质量 (0-51, 越大压缩越狠，23是默认，28是较强压缩)
            resolution: 目标分辨率，如 "720x1280" 或 None保持原样
        """
        import subprocess
        
        cmd = ['ffmpeg', '-i', input_path, '-y']
        
        # 视频编码参数
        cmd.extend(['-c:v', 'libx264', '-crf', str(crf)])
        
        # 分辨率缩放
        if resolution:
            cmd.extend(['-vf', f'scale={resolution}'])
        
        # 音频处理
        cmd.extend(['-c:a', 'aac', '-b:a', '128k'])
        
        cmd.append(output_path)
        
        print(f"执行压缩: CRF={crf}, 分辨率={resolution or '保持原样'}")
        subprocess.run(cmd, capture_output=True)
        
        return output_path
    
    @staticmethod
    def simulate_platform_upload(input_path: str, output_path: str,
                                 platform: str = 'douyin') -> str:
        """
        模拟短视频平台上传后的处理
        
        Args:
            platform: 'douyin' | 'kuaishou' | 'bilibili' | 'youtube'
        """
        import subprocess
        
        # 不同平台的典型参数
        platform_settings = {
            'douyin': {
                'crf': 26,
                'resolution': '720x1280',  # 竖屏
                'fps': 30,
                'bitrate': '2M'
            },
            'kuaishou': {
                'crf': 28,
                'resolution': '720x1280',
                'fps': 30,
                'bitrate': '1.5M'
            },
            'bilibili': {
                'crf': 23,
                'resolution': '1920x1080',
                'fps': 30,
                'bitrate': '3M'
            },
            'youtube': {
                'crf': 21,
                'resolution': '1920x1080',
                'fps': 30,
                'bitrate': '5M'
            }
        }
        
        settings = platform_settings.get(platform, platform_settings['douyin'])
        
        cmd = [
            'ffmpeg', '-i', input_path, '-y',
            '-c:v', 'libx264',
            '-crf', str(settings['crf']),
            '-vf', f"scale={settings['resolution']}",
            '-r', str(settings['fps']),
            '-b:v', settings['bitrate'],
            '-c:a', 'aac', '-b:a', '128k',
            output_path
        ]
        
        print(f"模拟 {platform} 平台处理...")
        subprocess.run(cmd, capture_output=True)
        
        return output_path
    
    @staticmethod
    def add_noise_to_video(input_path: str, output_path: str, 
                           noise_level: float = 0.02) -> str:
        """
        给视频添加噪声
        """
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 添加高斯噪声
            noise = np.random.normal(0, noise_level * 255, frame.shape).astype(np.float32)
            noisy_frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            out.write(noisy_frame)
        
        cap.release()
        out.release()
        
        print(f"已添加噪声 (level={noise_level})")
        return output_path
    
    @staticmethod
    def crop_video(input_path: str, output_path: str, 
                   crop_ratio: float = 0.9) -> str:
        """
        裁剪视频（模拟二次创作裁剪）
        """
        import subprocess
        
        # 获取视频尺寸
        cap = cv2.VideoCapture(input_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        # 计算裁剪参数
        new_w = int(width * crop_ratio)
        new_h = int(height * crop_ratio)
        x = (width - new_w) // 2
        y = (height - new_h) // 2
        
        cmd = [
            'ffmpeg', '-i', input_path, '-y',
            '-vf', f'crop={new_w}:{new_h}:{x}:{y},scale={width}:{height}',
            '-c:a', 'copy',
            output_path
        ]
        
        print(f"裁剪视频: 保留 {crop_ratio*100:.0f}%")
        subprocess.run(cmd, capture_output=True)
        
        return output_path


def generate_test_video_from_images(image_dir: str, output_path: str,
                                    num_frames: int = 90, fps: int = 30,
                                    size: Tuple[int, int] = (720, 1280)):
    """
    从图像目录生成测试视频
    用于没有现成视频时的测试
    """
    import glob
    
    # 获取图像
    image_files = glob.glob(os.path.join(image_dir, '*.jpg'))
    image_files += glob.glob(os.path.join(image_dir, '*.png'))
    
    if len(image_files) < num_frames:
        # 循环使用图像
        image_files = (image_files * (num_frames // len(image_files) + 1))[:num_frames]
    else:
        image_files = image_files[:num_frames]
    
    # 创建视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, size)
    
    for img_path in tqdm(image_files, desc="生成测试视频"):
        img = cv2.imread(img_path)
        img = cv2.resize(img, size)
        out.write(img)
    
    out.release()
    print(f"✓ 测试视频已生成: {output_path}")
    print(f"  时长: {num_frames/fps:.1f}秒, {fps}fps, {size[0]}x{size[1]}")