"""
视频水印处理器 V2 - 完整修复版
"""

import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import torchvision.transforms as transforms
from typing import List, Tuple, Optional


class VideoWatermarkProcessorV2:
    """
    高质量视频水印处理器 - 修复版
    """
    
    def __init__(self, model, device, image_size=128, message_length=32):
        self.model = model
        self.device = device
        self.image_size = image_size
        self.message_length = message_length
        
        self.to_tensor = transforms.ToTensor()
        self.model.eval()
    
    def _normalize(self, tensor):
        """归一化到[-1, 1]"""
        return tensor * 2 - 1
    
    def _denormalize(self, tensor):
        """反归一化到[0, 1]"""
        return torch.clamp((tensor + 1) / 2, 0, 1)
    
    def _create_blend_weight(self, size: int, overlap: int) -> np.ndarray:
        """创建用于块融合的权重矩阵"""
        weight = np.ones((size, size), dtype=np.float64)
        
        # 边缘渐变
        for i in range(overlap):
            factor = (i + 1) / (overlap + 1)
            weight[i, :] *= factor
            weight[-(i+1), :] *= factor
            weight[:, i] *= factor
            weight[:, -(i+1)] *= factor
        
        return weight
    
    def _create_blend_mask(self, size: int, border: int = 20) -> np.ndarray:
        """创建用于中心区域混合的mask"""
        mask = np.ones((size, size), dtype=np.float32)
        
        for i in range(border):
            factor = (i + 1) / (border + 1)
            mask[i, :] *= factor
            mask[-(i+1), :] *= factor
            mask[:, i] *= factor
            mask[:, -(i+1)] *= factor
        
        return mask
    
    # ==================== 嵌入方法 ====================
    
    def embed_frame_tiled(self, frame: np.ndarray, message: torch.Tensor,
                          strength: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        分块嵌入水印 - 正确的方法
        
        将图像分成多个块，每块独立处理，保持空间一致性
        """
        H, W = frame.shape[:2]
        tile_size = self.image_size
        
        # 计算需要多少块（带重叠）
        overlap = 16
        step = tile_size - overlap
        
        # 确保覆盖整个图像
        n_rows = max(1, int(np.ceil((H - overlap) / step)))
        n_cols = max(1, int(np.ceil((W - overlap) / step)))
        
        # 输出图像和权重（用于混合）
        output = np.zeros((H, W, 3), dtype=np.float64)
        weight = np.zeros((H, W), dtype=np.float64)
        
        # 创建混合权重（中心权重高，边缘权重低）
        blend_weight = self._create_blend_weight(tile_size, overlap)
        
        with torch.no_grad():
            for i in range(n_rows):
                for j in range(n_cols):
                    # 计算块的位置
                    y1 = min(i * step, H - tile_size)
                    x1 = min(j * step, W - tile_size)
                    y1 = max(0, y1)
                    x1 = max(0, x1)
                    y2 = min(y1 + tile_size, H)
                    x2 = min(x1 + tile_size, W)
                    
                    # 提取块
                    tile = frame[y1:y2, x1:x2].copy()
                    tile_h, tile_w = tile.shape[:2]
                    
                    # 如果块不是正方形，需要padding
                    if tile_h != tile_size or tile_w != tile_size:
                        padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                        padded[:tile_h, :tile_w] = tile
                        tile = padded
                    
                    # 转换为tensor
                    tile_tensor = self.to_tensor(tile).unsqueeze(0).to(self.device)
                    tile_tensor = self._normalize(tile_tensor)
                    
                    # 嵌入水印
                    encoded_tensor = self.model.encode(tile_tensor, message)
                    
                    # 应用强度（与原始混合）
                    encoded_tensor = tile_tensor + (encoded_tensor - tile_tensor) * strength
                    
                    # 转回numpy
                    encoded_np = self._denormalize(encoded_tensor).squeeze(0)
                    encoded_np = encoded_np.permute(1, 2, 0).cpu().numpy()
                    encoded_tile = (encoded_np * 255).astype(np.float64)
                    
                    # 获取实际使用的区域和权重
                    actual_h = y2 - y1
                    actual_w = x2 - x1
                    tile_to_use = encoded_tile[:actual_h, :actual_w]
                    weight_to_use = blend_weight[:actual_h, :actual_w]
                    
                    # 累加到输出
                    output[y1:y2, x1:x2] += tile_to_use * weight_to_use[:, :, np.newaxis]
                    weight[y1:y2, x1:x2] += weight_to_use
        
        # 归一化
        weight = np.maximum(weight, 1e-8)
        output = output / weight[:, :, np.newaxis]
        output = np.clip(output, 0, 255).astype(np.uint8)
        
        # 计算PSNR
        mse = np.mean((frame.astype(float) - output.astype(float)) ** 2)
        psnr = 10 * np.log10(255**2 / (mse + 1e-10))
        
        return output, psnr
    
    def embed_frame_center(self, frame: np.ndarray, message: torch.Tensor,
                           strength: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        中心区域嵌入 - 简单有效的方法
        """
        H, W = frame.shape[:2]
        tile_size = self.image_size
        
        # 计算中心区域
        center_y = (H - tile_size) // 2
        center_x = (W - tile_size) // 2
        
        # 确保不越界
        center_y = max(0, min(center_y, H - tile_size))
        center_x = max(0, min(center_x, W - tile_size))
        
        # 提取中心区域
        center_tile = frame[center_y:center_y+tile_size, center_x:center_x+tile_size].copy()
        
        # 转换为tensor
        tile_tensor = self.to_tensor(center_tile).unsqueeze(0).to(self.device)
        tile_tensor = self._normalize(tile_tensor)
        
        with torch.no_grad():
            # 嵌入水印
            encoded_tensor = self.model.encode(tile_tensor, message)
            
            # 应用强度
            encoded_tensor = tile_tensor + (encoded_tensor - tile_tensor) * strength
        
        # 转回numpy
        encoded_np = self._denormalize(encoded_tensor).squeeze(0)
        encoded_np = encoded_np.permute(1, 2, 0).cpu().numpy()
        encoded_tile = (encoded_np * 255).astype(np.uint8)
        
        # 创建输出（复制原图）
        output = frame.copy()
        
        # 使用渐变混合将水印区域融入原图
        blend_mask = self._create_blend_mask(tile_size, border=20)
        
        for c in range(3):
            output[center_y:center_y+tile_size, center_x:center_x+tile_size, c] = \
                (encoded_tile[:, :, c] * blend_mask + 
                 frame[center_y:center_y+tile_size, center_x:center_x+tile_size, c] * (1 - blend_mask)).astype(np.uint8)
        
        # 计算PSNR
        mse = np.mean((frame.astype(float) - output.astype(float)) ** 2)
        psnr = 10 * np.log10(255**2 / (mse + 1e-10))
        
        return output, psnr
    
    def embed_frame_resize(self, frame: np.ndarray, message: torch.Tensor,
                           strength: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        缩放嵌入 - 保持一致性的方法
        """
        H, W = frame.shape[:2]
        
        # 缩小到模型尺寸
        frame_small = cv2.resize(frame, (self.image_size, self.image_size), 
                                  interpolation=cv2.INTER_AREA)
        
        # 转换为tensor
        frame_tensor = self.to_tensor(frame_small).unsqueeze(0).to(self.device)
        frame_tensor = self._normalize(frame_tensor)
        
        with torch.no_grad():
            # 嵌入水印
            encoded_tensor = self.model.encode(frame_tensor, message)
            
            # 应用强度
            encoded_tensor = frame_tensor + (encoded_tensor - frame_tensor) * strength
        
        # 转回numpy（小尺寸）
        encoded_small = self._denormalize(encoded_tensor).squeeze(0)
        encoded_small = encoded_small.permute(1, 2, 0).cpu().numpy()
        encoded_small = (encoded_small * 255).astype(np.uint8)
        
        # 放大回原尺寸
        encoded_large = cv2.resize(encoded_small, (W, H), interpolation=cv2.INTER_LANCZOS4)
        
        # 与原图混合，减少模糊感
        alpha = 0.7
        output = cv2.addWeighted(encoded_large, alpha, frame, 1 - alpha, 0)
        
        # 计算PSNR
        mse = np.mean((frame.astype(float) - output.astype(float)) ** 2)
        psnr = 10 * np.log10(255**2 / (mse + 1e-10))
        
        return output, psnr
    
    # ==================== 提取方法 ====================
    
    def extract_frame_tiled(self, frame: np.ndarray) -> np.ndarray:
        """
        分块提取水印 - 与 tiled 嵌入对应
        """
        H, W = frame.shape[:2]
        tile_size = self.image_size
        overlap = 16
        step = tile_size - overlap
        
        n_rows = max(1, int(np.ceil((H - overlap) / step)))
        n_cols = max(1, int(np.ceil((W - overlap) / step)))
        
        all_decoded = []
        
        with torch.no_grad():
            for i in range(n_rows):
                for j in range(n_cols):
                    y1 = min(i * step, H - tile_size)
                    x1 = min(j * step, W - tile_size)
                    y1 = max(0, y1)
                    x1 = max(0, x1)
                    y2 = min(y1 + tile_size, H)
                    x2 = min(x1 + tile_size, W)
                    
                    tile = frame[y1:y2, x1:x2].copy()
                    tile_h, tile_w = tile.shape[:2]
                    
                    if tile_h != tile_size or tile_w != tile_size:
                        padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                        padded[:tile_h, :tile_w] = tile
                        tile = padded
                    
                    tile_tensor = self.to_tensor(tile).unsqueeze(0).to(self.device)
                    tile_tensor = self._normalize(tile_tensor)
                    
                    decoded = self.model.decode(tile_tensor)
                    all_decoded.append(decoded.cpu().numpy())
        
        return np.concatenate(all_decoded, axis=0)
    
    def extract_frame(self, frame: np.ndarray, method: str = 'simple') -> np.ndarray:
        """
        从帧中提取水印
        
        Args:
            method: 'simple' | 'center' | 'tiled'
        """
        H, W = frame.shape[:2]
        
        if method == 'tiled':
            return self.extract_frame_tiled(frame)
        
        elif method == 'center':
            center_y = (H - self.image_size) // 2
            center_x = (W - self.image_size) // 2
            center_y = max(0, min(center_y, H - self.image_size))
            center_x = max(0, min(center_x, W - self.image_size))
            
            center_tile = frame[center_y:center_y+self.image_size, 
                                center_x:center_x+self.image_size]
            
            if center_tile.shape[0] == self.image_size and center_tile.shape[1] == self.image_size:
                center_tensor = self.to_tensor(center_tile).unsqueeze(0).to(self.device)
                center_tensor = self._normalize(center_tensor)
                
                with torch.no_grad():
                    decoded = self.model.decode(center_tensor)
                return decoded.cpu().numpy()
            return np.zeros((1, self.message_length))
        
        else:  # simple
            frame_small = cv2.resize(frame, (self.image_size, self.image_size),
                                      interpolation=cv2.INTER_AREA)
            frame_tensor = self.to_tensor(frame_small).unsqueeze(0).to(self.device)
            frame_tensor = self._normalize(frame_tensor)
            
            with torch.no_grad():
                decoded = self.model.decode(frame_tensor)
            return decoded.cpu().numpy()
    
    # ==================== 视频处理 ====================
    
    def embed_watermark_video(self, video_path: str, message: List[int],
                              output_path: str, method: str = 'tiled',
                              strength: float = 1.0) -> dict:
        """
        视频水印嵌入
        
        Args:
            method: 'tiled' | 'center' | 'resize'
        """
        print(f"\n{'='*60}")
        print(f"视频水印嵌入 (方法: {method}, 强度: {strength})")
        print(f"{'='*60}")
        
        # 读取视频
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"视频: {width}x{height}, {fps:.1f}fps, {total_frames}帧")
        
        # 准备消息
        message_tensor = torch.tensor(message, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # 准备输出
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        psnr_list = []
        
        # 选择嵌入方法
        if method == 'tiled':
            embed_func = self.embed_frame_tiled
        elif method == 'center':
            embed_func = self.embed_frame_center
        elif method == 'resize':
            embed_func = self.embed_frame_resize
        else:
            raise ValueError(f"未知方法: {method}")
        
        with torch.no_grad():
            for _ in tqdm(range(total_frames), desc="嵌入水印"):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # BGR -> RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 嵌入水印
                encoded_rgb, psnr = embed_func(frame_rgb, message_tensor, strength)
                
                psnr_list.append(psnr)
                
                # RGB -> BGR
                encoded_bgr = cv2.cvtColor(encoded_rgb, cv2.COLOR_RGB2BGR)
                out.write(encoded_bgr)
        
        cap.release()
        out.release()
        
        result = {
            'input': video_path,
            'output': output_path,
            'method': method,
            'strength': strength,
            'avg_psnr': float(np.mean(psnr_list)),
            'min_psnr': float(np.min(psnr_list)),
            'total_frames': total_frames
        }
        
        print(f"\n✓ 嵌入完成!")
        print(f"  平均PSNR: {result['avg_psnr']:.2f} dB")
        print(f"  输出: {output_path}")
        
        return result
    
    def extract_watermark_video(self, video_path: str,
                                original_message: Optional[List[int]] = None,
                                sample_frames: int = 30,
                                extract_method: str = 'simple') -> dict:
        """
        从视频提取水印
        
        Args:
            extract_method: 'simple' | 'center' | 'tiled'
        """
        print(f"\n提取水印: {os.path.basename(video_path)} (方法: {extract_method})")
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 采样帧
        if sample_frames > 0 and sample_frames < total_frames:
            indices = np.linspace(0, total_frames-1, sample_frames, dtype=int)
        else:
            indices = range(total_frames)
        
        all_decoded = []
        
        with torch.no_grad():
            for idx in tqdm(indices, desc="提取"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if not ret:
                    continue
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                decoded = self.extract_frame(frame_rgb, method=extract_method)
                all_decoded.append(decoded)
        
        cap.release()
        
        if not all_decoded:
            return {'error': '无法提取任何帧'}
        
        # 合并所有结果
        all_decoded = np.concatenate(all_decoded, axis=0)
        
        # 多数投票
        binary = (all_decoded > 0.5).astype(int)
        final_message = (np.mean(binary, axis=0) > 0.5).astype(int)
        
        # 计算置信度
        avg_probs = np.mean(all_decoded, axis=0)
        confidence = np.mean(np.abs(avg_probs - 0.5) * 2)
        
        result = {
            'extracted_message': ''.join(map(str, final_message)),
            'confidence': float(confidence),
            'num_samples': len(all_decoded)
        }
        
        if original_message is not None:
            original = np.array(original_message)
            accuracy = float(np.mean(final_message == original))
            result['accuracy'] = accuracy
            print(f"  准确率: {accuracy*100:.2f}%")
        
        return result