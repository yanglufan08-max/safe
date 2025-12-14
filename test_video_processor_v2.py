"""
VideoWatermarkProcessorV2.extract_frame_tiled 方法的全面单元测试
测试覆盖正常情况、边界情况和异常情况
"""

import unittest
import torch
import numpy as np
import cv2
from unittest.mock import Mock, MagicMock, patch
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from video_processor_v2 import VideoWatermarkProcessorV2


class MockModel:
    """模拟的水印模型"""
    def __init__(self, device='cpu'):
        self.device = device
    
    def decode(self, tensor):
        # 模拟返回一个随机的水印消息
        batch_size = tensor.shape[0]
        return torch.rand(batch_size, 32)  # 假设message_length=32


class TestExtractFrameTiled(unittest.TestCase):
    """测试 extract_frame_tiled 方法"""
    
    def setUp(self):
        """测试前的设置"""
        self.mock_model = MockModel()
        self.device = torch.device('cpu')
        self.image_size = 128
        self.message_length = 32
        
        self.processor = VideoWatermarkProcessorV2(
            model=self.mock_model,
            device=self.device,
            image_size=self.image_size,
            message_length=self.message_length
        )
    
    def create_test_frame(self, height, width, channels=3):
        """创建测试用的帧"""
        return np.random.randint(0, 255, (height, width, channels), dtype=np.uint8)
    
    def test_extract_frame_tiled_normal_case(self):
        """测试正常情况：大于tile_size的图像"""
        # 创建一个较大的测试帧 (300x200x3)
        frame = self.create_test_frame(200, 300)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 验证返回的形状
        expected_rows = max(1, int(np.ceil((200 - 16) / (128 - 16))))
        expected_cols = max(1, int(np.ceil((300 - 16) / (128 - 16))))
        expected_tiles = expected_rows * expected_cols
        
        self.assertEqual(result.shape[0], expected_tiles)
        self.assertEqual(result.shape[1], self.message_length)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1))
    
    def test_extract_frame_tiled_exact_tile_size(self):
        """测试正好等于tile_size的图像"""
        frame = self.create_test_frame(self.image_size, self.image_size)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该只有一个tile
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_smaller_than_tile_size(self):
        """测试小于tile_size的图像"""
        frame = self.create_test_frame(64, 64)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该只有一个tile，会被padding到tile_size
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_very_small_image(self):
        """测试非常小的图像 (10x10)"""
        frame = self.create_test_frame(10, 10)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该只有一个tile
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_single_row(self):
        """测试只有一行的tile情况"""
        frame = self.create_test_frame(100, 300)  # 高度小于tile_size，宽度大于
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该只有一行
        expected_cols = max(1, int(np.ceil((300 - 16) / (128 - 16))))
        self.assertEqual(result.shape[0], expected_cols)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_single_column(self):
        """测试只有一列的tile情况"""
        frame = self.create_test_frame(300, 100)  # 宽度小于tile_size，高度大于
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该只有一列
        expected_rows = max(1, int(np.ceil((300 - 16) / (128 - 16))))
        self.assertEqual(result.shape[0], expected_rows)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_large_image(self):
        """测试大图像 (1000x800)"""
        frame = self.create_test_frame(800, 1000)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 计算预期的tile数量
        expected_rows = max(1, int(np.ceil((800 - 16) / (128 - 16))))
        expected_cols = max(1, int(np.ceil((1000 - 16) / (128 - 16))))
        expected_tiles = expected_rows * expected_cols
        
        self.assertEqual(result.shape[0], expected_tiles)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_different_channels(self):
        """测试不同通道数的情况"""
        # 测试灰度图像 (单通道)
        frame_gray = np.random.randint(0, 255, (150, 150), dtype=np.uint8)
        
        # 应该能处理单通道图像
        result = self.processor.extract_frame_tiled(frame_gray)
        self.assertEqual(result.shape[1], self.message_length)
        
        # 测试4通道图像 (RGBA)
        frame_rgba = np.random.randint(0, 255, (150, 150, 4), dtype=np.uint8)
        result = self.processor.extract_frame_tiled(frame_rgba)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_edge_case_coordinates(self):
        """测试边界坐标计算"""
        # 测试边缘情况：图像尺寸略大于tile_size
        frame = self.create_test_frame(130, 130)  # 略大于128
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该有4个tile (2x2)
        self.assertEqual(result.shape[0], 4)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_zero_coordinates(self):
        """测试坐标为0的边界情况"""
        frame = self.create_test_frame(50, 50)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 应该处理边界坐标
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_model_call_validation(self):
        """测试模型调用的正确性"""
        frame = self.create_test_frame(150, 150)
        
        # 使用mock来跟踪模型调用
        original_decode = self.mock_model.decode
        call_count = 0
        call_tensors = []
        
        def track_decode(tensor):
            nonlocal call_count
            call_count += 1
            call_tensors.append(tensor.clone())
            return original_decode(tensor)
        
        self.mock_model.decode = track_decode
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 验证模型被调用的次数
        expected_calls = 4  # 2x2 grid
        self.assertEqual(call_count, expected_calls)
        
        # 验证每个调用tensor的形状
        for tensor in call_tensors:
            self.assertEqual(tensor.shape[0], 1)  # batch size
            self.assertEqual(tensor.shape[1], 3)  # channels
            self.assertEqual(tensor.shape[2], self.image_size)  # height
            self.assertEqual(tensor.shape[3], self.image_size)  # width
    
    def test_extract_frame_tiled_tensor_normalization(self):
        """测试tensor归一化"""
        frame = self.create_test_frame(100, 100)
        
        # 拦截_normalize调用
        normalized_values = []
        
        original_normalize = self.processor._normalize
        def track_normalize(tensor):
            normalized_values.append(tensor.clone())
            return original_normalize(tensor)
        
        self.processor._normalize = track_normalize
        
        self.processor.extract_frame_tiled(frame)
        
        # 验证输入tensor的范围 [0, 1]
        for tensor in normalized_values:
            self.assertTrue(torch.all(tensor >= 0))
            self.assertTrue(torch.all(tensor <= 1))
    
    @patch('torch.no_grad')
    def test_extract_frame_tiled_no_grad_context(self, mock_no_grad):
        """测试是否在torch.no_grad上下文中执行"""
        frame = self.create_test_frame(100, 100)
        
        # 设置context manager
        mock_no_grad.return_value.__enter__ = Mock(return_value=None)
        mock_no_grad.return_value.__exit__ = Mock(return_value=None)
        
        self.processor.extract_frame_tiled(frame)
        
        # 验证torch.no_grad被调用
        mock_no_grad.assert_called_once()
    
    def test_extract_frame_tiled_device_transfer(self):
        """测试设备转移"""
        frame = self.create_test_frame(100, 100)
        
        # 使用不同的设备
        device_gpu = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        processor_gpu = VideoWatermarkProcessorV2(
            model=self.mock_model,
            device=device_gpu,
            image_size=self.image_size,
            message_length=self.message_length
        )
        
        result = processor_gpu.extract_frame_tiled(frame)
        
        # 结果应该总是返回到CPU
        self.assertEqual(result.shape[1], self.message_length)
    
    def test_extract_frame_tiled_output_consistency(self):
        """测试输出的一致性"""
        frame = self.create_test_frame(150, 150)
        
        # 多次调用应该产生相同的结果
        result1 = self.processor.extract_frame_tiled(frame)
        result2 = self.processor.extract_frame_tiled(frame)
        
        # 由于模型是随机的，我们主要检查形状
        self.assertEqual(result1.shape, result2.shape)
        self.assertEqual(result1.shape[0], 4)  # 2x2 grid
        self.assertEqual(result1.shape[1], self.message_length)
    
    def test_extract_frame_tiled_memory_efficiency(self):
        """测试内存效率"""
        # 创建一个可能导致内存问题的较大帧
        frame = self.create_test_frame(500, 500)
        
        # 应该不会导致内存错误
        try:
            result = self.processor.extract_frame_tiled(frame)
            self.assertIsNotNone(result)
            self.assertEqual(result.shape[1], self.message_length)
        except MemoryError:
            self.fail("extract_frame_tiled caused a memory error")
    
    def test_extract_frame_tiled_type_validation(self):
        """测试输入类型验证"""
        # 测试numpy数组
        frame_np = self.create_test_frame(100, 100)
        result_np = self.processor.extract_frame_tiled(frame_np)
        self.assertIsInstance(result_np, np.ndarray)
        
        # 测试list输入 (应该被转换)
        frame_list = frame_np.tolist()
        result_list = self.processor.extract_frame_tiled(frame_list)
        self.assertIsInstance(result_list, np.ndarray)
    
    def test_extract_frame_tiled_value_range_preservation(self):
        """测试值范围保持"""
        # 创建特定值的帧
        frame = np.full((150, 150, 3), 128, dtype=np.uint8)
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 输出应该在合理范围内
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1))


class TestExtractFrameTiledIntegration(unittest.TestCase):
    """集成测试"""
    
    def setUp(self):
        """设置"""
        self.mock_model = MockModel()
        self.processor = VideoWatermarkProcessorV2(
            model=self.mock_model,
            device=torch.device('cpu'),
            image_size=128,
            message_length=32
        )
    
    def test_with_realistic_video_frame(self):
        """测试真实的视频帧"""
        # 创建一个更真实的帧 (带有渐变)
        height, width = 240, 320
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 创建渐变效果
        for y in range(height):
            for x in range(width):
                frame[y, x] = [
                    int(255 * y / height),  # Red gradient
                    int(255 * x / width),   # Green gradient  
                    128                     # Constant blue
                ]
        
        result = self.processor.extract_frame_tiled(frame)
        
        # 验证结果
        self.assertGreater(result.shape[0], 0)
        self.assertEqual(result.shape[1], 32)
    
    def test_computation_performance(self):
        """测试计算性能"""
        import time
        
        # 创建中等大小的帧
        frame = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # 测量执行时间
        start_time = time.time()
        result = self.processor.extract_frame_tiled(frame)
        end_time = time.time()
        
        execution_time = end_time - start_time
        
        # 应该在合理时间内完成 (例如1秒内)
        self.assertLess(execution_time, 1.0)
        self.assertIsNotNone(result)


if __name__ == '__main__':
    # 配置测试运行器
    unittest.main(verbosity=2)