"""
视频水印测试 V2 - 修复版
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.network import VideoWatermarkSystem
from video_processor_v2 import VideoWatermarkProcessorV2


def create_comparison_demo(processor, video_path, message, output_dir):
    """
    创建方法对比演示
    """
    print("\n创建方法对比演示...")
    
    # 读取一帧
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("无法读取视频帧")
        return
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    message_tensor = torch.tensor(message, dtype=torch.float32).unsqueeze(0).to(processor.device)
    
    # 测试不同方法 - (嵌入方法, 提取方法, 强度)
    methods = [
        ('center', 'center', 1.0),
        ('resize', 'simple', 1.0),
    ]
    
    results = []
    
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    
    # 原图
    axes[0].imshow(frame_rgb)
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    for i, (embed_method, extract_method, strength) in enumerate(methods):
        # 嵌入
        if embed_method == 'center':
            encoded, psnr = processor.embed_frame_center(frame_rgb, message_tensor, strength)
        elif embed_method == 'resize':
            encoded, psnr = processor.embed_frame_resize(frame_rgb, message_tensor, strength)
        
        # 提取验证
        decoded = processor.extract_frame(encoded, method=extract_method)
        binary = (decoded > 0.5).astype(int)
        final = (np.mean(binary, axis=0) > 0.5).astype(int)
        accuracy = np.mean(final == np.array(message)) * 100
        
        results.append({
            'method': embed_method,
            'extract': extract_method,
            'psnr': psnr,
            'accuracy': accuracy
        })
        
        axes[i + 1].imshow(encoded)
        axes[i + 1].set_title(f'{embed_method}\nPSNR={psnr:.1f}dB, Acc={accuracy:.1f}%', 
                              fontsize=11, fontweight='bold')
        axes[i + 1].axis('off')
    
    plt.suptitle('Watermark Methods Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'method_comparison.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print("✓ 对比图保存: method_comparison.png")
    
    # 打印结果表格
    print("\n方法对比结果:")
    print("-" * 60)
    print(f"{'嵌入方法':<12} {'提取方法':<12} {'PSNR (dB)':<12} {'准确率 (%)':<12}")
    print("-" * 60)
    for r in results:
        print(f"{r['method']:<12} {r['extract']:<12} {r['psnr']:<12.2f} {r['accuracy']:<12.1f}")
    print("-" * 60)
    
    return results


def test_video_attacks(processor, encoded_path, message, output_dir, embed_method='center'):
    """
    测试各种攻击
    """
    results = {}
    video_name = os.path.splitext(os.path.basename(encoded_path))[0]
    
    # 根据嵌入方法选择提取方法
    method_mapping = {
        'center': 'center',
        'resize': 'simple',
    }
    extract_method = method_mapping.get(embed_method, 'simple')
    
    print(f"嵌入方法: {embed_method}, 提取方法: {extract_method}")
    
    # 1. 无攻击
    print("\n测试: 无攻击")
    result = processor.extract_watermark_video(
        encoded_path, message, sample_frames=20, extract_method=extract_method
    )
    results['none'] = result.get('accuracy', 0)
    
    # 2. JPEG压缩
    for quality in [90, 70, 50]:
        print(f"\n测试: 重编码 (quality={quality})")
        attacked_path = os.path.join(output_dir, f'{video_name}_q{quality}.avi')
        
        cap = cv2.VideoCapture(encoded_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(attacked_path, fourcc, fps, (width, height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, encoded = cv2.imencode('.jpg', frame, encode_param)
            decoded_frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            out.write(decoded_frame)
        
        cap.release()
        out.release()
        
        result = processor.extract_watermark_video(
            attacked_path, message, sample_frames=20, extract_method=extract_method
        )
        results[f'jpeg_q{quality}'] = result.get('accuracy', 0)
    
    # 3. 添加噪声
    for noise_std in [5, 10, 20]:
        print(f"\n测试: 噪声 (std={noise_std})")
        attacked_path = os.path.join(output_dir, f'{video_name}_noise{noise_std}.mp4')
        
        cap = cv2.VideoCapture(encoded_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(attacked_path, fourcc, fps, (width, height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            noise = np.random.normal(0, noise_std, frame.shape).astype(np.float32)
            noisy = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            out.write(noisy)
        
        cap.release()
        out.release()
        
        result = processor.extract_watermark_video(
            attacked_path, message, sample_frames=20, extract_method=extract_method
        )
        results[f'noise_std{noise_std}'] = result.get('accuracy', 0)
    
    # 4. 缩放
    for scale in [0.75, 0.5]:
        print(f"\n测试: 缩放 ({scale}x)")
        attacked_path = os.path.join(output_dir, f'{video_name}_scale{scale}.mp4')
        
        cap = cv2.VideoCapture(encoded_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        new_w, new_h = int(width * scale), int(height * scale)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(attacked_path, fourcc, fps, (width, height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            restored = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
            out.write(restored)
        
        cap.release()
        out.release()
        
        result = processor.extract_watermark_video(
            attacked_path, message, sample_frames=20, extract_method=extract_method
        )
        results[f'scale_{scale}'] = result.get('accuracy', 0)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='视频水印测试')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best.pth')
    parser.add_argument('--video', type=str, help='输入视频路径')
    parser.add_argument('--video_dir', type=str, default='./data/test_videos',
                        help='视频文件夹路径（批量测试）')
    parser.add_argument('--output_dir', type=str, default='./results/video_test_v2')
    parser.add_argument('--strength', type=float, default=1.0)
    parser.add_argument('--method', type=str, default='center',
                        choices=['center', 'resize'], help='嵌入方法（推荐center）')
    
    args = parser.parse_args()
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 加载模型
    print(f"加载模型: {args.checkpoint}")
    model = VideoWatermarkSystem(message_length=32).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建处理器
    processor = VideoWatermarkProcessorV2(model, device, image_size=128, message_length=32)
    
    # 水印消息
    message = [1,0,1,1,0,0,1,0, 1,1,0,1,0,1,0,0, 
               1,0,1,0,1,1,0,1, 0,1,0,1,1,0,0,1]
    print(f"水印消息: {''.join(map(str, message))}")
    
    # 获取视频
    if args.video and os.path.exists(args.video):
        video_path = args.video
    else:
        import glob
        video_files = []
        for ext in ['mp4', 'avi', 'mov', 'MP4', 'AVI', 'MOV']:
            video_files.extend(glob.glob(os.path.join(args.video_dir, f'*.{ext}')))
        if video_files:
            video_path = video_files[0]
            print(f"使用视频: {video_path}")
        else:
            print("未找到视频文件！")
            return
    
    # 1. 对比演示
    create_comparison_demo(processor, video_path, message, output_dir)
    
    # 2. 嵌入水印
    print(f"\n{'='*60}")
    print(f"嵌入水印 (方法: {args.method}, 强度: {args.strength})")
    print(f"{'='*60}")
    
    encoded_path = os.path.join(output_dir, 'watermarked.mp4')
    embed_result = processor.embed_watermark_video(
        video_path, message, encoded_path,
        method=args.method, strength=args.strength
    )
    
    # 3. 攻击测试
    print(f"\n{'='*60}")
    print("攻击鲁棒性测试")
    print(f"{'='*60}")
    
    attack_results = test_video_attacks(
        processor, encoded_path, message, output_dir, 
        embed_method=args.method
    )
    
    # 4. 汇总结果
    print(f"\n{'='*60}")
    print("测试结果汇总")
    print(f"{'='*60}")
    print(f"\n嵌入质量: PSNR = {embed_result['avg_psnr']:.2f} dB")
    print(f"\n攻击测试结果:")
    print("-" * 40)
    print(f"{'攻击类型':<20} {'准确率 (%)':<15}")
    print("-" * 40)
    for attack, acc in sorted(attack_results.items()):
        print(f"{attack:<20} {acc*100:<15.1f}")
    print("-" * 40)
    
    # 计算平均准确率
    avg_acc = np.mean(list(attack_results.values())) * 100
    print(f"{'平均':<20} {avg_acc:<15.1f}")
    
    # 保存结果
    final_result = {
        'embed': embed_result,
        'attacks': {k: float(v) for k, v in attack_results.items()},
        'message': ''.join(map(str, message)),
        'settings': {
            'method': args.method,
            'strength': args.strength
        }
    }
    
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(final_result, f, indent=2)
    
    print(f"\n✓ 所有结果保存在: {output_dir}")


if __name__ == '__main__':
    main()