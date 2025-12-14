"""
视频水印测试主脚本
完整测试流程：嵌入 -> 攻击 -> 提取 -> 评估
"""

import os
import sys
import argparse
import json
from datetime import datetime
import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.network import VideoWatermarkSystem
from video_processor import (
    VideoWatermarkProcessor, 
    VideoAttackSimulator,
    generate_test_video_from_images
)


def test_single_video(processor, video_path, message, output_dir, attacks_to_test):
    """
    测试单个视频
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    video_output_dir = os.path.join(output_dir, video_name)
    os.makedirs(video_output_dir, exist_ok=True)
    
    results = {
        'video_name': video_name,
        'original_path': video_path,
        'message': ''.join(map(str, message)),
        'attacks': {}
    }
    
    # 1. 嵌入水印
    print(f"\n{'='*60}")
    print(f"测试视频: {video_name}")
    print(f"{'='*60}")
    
    encoded_path = os.path.join(video_output_dir, f'{video_name}_encoded.mp4')
    embed_result = processor.embed_watermark_video(video_path, message, encoded_path)
    results['embed_psnr'] = embed_result['avg_psnr']
    
    # 2. 无攻击提取测试
    if 'none' in attacks_to_test:
        print("\n--- 测试: 无攻击 ---")
        extract_result = processor.extract_watermark_video(
            encoded_path, message, sample_frames=30
        )
        results['attacks']['none'] = {
            'accuracy': extract_result.get('accuracy_vote', 0),
            'ber': extract_result.get('ber_vote', 1),
            'consistency': extract_result['frame_consistency_mean']
        }
    
    # 3. 各种攻击测试
    simulator = VideoAttackSimulator()
    
    # JPEG/H.264压缩
    if 'compression' in attacks_to_test:
        for crf in [23, 28, 35]:
            print(f"\n--- 测试: H.264压缩 (CRF={crf}) ---")
            attacked_path = os.path.join(video_output_dir, f'{video_name}_crf{crf}.mp4')
            simulator.compress_video(encoded_path, attacked_path, crf=crf)
            
            extract_result = processor.extract_watermark_video(
                attacked_path, message, sample_frames=30
            )
            results['attacks'][f'compression_crf{crf}'] = {
                'accuracy': extract_result.get('accuracy_vote', 0),
                'ber': extract_result.get('ber_vote', 1),
                'consistency': extract_result['frame_consistency_mean']
            }
    
    # 平台模拟
    if 'platform' in attacks_to_test:
        for platform in ['douyin', 'bilibili']:
            print(f"\n--- 测试: {platform}平台模拟 ---")
            attacked_path = os.path.join(video_output_dir, f'{video_name}_{platform}.mp4')
            try:
                simulator.simulate_platform_upload(encoded_path, attacked_path, platform)
                
                extract_result = processor.extract_watermark_video(
                    attacked_path, message, sample_frames=30
                )
                results['attacks'][f'platform_{platform}'] = {
                    'accuracy': extract_result.get('accuracy_vote', 0),
                    'ber': extract_result.get('ber_vote', 1),
                    'consistency': extract_result['frame_consistency_mean']
                }
            except Exception as e:
                print(f"  ⚠️ {platform}模拟失败: {e}")
                results['attacks'][f'platform_{platform}'] = {'error': str(e)}
    
    # 噪声
    if 'noise' in attacks_to_test:
        for noise_level in [0.02, 0.05]:
            print(f"\n--- 测试: 噪声 (level={noise_level}) ---")
            attacked_path = os.path.join(video_output_dir, f'{video_name}_noise{noise_level}.mp4')
            simulator.add_noise_to_video(encoded_path, attacked_path, noise_level)
            
            extract_result = processor.extract_watermark_video(
                attacked_path, message, sample_frames=30
            )
            results['attacks'][f'noise_{noise_level}'] = {
                'accuracy': extract_result.get('accuracy_vote', 0),
                'ber': extract_result.get('ber_vote', 1),
                'consistency': extract_result['frame_consistency_mean']
            }
    
    # 裁剪
    if 'crop' in attacks_to_test:
        for crop_ratio in [0.9, 0.8]:
            print(f"\n--- 测试: 裁剪 (保留{crop_ratio*100:.0f}%) ---")
            attacked_path = os.path.join(video_output_dir, f'{video_name}_crop{crop_ratio}.mp4')
            try:
                simulator.crop_video(encoded_path, attacked_path, crop_ratio)
                
                extract_result = processor.extract_watermark_video(
                    attacked_path, message, sample_frames=30
                )
                results['attacks'][f'crop_{crop_ratio}'] = {
                    'accuracy': extract_result.get('accuracy_vote', 0),
                    'ber': extract_result.get('ber_vote', 1),
                    'consistency': extract_result['frame_consistency_mean']
                }
            except Exception as e:
                print(f"  ⚠️ 裁剪失败: {e}")
    
    return results


def generate_video_report(all_results, output_dir):
    """
    生成视频测试报告
    """
    report_path = os.path.join(output_dir, 'video_test_report.json')
    
    # 保存JSON报告
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # 生成汇总表格
    print("\n" + "="*80)
    print("视频水印测试汇总报告")
    print("="*80)
    
    # 收集所有攻击类型
    all_attacks = set()
    for result in all_results:
        all_attacks.update(result['attacks'].keys())
    all_attacks = sorted(all_attacks)
    
    # 打印表头
    print(f"\n{'视频名称':<20} {'嵌入PSNR':>10}", end='')
    for attack in all_attacks[:5]:  # 只显示前5种攻击
        print(f" {attack[:12]:>12}", end='')
    print()
    print("-"*80)
    
    # 打印每个视频的结果
    for result in all_results:
        print(f"{result['video_name']:<20} {result['embed_psnr']:>10.2f}", end='')
        for attack in all_attacks[:5]:
            if attack in result['attacks'] and 'accuracy' in result['attacks'][attack]:
                acc = result['attacks'][attack]['accuracy'] * 100
                print(f" {acc:>11.1f}%", end='')
            else:
                print(f" {'N/A':>12}", end='')
        print()
    
    # 计算平均值
    print("-"*80)
    print(f"{'平均':<20}", end='')
    avg_psnr = np.mean([r['embed_psnr'] for r in all_results])
    print(f" {avg_psnr:>10.2f}", end='')
    
    for attack in all_attacks[:5]:
        accs = []
        for result in all_results:
            if attack in result['attacks'] and 'accuracy' in result['attacks'][attack]:
                accs.append(result['attacks'][attack]['accuracy'])
        if accs:
            print(f" {np.mean(accs)*100:>11.1f}%", end='')
        else:
            print(f" {'N/A':>12}", end='')
    print()
    
    # 生成可视化
    generate_video_visualization(all_results, output_dir)
    
    print(f"\n✓ 报告已保存: {report_path}")


def generate_video_visualization(all_results, output_dir):
    """
    生成视频测试可视化图表
    """
    # 收集数据
    attacks_data = {}
    for result in all_results:
        for attack, data in result['attacks'].items():
            if 'accuracy' in data:
                if attack not in attacks_data:
                    attacks_data[attack] = []
                attacks_data[attack].append(data['accuracy'] * 100)
    
    # 计算平均准确率
    attack_names = []
    avg_accuracies = []
    std_accuracies = []
    
    for attack, accs in sorted(attacks_data.items()):
        attack_names.append(attack)
        avg_accuracies.append(np.mean(accs))
        std_accuracies.append(np.std(accs))
    
    # 绘图
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(attack_names))
    bars = ax.bar(x, avg_accuracies, yerr=std_accuracies, capsize=5,
                  color='steelblue', alpha=0.8, edgecolor='black')
    
    # 添加数值标签
    for bar, acc in zip(bars, avg_accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 添加阈值线
    ax.axhline(y=90, color='green', linestyle='--', alpha=0.7, label='90% 阈值')
    ax.axhline(y=50, color='red', linestyle=':', alpha=0.5, label='随机猜测')
    
    ax.set_xlabel('攻击类型', fontsize=12, fontweight='bold')
    ax.set_ylabel('水印提取准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('视频水印鲁棒性测试结果', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(attack_names, rotation=45, ha='right', fontsize=10)
    ax.set_ylim(0, 110)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'video_robustness_results.png'), 
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'video_robustness_results.pdf'), 
                bbox_inches='tight')
    plt.close()
    
    print(f"✓ 可视化图表已保存")


def main():
    parser = argparse.ArgumentParser(description='视频水印测试')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')
    parser.add_argument('--video_dir', type=str, default='./data/test_videos',
                        help='测试视频目录')
    parser.add_argument('--output_dir', type=str, default='./results/video_test',
                        help='输出目录')
    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--message_length', type=int, default=32)
    parser.add_argument('--generate_test', action='store_true',
                        help='从图像生成测试视频')
    parser.add_argument('--image_dir', type=str, default='./data/val2017',
                        help='用于生成测试视频的图像目录')
    
    args = parser.parse_args()
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    print(f"加载模型: {args.checkpoint}")
    model = VideoWatermarkSystem(message_length=args.message_length).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ 模型加载成功")
    
    # 创建处理器
    processor = VideoWatermarkProcessor(
        model, device, 
        image_size=args.image_size,
        message_length=args.message_length
    )
    
    # 如果需要，生成测试视频
    if args.generate_test:
        print("\n生成测试视频...")
        os.makedirs(args.video_dir, exist_ok=True)
        test_video_path = os.path.join(args.video_dir, 'generated_test.mp4')
        generate_test_video_from_images(
            args.image_dir, 
            test_video_path,
            num_frames=90,  # 3秒 @ 30fps
            fps=30
        )
    
    # 获取测试视频列表
    video_files = []
    for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv']:
        import glob
        video_files.extend(glob.glob(os.path.join(args.video_dir, ext)))
    
    if not video_files:
        print(f"⚠️ 未找到测试视频，请将视频放入 {args.video_dir}")
        print("  或使用 --generate_test 从图像生成测试视频")
        return
    
    print(f"\n找到 {len(video_files)} 个测试视频")
    
    # 定义水印消息
    message = [1, 0, 1, 1, 0, 0, 1, 0,
               1, 1, 0, 1, 0, 1, 0, 0,
               1, 0, 1, 0, 1, 1, 0, 1,
               0, 1, 0, 1, 1, 0, 0, 1]
    print(f"水印消息: {''.join(map(str, message))}")
    
    # 定义要测试的攻击类型
    attacks_to_test = ['none', 'compression', 'noise', 'crop']
    # 如果安装了ffmpeg，可以测试平台模拟
    # attacks_to_test.append('platform')
    
    # 测试每个视频
    all_results = []
    for video_path in video_files:
        try:
            result = test_single_video(
                processor, video_path, message, output_dir, attacks_to_test
            )
            all_results.append(result)
        except Exception as e:
            print(f"⚠️ 处理视频失败 {video_path}: {e}")
            import traceback
            traceback.print_exc()
    
    # 生成报告
    if all_results:
        generate_video_report(all_results, output_dir)
    
    print(f"\n{'='*60}")
    print("✓ 视频测试完成！")
    print(f"结果保存在: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()