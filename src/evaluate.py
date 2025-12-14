"""
完整评估脚本
测试模型在各种攻击下的性能
"""

import os
import sys
import argparse
import json
from collections import defaultdict

import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.network import VideoWatermarkSystem
from attacks.attack_layer import CombinedAttack
from utils.dataset import get_dataloader
from utils.metrics import calculate_all_metrics


class Evaluator:
    """
    模型评估器
    """
    def __init__(self, checkpoint_path, config):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config
        
        # 加载模型
        self.model = VideoWatermarkSystem(
            message_length=config.message_length
        ).to(self.device)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"模型加载完成: {checkpoint_path}")
        print(f"训练epoch: {checkpoint['epoch']}")
        
        # 攻击层
        self.attack_layer = CombinedAttack().to(self.device)
        
        # 数据加载器
        self.dataloader = get_dataloader(
            config.test_data,
            batch_size=config.batch_size,
            image_size=config.image_size,
            message_length=config.message_length,
            shuffle=False
        )
    
    def evaluate_attack(self, attack_type, num_samples=500):
        """
        评估特定攻击类型
        """
        metrics_list = defaultdict(list)
        
        sample_count = 0
        
        with torch.no_grad():
            for images, messages in tqdm(self.dataloader, desc=f'Testing {attack_type}'):
                if sample_count >= num_samples:
                    break
                
                images = images.to(self.device)
                messages = messages.to(self.device)
                
                # 编码
                encoded_images = self.model.encode(images, messages)
                
                # 攻击
                attacked_images = self.attack_layer(encoded_images, attack_type)
                
                # 解码
                decoded_messages = self.model.decode(attacked_images)
                
                # 计算指标
                metrics = calculate_all_metrics(
                    images, encoded_images,
                    messages, decoded_messages
                )
                
                for k, v in metrics.items():
                    metrics_list[k].append(v)
                
                sample_count += images.size(0)
        
        # 计算平均值和标准差
        results = {}
        for k, v in metrics_list.items():
            results[k] = {
                'mean': np.mean(v),
                'std': np.std(v)
            }
        
        return results
    
    def run_full_evaluation(self):
        """
        运行完整评估
        """
        attack_types = [
            'none',      # 无攻击
            'jpeg',      # JPEG压缩
            'noise',     # 高斯噪声
            'blur',      # 高斯模糊
            'crop',      # 随机裁剪
            'resize',    # 分辨率缩放
            'color',     # 颜色抖动
            'screen',    # 屏幕截图模拟
            'combined'   # 组合攻击
        ]
        
        all_results = {}
        
        print("\n" + "=" * 60)
        print("开始完整评估")
        print("=" * 60)
        
        for attack in attack_types:
            print(f"\n评估攻击类型: {attack}")
            results = self.evaluate_attack(attack)
            all_results[attack] = results
            
            print(f"  PSNR: {results['psnr']['mean']:.2f} ± {results['psnr']['std']:.2f} dB")
            print(f"  SSIM: {results['ssim']['mean']:.4f} ± {results['ssim']['std']:.4f}")
            print(f"  BER:  {results['ber']['mean']*100:.2f} ± {results['ber']['std']*100:.2f} %")
            print(f"  Acc:  {results['accuracy']['mean']*100:.2f} ± {results['accuracy']['std']*100:.2f} %")
        
        return all_results
    
    def generate_report(self, results, output_dir):
        """
        生成评估报告和可视化
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 保存JSON结果
        json_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(json_path, 'w') as f:
            # 转换为可序列化格式
            serializable_results = {}
            for attack, metrics in results.items():
                serializable_results[attack] = {
                    k: {'mean': float(v['mean']), 'std': float(v['std'])}
                    for k, v in metrics.items()
                }
            json.dump(serializable_results, f, indent=2)
        
        # 2. 生成性能表格（用于论文）
        self._generate_latex_table(results, output_dir)
        
        # 3. 生成可视化图表
        self._generate_plots(results, output_dir)
        
        print(f"\n报告已保存到: {output_dir}")
    
    def _generate_latex_table(self, results, output_dir):
        """生成LaTeX格式的表格"""
        latex = """
\\begin{table}[h]
\\centering
\\caption{不同攻击下的水印性能评估}
\\label{tab:attack_results}
\\begin{tabular}{lcccc}
\\hline
攻击类型 & PSNR (dB) & SSIM & BER (\\%) & Accuracy (\\%) \\\\
\\hline
"""
        attack_names_cn = {
            'none': '无攻击',
            'jpeg': 'JPEG压缩',
            'noise': '高斯噪声',
            'blur': '高斯模糊',
            'crop': '随机裁剪',
            'resize': '分辨率缩放',
            'color': '颜色抖动',
            'screen': '屏幕截图',
            'combined': '组合攻击'
        }
        
        for attack, metrics in results.items():
            name = attack_names_cn.get(attack, attack)
            psnr = f"{metrics['psnr']['mean']:.2f}"
            ssim_val = f"{metrics['ssim']['mean']:.4f}"
            ber = f"{metrics['ber']['mean']*100:.2f}"
            acc = f"{metrics['accuracy']['mean']*100:.2f}"
            
            latex += f"{name} & {psnr} & {ssim_val} & {ber} & {acc} \\\\\n"
        
        latex += """\\hline
\\end{tabular}
\\end{table}
"""
        
        with open(os.path.join(output_dir, 'table.tex'), 'w', encoding='utf-8') as f:
            f.write(latex)
    
    def _generate_plots(self, results, output_dir):
        """生成可视化图表"""
        attacks = list(results.keys())
        
        # 图1: 准确率柱状图
        plt.figure(figsize=(12, 5))
        
        accuracies = [results[a]['accuracy']['mean'] * 100 for a in attacks]
        acc_stds = [results[a]['accuracy']['std'] * 100 for a in attacks]
        
        bars = plt.bar(attacks, accuracies, yerr=acc_stds, capsize=5,
                       color='steelblue', alpha=0.8)
        
        plt.xlabel('Attack Type', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.title('Watermark Extraction Accuracy under Different Attacks', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 105)
        
        # 添加数值标签
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'accuracy_comparison.png'), dpi=300)
        plt.savefig(os.path.join(output_dir, 'accuracy_comparison.pdf'))
        plt.close()
        
        # 图2: PSNR柱状图
        plt.figure(figsize=(10, 5))
        
        # 只显示无攻击时的PSNR（编码质量）
        psnr = results['none']['psnr']['mean']
        ssim_val = results['none']['ssim']['mean']
        
        metrics = ['PSNR (dB)', 'SSIM×100']
        values = [psnr, ssim_val * 100]
        
        plt.bar(metrics, values, color=['coral', 'mediumseagreen'], alpha=0.8)
        plt.title('Encoded Image Quality Metrics', fontsize=14)
        plt.ylabel('Value', fontsize=12)
        
        for i, v in enumerate(values):
            plt.text(i, v + 1, f'{v:.2f}', ha='center', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'quality_metrics.png'), dpi=300)
        plt.close()
        
        # 图3: 雷达图
        self._plot_radar(results, output_dir)
    
    def _plot_radar(self, results, output_dir):
        """绘制雷达图对比"""
        import matplotlib.pyplot as plt
        from math import pi
        
        attacks = ['none', 'jpeg', 'noise', 'crop', 'resize']
        
        # 准备数据
        accuracies = [results[a]['accuracy']['mean'] for a in attacks]
        
        # 雷达图参数
        categories = ['无攻击', 'JPEG', '噪声', '裁剪', '缩放']
        N = len(categories)
        
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        
        values = accuracies + [accuracies[0]]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        ax.plot(angles, values, 'o-', linewidth=2, label='Our Method')
        ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12)
        ax.set_ylim(0, 1)
        
        plt.title('Robustness under Different Attacks', fontsize=14, pad=20)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'radar_chart.png'), dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型检查点路径')
    parser.add_argument('--test_data', type=str, default='./data/val2017',
                       help='测试数据目录')
    parser.add_argument('--output_dir', type=str, default='./results/evaluation',
                       help='输出目录')
    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--message_length', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=32)
    
    config = parser.parse_args()
    
    # 运行评估
    evaluator = Evaluator(config.checkpoint, config)
    results = evaluator.run_full_evaluation()
    evaluator.generate_report(results, config.output_dir)


if __name__ == '__main__':
    main()