"""
训练脚本
"""

import os
import sys
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.network import VideoWatermarkSystem
from attacks.attack_layer import CombinedAttack
from utils.dataset import get_dataloader
from utils.metrics import calculate_psnr, calculate_ssim, calculate_ber


class Trainer:
    """
    训练器类
    """
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 创建模型
        self.model = VideoWatermarkSystem(
            message_length=config.message_length,
            use_discriminator=config.use_gan
        ).to(self.device)
        
        # 创建攻击层
        self.attack_layer = CombinedAttack(
            attacks=('none', 'jpeg', 'noise', 'blur', 'crop', 'resize', 'color'),
            attack_prob=config.attack_prob
        ).to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            betas=(0.9, 0.999)
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=config.lr_decay_step,
            gamma=0.5
        )
        
        # 损失函数
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        
        # 创建数据加载器
        self.train_loader = get_dataloader(
            config.train_data,
            batch_size=config.batch_size,
            image_size=config.image_size,
            message_length=config.message_length,
            num_workers=config.num_workers
        )
        
        # TensorBoard
        log_dir = os.path.join(config.log_dir, datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.writer = SummaryWriter(log_dir)
        
        # 保存路径
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        
        # 训练状态
        self.global_step = 0
        self.best_accuracy = 0
    
    def compute_loss(self, image, encoded_image, message, decoded_message):
        """
        计算总损失
        
        Loss = λ1 * L_image + λ2 * L_message
        
        其中：
        - L_image: 图像质量损失 (MSE)
        - L_message: 消息提取损失 (BCE)
        """
        # 图像质量损失
        image_loss = self.mse_loss(encoded_image, image)
        
        # 消息提取损失
        message_loss = self.bce_loss(decoded_message, message)
        
        # 总损失
        total_loss = (self.config.lambda_image * image_loss + 
                     self.config.lambda_message * message_loss)
        
        return total_loss, image_loss, message_loss
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        
        epoch_losses = {
            'total': [], 'image': [], 'message': []
        }
        epoch_metrics = {
            'psnr': [], 'accuracy': []
        }
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, (images, messages) in enumerate(pbar):
            images = images.to(self.device)
            messages = messages.to(self.device)
            
            # 前向传播
            encoded_images, attacked_images, decoded_messages = self.model(
                images, messages, self.attack_layer
            )
            
            # 计算损失
            total_loss, image_loss, message_loss = self.compute_loss(
                images, encoded_images, messages, decoded_messages
            )
            
            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # 计算指标
            with torch.no_grad():
                # PSNR
                psnr = calculate_psnr(images, encoded_images)
                
                # 准确率
                pred_messages = (decoded_messages > 0.5).float()
                accuracy = (pred_messages == messages).float().mean().item()
            
            # 记录
            epoch_losses['total'].append(total_loss.item())
            epoch_losses['image'].append(image_loss.item())
            epoch_losses['message'].append(message_loss.item())
            epoch_metrics['psnr'].append(psnr)
            epoch_metrics['accuracy'].append(accuracy)
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'psnr': f"{psnr:.2f}",
                'acc': f"{accuracy*100:.1f}%"
            })
            
            # TensorBoard记录
            if self.global_step % 100 == 0:
                self.writer.add_scalar('Loss/total', total_loss.item(), self.global_step)
                self.writer.add_scalar('Loss/image', image_loss.item(), self.global_step)
                self.writer.add_scalar('Loss/message', message_loss.item(), self.global_step)
                self.writer.add_scalar('Metrics/PSNR', psnr, self.global_step)
                self.writer.add_scalar('Metrics/Accuracy', accuracy, self.global_step)
            
            self.global_step += 1
        
        # 返回epoch平均指标
        return {
            'loss': np.mean(epoch_losses['total']),
            'image_loss': np.mean(epoch_losses['image']),
            'message_loss': np.mean(epoch_losses['message']),
            'psnr': np.mean(epoch_metrics['psnr']),
            'accuracy': np.mean(epoch_metrics['accuracy'])
        }
    
    def evaluate(self, attack_type='none'):
        """
        评估模型在特定攻击下的性能
        """
        self.model.eval()
        
        psnrs, accuracies = [], []
        
        with torch.no_grad():
            for images, messages in self.train_loader:
                images = images.to(self.device)
                messages = messages.to(self.device)
                
                # 编码
                encoded_images = self.model.encode(images, messages)
                
                # 攻击
                attacked_images = self.attack_layer(encoded_images, attack_type)
                
                # 解码
                decoded_messages = self.model.decode(attacked_images)
                
                # 计算指标
                psnr = calculate_psnr(images, encoded_images)
                pred_messages = (decoded_messages > 0.5).float()
                accuracy = (pred_messages == messages).float().mean().item()
                
                psnrs.append(psnr)
                accuracies.append(accuracy)
                
                # 只评估一部分
                if len(psnrs) >= 50:
                    break
        
        return {
            'psnr': np.mean(psnrs),
            'accuracy': np.mean(accuracies)
        }
    
    def save_checkpoint(self, epoch, metrics):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        # 保存最新
        path = os.path.join(self.config.checkpoint_dir, 'latest.pth')
        torch.save(checkpoint, path)
        
        # 保存最佳
        if metrics['accuracy'] > self.best_accuracy:
            self.best_accuracy = metrics['accuracy']
            best_path = os.path.join(self.config.checkpoint_dir, 'best.pth')
            torch.save(checkpoint, best_path)
            print(f"  ✓ 保存最佳模型 (accuracy: {self.best_accuracy*100:.2f}%)")
    
    def train(self):
        """完整训练流程"""
        print(f"\n{'='*60}")
        print("开始训练")
        print(f"{'='*60}")
        print(f"训练数据: {self.config.train_data}")
        print(f"批次大小: {self.config.batch_size}")
        print(f"图像大小: {self.config.image_size}")
        print(f"消息长度: {self.config.message_length} bits")
        print(f"总epochs: {self.config.epochs}")
        print(f"{'='*60}\n")
        
        for epoch in range(1, self.config.epochs + 1):
            # 训练一个epoch
            metrics = self.train_epoch(epoch)
            
            # 学习率调整
            self.scheduler.step()
            
            # 打印epoch结果
            print(f"\nEpoch {epoch} 结果:")
            print(f"  Loss: {metrics['loss']:.4f}")
            print(f"  PSNR: {metrics['psnr']:.2f} dB")
            print(f"  Accuracy: {metrics['accuracy']*100:.2f}%")
            
            # 评估不同攻击
            if epoch % 5 == 0:
                print("\n  各攻击类型评估:")
                for attack in ['none', 'jpeg', 'noise', 'crop']:
                    eval_metrics = self.evaluate(attack)
                    print(f"    {attack}: PSNR={eval_metrics['psnr']:.2f}, "
                          f"Acc={eval_metrics['accuracy']*100:.2f}%")
            
            # 保存检查点
            self.save_checkpoint(epoch, metrics)
        
        print(f"\n{'='*60}")
        print("训练完成！")
        print(f"最佳准确率: {self.best_accuracy*100:.2f}%")
        print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='训练视频水印模型')
    
    # 数据参数
    parser.add_argument('--train_data', type=str, default='./data/train2017',
                       help='训练数据目录')
    parser.add_argument('--image_size', type=int, default=128,
                       help='图像大小')
    parser.add_argument('--message_length', type=int, default=32,
                       help='水印消息长度(bits)')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练epochs数')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--lr_decay_step', type=int, default=20,
                       help='学习率衰减步数')
    
    # 损失权重
    parser.add_argument('--lambda_image', type=float, default=1.0,
                       help='图像损失权重')
    parser.add_argument('--lambda_message', type=float, default=0.7,
                       help='消息损失权重')
    
    # 攻击参数
    parser.add_argument('--attack_prob', type=float, default=0.8,
                       help='训练时攻击概率')
    
    # 其他
    parser.add_argument('--use_gan', action='store_true',
                       help='是否使用GAN判别器')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='检查点保存目录')
    parser.add_argument('--log_dir', type=str, default='./results/logs',
                       help='TensorBoard日志目录')
    
    config = parser.parse_args()
    
    # 创建训练器并开始训练
    trainer = Trainer(config)
    trainer.train()


if __name__ == '__main__':
    main()