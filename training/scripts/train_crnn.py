#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CRNN模型训练脚本
包含完整的训练流程：数据加载、模型训练、验证、保存
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import json
import argparse
from tqdm import tqdm
import logging

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.crnn import CRNN

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OCRDataset(Dataset):
    """OCR数据集类"""
    
    def __init__(self, data_dir, labels_file, transform=None, img_height=32, img_width=128):
        self.data_dir = data_dir
        self.transform = transform
        self.img_height = img_height
        self.img_width = img_width
        
        # 字符集：数字 + 字母 + 空白
        self.characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        self.char_to_idx = {char: idx for idx, char in enumerate(self.characters)}
        self.idx_to_char = {idx: char for idx, char in enumerate(self.characters)}
        self.num_chars = len(self.characters)
        
        # 加载标签
        self.samples = self._load_labels(labels_file)
        
    def _load_labels(self, labels_file):
        """加载标签文件"""
        samples = []
        if os.path.exists(labels_file):
            with open(labels_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split('\t')
                        if len(parts) >= 2:
                            img_path = parts[0]
                            text = parts[1]
                            if os.path.exists(os.path.join(self.data_dir, img_path)):
                                samples.append((img_path, text))
        else:
            # 如果没有标签文件，创建一些示例数据
            logger.warning(f"Labels file {labels_file} not found, creating sample data")
            samples = self._create_sample_data()
        
        logger.info(f"Loaded {len(samples)} samples")
        return samples
    
    def _create_sample_data(self):
        """创建示例数据"""
        samples = []
        # 创建一些示例图片和标签
        for i in range(100):
            img_path = f"sample_{i:03d}.jpg"
            text = f"Sample{i:03d}"
            samples.append((img_path, text))
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, text = self.samples[idx]
        
        # 加载图片
        try:
            image = Image.open(os.path.join(self.data_dir, img_path)).convert('RGB')
        except:
            # 如果图片不存在，创建空白图片
            image = Image.new('RGB', (self.img_width, self.img_height), color='white')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 编码文本
        text_encoded = self._encode_text(text)
        
        return image, text_encoded, len(text)
    
    def _encode_text(self, text):
        """将文本编码为数字序列"""
        encoded = []
        for char in text:
            if char in self.char_to_idx:
                encoded.append(self.char_to_idx[char])
            else:
                encoded.append(0)  # 未知字符用0表示
        return torch.tensor(encoded, dtype=torch.long)

def collate_fn(batch):
    """自定义批处理函数"""
    images, texts, lengths = zip(*batch)
    
    # 堆叠图片
    images = torch.stack(images, 0)
    
    # 处理文本序列
    max_len = max(lengths)
    text_tensor = torch.zeros(len(batch), max_len, dtype=torch.long)
    
    for i, text in enumerate(texts):
        text_tensor[i, :len(text)] = text
    
    return images, text_tensor, torch.tensor(lengths, dtype=torch.long)

class CTCLoss(nn.Module):
    """CTC损失函数"""
    
    def __init__(self, blank=0):
        super(CTCLoss, self).__init__()
        self.blank = blank
        self.ctc_loss = nn.CTCLoss(blank=blank, reduction='mean', zero_infinity=True)
    
    def forward(self, logits, targets, input_lengths, target_lengths):
        """计算CTC损失"""
        # logits: [B, T, C] -> [T, B, C]
        logits = logits.permute(1, 0, 2)
        
        # 计算损失
        loss = self.ctc_loss(logits, targets, input_lengths, target_lengths)
        return loss

def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, (images, texts, lengths) in enumerate(pbar):
        images = images.to(device)
        texts = texts.to(device)
        lengths = lengths.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        
        # 计算输入长度（假设输出序列长度与输入图片宽度相关）
        input_lengths = torch.full((images.size(0),), outputs.size(1), dtype=torch.long, device=device)
        
        # 计算损失
        loss = criterion(outputs, texts, input_lengths, lengths)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # 更新进度条
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / num_batches
    logger.info(f'Epoch {epoch} - Average Loss: {avg_loss:.4f}')
    return avg_loss

def validate(model, dataloader, criterion, device):
    """验证模型"""
    model.eval()
    total_loss = 0
    num_batches = len(dataloader)
    
    with torch.no_grad():
        for images, texts, lengths in tqdm(dataloader, desc='Validation'):
            images = images.to(device)
            texts = texts.to(device)
            lengths = lengths.to(device)
            
            outputs = model(images)
            input_lengths = torch.full((images.size(0),), outputs.size(1), dtype=torch.long, device=device)
            
            loss = criterion(outputs, texts, input_lengths, lengths)
            total_loss += loss.item()
    
    avg_loss = total_loss / num_batches
    logger.info(f'Validation Loss: {avg_loss:.4f}')
    return avg_loss

def main():
    parser = argparse.ArgumentParser(description='Train CRNN model')
    parser.add_argument('--data_dir', default='training/data', help='Data directory')
    parser.add_argument('--labels_file', default='training/data/labels.txt', help='Labels file')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save_dir', default='models/crnn', help='Model save directory')
    parser.add_argument('--device', default='auto', help='Device (cpu/cuda/auto)')
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    logger.info(f'Using device: {device}')
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 数据变换
    transform = transforms.Compose([
        transforms.Resize((32, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # 创建数据集
    train_dataset = OCRDataset(args.data_dir, args.labels_file, transform)
    
    # 分割训练和验证集
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    # 创建模型
    model = CRNN(num_chars=train_dataset.dataset.num_chars).to(device)
    
    # 损失函数和优化器
    criterion = CTCLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    # 训练循环
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # 验证
        val_loss = validate(model, val_loader, criterion, device)
        
        # 学习率调度
        scheduler.step()
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'num_chars': train_dataset.dataset.num_chars,
                'characters': train_dataset.dataset.characters
            }, model_path)
            logger.info(f'Saved best model to {model_path}')
    
    # 保存最终模型
    final_model_path = os.path.join(args.save_dir, 'final_model.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'num_chars': train_dataset.dataset.num_chars,
        'characters': train_dataset.dataset.characters
    }, final_model_path)
    
    logger.info(f'Training completed. Final model saved to {final_model_path}')

if __name__ == '__main__':
    main()
